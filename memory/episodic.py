"""Episodic event model + record/search (Phase 3.1).

Sources, never confused:
- source="agent": an observation or claim from a coding session. Useful, but
  NOT ground truth.
- source="git": a deterministic derivation from repository history.
- source="capture": tool activity recorded automatically by the OpenCode
  capture service (what the agent looked up). Searchable, but never
  presented as a finding.

Timestamps are injectable so tests never depend on wall-clock time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from memory import redact as redact_mod
from memory import store as store_mod
from memory import task_library


EVENT_TYPES = frozenset(
    {"investigation", "attempt", "decision", "observation", "git_change"}
)
SOURCES = frozenset({"agent", "git", "capture"})

# Optional lifecycle, kept in the payload so no schema change is needed and
# historical events (no status) stay valid:
#   payload["status"]: how much the recorder stands behind the claim.
#   payload["supersedes"]: ids of earlier events this one replaces.
# "superseded" is derived (a later event names it); never stored.
STATUSES = frozenset({"hypothesis", "observed", "verified"})
MAX_ACCEPTANCE_CHECKS = 6
MAX_ACCEPTANCE_CHARS = 180


def acceptance_checks(payload: dict) -> list[str]:
    """Return validated, bounded descriptions of expected behavior."""
    if "acceptance" not in payload:
        return []
    checks = payload["acceptance"]
    if not isinstance(checks, list) or not 1 <= len(checks) <= MAX_ACCEPTANCE_CHECKS:
        raise ValueError(f"acceptance must contain 1 to {MAX_ACCEPTANCE_CHECKS} checks")
    normalized = []
    for check in checks:
        if (not isinstance(check, str) or not 1 <= len(check.strip()) <= MAX_ACCEPTANCE_CHARS
                or any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in check)):
            raise ValueError(f"each acceptance check must be one line of up to {MAX_ACCEPTANCE_CHARS} characters")
        normalized.append(check.strip())
    return list(dict.fromkeys(normalized))


def _supersedes_ids(payload: dict) -> list[int]:
    value = payload.get("supersedes")
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    if not values or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values):
        raise ValueError("supersedes must be a positive event id or a list of them")
    return values


@dataclass(frozen=True)
class Event:
    id: int
    type: str
    timestamp: str
    source: str
    repo: str
    commit: str | None = None
    file: str | None = None
    symbol: str | None = None
    payload: dict = field(default_factory=dict)
    superseded_by: int | None = None
    task_id: str | None = None
    evidence: list[dict] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    search_tier: int = field(default=0, repr=False, compare=False)

    def as_record(self) -> dict:
        record = asdict(self)
        del record["search_tier"]
        if self.task_id is None:
            del record["task_id"]
        if not self.evidence:
            del record["evidence"]
        if not self.evidence_refs:
            del record["evidence_refs"]
        return record


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_event(
    *,
    type: str,
    source: str = "agent",
    timestamp: str | None = None,
    repo: str,
    commit: str | None = None,
    file: str | None = None,
    symbol: str | None = None,
    payload: dict | None = None,
    source_id: str | None = None,
) -> dict:
    """Normalize one event or raise ValueError describing the problem."""
    if type not in EVENT_TYPES:
        raise ValueError(
            f"unknown event type {type!r}; expected one of {sorted(EVENT_TYPES)}"
        )
    if source not in SOURCES:
        raise ValueError(
            f"unknown event source {source!r}; expected one of {sorted(SOURCES)}"
        )
    if not isinstance(repo, str) or not repo.strip():
        raise ValueError("repo must be a non-empty repository identity string")
    for label, value in (("commit", commit), ("file", file), ("symbol", symbol)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{label} must be a non-empty string or None")
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict or None")
    status = payload.get("status")
    if status is not None and status not in STATUSES:
        raise ValueError(f"unknown status {status!r}; expected one of {sorted(STATUSES)}")
    _supersedes_ids(payload)
    if "acceptance" in payload:
        if type != "decision":
            raise ValueError("acceptance checks belong on decisions")
        payload = {**payload, "acceptance": acceptance_checks(payload)}
    payload = redact_mod.redact_value(payload)
    try:
        payload_text = json.dumps(payload, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"payload is not JSON-serializable: {exc}") from exc
    return {
        "type": type,
        "timestamp": timestamp or utcnow_iso(),
        "source": source,
        "repo": redact_mod.redact_text(repo.strip()),
        "commit": redact_mod.redact_text(commit.strip()) if commit else None,
        "file": redact_mod.redact_text(file.strip()) if file else None,
        "symbol": redact_mod.redact_text(symbol.strip()) if symbol else None,
        "payload": payload,
        "payload_text": payload_text,
        "source_id": source_id.strip() if isinstance(source_id, str) and source_id.strip() else None,
    }


def record_event(
    conn: Any,
    autocommit: bool = True,
    *,
    task_id: str | None = None,
    evidence: list[dict] | None = None,
    project_root: Path | None = None,
    **fields,
) -> int:
    """Validate, persist, and index one event; return its id."""
    event = validate_event(**fields)
    if task_id is not None:
        task_library.get_task(conn, task_id)
    if evidence:
        store_mod.ensure_evidence_schema(conn)
    links = task_library.evidence_links(conn, evidence, project_root)
    started_batch = False
    if not conn.in_transaction:
        conn.begin_batch()
        started_batch = True
    use_savepoint = conn.in_batch
    if use_savepoint:
        conn.savepoint("record_event")
    try:
        event_id, inserted = _insert_event(conn, event, task_id, links)
    except BaseException:
        if use_savepoint:
            conn.rollback_to("record_event")
            conn.release_savepoint("record_event")
        if started_batch:
            conn.rollback()
        raise
    if use_savepoint:
        conn.release_savepoint("record_event")
    if autocommit and inserted and conn.in_transaction:
        conn.commit()
    elif started_batch and not inserted:
        conn.rollback()
    return event_id


def _insert_event(
    conn: Any,
    event: dict,
    task_id: str | None,
    links: list[tuple[int | None, str | None, str | None]],
) -> tuple[int, bool]:
    ws = conn.workspace_id
    supersedes_ids = _supersedes_ids(event["payload"])
    for old_id in supersedes_ids:
        pending = conn.batch_state.events.get(old_id) if conn.batch_state is not None else None
        if pending is not None:
            existing_task = pending.get("task_id")
        else:
            rows = conn.execute_read(
                "MATCH (old:Event {uid: $uid}) RETURN old.task_id AS task_id",
                {"uid": f"{ws}::{old_id}"},
            )
            if not rows:
                raise ValueError(f"supersedes refers to unknown event id {old_id} in this project")
            existing_task = rows[0].get("task_id")
        if existing_task != task_id:
            raise ValueError("a replacement and the event it supersedes must have the same task scope")

    src = event["source_id"]
    ws_src = f"{ws}::{src}" if src else None
    if ws_src is not None:
        if conn.batch_state is not None and ws_src in conn.batch_state.event_sources:
            existing_id = conn.batch_state.event_sources[ws_src]
            existing_task = conn.batch_state.events[existing_id].get("task_id")
            if task_id is not None and existing_task != task_id:
                raise ValueError("source ID already belongs to an event with a different task scope")
            return existing_id, False
        rows = conn.execute_read(
            "MATCH (e:Event {ws_source_id: $ws_src}) RETURN e.id AS id, e.task_id AS task_id LIMIT 1",
            {"ws_src": ws_src},
        )
        if rows:
            if task_id is not None and rows[0].get("task_id") != task_id:
                raise ValueError("source ID already belongs to an event with a different task scope")
            return int(rows[0]["id"]), False

    event_id = conn.next_id("event")
    payload_dict = event["payload"] if isinstance(event["payload"], dict) else {}
    sym = event["symbol"] or ""
    fil = event["file"] or ""
    file_norm = fil.replace("\\", "/") if fil else None
    status = payload_dict.get("status")
    payload_kind = payload_dict.get("kind")
    failed_checks = payload_dict.get("failed_checks")
    has_failed_checks = bool(
        event["source"] == "capture"
        and payload_kind == "test_outcome"
        and isinstance(failed_checks, list)
        and len(failed_checks) > 0
    )
    aliases = store_mod._identifier_aliases(event["type"], sym, fil, event["payload_text"])
    word_splits = store_mod._snake_splits(event["type"], sym, fil, event["payload_text"])

    if conn.batch_state is not None:
        conn.batch_state.events[event_id] = {
            "id": event_id,
            "task_id": task_id,
            "supersedes": [o for o in supersedes_ids if o != event_id],
        }
        if ws_src is not None:
            conn.batch_state.event_sources[ws_src] = event_id

    evt_uid = f"{ws}::{event_id}"
    conn.execute_write(
        "CREATE (e:Event {"
        "uid: $uid, workspace_id: $ws, id: $id, type: $type, timestamp: $timestamp, "
        "source: $source, repo: $repo, commit_sha: $commit_sha, file: $file, file_norm: $file_norm, "
        "symbol: $symbol, payload: $payload, payload_text: $payload_text, aliases: $aliases, "
        "word_splits: $word_splits, source_id: $source_id, ws_source_id: $ws_source_id, "
        "task_id: $task_id, status: $status, payload_kind: $payload_kind, "
        "has_failed_checks: $has_failed_checks})",
        {
            "uid": evt_uid,
            "ws": ws,
            "id": event_id,
            "type": event["type"],
            "timestamp": event["timestamp"],
            "source": event["source"],
            "repo": event["repo"],
            "commit_sha": event["commit"],
            "file": event["file"],
            "file_norm": file_norm,
            "symbol": event["symbol"],
            "payload": event["payload_text"],
            "payload_text": event["payload_text"],
            "aliases": aliases,
            "word_splits": word_splits,
            "source_id": src,
            "ws_source_id": ws_src,
            "task_id": task_id,
            "status": status if isinstance(status, str) else None,
            "payload_kind": payload_kind if isinstance(payload_kind, str) else None,
            "has_failed_checks": has_failed_checks,
        },
    )
    if task_id is not None:
        conn.execute_write(
            "MATCH (e:Event {uid: $e_uid}), (t:Task {uid: $t_uid}) CREATE (e)-[:IN_TASK]->(t)",
            {"e_uid": evt_uid, "t_uid": f"{ws}::{task_id}"},
        )
    sup_pairs = [{"old_uid": f"{ws}::{old_id}"} for old_id in supersedes_ids if old_id != event_id]
    if sup_pairs:
        conn.execute_write(
            "UNWIND $rows AS row MATCH (n:Event {uid: $e_uid}), (o:Event {uid: row.old_uid}) "
            "CREATE (n)-[:SUPERSEDES]->(o)",
            {"e_uid": evt_uid, "rows": sup_pairs},
        )
    if links:
        evd_rows = []
        tx_rows = []
        for idx, (tid, gcommit, gpath) in enumerate(links):
            ref = f"ev_{uuid4().hex}"
            evd_uid = f"{ws}::{ref}"
            evd_rows.append({
                "uid": evd_uid,
                "reference": ref,
                "event_id": event_id,
                "transcript_id": tid,
                "git_commit": gcommit,
                "git_path": gpath,
                "seq": idx,
            })
            if tid is not None:
                tx_rows.append({"evd_uid": evd_uid, "msg_uid": f"{ws}::{tid}"})
        conn.execute_write(
            "UNWIND $rows AS row MATCH (e:Event {uid: $e_uid}) "
            "CREATE (ev:Evidence {uid: row.uid, workspace_id: $ws, reference: row.reference, "
            "event_id: row.event_id, transcript_id: row.transcript_id, git_commit: row.git_commit, "
            "git_path: row.git_path, seq: row.seq}) "
            "CREATE (e)-[:HAS_EVIDENCE]->(ev)",
            {"ws": ws, "e_uid": evt_uid, "rows": evd_rows},
        )
        if tx_rows:
            conn.execute_write(
                "UNWIND $rows AS row MATCH (ev:Evidence {uid: row.evd_uid}), (m:TranscriptMessage {uid: row.msg_uid}) "
                "CREATE (ev)-[:ABOUT_TRANSCRIPT]->(m)",
                {"rows": tx_rows},
            )
    return event_id, True


def superseded_map(conn: Any, task_id: str | None = None) -> dict[int, int]:
    """Map each superseded event id to the newest event that supersedes it."""
    ws = conn.workspace_id
    params: dict[str, Any] = {"ws": ws}
    scope = ""
    if task_id is not None:
        scope = " WHERE newer.task_id = $task_id"
        params["task_id"] = task_id
    rows = conn.execute_read(
        f"MATCH (newer:Event {{workspace_id: $ws}})-[:SUPERSEDES]->(old:Event {{workspace_id: $ws}}){scope} "
        "RETURN old.id AS old_id, newer.id AS new_id ORDER BY newer.id",
        params,
    )
    result: dict[int, int] = {}
    for row in rows:
        old_id, new_id = int(row["old_id"]), int(row["new_id"])
        if old_id != new_id:
            result[old_id] = new_id
    if conn.batch_state is not None:
        for evt in conn.batch_state.events.values():
            if task_id is not None and evt.get("task_id") != task_id:
                continue
            for old_id in evt.get("supersedes") or ():
                if old_id != evt["id"]:
                    result[int(old_id)] = int(evt["id"])
    return result


def _evidence_by_event(conn: Any, rows: list[dict[str, Any]], limit_per_event: int | None = None) -> dict[int, list[dict]]:
    if not rows:
        return {}
    ws = conn.workspace_id
    has_ref = store_mod.has_evidence_schema(conn)
    links = conn.execute_read(
        "MATCH (e:Event {workspace_id: $ws})-[:HAS_EVIDENCE]->(ev:Evidence {workspace_id: $ws}) "
        "WHERE e.id IN $ids "
        "RETURN ev.event_id AS event_id, ev.transcript_id AS transcript_id, "
        "ev.git_commit AS git_commit, ev.git_path AS git_path, ev.reference AS ref "
        "ORDER BY ev.event_id, coalesce(ev.seq, 0), ev.uid",
        {"ws": ws, "ids": [int(row["id"]) for row in rows]},
    )
    result: dict[int, list[dict]] = {}
    for row in links:
        event_id = int(row["event_id"])
        bucket = result.setdefault(event_id, [])
        if limit_per_event is not None and len(bucket) >= limit_per_event:
            continue
        link = (
            {"type": "transcript", "message_id": int(row["transcript_id"])}
            if row["transcript_id"] is not None
            else {"type": "git", "commit": row["git_commit"], "path": row["git_path"]}
        )
        link["reference"] = row["ref"] if has_ref else None
        bucket.append(link)
    return result


def _row_to_event(row: dict[str, Any], superseded: dict[int, int], evidence: dict[int, list[dict]]) -> Event:
    event_id = int(row["id"])
    links = evidence.get(event_id, [])
    return Event(
        id=event_id,
        type=row["type"],
        timestamp=row["timestamp"],
        source=row["source"],
        repo=row["repo"],
        commit=row.get("commit_sha"),
        file=row.get("file"),
        symbol=row.get("symbol"),
        payload=json.loads(row["payload"]),
        superseded_by=superseded.get(event_id),
        task_id=row.get("task_id"),
        evidence=[{k: v for k, v in link.items() if k != "reference"} for link in links],
        evidence_refs=[link["reference"] for link in links if link["reference"]],
        search_tier=int(row.get("search_tier") or 0),
    )


def code_file_history(conn: Any) -> dict[str, list[Event]]:
    """Bounded export of records explicitly attached to indexed paths."""
    ws = conn.workspace_id
    pairs = conn.execute_read(
        """
        CALL {
            MATCH (f:IndexedFile {workspace_id: $ws}), (e:Event {workspace_id: $ws})
            WHERE e.file_norm = f.file
            RETURN f.file AS attached_path, e AS event
            UNION
            MATCH (f:IndexedFile {workspace_id: $ws}),
                  (e:Event {workspace_id: $ws})-[:HAS_EVIDENCE]->(ev:Evidence {workspace_id: $ws})
            WHERE ev.git_path = f.file
            RETURN f.file AS attached_path, e AS event
        }
        WITH attached_path, event
        ORDER BY attached_path, event.id DESC
        WITH attached_path, collect(event)[0..6] AS top_events
        UNWIND range(0, size(top_events) - 1) AS rank
        WITH attached_path, top_events[rank] AS e, rank
        ORDER BY rank ASC, attached_path ASC, e.id DESC
        LIMIT 800
        RETURN attached_path, e.id AS id, e.type AS type, e.timestamp AS timestamp,
               e.source AS source, e.repo AS repo, e.commit_sha AS commit_sha,
               e.file AS file, e.symbol AS symbol, e.payload AS payload, e.task_id AS task_id
        """,
        {"ws": ws},
    )
    superseded = superseded_map(conn, None) if pairs else {}
    links = _evidence_by_event(conn, pairs)
    result: dict[str, list[Event]] = {}
    for row in pairs:
        result.setdefault(row["attached_path"], []).append(_row_to_event(row, superseded, links))
    return result


def search_events(
    conn: Any,
    *,
    type: str | None = None,
    query: str | None = None,
    symbol: str | None = None,
    file: str | None = None,
    commit: str | None = None,
    limit: int = 10,
    task_id: str | None = None,
    unassigned_only: bool = False,
    newest_first: bool = False,
    ids: list[int] | None = None,
    decision_only: bool = False,
    captured_failure_only: bool = False,
    normalize_file: bool = False,
    natural: bool = False,
    active_only: bool = False,
) -> list[Event]:
    """Narrow bounded retrieval."""
    ws = conn.workspace_id
    clauses: list[str] = ["node.workspace_id = $ws"]
    params: dict[str, Any] = {"ws": ws}
    if ids is not None:
        if not ids:
            return []
        clauses.append("node.id IN $ids")
        params["ids"] = [int(i) for i in ids[:store_mod.MAX_LIMIT]]
    if decision_only:
        clauses.append("(node.type = 'decision' OR node.status = 'verified')")
    if captured_failure_only:
        clauses.append("coalesce(node.has_failed_checks, false)")
    if task_id is not None:
        task_library.get_task(conn, task_id)
        clauses.append("node.task_id = $task_id")
        params["task_id"] = task_id
    elif unassigned_only and store_mod.has_task_schema(conn):
        clauses.append("node.task_id IS NULL")
    superseded = superseded_map(conn, task_id)
    if active_only:
        clauses.append("NOT node.id IN $superseded_ids AND node.source <> 'capture'")
        params["superseded_ids"] = list(superseded)
    if type is not None:
        if type not in EVENT_TYPES:
            raise ValueError(f"unknown event type filter {type!r}")
        clauses.append("node.type = $type")
        params["type"] = type
    if symbol is not None:
        clauses.append("node.symbol = $symbol")
        params["symbol"] = symbol
    if commit is not None:
        clauses.append("node.commit_sha = $commit")
        params["commit"] = commit
    if file is not None:
        if normalize_file:
            clauses.append("node.file_norm = $file")
            params["file"] = file.replace("\\", "/")
        else:
            clauses.append("node.file = $file")
            params["file"] = file

    bounded_limit = store_mod.clamp_limit(limit)
    where_expr = " AND ".join(clauses)
    return_cols = (
        "node.id AS id, node.type AS type, node.timestamp AS timestamp, node.source AS source, "
        "node.repo AS repo, node.commit_sha AS commit_sha, node.file AS file, node.symbol AS symbol, "
        "node.payload AS payload, node.task_id AS task_id"
    )
    if query is not None and query.strip():
        plan = store_mod.fts_search(
            query,
            "events_fts",
            natural=natural,
            aliases=store_mod.search_aliases(conn, "events_fts", natural=natural),
        )
        rows = store_mod.query_fulltext_nodes(
            conn,
            plan,
            where_clause=where_expr,
            return_clause=return_cols,
            params=params,
            limit=bounded_limit,
            extra_order_by="node.id DESC",
        )
    else:
        order = "node.id DESC" if newest_first else "node.id ASC"
        params["limit"] = bounded_limit
        rows = conn.execute_read(
            f"MATCH (node:Event {{workspace_id: $ws}}) WHERE {where_expr} "
            f"RETURN {return_cols}, 0 AS search_tier ORDER BY {order} LIMIT $limit",
            params,
        )
    evidence = _evidence_by_event(conn, rows)
    return [_row_to_event(row, superseded, evidence) for row in rows]
