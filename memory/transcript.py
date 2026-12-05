"""Transcript message model + record/search (Phase 4: transcript memory).

Minimal model: session_id, role, content, timestamp, metadata.
FTS5 for search, bounded results, deterministic ordering.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from memory import redact as redact_mod
from memory import store as store_mod

ROLES = frozenset({"user", "assistant", "system", "tool"})
DECISION_WORDS = ("approved", "agreed", "decided", "decision", "must", "never", "requires")

_ACTIVE_EVIDENCE = (
    "NOT ("
    "  EXISTS { MATCH (retired:Event {workspace_id: $ws})-[:HAS_EVIDENCE]->(:Evidence {workspace_id: $ws})-[:ABOUT_TRANSCRIPT]->(node) WHERE retired.id IN $exclude_superseded } "
    "  AND NOT EXISTS { MATCH (active:Event {workspace_id: $ws})-[:HAS_EVIDENCE]->(:Evidence {workspace_id: $ws})-[:ABOUT_TRANSCRIPT]->(node) WHERE NOT active.id IN $exclude_superseded }"
    ")"
)


@dataclass(frozen=True)
class TranscriptMessage:
    id: int
    session_id: str
    role: str
    content: str
    timestamp: str
    metadata: dict = field(default_factory=dict)
    search_tier: int = field(default=0, repr=False, compare=False)

    def as_record(self) -> dict:
        row = asdict(self)
        del row["search_tier"]
        return row


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_message(
    *,
    session_id: str,
    role: str,
    content: str,
    timestamp: str | None = None,
    metadata: dict | None = None,
    source_id: str | None = None,
) -> dict:
    """Normalize one transcript message or raise ValueError describing the problem."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(ROLES)}")
    if not isinstance(content, str):
        raise ValueError("content must be a string")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a dict or None")
    if source_id is not None and (not isinstance(source_id, str) or not source_id.strip()):
        raise ValueError("source_id must be a non-empty string or None")
    try:
        metadata_text = json.dumps(redact_mod.redact_value(metadata), sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"metadata is not JSON-serializable: {exc}") from exc
    return {
        "session_id": session_id.strip(),
        "role": role,
        "content": redact_mod.redact_text(content),
        "timestamp": timestamp or utcnow_iso(),
        "metadata": metadata,
        "metadata_text": metadata_text,
        "source_id": source_id.strip() if source_id else None,
    }


def record_message(conn: Any, autocommit: bool = True, **fields) -> int:
    """Validate, persist, and index one transcript message; return its id."""
    msg = validate_message(**fields)
    ws = conn.workspace_id
    src = msg["source_id"]
    ws_src = f"{ws}::{src}" if src else None

    if ws_src is not None:
        if conn.batch_state is not None and ws_src in conn.batch_state.transcript_sources:
            return conn.batch_state.transcript_sources[ws_src]
        existing = conn.execute_read(
            "MATCH (m:TranscriptMessage {ws_source_id: $ws_src}) RETURN m.id AS id LIMIT 1",
            {"ws_src": ws_src},
        )
        if existing:
            return int(existing[0]["id"])

    msg_id = conn.next_id("message")
    meta = msg["metadata"] if isinstance(msg["metadata"], dict) else {}
    pt = meta.get("part_type")
    part_type = str(pt) if pt is not None else ""
    incomplete = bool(meta.get("incomplete"))
    aliases = store_mod._identifier_aliases(msg["session_id"], msg["role"], msg["content"])
    word_splits = store_mod._snake_splits(msg["session_id"], msg["role"], msg["content"])

    if conn.batch_state is not None:
        conn.batch_state.transcripts[msg_id] = {
            "id": msg_id,
            "session_id": msg["session_id"],
            "role": msg["role"],
            "content": msg["content"],
            "timestamp": msg["timestamp"],
            "metadata": msg["metadata_text"],
            "source_id": src,
        }
        if ws_src is not None:
            conn.batch_state.transcript_sources[ws_src] = msg_id

    conn.execute_write(
        "CREATE (m:TranscriptMessage {"
        "uid: $uid, workspace_id: $ws, id: $id, session_id: $session_id, role: $role, "
        "content: $content, timestamp: $timestamp, metadata: $metadata, "
        "part_type: $part_type, incomplete: $incomplete, aliases: $aliases, word_splits: $word_splits, "
        "source_id: $source_id, ws_source_id: $ws_source_id})",
        {
            "uid": f"{ws}::{msg_id}",
            "ws": ws,
            "id": msg_id,
            "session_id": msg["session_id"],
            "role": msg["role"],
            "content": msg["content"],
            "timestamp": msg["timestamp"],
            "metadata": msg["metadata_text"],
            "part_type": part_type,
            "incomplete": incomplete,
            "aliases": aliases,
            "word_splits": word_splits,
            "source_id": src,
            "ws_source_id": ws_src,
        },
    )
    if autocommit and conn.in_transaction:
        conn.commit()
    return msg_id


def _row_to_message(row: dict[str, Any]) -> TranscriptMessage:
    return TranscriptMessage(
        id=int(row["id"]),
        session_id=row["session_id"],
        role=row["role"],
        content=row["content"],
        timestamp=row["timestamp"],
        metadata=json.loads(row["metadata"]),
        search_tier=int(row.get("search_tier") or 0),
    )


def search_messages(
    conn: Any,
    *,
    session_id: str | None = None,
    role: str | None = None,
    query: str | None = None,
    limit: int = 10,
    unassigned_only: bool = False,
    task_id: str | None = None,
    exclude_session_id: str | None = None,
    decision_only: bool = False,
    exclude_superseded: list[int] | None = None,
    natural: bool = False,
    conversation_only: bool = False,
) -> list[TranscriptMessage]:
    """Narrow bounded retrieval."""
    if role is not None and role not in ROLES:
        raise ValueError(f"unknown role filter {role!r}; expected one of {sorted(ROLES)}")

    ws = conn.workspace_id
    clauses: list[str] = ["node.workspace_id = $ws"]
    params: dict[str, Any] = {"ws": ws}
    if conversation_only:
        clauses.append("node.role IN ['user', 'assistant']")
    if exclude_superseded and store_mod.has_evidence_schema(conn):
        clauses.append(_ACTIVE_EVIDENCE)
        params["exclude_superseded"] = [int(x) for x in exclude_superseded]
    if session_id is not None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string or None")
        clauses.append("node.session_id = $session_id")
        params["session_id"] = session_id.strip()
    if role is not None:
        clauses.append("node.role = $role")
        params["role"] = role
    if task_id is not None:
        if unassigned_only:
            raise ValueError("task_id and unassigned_only are mutually exclusive")
        if not store_mod.has_session_bindings(conn):
            return []
        clauses.append(_BOUND_SESSION_FILTER)
        params["task_uid"] = f"{ws}::{task_id}"
    elif unassigned_only and store_mod.has_session_bindings(conn):
        clauses.append(_UNASSIGNED_SESSION)
    if exclude_session_id is not None:
        clauses.append("node.session_id <> $exclude_session_id")
        params["exclude_session_id"] = exclude_session_id

    bounded_limit = store_mod.clamp_limit(limit)
    where_expr = " AND ".join(clauses)
    if query is not None and query.strip():
        cues = store_mod.fts_query(" OR ".join(DECISION_WORDS)) if decision_only else None
        plan = store_mod.fts_search(
            query,
            "transcript_messages_fts",
            natural=natural,
            aliases=store_mod.search_aliases(conn, "transcript_messages_fts", natural=natural),
            required_content_query=cues,
        )
        rows = store_mod.query_fulltext_nodes(
            conn,
            plan,
            where_clause=where_expr,
            return_clause=(
                "node.id AS id, node.session_id AS session_id, node.role AS role, "
                "node.content AS content, node.timestamp AS timestamp, node.metadata AS metadata"
            ),
            params=params,
            limit=bounded_limit,
            extra_order_by="node.id DESC",
        )
    else:
        params["limit"] = bounded_limit
        rows = conn.execute_read(
            f"MATCH (node:TranscriptMessage {{workspace_id: $ws}}) WHERE {where_expr} "
            "RETURN node.id AS id, node.session_id AS session_id, node.role AS role, "
            "node.content AS content, node.timestamp AS timestamp, node.metadata AS metadata, 0 AS search_tier "
            "ORDER BY node.id ASC LIMIT $limit",
            params,
        )
    return [_row_to_message(row) for row in rows]


def get_session_messages(
    conn: Any,
    session_id: str,
    limit: int = 50,
) -> list[TranscriptMessage]:
    """Retrieve all messages for a session, ordered by insertion (deterministic)."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    rows = conn.execute_read(
        "MATCH (tm:TranscriptMessage {workspace_id: $ws, session_id: $sid}) "
        "RETURN tm.id AS id, tm.session_id AS session_id, tm.role AS role, "
        "tm.content AS content, tm.timestamp AS timestamp, tm.metadata AS metadata "
        "ORDER BY tm.id ASC LIMIT $limit",
        {"ws": conn.workspace_id, "sid": session_id.strip(), "limit": store_mod.clamp_limit(limit)},
    )
    return [_row_to_message(row) for row in rows]


# Captured OpenCode parts that are status markers, not conversation.
NON_CONVERSATIONAL_PART_TYPES = ("step-finish", "step-start", "tool", "reasoning")


def get_recent_conversation(
    conn: Any,
    session_id: str,
    limit: int = 10,
    *,
    exclude_superseded: list[int] | None = None,
) -> list[TranscriptMessage]:
    """The newest ``limit`` user/assistant messages of a session, oldest first."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    ws = conn.workspace_id
    params: dict[str, Any] = {
        "ws": ws,
        "sid": session_id.strip(),
        "non_conv": list(NON_CONVERSATIONAL_PART_TYPES),
        "limit": store_mod.clamp_limit(limit),
    }
    active_clause = ""
    if exclude_superseded and store_mod.has_evidence_schema(conn):
        active_clause = f" AND {_ACTIVE_EVIDENCE}"
        params["exclude_superseded"] = [int(x) for x in exclude_superseded]
    rows = conn.execute_read(
        "MATCH (node:TranscriptMessage {workspace_id: $ws, session_id: $sid}) "
        "WHERE node.role IN ['user', 'assistant'] "
        "AND trim(node.content) <> '' "
        "AND NOT coalesce(node.part_type, '') IN $non_conv "
        "AND NOT coalesce(node.incomplete, false) "
        f"{active_clause} "
        "RETURN node.id AS id, node.session_id AS session_id, node.role AS role, "
        "node.content AS content, node.timestamp AS timestamp, node.metadata AS metadata "
        "ORDER BY node.id DESC LIMIT $limit",
        params,
    )
    return [_row_to_message(row) for row in reversed(rows)]


def session_parent(conn: Any, session_id: str) -> str | None:
    """Parent session id recorded at capture time (subagent sessions), if any."""
    rows = conn.execute_read(
        "MATCH (tm:TranscriptMessage {ws_source_id: $ws_src}) "
        "WHERE tm.session_id = $sid AND tm.role = 'system' "
        "RETURN tm.metadata AS metadata LIMIT 1",
        {"ws_src": f"{conn.workspace_id}::session:{session_id}", "sid": session_id},
    )
    if not rows:
        return None
    try:
        meta = json.loads(rows[0]["metadata"])
    except (TypeError, ValueError):
        return None
    parent = meta.get("parent_id") if isinstance(meta, dict) else None
    return parent or None


_BOUND_SESSION_FILTER = (
    "EXISTS { "
    "  MATCH (marker:TranscriptMessage {workspace_id: $ws, session_id: node.session_id, role: 'system'})"
    "-[:BOUND_TO_TASK]->(:Task {uid: $task_uid}) "
    "  WHERE marker.source_id = 'session:' + node.session_id "
    "}"
)
_UNASSIGNED_SESSION = (
    "NOT EXISTS { "
    "  MATCH (marker:TranscriptMessage {workspace_id: $ws, session_id: node.session_id})"
    "-[:BOUND_TO_TASK]->(:Task {workspace_id: $ws}) "
    "  WHERE marker.source_id = 'session:' + node.session_id "
    "}"
)


def list_sessions(conn: Any, limit: int = 50, *, unassigned_only: bool = False) -> list[dict]:
    """List distinct session_ids with message counts, newest first."""
    ws = conn.workspace_id
    where = f" WHERE {_UNASSIGNED_SESSION}" if unassigned_only and store_mod.has_session_bindings(conn) else ""
    rows = conn.execute_read(
        f"MATCH (node:TranscriptMessage {{workspace_id: $ws}}){where} "
        "WITH node.session_id AS session_id, count(node) AS count, "
        "max(node.timestamp) AS last_activity, max(node.id) AS max_id "
        "RETURN session_id, count, last_activity "
        "ORDER BY last_activity DESC, max_id DESC LIMIT $limit",
        {"ws": ws, "limit": store_mod.clamp_limit(limit)},
    )
    return [dict(row) for row in rows]


def count_messages(conn: Any) -> int:
    """Total transcript message count."""
    rows = conn.execute_read(
        "MATCH (tm:TranscriptMessage {workspace_id: $ws}) RETURN count(tm) AS c",
        {"ws": conn.workspace_id},
    )
    return int(rows[0]["c"]) if rows else 0
