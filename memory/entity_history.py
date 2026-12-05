"""Project-local joins from code entities to canonical engineering records."""

from collections import defaultdict
import json
from memory import episodic, evidence, redact

TYPES = {"investigation": "INVESTIGATED_IN", "attempt": "ATTEMPTED_IN", "decision": "DECIDED_IN",
         "observation": "OBSERVED_IN", "git_change": "CHANGED_BY"}
MAX_EXPORT_EVENTS = 800
MAX_EVIDENCE = 20


def _link(kind, payload):
    if payload.get("kind") == "test_outcome":
        return "TESTED_IN"
    if kind == "attempt" and payload.get("outcome") in ("failed", "failure", "rejected"):
        return "FAILED_IN"
    return TYPES[kind]


def _title(payload):
    for key in ("summary", "finding", "decision", "title", "message", "subject", "description", "reason"):
        text = payload.get(key)
        if isinstance(text, str) and text.strip():
            return redact.redact_text(text.strip())[:400]
    return ""


def candidates(conn, node_ids, task_id=None, limit=30, unassigned_only=False, *, exclude=()):
    """Shortlist exact definitions and evidence-backed decisions before routine file history."""
    if not node_ids:
        return []
    ws = conn.workspace_id
    params: dict = {
        "ws": ws,
        "node_ids": list(node_ids),
        "exclude": list(exclude),
        "limit": int(limit),
    }
    if task_id:
        scope = " AND e.task_id = $task_id"
        params["task_id"] = task_id
    elif unassigned_only:
        scope = " AND e.task_id IS NULL"
    else:
        scope = ""
    return conn.execute_read(
        f"""
        CALL {{
            MATCH (n:CodeNode {{workspace_id: $ws}}), (e:Event {{workspace_id: $ws}})
            WHERE n.id IN $node_ids AND e.file_norm = n.path
              AND (e.source <> 'capture' OR e.payload_kind = 'test_outcome')
            RETURN n AS node, e AS event
            UNION
            MATCH (n:CodeNode {{workspace_id: $ws}}),
                  (e:Event {{workspace_id: $ws}})-[:HAS_EVIDENCE]->(ev:Evidence {{workspace_id: $ws}})
            WHERE n.id IN $node_ids AND n.kind IN ['file', 'module'] AND ev.git_path = n.path
            RETURN n AS node, e AS event
        }}
        WITH DISTINCT node AS n, event AS e
        WHERE (n.kind IN ['file', 'module'] OR (
            n.line IS NOT NULL AND e.file_norm = n.path AND (
                e.symbol = n.qualified_name OR (
                    e.symbol = n.name AND COUNT {{
                        MATCH (same:CodeNode {{workspace_id: $ws}})
                        WHERE same.path = n.path AND same.name = n.name AND same.line IS NOT NULL
                    }} = 1
                )
            )
        ))
        {scope}
        AND NOT e.id IN $exclude
        WITH n, e,
             CASE WHEN n.line IS NOT NULL THEN 1 ELSE 0 END AS definition_match,
             CASE WHEN e.type = 'decision' AND e.status = 'verified' AND EXISTS {{
                 MATCH (e)-[:HAS_EVIDENCE]->(:Evidence {{workspace_id: $ws}})
             }} THEN 1 ELSE 0 END AS verified_decision
        RETURN n.id AS node_id, e.id AS id, definition_match, verified_decision
        ORDER BY definition_match DESC, verified_decision DESC, e.id DESC, node_id ASC
        LIMIT $limit
        """,
        params,
    )


def records(conn, project, ids):
    if not ids:
        return {}
    ws = conn.workspace_id
    rows = conn.execute_read(
        "MATCH (e:Event {workspace_id: $ws}) WHERE e.id IN $ids "
        "RETURN e.id AS id, e.type AS type, e.timestamp AS timestamp, e.source AS source, "
        "e.repo AS repo, e.commit_sha AS commit_sha, e.file AS file, e.symbol AS symbol, "
        "e.payload AS payload, e.task_id AS task_id",
        {"ws": ws, "ids": [int(i) for i in ids]},
    )
    references = episodic._evidence_by_event(conn, rows, limit_per_event=MAX_EVIDENCE)
    transcript_ids = sorted({item["message_id"] for refs in references.values() for item in refs if item["type"] == "transcript"})
    present = {
        int(row["id"])
        for row in conn.execute_read(
            "MATCH (m:TranscriptMessage {workspace_id: $ws}) WHERE m.id IN $tids RETURN m.id AS id",
            {"ws": ws, "tids": transcript_ids},
        )
    } if transcript_ids else set()
    superseded = episodic.superseded_map(conn)
    git_keys = [
        (item["commit"], item["path"]) for refs in references.values() for item in refs
        if item["type"] == "git"
    ]
    git_keys.extend((row["commit_sha"], row["file"].replace("\\", "/")) for row in rows if row["commit_sha"] and row["file"])
    objects = evidence.git_objects(project, git_keys)
    freshness = {key: evidence.freshness(project, key[1], value) for key, value in objects.items()}
    result = {}
    for row in sorted(rows, key=lambda item: -item["id"]):
        payload = json.loads(row["payload"])
        links = references.get(row["id"], [])
        states = []
        for link in links:
            if link["type"] == "git":
                key = (link["commit"], link["path"])
                link["freshness"] = freshness.get(key, "unknown")
                link["availability"] = "available" if objects.get(key, (None,))[0] else "missing"
                states.append(link["freshness"])
            else:
                link["freshness"] = "unknown"
                link["availability"] = "available" if link["message_id"] in present else "missing"
        if row["commit_sha"] and row["file"]:
            key = (row["commit_sha"], row["file"].replace("\\", "/"))
            state = freshness.get(key, "unknown")
            states.append(state)
            if row["source"] == "git" and objects.get(key, (None,))[0] and not any(
                link["type"] == "git" and (link["commit"], link["path"]) == key for link in links
            ):
                links.append({"type": "git", "commit": key[0], "path": key[1], "freshness": state,
                              "reference": None, "availability": "available"})
        result[row["id"]] = {
            "id": row["id"], "type": row["type"], "relationship": _link(row["type"], payload),
            "status": payload.get("status") if payload.get("status") in episodic.STATUSES else "recorded",
            "freshness": "stale" if "stale" in states else "current" if states and set(states) == {"current"} else "unknown",
            "supersededBy": superseded.get(row["id"]), "summary": _title(payload),
            "evidence": links, "task": row["task_id"],
        }
    return result


def neighborhood(conn, project, node_id):
    rows = candidates(conn, [node_id])
    return [{key: value for key, value in item.items() if key != "summary"}
            for item in records(conn, project, [row["id"] for row in rows]).values()]


def get(conn, project, event_id):
    if type(event_id) is not int or event_id < 1:
        raise ValueError("use a positive TRACE event ID")
    result = records(conn, project, [event_id]).get(event_id)
    if result is None:
        raise ValueError("event is unavailable in this project")
    return result


def export(conn, project):
    """Opt-in derived history. Each selected event has one metadata record."""
    ws = conn.workspace_id
    rows = conn.execute_read(
        """
        CALL {
            MATCH (e:Event {workspace_id: $ws}), (n:CodeNode {workspace_id: $ws, kind: 'file'})
            WHERE e.file_norm = n.path AND (e.source <> 'capture' OR e.payload_kind = 'test_outcome')
            RETURN e.id AS id
            UNION
            MATCH (e:Event {workspace_id: $ws})-[:HAS_EVIDENCE]->(ev:Evidence {workspace_id: $ws}),
                  (n:CodeNode {workspace_id: $ws, kind: 'file'})
            WHERE ev.git_path = n.path
            RETURN e.id AS id
        }
        RETURN id ORDER BY id DESC LIMIT $limit
        """,
        {"ws": ws, "limit": MAX_EXPORT_EVENTS},
    )
    ids = [int(row["id"]) for row in rows]
    if not ids:
        return {}, {}
    nodes = defaultdict(list)
    link_rows = conn.execute_read(
        """
        CALL {
            MATCH (e:Event {workspace_id: $ws})
            WHERE e.id IN $ids AND e.file_norm IS NOT NULL
            RETURN e AS event, e.file_norm AS path
            UNION
            MATCH (e:Event {workspace_id: $ws})-[:HAS_EVIDENCE]->(ev:Evidence {workspace_id: $ws})
            WHERE e.id IN $ids AND ev.git_path IS NOT NULL
            RETURN e AS event, ev.git_path AS path
        }
        WITH event AS e, path
        MATCH (n:CodeNode {workspace_id: $ws, path: path})
        WHERE n.kind IN ['file', 'module'] OR (
            n.line IS NOT NULL AND e.file_norm = n.path AND (
                n.qualified_name = e.symbol OR (
                    n.name = e.symbol AND COUNT {
                        MATCH (same:CodeNode {workspace_id: $ws})
                        WHERE same.path = n.path AND same.name = n.name AND same.line IS NOT NULL
                    } = 1
                )
            )
        )
        RETURN DISTINCT n.id AS id, e.id AS event_id
        ORDER BY event_id DESC, id ASC
        """,
        {"ws": ws, "ids": ids},
    )
    for row in link_rows:
        nodes[row["id"]].append(int(row["event_id"]))
    data = records(conn, project, ids)
    for item in data.values():
        item.pop("summary")
    return dict(nodes), data


def available(conn):
    return bool(conn.execute_read(
        "MATCH (n:CodeNode {workspace_id: $ws}) RETURN n.id AS id LIMIT 1",
        {"ws": conn.workspace_id},
    ))
