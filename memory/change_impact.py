"""Trace bounded, static dependency paths into an indexed change."""

from __future__ import annotations

from collections import deque
from pathlib import PurePosixPath

from memory import entity_graph, store
from memory.web_structure import JS_SUFFIXES, TS_SUFFIXES

MAX_DEPTH = 5
MAX_SEEDS = 256
MAX_EDGES = 2048


def _is_test(path: str) -> bool:
    file = PurePosixPath(path.lower())
    if file.suffix == ".py":
        return file.stem == "test" or file.stem.startswith("test_") or file.stem.endswith("_test")
    if file.suffix in (*JS_SUFFIXES, *TS_SUFFIXES):
        return file.stem.endswith((".test", ".spec")) or "__tests__" in file.parts[:-1]
    return False


_NODE_PROJECTION = (
    "n.id AS id, n.parent_id AS parent_id, n.kind AS kind, n.name AS name, "
    "n.qualified_name AS qualified_name, n.path AS path, n.language AS language, "
    "n.line AS line, n.byte_column AS byte_column, n.end_line AS end_line, n.end_byte_column AS end_byte_column"
)
_IMPACT_RELS = sorted(store.ALLOWED_STRUCTURAL_RELS - {"CONTAINS", "DEFINES"})


def _targets(conn, selector: str) -> list[dict]:
    ws = conn.workspace_id
    rows = conn.execute_read(
        f"MATCH (n:CodeNode {{workspace_id: $ws}}) "
        f"WHERE n.id = $sel OR (n.kind = 'file' AND n.path = $norm) "
        f"RETURN {_NODE_PROJECTION} LIMIT 2",
        {"ws": ws, "sel": selector, "norm": selector.replace("\\", "/")},
    )
    if not rows:
        rows = conn.execute_read(
            f"MATCH (n:CodeNode {{workspace_id: $ws}}) "
            f"WHERE n.qualified_name = $sel OR n.name = $sel "
            f"RETURN {_NODE_PROJECTION}, (n.qualified_name <> $sel) AS non_exact "
            "ORDER BY non_exact ASC, n.path, n.line, n.byte_column, n.id LIMIT 11",
            {"ws": ws, "sel": selector},
        )
        rows = [{k: v for k, v in row.items() if k != "non_exact"} for row in rows]
        if rows and rows[0]["qualified_name"] == selector:
            rows = [row for row in rows if row["qualified_name"] == selector]
    return [dict(row) for row in rows]


def query(conn, selector: str, depth: int = 2, limit: int = 10) -> dict:
    if not 1 <= depth <= MAX_DEPTH:
        raise ValueError(f"impact depth must be between 1 and {MAX_DEPTH}")
    selector = selector.strip()
    if not selector or len(selector) > 1024:
        raise ValueError("impact target must be a node ID, name or repository-relative path (up to 1024 characters)")
    ws = conn.workspace_id
    limit = store.clamp_limit(limit)
    stamp = store.get_structural_fingerprint(conn)
    result = {"index_generation": stamp["file_mtimes"] if stamp else None, "revision_kind": "working-tree",
              "depth": depth, "limit": limit, "affected": [], "truncated": False}
    matches = _targets(conn, selector)
    if len(matches) != 1:
        return {**result, "status": "ambiguous" if matches else "not_found", "matches": matches[:10],
                "truncated": len(matches) > 10}
    target = matches[0]
    if target["kind"] == "file":
        seed_rows = conn.execute_read(
            "MATCH (n:CodeNode {workspace_id: $ws, path: $path}) "
            "WHERE n.kind = 'module' OR n.line IS NOT NULL "
            "RETURN n.id AS id, (n.kind <> 'module') AS non_mod "
            "ORDER BY non_mod ASC, n.line, n.id LIMIT $limit",
            {"ws": ws, "path": target["path"], "limit": MAX_SEEDS + 1},
        )
        seeds = [row["id"] for row in seed_rows]
        if not seeds:
            return {**result, "status": "not_indexed", "target": target}
    elif target["kind"] in entity_graph.CONTAINERS - {"package"}:
        return {**result, "status": "not_indexed", "target": target}
    else:
        seeds = [target["id"]]

    result.update(status="ok", target=target, truncated=len(seeds) > MAX_SEEDS)
    seen = set(seeds)
    frontier = deque((node_id, ()) for node_id in seeds[:MAX_SEEDS])
    reported = {target["path"]}
    remaining = MAX_EDGES
    while frontier:
        node_id, chain = frontier.popleft()
        rows = conn.execute_read(
            "MATCH (src:CodeNode {workspace_id: $ws})-[e]->(dst:CodeNode {uid: $dst_uid}) "
            "WHERE type(e) IN $allowed "
            "RETURN e.id AS id, src.id AS source_id, dst.id AS target_id, e.kind AS kind, "
            "e.confidence AS confidence, e.path AS path, e.line AS line, e.byte_column AS byte_column, "
            "e.label AS label, src.path AS source_path, src.qualified_name AS source_name "
            "ORDER BY e.kind, e.path, e.line, e.byte_column, e.id LIMIT $limit",
            {"ws": ws, "dst_uid": f"{ws}::{node_id}", "allowed": _IMPACT_RELS, "limit": remaining + 1},
        )
        for row in rows[:remaining]:
            edge = dict(row)
            dependent = edge["source_id"]
            if dependent in seen:
                continue
            seen.add(dependent)
            route = (*chain, edge)
            if len(route) < depth:
                frontier.append((dependent, route))
            path = edge["source_path"]
            if path in reported:
                continue
            if len(result["affected"]) == limit:
                result["truncated"] = True
                return result
            reported.add(path)
            result["affected"].append({"path": path, "is_test": _is_test(path), "distance": len(route),
                                       "via": list(reversed(route))})
        if len(rows) > remaining:
            result["truncated"] = True
            return result
        remaining -= len(rows)
    return result
