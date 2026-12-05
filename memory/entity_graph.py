"""Canonical structural graph and bounded queries over its SQLite snapshot."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import PurePosixPath
from typing import NamedTuple

from memory import store
from memory.code_graph import Resolution
from memory.graph_model import Fragment
from memory.web_structure import TS_SUFFIXES

ROOT = "repository"
KINDS = {
    "imports": "IMPORTS", "re-exports": "RE_EXPORTS", "calls": "CALLS",
    "references": "REFERENCES", "extends": "EXTENDS", "implements": "IMPLEMENTS",
}
CONTAINERS = {"repository", "directory", "package"}


class Node(NamedTuple):
    id: str
    parent_id: str | None
    kind: str
    name: str
    qualified_name: str
    path: str
    language: str | None = None
    line: int | None = None
    byte_column: int | None = None
    end_line: int | None = None
    end_byte_column: int | None = None


class Edge(NamedTuple):
    id: str
    source_id: str
    target_id: str | None
    kind: str
    confidence: str
    path: str
    line: int | None
    byte_column: int | None
    label: str


def _id(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()[:32]


def _language(path: str) -> str:
    suffix = PurePosixPath(path).suffix.lower()
    if suffix in TS_SUFFIXES:
        return "typescript"
    return {".py": "python", ".astro": "astro", ".gs": "apps-script"}.get(suffix, "javascript")


def _end(node: Node) -> tuple[int, int]:
    return node.end_line, node.end_byte_column


def _definition_nodes(path, fragment, module):
    stack = []
    siblings = Counter()
    for definition in sorted(fragment.definitions, key=lambda item: (item.line, item.column, -item.end_line, -item.end_column)):
        start = (definition.line, definition.column)
        end = (definition.end_line, definition.end_column)
        while stack and (start >= _end(stack[-1]) or end > _end(stack[-1])):
            stack.pop()
        parent = stack[-1] if stack else module
        kind = definition.kind
        if kind == "function" and parent.kind == "class" and module.language == "python":
            kind = "method"
        scope = (parent.id, kind, definition.name)
        ordinal = siblings[scope]
        siblings[scope] += 1
        qualified = f"{parent.qualified_name}.{definition.name}"
        node = Node(_id(*scope, ordinal), parent.id, kind, definition.name, qualified, path, module.language, *start, *end)
        stack.append(node)
        yield node


def _edge(source, target, kind, confidence, path, line, column, label):
    return Edge(_id(source, target, kind, path, line, column, label),
                source, target, kind, confidence, path, line, column, label)


def build(files: list[str], fragments: dict[str, Fragment], packages: dict[str, dict],
          resolutions: list[Resolution]) -> tuple[dict[str, Node], set[Edge], int]:
    nodes = {ROOT: Node(ROOT, None, "repository", "Repository", "", ".")}
    dirs = {str(parent) for path in files for parent in PurePosixPath(path).parents}
    package_names = {str(PurePosixPath(path).parent): manifest["name"] for path, manifest in packages.items()}
    for path in fragments:
        if PurePosixPath(path).name == "__init__.py":
            directory = PurePosixPath(path).parent
            if directory.parts:
                package_names.setdefault(str(directory), directory.name)
    folders = {".": ROOT}
    for path in sorted(dirs, key=lambda value: (len(PurePosixPath(value).parts), value)):
        if path == "." and path not in package_names:
            continue
        directory = PurePosixPath(path)
        kind = "package" if path in package_names else "directory"
        node_id = _id(kind, path)
        nodes[node_id] = Node(node_id, folders[str(directory.parent)], kind, package_names.get(path, directory.name),
                              path, path)
        folders[path] = node_id

    modules = {}
    locations = {}
    definitions = defaultdict(list)
    for path in files:
        file_path = PurePosixPath(path)
        file_id = _id("file", path)
        fragment = fragments.get(path)
        language = _language(path) if fragment is not None else None
        nodes[file_id] = Node(file_id, folders[str(file_path.parent)], "file", file_path.name, path, path, language)
        if fragment is None:
            continue
        module = Node(_id("module", path), file_id, "module", file_path.stem, path, path, language)
        modules[path] = module.id
        nodes[module.id] = module
        for node in _definition_nodes(path, fragment, module):
            nodes[node.id] = node
            definitions[path].append(node)
            locations.setdefault((path, node.name, node.line), []).append(node.id)

    starts = {path: [(node.line, node.byte_column) for node in items] for path, items in definitions.items()}
    edges = set()
    unresolved = set()
    for row in resolutions:
        observation = row.observation
        position = (observation.line, observation.column)
        index = bisect_right(starts.get(row.file, []), position) - 1
        owner = definitions[row.file][index] if index >= 0 else nodes[modules[row.file]]
        while owner.line is not None and position >= _end(owner):
            owner = nodes[owner.parent_id]
        target = None
        if row.target_file is not None:
            if row.target_name:
                matches = locations.get((row.target_file, row.target_name, row.target_line), [])
                if len(matches) == 1:
                    target = matches[0]
            else:
                target = modules[row.target_file]
        kind = KINDS[observation.kind]
        if target is None:
            unresolved.add((owner.id, kind, *position, observation.label))
        else:
            edges.add(_edge(owner.id, target, kind, "resolved", row.file, *position, observation.label))

    by_name = defaultdict(list)
    for path, manifest in packages.items():
        by_name[manifest["name"]].append(folders[str(PurePosixPath(path).parent)])
    for path, manifest in packages.items():
        source = folders[str(PurePosixPath(path).parent)]
        for section in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
            dependencies = manifest.get(section)
            if not isinstance(dependencies, dict):
                continue
            for name in dependencies:
                targets = by_name.get(name, [])
                if len(targets) == 1 and targets[0] != source:
                    edges.add(_edge(source, targets[0], "DEPENDS_ON", "explicit", path, None, None, name))
    return nodes, edges, len(unresolved)


_ALLOWED_EDGE_RELS = sorted(store.ALLOWED_STRUCTURAL_RELS - {"CONTAINS", "DEFINES"})
_NODE_PROJECTION = (
    "n.id AS id, n.parent_id AS parent_id, n.kind AS kind, n.name AS name, "
    "n.qualified_name AS qualified_name, n.path AS path, n.language AS language, "
    "n.line AS line, n.byte_column AS byte_column, n.end_line AS end_line, n.end_byte_column AS end_byte_column"
)
_EDGE_PROJECTION = (
    "e.id AS id, src.id AS source_id, dst.id AS target_id, e.kind AS kind, e.confidence AS confidence, "
    "e.path AS path, e.line AS line, e.byte_column AS byte_column, e.label AS label"
)


def publish(conn, nodes: dict[str, Node], edges: set[Edge]) -> None:
    ws = conn.workspace_id
    previous_nodes = {
        row["id"]: Node(
            row["id"], row["parent_id"], row["kind"], row["name"], row["qualified_name"],
            row["path"], row["language"], row["line"], row["byte_column"], row["end_line"], row["end_byte_column"],
        )
        for row in conn.execute_read(
            f"MATCH (n:CodeNode {{workspace_id: $ws}}) RETURN {_NODE_PROJECTION}",
            {"ws": ws},
        )
    }
    previous_edges = {
        Edge(
            row["id"], row["source_id"], row["target_id"], row["kind"], row["confidence"],
            row["path"], row["line"], row["byte_column"], row["label"],
        )
        for row in conn.execute_read(
            f"MATCH (src:CodeNode {{workspace_id: $ws}})-[e]->(dst:CodeNode {{workspace_id: $ws}}) "
            f"WHERE type(e) IN $allowed RETURN {_EDGE_PROJECTION}",
            {"ws": ws, "allowed": _ALLOWED_EDGE_RELS},
        )
    }

    removed_edges = [edge.id for edge in previous_edges - edges]
    if removed_edges:
        conn.execute_write(
            "UNWIND $ids AS eid "
            "MATCH (:CodeNode {workspace_id: $ws})-[e]->(:CodeNode {workspace_id: $ws}) "
            "WHERE e.id = eid AND type(e) IN $allowed DELETE e",
            {"ws": ws, "ids": removed_edges, "allowed": _ALLOWED_EDGE_RELS},
        )

    changed = [node for node in nodes.values() if previous_nodes.get(node.id) != node]
    if changed:
        conn.execute_write(
            "UNWIND $rows AS row "
            "MERGE (n:CodeNode {uid: row.uid}) "
            "SET n.workspace_id = $ws, n.id = row.id, n.parent_id = row.parent_id, "
            "n.kind = row.kind, n.name = row.name, n.qualified_name = row.qualified_name, "
            "n.path = row.path, n.language = row.language, n.line = row.line, "
            "n.byte_column = row.byte_column, n.end_line = row.end_line, n.end_byte_column = row.end_byte_column",
            {
                "ws": ws,
                "rows": [
                    {
                        "uid": f"{ws}::{node.id}",
                        "id": node.id,
                        "parent_id": node.parent_id,
                        "kind": node.kind,
                        "name": node.name,
                        "qualified_name": node.qualified_name,
                        "path": node.path,
                        "language": node.language,
                        "line": node.line,
                        "byte_column": node.byte_column,
                        "end_line": node.end_line,
                        "end_byte_column": node.end_byte_column,
                    }
                    for node in changed
                ],
            },
        )

    # Refresh CONTAINS/DEFINES links whenever a node's parent_id, kind, or parent's kind changes.
    changed_ids = {node.id for node in changed}
    containment_affected = [
        node
        for node in nodes.values()
        if node.id in changed_ids or (node.parent_id and node.parent_id in changed_ids)
    ]
    if containment_affected:
        conn.execute_write(
            "UNWIND $uids AS cuid MATCH (:CodeNode {workspace_id: $ws})-[r:CONTAINS|DEFINES]->(c:CodeNode {uid: cuid}) DELETE r",
            {"ws": ws, "uids": [f"{ws}::{n.id}" for n in containment_affected]},
        )
        contains_pairs = []
        defines_pairs = []
        for node in containment_affected:
            if not node.parent_id or node.parent_id not in nodes:
                continue
            parent = nodes[node.parent_id]
            pair = {"p_uid": f"{ws}::{parent.id}", "c_uid": f"{ws}::{node.id}"}
            if parent.kind in CONTAINERS or node.kind == "module":
                contains_pairs.append(pair)
            else:
                defines_pairs.append(pair)
        if contains_pairs:
            conn.execute_write(
                "UNWIND $rows AS row MATCH (p:CodeNode {uid: row.p_uid}), (c:CodeNode {uid: row.c_uid}) "
                "CREATE (p)-[:CONTAINS]->(c)",
                {"rows": contains_pairs},
            )
        if defines_pairs:
            conn.execute_write(
                "UNWIND $rows AS row MATCH (p:CodeNode {uid: row.p_uid}), (c:CodeNode {uid: row.c_uid}) "
                "CREATE (p)-[:DEFINES]->(c)",
                {"rows": defines_pairs},
            )

    removed_nodes = [f"{ws}::{key}" for key in previous_nodes.keys() - nodes.keys()]
    if removed_nodes:
        conn.execute_write(
            "UNWIND $uids AS uid MATCH (n:CodeNode {uid: uid}) DETACH DELETE n",
            {"uids": removed_nodes},
        )

    added_edges = sorted(edges - previous_edges)
    if added_edges:
        by_rel: dict[str, list[dict]] = defaultdict(list)
        for edge in added_edges:
            if edge.kind not in store.ALLOWED_STRUCTURAL_RELS - {"CONTAINS", "DEFINES"}:
                raise ValueError(f"Unsupported structural edge kind: {edge.kind!r}")
            by_rel[edge.kind].append({
                "src_uid": f"{ws}::{edge.source_id}",
                "dst_uid": f"{ws}::{edge.target_id}",
                "id": edge.id,
                "kind": edge.kind,
                "confidence": edge.confidence,
                "path": edge.path,
                "line": edge.line,
                "byte_column": edge.byte_column,
                "label": edge.label,
            })
        for rel_kind, rows in by_rel.items():
            conn.execute_write(
                "UNWIND $rows AS row "
                "MATCH (src:CodeNode {uid: row.src_uid}), (dst:CodeNode {uid: row.dst_uid}) "
                f"CREATE (src)-[:{rel_kind} {{id: row.id, kind: row.kind, confidence: row.confidence, "
                "path: row.path, line: row.line, byte_column: row.byte_column, label: row.label}]->(dst)",
                {"rows": rows},
            )


def _node_result(row) -> dict:
    node = dict(row)
    node["source_status"] = "indexed" if node["language"] else "inventory"
    return node


def _containment(parent: dict, child: dict) -> str:
    return "CONTAINS" if parent["kind"] in CONTAINERS or child["kind"] == "module" else "DEFINES"


def _with_unresolved(conn, focus: dict, resolved: list[dict]) -> list[dict]:
    """Project missing targets from the one file's cached facts."""
    if focus["kind"] != "module" and focus["line"] is None:
        return resolved
    ws = conn.workspace_id
    frag_rows = conn.execute_read(
        "MATCH (f:StructuralFragment {workspace_id: $ws, file: $file}) RETURN f.payload AS payload",
        {"ws": ws, "file": focus["path"]},
    )
    fragment = Fragment.decode(bytes(frag_rows[0]["payload"]))
    children = conn.execute_read(
        "MATCH (n:CodeNode {workspace_id: $ws, parent_id: $pid}) WHERE n.line IS NOT NULL "
        "RETURN n.line AS line, n.byte_column AS byte_column, n.end_line AS end_line, n.end_byte_column AS end_byte_column "
        "ORDER BY n.line, n.byte_column, n.end_line DESC, n.end_byte_column DESC",
        {"ws": ws, "pid": focus["id"]},
    )
    starts = [(row["line"], row["byte_column"]) for row in children]
    seen = {(item["kind"], item["line"], item["byte_column"], item["label"]) for item in resolved}
    for observation in fragment.observations:
        position = (observation.line, observation.column)
        if focus["line"] is not None and not (
            (focus["line"], focus["byte_column"]) <= position < (focus["end_line"], focus["end_byte_column"])
        ):
            continue
        index = bisect_right(starts, position) - 1
        if index >= 0 and position < (children[index]["end_line"], children[index]["end_byte_column"]):
            continue
        key = (KINDS[observation.kind], *position, observation.label)
        if key in seen:
            continue
        seen.add(key)
        edge = _edge(focus["id"], None, key[0], "unresolved", focus["path"], *position, observation.label)
        resolved.append({**edge._asdict(), "peer_name": None, "peer_path": None})
    return sorted(resolved, key=lambda edge: (edge["kind"], edge["path"], edge["line"], edge["byte_column"], edge["id"]))


def query(conn, node_id: str | None = None, name: str | None = None, limit: int = 10, offset: int = 0) -> dict:
    limit = store.clamp_limit(limit)
    if not 0 <= offset <= 1_000_000:
        raise ValueError("graph offset must be between 0 and 1000000")
    ws = conn.workspace_id
    stamp = store.get_structural_fingerprint(conn)
    header = {
        "index_generation": stamp["file_mtimes"] if stamp else None,
        "revision_kind": "working-tree",
        "limit": limit,
        "offset": offset,
    }
    if name is not None:
        query_text = name.strip()
        rows = conn.execute_read(
            "MATCH (n:CodeNode {workspace_id: $ws}) "
            "WHERE n.name = $q OR n.qualified_name = $q OR n.path = $norm "
            "OPTIONAL MATCH (f:StructuralFragment {workspace_id: $ws, file: n.path}) "
            f"RETURN {_NODE_PROJECTION}, f.source_hash AS source_hash "
            "ORDER BY n.path, n.line, n.kind, n.id SKIP $offset LIMIT $limit",
            {"ws": ws, "q": query_text, "norm": query_text.replace("\\", "/"), "offset": offset, "limit": limit + 1},
        )
        return {**header, "matches": [_node_result(row) for row in rows[:limit]], "has_more": len(rows) > limit}

    focus_rows = conn.execute_read(
        "MATCH (n:CodeNode {uid: $uid}) "
        "OPTIONAL MATCH (f:StructuralFragment {workspace_id: $ws, file: n.path}) "
        f"RETURN {_NODE_PROJECTION}, f.source_hash AS source_hash",
        {"ws": ws, "uid": f"{ws}::{node_id or ROOT}"},
    )
    if not focus_rows:
        raise ValueError("graph node was not found in this index generation")
    focus = _node_result(focus_rows[0])
    parent = None
    if focus["parent_id"]:
        parent_rows = conn.execute_read(
            f"MATCH (n:CodeNode {{uid: $uid}}) RETURN {_NODE_PROJECTION}",
            {"uid": f"{ws}::{focus['parent_id']}"},
        )
        if parent_rows:
            parent = parent_rows[0]
    children = conn.execute_read(
        f"MATCH (n:CodeNode {{workspace_id: $ws, parent_id: $pid}}) "
        f"RETURN {_NODE_PROJECTION} ORDER BY n.kind, n.name, n.id SKIP $offset LIMIT $limit",
        {"ws": ws, "pid": focus["id"], "offset": offset, "limit": limit + 1},
    )
    result = {
        **header, "node": focus,
        "parent": {**_node_result(parent), "relationship": _containment(parent, focus)} if parent else None,
        "children": [{**_node_result(child), "relationship": _containment(focus, child)} for child in children[:limit]],
        "children_has_more": len(children) > limit,
    }
    focus_uid = f"{ws}::{focus['id']}"
    outgoing_all = conn.execute_read(
        f"MATCH (src:CodeNode {{uid: $uid}})-[e]->(dst:CodeNode {{workspace_id: $ws}}) "
        f"WHERE type(e) IN $allowed "
        f"RETURN {_EDGE_PROJECTION}, dst.qualified_name AS peer_name, dst.path AS peer_path "
        "ORDER BY e.kind, e.path, e.line, e.byte_column, e.id",
        {"ws": ws, "uid": focus_uid, "allowed": _ALLOWED_EDGE_RELS},
    )
    if focus["kind"] == "module" or focus["line"] is not None:
        out_rows = _with_unresolved(conn, focus, outgoing_all)[offset:offset + limit + 1]
    else:
        out_rows = outgoing_all[offset:offset + limit + 1]
    result["outgoing"] = [dict(item) for item in out_rows[:limit]]
    result["outgoing_has_more"] = len(out_rows) > limit

    in_rows = conn.execute_read(
        f"MATCH (src:CodeNode {{workspace_id: $ws}})-[e]->(dst:CodeNode {{uid: $uid}}) "
        f"WHERE type(e) IN $allowed "
        f"RETURN {_EDGE_PROJECTION}, src.qualified_name AS peer_name, src.path AS peer_path "
        "ORDER BY e.kind, e.path, e.line, e.byte_column, e.id SKIP $offset LIMIT $limit",
        {"ws": ws, "uid": focus_uid, "allowed": _ALLOWED_EDGE_RELS, "offset": offset, "limit": limit + 1},
    )
    result["incoming"] = [dict(item) for item in in_rows[:limit]]
    result["incoming_has_more"] = len(in_rows) > limit
    return result


def callers(conn, selector: str, limit: int = 10, offset: int = 0, *, include_unresolved: bool = False) -> dict:
    """Page through resolved call sites for one exact graph definition."""
    if not 0 <= offset <= 1_000_000:
        raise ValueError("caller offset must be between 0 and 1000000")
    limit = store.clamp_limit(limit)
    ws = conn.workspace_id
    selector = selector.strip().replace("\\", "/")
    rows = conn.execute_read(
        "MATCH (n:CodeNode {workspace_id: $ws}) "
        "WHERE n.line IS NOT NULL AND (n.id = $sel OR n.qualified_name = $sel) "
        "RETURN n.id AS id, n.name AS name, n.qualified_name AS qualified_name, n.path AS path, n.line AS line "
        "ORDER BY n.path, n.line, n.byte_column, n.id LIMIT 11",
        {"ws": ws, "sel": selector},
    )
    if not rows:
        rows = conn.execute_read(
            "MATCH (n:CodeNode {workspace_id: $ws, name: $sel}) WHERE n.line IS NOT NULL "
            "RETURN n.id AS id, n.name AS name, n.qualified_name AS qualified_name, n.path AS path, n.line AS line "
            "ORDER BY n.path, n.line, n.byte_column, n.id LIMIT 11",
            {"ws": ws, "sel": selector},
        )
    page = {"status": "ok", "callers": [], "total": 0, "offset": offset, "limit": limit, "next_offset": None}
    if not rows:
        return {**page, "status": "not_found"}
    if len(rows) > 1:
        return {**page, "status": "ambiguous", "matches": [dict(row) for row in rows[:10]],
                "matches_truncated": len(rows) > 10}
    target = dict(rows[0])
    target_uid = f"{ws}::{target['id']}"
    total = int(conn.execute_read(
        "MATCH (:CodeNode {workspace_id: $ws})-[e:CALLS]->(:CodeNode {uid: $uid}) RETURN count(e) AS c",
        {"ws": ws, "uid": target_uid},
    )[0]["c"])
    sites = conn.execute_read(
        "MATCH (n:CodeNode {workspace_id: $ws})-[e:CALLS]->(:CodeNode {uid: $uid}) "
        "RETURN n.name AS caller, e.path AS file, e.line AS line "
        "ORDER BY e.path, e.line, e.byte_column, e.id SKIP $offset LIMIT $limit",
        {"ws": ws, "uid": target_uid, "offset": offset, "limit": limit},
    )
    page.update(target=target, callers=[dict(row) for row in sites], total=total,
                next_offset=offset + limit if offset + limit < total else None)
    if include_unresolved:
        uncertain = conn.execute_read(
            "MATCH (u:UnresolvedRel {workspace_id: $ws, rel: 'calls', dst: $name}) "
            "WHERE NOT EXISTS { "
            "  MATCH (:CodeNode {workspace_id: $ws})-[e:CALLS {label: $name}]->(:CodeNode {workspace_id: $ws}) "
            "  WHERE e.path = u.file AND e.line = u.line "
            "} "
            "RETURN DISTINCT u.src AS caller, u.file AS file, u.line AS line "
            "ORDER BY u.file, u.line, u.src LIMIT $limit",
            {"ws": ws, "name": target["name"], "limit": limit + 1},
        )
        page["unresolved_name_matches"] = [dict(row) for row in uncertain[:limit]]
        page["unresolved_truncated"] = len(uncertain) > limit
    return page
