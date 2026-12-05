from contextlib import closing
import json
import subprocess

import pytest

from memory import entity_graph, episodic, store, structural, task_library, transcript
from memory.graph_model import Fragment
from trace_memory import cli, project


def write(root, path, text):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")
    return file


def only(conn, name, path=None, kind=None):
    matches = entity_graph.query(conn, name=name, limit=50)["matches"]
    node, = [row for row in matches if (path is None or row["path"] == path) and (kind is None or row["kind"] == kind)]
    return node


def outgoing(conn, node):
    return entity_graph.query(conn, node_id=node["id"], limit=50)["outgoing"]


def test_parser_cache_round_trips_repeated_long_caller_names():
    caller = "f" * 300
    source = (f"def {caller}():\n" + "    x()\n" * 30_000).encode()
    parsed = structural._parse("large.py", source, ".py")
    cached = Fragment.decode(parsed.encode())
    assert cached.relationships == parsed.relationships
    assert cached.observations == parsed.observations


def test_graph_exposes_containment_exact_edges_and_uncertainty(tmp_path, capsys):
    root = tmp_path / "repo"
    write(root, "pkg/__init__.py", "")
    write(root, "pkg/service.py", """
class Base:
    def run(self):
        def nested():
            return helper()
        return nested()

def helper():
    return 1
""".lstrip())
    write(root, "pkg/consumer.py", """
from .service import Base, helper
class Consumer(Base):
    def run(self):
        helper()
        self.dynamic()
""".lstrip())
    write(root, "packages/contracts/package.json", '{"name":"@fixture/contracts","exports":"./index.ts"}')
    write(root, "packages/contracts/index.ts", """
export interface Contract {}
export class Base {}
export function helper() { return 1; }
""".lstrip())
    write(root, "apps/web/package.json", '{"name":"@fixture/site","dependencies":{"@fixture/contracts":"workspace:*"}}')
    write(root, "apps/web/run.ts", """
import { Base, helper } from '@fixture/contracts';
import type { Contract } from '@fixture/contracts';
class Site extends Base implements Contract {
  run() { helper(); }
}
namespace Nested { export function deep() { helper(); } }
""".lstrip())
    write(root, "apps/web/Component.astro",
          "<section><script>import { helper } from '@fixture/contracts'; function render(){ helper(); }</script></section>")
    write(root, "docs/deeper/arbitrary/reference.md", "# inventory only\n")
    write(root, ".env", "ignored")

    stats = project.init_project(root)
    database = project.db_path(root)
    assert stats["parsed_files"] == 6
    with closing(store.connect(database)) as conn:
        assert conn.execute_read(
            "MATCH (n:CodeNode {workspace_id: $ws}) WHERE n.parent_id IS NOT NULL "
            "AND NOT EXISTS { MATCH (:CodeNode {workspace_id: $ws, id: n.parent_id}) } RETURN count(n) AS c",
            {"ws": conn.workspace_id},
        )[0]["c"] == 0
        run = only(conn, "run", "pkg/service.py")
        consumer = only(conn, "run", "pkg/consumer.py")
        ts_method = only(conn, "run", "apps/web/run.ts", "method")
        assert {run["kind"], consumer["kind"], ts_method["kind"]} == {"method"}
        assert len({run["id"], consumer["id"], ts_method["id"]}) == 3
        nested = only(conn, "nested", "pkg/service.py")
        assert nested["parent_id"] == run["id"]
        assert nested["qualified_name"] == "pkg/service.py.Base.run.nested"
        assert (nested["line"], nested["byte_column"], nested["end_line"]) == (3, 13, 4)
        assert entity_graph.query(conn, node_id=run["id"])["children"][0]["relationship"] == "DEFINES"
        py_helper = only(conn, "helper", "pkg/service.py")
        ts_helper = only(conn, "helper", "packages/contracts/index.ts")
        assert any(e["kind"] == "CALLS" and e["target_id"] == py_helper["id"] for e in outgoing(conn, nested))
        assert any(e["kind"] == "CALLS" and e["target_id"] == py_helper["id"] for e in outgoing(conn, consumer))
        assert any(e["kind"] == "CALLS" and e["target_id"] == ts_helper["id"] for e in outgoing(conn, ts_method))
        unknown, = [e for e in outgoing(conn, consumer) if e["label"] == "dynamic"]
        assert unknown["confidence"] == "unresolved" and unknown["target_id"] is None
        assert not conn.execute_read(
            "MATCH (:CodeNode {workspace_id: $ws})-[e]->(:CodeNode {workspace_id: $ws}) "
            "WHERE e.label = 'dynamic' RETURN 1 AS hit LIMIT 1",
            {"ws": conn.workspace_id},
        )
        py_class = only(conn, "Consumer")
        py_base = only(conn, "Base", "pkg/service.py")
        assert any(e["kind"] == "EXTENDS" and e["target_id"] == py_base["id"] for e in outgoing(conn, py_class))
        site = only(conn, "Site")
        assert {e["kind"] for e in outgoing(conn, site)} == {"EXTENDS", "IMPLEMENTS"}
        module = only(conn, "apps/web/run.ts", kind="module")
        assert {e["kind"] for e in outgoing(conn, module)} == {"IMPORTS", "REFERENCES"}
        package = only(conn, "@fixture/site")
        assert outgoing(conn, package)[0]["kind"] == "DEPENDS_ON"
        namespace = only(conn, "Nested")
        assert only(conn, "deep")["parent_id"] == namespace["id"]
        render = only(conn, "render", "apps/web/Component.astro")
        assert render["byte_column"] == (root / render["path"]).read_bytes().index(b"render") + 1
        assert outgoing(conn, render)[0]["target_id"] == ts_helper["id"]
        assert only(conn, "reference.md")["source_status"] == "inventory"
        assert not entity_graph.query(conn, name=".env")["matches"]
        assert store.find_definition(conn, "run")[0]["kind"] in {"function", "method"}

    assert cli.main(["graph", str(root), "--find", "run", "--limit", "1"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["has_more"] and first["revision_kind"] == "working-tree"
    assert cli.main(["graph", str(root), "--find", "run", "--limit", "1", "--offset", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["matches"][0]["id"] != first["matches"][0]["id"]
    assert cli.main(["graph", str(root), "--node", "does-not-exist"]) == 2


def test_incremental_graph_updates_unchanged_callers_and_matches_clean_build(tmp_path):
    root = tmp_path / "repo"
    target = write(root, "target.ts", "export function run() {}\n")
    consumer = write(root, "caller.ts", "import { run } from './target';\nexport function caller() { run(); }\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True, capture_output=True)
    project.init_project(root)
    database = project.db_path(root)
    with closing(store.connect(database)) as conn:
        original = only(conn, "run")
        caller = only(conn, "caller", "caller.ts", "function")
        legacy_caller = conn.execute_read(
            "MATCH (s:Symbol {workspace_id: $ws, name: 'caller'}) RETURN s.id AS id",
            {"ws": conn.workspace_id},
        )[0]["id"]

    target.write_text("\n\nexport function run() {}\n", encoding="utf-8")
    assert not structural.is_structural_fresh(root)
    shifted = structural.ensure_structural_memory(root)
    assert (shifted["parsed_files"], shifted["cached_files"]) == (1, 1)
    with closing(store.connect(database)) as conn:
        same = only(conn, "run")
        assert same["id"] == original["id"] and same["line"] == 3
        assert same["source_hash"] != original["source_hash"]
        assert conn.execute_read(
            "MATCH (s:Symbol {workspace_id: $ws, name: 'caller'}) RETURN s.id AS id",
            {"ws": conn.workspace_id},
        )[0]["id"] == legacy_caller
        assert outgoing(conn, caller)[0]["target_id"] == original["id"]

    moved = target.rename(root / "renamed.ts")
    stats = structural.index_workspace(root, database)
    assert (stats["parsed_files"], stats["cached_files"]) == (1, 1)
    with closing(store.connect(database)) as conn:
        assert only(conn, "run")["id"] != original["id"]
        assert not entity_graph.query(conn, name="target.ts")["matches"]
        assert outgoing(conn, caller)[0]["confidence"] == "unresolved"
        assert conn.execute_read(
            "MATCH (:CodeNode {workspace_id: $ws})-[e]->(dst:CodeNode {uid: $uid}) "
            "WHERE type(e) IN $allowed RETURN count(e) AS c",
            {
                "ws": conn.workspace_id,
                "uid": f"{conn.workspace_id}::{original['id']}",
                "allowed": sorted(store.ALLOWED_STRUCTURAL_RELS - {"CONTAINS", "DEFINES"}),
            },
        )[0]["c"] == 0

    consumer.write_text("import { run } from './renamed';\nexport function caller() { run(); }\n", encoding="utf-8")
    write(root, "docs/new.md", "# inventory\n")
    assert structural.ensure_structural_memory(root)["parsed_files"] == 1
    with closing(store.connect(database)) as conn:
        assert outgoing(conn, caller)[0]["target_id"] == only(conn, "run")["id"]
        assert only(conn, "new.md")["kind"] == "file"

    moved.unlink()
    assert structural.ensure_structural_memory(root)["parsed_files"] == 0
    oracle = tmp_path / "oracle.store.json"
    structural.index_workspace(root, oracle)

    def _graph_dump(c):
        ws = c.workspace_id
        nodes = {
            (r["id"], r["parent_id"], r["kind"], r["name"], r["qualified_name"], r["path"],
             r["language"], r["line"], r["byte_column"], r["end_line"], r["end_byte_column"])
            for r in c.execute_read(
                "MATCH (n:CodeNode {workspace_id: $ws}) RETURN n.id AS id, n.parent_id AS parent_id, "
                "n.kind AS kind, n.name AS name, n.qualified_name AS qualified_name, n.path AS path, "
                "n.language AS language, n.line AS line, n.byte_column AS byte_column, "
                "n.end_line AS end_line, n.end_byte_column AS end_byte_column",
                {"ws": ws},
            )
        }
        edges = {
            (r["id"], r["src_id"], r["dst_id"], r["kind"], r["confidence"], r["path"],
             r["line"], r["byte_column"], r["label"])
            for r in c.execute_read(
                "MATCH (a:CodeNode {workspace_id: $ws})-[e]->(b:CodeNode {workspace_id: $ws}) "
                "WHERE type(e) IN $allowed "
                "RETURN e.id AS id, a.id AS src_id, b.id AS dst_id, e.kind AS kind, "
                "e.confidence AS confidence, e.path AS path, e.line AS line, "
                "e.byte_column AS byte_column, e.label AS label",
                {"ws": ws, "allowed": sorted(store.ALLOWED_STRUCTURAL_RELS - {"CONTAINS", "DEFINES"})},
            )
        }
        links = {
            (r["sf"], r["tf"], r["kind"], r["sl"], r["ts"], r["tl"])
            for r in c.execute_read(
                "MATCH (l:CodeLink {workspace_id: $ws}) RETURN l.source_file AS sf, "
                "l.target_file AS tf, l.kind AS kind, l.source_line AS sl, "
                "l.target_symbol AS ts, l.target_line AS tl",
                {"ws": ws},
            )
        }
        return nodes, edges, links

    with closing(store.connect(database)) as conn, closing(store.connect(oracle)) as clean:
        assert not entity_graph.query(conn, name="run")["matches"]
        assert outgoing(conn, caller)[0]["confidence"] == "unresolved"
        assert conn.execute_read(
            "MATCH (n:CodeNode {workspace_id: $ws}) WHERE n.parent_id IS NOT NULL "
            "AND NOT EXISTS { MATCH (:CodeNode {workspace_id: $ws, id: n.parent_id}) } RETURN count(n) AS c",
            {"ws": conn.workspace_id},
        )[0]["c"] == 0
        assert _graph_dump(conn) == _graph_dump(clean)


def test_package_configuration_resolves_cached_calls_and_keeps_inline_scopes_distinct(tmp_path):
    root = tmp_path / "repo"
    manifest = write(root, "lib/package.json", '{"name":"fixture-lib","exports":"./first.ts"}')
    write(root, "lib/first.ts", "export function go() {}\n")
    write(root, "lib/second.ts", "export function go() {}\n")
    write(root, "client.ts", "import { go } from 'fixture-lib'; class First { run(){ go(); } } class Second { run(){ go(); } }")
    project.init_project(root)
    database = project.db_path(root)
    with closing(store.connect(database)) as conn:
        first = only(conn, "client.ts.First.run")
        second = only(conn, "client.ts.Second.run")
        assert first["id"] != second["id"] and first["line"] == second["line"] == 1
        assert first["byte_column"] < second["byte_column"]
        assert all(outgoing(conn, node)[0]["peer_path"] == "lib/first.ts" for node in (first, second))

    manifest.write_text('{"name":"fixture-lib","exports":"./second.ts"}', encoding="utf-8")
    stats = structural.ensure_structural_memory(root)
    assert (stats["parsed_files"], stats["cached_files"]) == (0, 3)
    with closing(store.connect(database)) as conn:
        for node in (first, second):
            call, = outgoing(conn, node)
            assert call["peer_path"] == "lib/second.ts" and call["kind"] == "CALLS"
        assert only(conn, r"lib\second.ts", kind="file")["path"] == "lib/second.ts"


def test_upgrade_and_failed_publication_preserve_memory_and_old_graph(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    source = write(root, "service.py", "def first():\n    return 1\n")
    database = project.db_path(root)
    def _legacy_memory_dump(c):
        ws = c.workspace_id
        return {
            "events": [dict(r) for r in c.execute_read(
                "MATCH (e:Event {workspace_id: $ws}) RETURN e.id AS id, e.type AS type, e.payload AS payload ORDER BY e.id",
                {"ws": ws},
            )],
            "transcripts": [dict(r) for r in c.execute_read(
                "MATCH (m:TranscriptMessage {workspace_id: $ws}) RETURN m.id AS id, m.content AS content ORDER BY m.id",
                {"ws": ws},
            )],
            "tasks": [dict(r) for r in c.execute_read(
                "MATCH (t:Task {workspace_id: $ws}) RETURN t.id AS id, t.title AS title ORDER BY t.id",
                {"ws": ws},
            )],
            "evidence": [dict(r) for r in c.execute_read(
                "MATCH (ev:Evidence {workspace_id: $ws}) RETURN ev.reference AS reference, ev.event_id AS event_id ORDER BY ev.reference",
                {"ws": ws},
            )],
        }

    with closing(store.connect(database)) as conn:
        store.init_schema(conn)
        task = task_library.create_task(conn, "Existing investigation")["id"]
        message = transcript.record_message(conn, session_id="old", role="assistant", content="Existing evidence.")
        event = episodic.record_event(
            conn, type="observation", repo="fixture", task_id=task, payload={"message": "Existing event."},
            evidence=[{"type": "transcript", "message_id": message}], project_root=root,
        )
        store.clear(conn)
        store.insert_symbol(conn, "old", "function", "deleted.py", 1, "")
        conn.execute_write(
            "MATCH (w:WorkspaceMeta {uid: $ws}) SET w.schema_version = 1",
            {"ws": conn.workspace_id},
        )
        old_records = _legacy_memory_dump(conn)
    assert structural.ensure_structural_memory(root)["parsed_files"] == 1
    with closing(store.connect(database)) as conn:
        assert conn.execute_read(
            "MATCH (w:WorkspaceMeta {uid: $ws}) RETURN w.schema_version AS v",
            {"ws": conn.workspace_id},
        )[0]["v"] == 2
        assert not store.find_definition(conn, "old")
        before = only(conn, "first")
        marker = store.get_structural_fingerprint(conn)
        assert conn.execute_read(
            "MATCH (e:Event {workspace_id: $ws}) RETURN e.id AS id",
            {"ws": conn.workspace_id},
        )[0]["id"] == event
        assert _legacy_memory_dump(conn) == old_records

    source.write_text("def second():\n    return 2\n", encoding="utf-8")
    original_publish = entity_graph.publish

    def fail(conn, nodes, edges):
        original_publish(conn, nodes, edges)
        raise RuntimeError("after graph writes")

    monkeypatch.setattr(entity_graph, "publish", fail)
    with pytest.raises(RuntimeError, match="after graph writes"):
        structural.index_workspace(root, database)
    with closing(store.connect(database)) as conn:
        assert only(conn, "first") == before
        assert store.find_definition(conn, "first") and not store.find_definition(conn, "second")
        assert store.search_symbols(conn, "first") and not store.search_symbols(conn, "second")
        assert store.get_structural_fingerprint(conn) == marker


def test_module_alias_calls_resolve_to_the_defining_file(tmp_path):
    root = tmp_path / "repo"
    write(root, "pkg/__init__.py", "")
    write(root, "pkg/service.py", "def helper():\n    return 1\n")
    write(root, "pkg/consumer.py", (
        "from pkg import service as svc\n"
        "from . import service\n"
        "def absolute():\n    return svc.helper()\n"
        "def relative():\n    return service.helper()\n"
        "def missing():\n    return svc.not_defined()\n"))
    project.init_project(root)
    with closing(store.connect(project.db_path(root))) as conn:
        helper = only(conn, "helper", "pkg/service.py")
        for caller in ("absolute", "relative"):
            assert any(e["kind"] == "CALLS" and e["target_id"] == helper["id"]
                       for e in outgoing(conn, only(conn, caller, "pkg/consumer.py"))), caller
        unknown, = [e for e in outgoing(conn, only(conn, "missing", "pkg/consumer.py")) if e["label"] == "not_defined"]
        assert unknown["target_id"] is None
