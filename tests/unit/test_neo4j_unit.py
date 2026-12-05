"""Offline unit tests for Neo4j config resolution, manifests, and Lucene translation."""

from __future__ import annotations

import json
import os
import pytest

from memory import neo4j_store, store
from trace_memory.project import TraceUserError


def test_config_resolution_precedence_and_redacted_repr(tmp_path, monkeypatch):
    home_cfg = tmp_path / "neo4j.json"
    home_cfg.write_text(
        json.dumps({
            "uri": "bolt://from-file:7687",
            "user": "file_user",
            "password": "super-secret-file-password",
            "database": "filedb",
        }),
        encoding="utf-8",
    )
    for var in (
        "TRACE_NEO4J_URI", "NEO4J_URI",
        "TRACE_NEO4J_USER", "NEO4J_USER", "NEO4J_USERNAME",
        "TRACE_NEO4J_PASSWORD", "NEO4J_PASSWORD",
        "TRACE_NEO4J_DATABASE", "NEO4J_DATABASE",
        "TRACE_NEO4J_IGNORE_HOME_CONFIG",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = neo4j_store.load_neo4j_config(home_cfg)
    assert cfg.uri == "bolt://from-file:7687"
    assert cfg.user == "file_user"
    assert cfg.password == "super-secret-file-password"
    assert cfg.database == "filedb"
    assert "super-secret-file-password" not in repr(cfg)

    monkeypatch.setenv("NEO4J_URI", "bolt://neo4j-env:7687")
    monkeypatch.setenv("TRACE_NEO4J_URI", "bolt://trace-env:7687")
    monkeypatch.setenv("TRACE_NEO4J_PASSWORD", "env-pw")
    cfg2 = neo4j_store.load_neo4j_config(home_cfg)
    assert cfg2.uri == "bolt://trace-env:7687"
    assert cfg2.password == "env-pw"

    monkeypatch.setenv("TRACE_NEO4J_IGNORE_HOME_CONFIG", "1")
    monkeypatch.delenv("TRACE_NEO4J_URI")
    monkeypatch.delenv("NEO4J_URI")
    monkeypatch.delenv("TRACE_NEO4J_PASSWORD")
    cfg3 = neo4j_store.load_neo4j_config(home_cfg)
    assert cfg3.uri == neo4j_store.DEFAULT_NEO4J_URI
    assert cfg3.password == ""


def test_manifest_bootstrap_zero_byte_corrupt_and_hardlink(tmp_path):
    store_path = tmp_path / ".agent-memory" / "store.json"
    store_path.parent.mkdir(parents=True)
    store_path.write_bytes(b"")  # 0-byte pre-created file (e.g. O_CREAT | O_EXCL)

    manifest = neo4j_store.ensure_store_file(store_path)
    assert manifest["backend"] == "neo4j"
    assert manifest["version"] == 1
    assert manifest["schema_version"] == 2
    assert len(manifest["workspace_id"]) == 32

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not-json", encoding="utf-8")
    with pytest.raises(neo4j_store.StoreManifestError):
        neo4j_store.read_manifest(corrupt)

    linked = tmp_path / "linked.json"
    try:
        os.link(store_path, linked)
    except OSError:
        pytest.skip("hardlinks unavailable on filesystem")
    with pytest.raises(TraceUserError):
        store.require_local_storage(tmp_path, linked)


def test_lucene_query_and_non_alias_tier_scoping():
    assert store.fts_query('"unbalanced') == '"\\"unbalanced"'
    assert store.fts_query("foo.bar()") == '"foo.bar()"'
    assert store.fts_query("refresh-token") == '"refresh-token"'
    assert store.fts_query("tok*") == "tok*"
    assert store.fts_query("refresh_tok*") == '(refresh_tok* OR ("refresh" AND tok*))'
    assert store.fts_query("Cache OR get") == '"Cache" OR "get"'
    assert store.fts_query("Find ZEPHYR 🧪") == '"Find" AND "ZEPHYR"'

    with pytest.raises(store.SearchQueryError):
        store.fts_query("()")
    with pytest.raises(store.SearchQueryError):
        store.fts_query("OR")

    plan = store.fts_search("session timeout bug", "events_fts", natural=True, aliases=True)
    assert len(plan.tiers) == 4
    assert "NOT aliases" not in plan.tiers[0]
    assert "NOT aliases" not in plan.tiers[1]
    assert "payload_text:" in plan.tiers[0]
    assert "type:" in plan.tiers[1] and "aliases:" not in plan.tiers[1]
    assert "session_timeout" not in plan.tiers[2]

    decision_plan = store.fts_search(
        "auth",
        "transcript_messages_fts",
        natural=False,
        aliases=True,
        required_content_query='"decided"',
    )
    assert len(decision_plan.tiers) == 1
    assert 'AND content:("decided")' in decision_plan.tiers[0]
