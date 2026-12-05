"""Migration safety tests: old databases must survive schema additions."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest

from memory import neo4j_store
from memory import store as store_mod
from memory import episodic as episodic_mod
from memory import transcript as transcript_mod
from memory import structural as structural_mod
from memory import task_library


FIXED_TS = "2026-03-01T10:00:00+00:00"


def _create_old_schema_db(db_path: Path):
    """Create a Neo4j workspace seeded in legacy pre-task v1 state."""
    conn = store_mod.connect(db_path)
    store_mod.init_schema(conn)
    return conn


def _seed_old_data(conn):
    """Seed structural + episodic data using old APIs."""
    store_mod.insert_symbol(conn, "get_session_timeout", "function", "auth/tokens.py", 10, "def get_session_timeout():")
    store_mod.insert_symbol(conn, "login", "function", "auth/login.py", 20, "def login():")
    store_mod.insert_relationship(conn, "login", "calls", "get_session_timeout", "auth/login.py", 25)
    store_mod.rebuild_fts(conn)

    episodic_mod.record_event(
        conn,
        type="investigation",
        source="agent",
        timestamp=FIXED_TS,
        repo="test-repo",
        symbol="get_session_timeout",
        payload={"finding": "timeout is 30s"},
    )
    episodic_mod.record_event(
        conn,
        type="decision",
        source="agent",
        timestamp=FIXED_TS,
        repo="test-repo",
        symbol="login",
        payload={"decision": "keep timeout at 30"},
    )
    conn.execute_write(
        "MATCH (e:Event {workspace_id: $ws}) SET e.aliases = null, e.word_splits = null, e.task_id = null",
        {"ws": conn.workspace_id},
    )
    conn.execute_write(
        "MATCH (w:WorkspaceMeta {uid: $ws}) SET w.schema_version = 1",
        {"ws": conn.workspace_id},
    )


def test_old_database_opens_and_works(tmp_path):
    """An older v1 workspace opens and upgrades cleanly via init_schema."""
    db_path = tmp_path / "store.json"
    conn = _create_old_schema_db(db_path)
    _seed_old_data(conn)
    conn.close()

    # Re-open and run init_schema (migration)
    conn = store_mod.connect(db_path)
    store_mod.init_schema(conn)  # This should add transcript tables additively
    conn.close()

    # Verify structural data still works
    conn = store_mod.connect(db_path)
    defs = store_mod.find_definition(conn, "get_session_timeout")
    assert len(defs) == 1
    assert defs[0]["name"] == "get_session_timeout"

    callers = store_mod.find_callers(conn, "get_session_timeout")
    assert len(callers) == 1
    assert callers[0]["caller"] == "login"

    # Verify episodic data still works
    events = episodic_mod.search_events(conn)
    assert len(events) == 2
    assert events[0].payload == {"finding": "timeout is 30s"}
    assert events[1].payload == {"decision": "keep timeout at 30"}

    # Verify transcript tables exist and work
    msgs = transcript_mod.search_messages(conn)
    assert msgs == []  # empty but functional

    # Record a transcript message
    msg_id = transcript_mod.record_message(
        conn,
        session_id="new-session",
        role="user",
        content="test transcript",
    )
    assert msg_id == 1
    msgs = transcript_mod.search_messages(conn)
    assert len(msgs) == 1
    assert msgs[0].content == "test transcript"

    conn.close()


def test_repeated_init_schema_is_safe(tmp_path):
    """Running init_schema multiple times must not corrupt data."""
    db_path = tmp_path / "store.json"
    conn = store_mod.connect(db_path)
    store_mod.init_schema(conn)

    # Add some data
    transcript_mod.record_message(conn, session_id="s1", role="user", content="msg1")
    conn.close()

    # Run init_schema again
    conn = store_mod.connect(db_path)
    store_mod.init_schema(conn)
    conn.close()

    # Data should still be there
    conn = store_mod.connect(db_path)
    msgs = transcript_mod.search_messages(conn)
    assert len(msgs) == 1
    assert msgs[0].content == "msg1"
    conn.close()


def test_index_workspace_preserves_transcripts(tmp_path):
    """structural.index_workspace must not delete transcript messages."""
    # Create project with structural + transcript data
    project = tmp_path / "project"
    project.mkdir()
    (project / "main.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

    db_path = project / ".agent-memory" / "store.json"
    structural_mod.index_workspace(project, db_path)

    conn = store_mod.connect(db_path)
    transcript_mod.record_message(conn, session_id="s1", role="user", content="before reindex")
    conn.close()

    # Re-index (this calls clear() which should NOT affect transcript tables)
    structural_mod.index_workspace(project, db_path)

    conn = store_mod.connect(db_path)
    msgs = transcript_mod.search_messages(conn)
    assert len(msgs) == 1
    assert msgs[0].content == "before reindex"

    # Structural data should be rebuilt
    defs = store_mod.find_definition(conn, "foo")
    assert len(defs) == 1
    conn.close()


def test_clear_events_does_not_affect_transcripts(tmp_path):
    """episodic clear_events must not delete transcript messages."""
    db_path = tmp_path / "store.json"
    conn = store_mod.connect(db_path)
    store_mod.init_schema(conn)

    # Add episodic event
    episodic_mod.record_event(
        conn,
        type="investigation",
        source="agent",
        timestamp=FIXED_TS,
        repo="test-repo",
        payload={"finding": "test"},
    )

    # Add transcript message
    transcript_mod.record_message(conn, session_id="s1", role="user", content="transcript msg")

    # Clear episodic events
    store_mod.clear_events(conn)

    # Episodic should be gone
    events = episodic_mod.search_events(conn)
    assert events == []

    # Transcript should remain
    msgs = transcript_mod.search_messages(conn)
    assert len(msgs) == 1
    assert msgs[0].content == "transcript msg"
    conn.close()


@pytest.mark.parametrize("version", [0, 1])
def test_task_upgrade_is_atomic_concurrent_and_preserves_legacy_fts(tmp_path, monkeypatch, version):
    db = tmp_path / "legacy.store.json"
    with closing(_create_old_schema_db(db)) as conn:
        _seed_old_data(conn)
        if version > 0:
            transcript_mod.record_message(conn, session_id="s1", role="user", content="legacy transcript")
            conn.execute_write(
                "MATCH (m:TranscriptMessage {workspace_id: $ws}) SET m.aliases = null, m.word_splits = null",
                {"ws": conn.workspace_id},
            )
        conn.execute_write(
            "MATCH (w:WorkspaceMeta {uid: $ws}) SET w.schema_version = $ver",
            {"ws": conn.workspace_id, "ver": version},
        )
        legacy_ids = [event.id for event in episodic_mod.search_events(conn, query="timeout")]
        assert set(legacy_ids) == {1, 2}

        def fail_upgrade(_handle):
            raise store_mod.StoreError("not authorized")

        monkeypatch.setattr(neo4j_store, "_upgrade_workspace_v2", fail_upgrade)
        with pytest.raises(store_mod.StoreError, match="not authorized"):
            store_mod.init_schema(conn)
        monkeypatch.undo()
        assert not conn.in_transaction
        assert not store_mod.has_task_schema(conn)
        assert conn.execute_read(
            "MATCH (w:WorkspaceMeta {uid: $ws}) RETURN w.schema_version AS v",
            {"ws": conn.workspace_id},
        )[0]["v"] == version
        assert [event.id for event in episodic_mod.search_events(conn, query="timeout")] == legacy_ids

    barrier = Barrier(2, timeout=10)

    def upgrade():
        with closing(store_mod.connect(db)) as conn:
            barrier.wait()
            store_mod.init_schema(conn)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda _: upgrade(), range(2)))

    with closing(store_mod.connect(db)) as conn:
        assert store_mod.has_task_schema(conn)
        task_id = task_library.create_task(conn, "Migrated task")["id"]
        task_library.link_event(conn, task_id, 1)
        store_mod.init_schema(conn)
        assert [event.id for event in episodic_mod.search_events(conn, query="timeout", task_id=task_id)] == [1]
        assert [event.id for event in episodic_mod.search_events(conn, query="timeout")] == legacy_ids
        assert len(transcript_mod.search_messages(conn, query="legacy")) == int(version > 0)
