"""Neo4j 5 property-graph storage engine, workspace manifest, and Lucene FTS helpers."""

from __future__ import annotations

import atexit
import base64
from dataclasses import dataclass, field
import datetime
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re
import stat
import threading
from typing import Any, Callable, Mapping, Sequence
import uuid

import neo4j
from neo4j.exceptions import (
    AuthError,
    ClientError,
    Neo4jError,
    ServiceUnavailable,
    SessionExpired,
    TransientError,
)

MEMORY_DIRNAME = ".agent-memory"
STORE_FILENAME = "store.json"
MANIFEST_VERSION = 1
MANIFEST_BACKEND = "neo4j"
SCHEMA_VERSION = 2

DEFAULT_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_NEO4J_USER = "neo4j"
DEFAULT_NEO4J_DATABASE = "neo4j"
BACKUP_FORMAT = "trace-neo4j-backup-v1"

USER_CONFIG_PATH = Path.home() / ".trace" / "neo4j.json"
_WORKSPACE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

_DRIVER_LOCK = threading.Lock()
_DRIVERS: dict[tuple[str, str, str], neo4j.Driver] = {}
_SCHEMA_LOCK = threading.Lock()
_READY_SCHEMAS: set[tuple[str, str]] = set()
_ACTIVE_CONNECT_HOOKS: list[Callable[[str, Path], None]] = []

_IDENTIFIER = re.compile(r"[^\W\d][\w]*")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_FTS_ATOM = re.compile(r'"(?:[^"]|"")*"\*?|\S+')
_FTS_OPERATORS = frozenset({"AND", "OR", "NOT"})
_NATURAL_ATOM = re.compile(r"[\w./\\'’-]+")
_DURATION = re.compile(r"\d+(?:ms|s|m|h)?")
_LOOKUP_VERBS = {"find", "recall", "show", "locate", "retrieve"}
_QUESTION_OPENERS = {
    "can", "could", "did", "do", "does", "how", "is", "should", "what", "when", "where", "which", "who", "why",
    "will", "would",
}
_GENERIC_SINGLE_TOPICS = {
    "change", "check", "continue", "explain", "fix", "happen", "help", "mean", "need", "run", "thing", "use", "work",
}
_QUERY_STOP = _LOOKUP_VERBS | {
    "about", "after", "and", "are", "can", "could", "did", "does", "for", "from", "had", "has",
    "have", "here", "how", "into", "just", "not", "now", "our", "please", "should", "that", "the",
    "their", "then", "there", "this", "was", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
}
_CONCEPTS = (
    ("old", "expired", "expire", "expiration", "stale"),
    ("fail", "failed", "failure", "reject", "rejected", "raise", "raised"),
    ("keep", "kept", "retain", "retained", "preserve", "preserved"),
)
_LUCENE_SPECIAL_RE = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')

ALLOWED_STRUCTURAL_RELS = frozenset({
    "CONTAINS",
    "DEFINES",
    "IMPORTS",
    "RE_EXPORTS",
    "CALLS",
    "REFERENCES",
    "EXTENDS",
    "IMPLEMENTS",
    "DEPENDS_ON",
})

_NON_ALIAS_FIELDS: dict[str, tuple[str, ...]] = {
    "events_fts": ("type", "symbol", "file", "payload_text", "word_splits"),
    "transcript_messages_fts": ("session_id", "role", "content", "word_splits"),
    "symbols_fts": ("name", "kind", "file", "signature", "word_splits"),
}

_CONSTRAINT_DDL: tuple[str, ...] = (
    "CREATE CONSTRAINT workspace_meta_uid IF NOT EXISTS FOR (w:WorkspaceMeta) REQUIRE w.uid IS UNIQUE",
    "CREATE CONSTRAINT code_node_uid IF NOT EXISTS FOR (n:CodeNode) REQUIRE n.uid IS UNIQUE",
    "CREATE CONSTRAINT symbol_uid IF NOT EXISTS FOR (s:Symbol) REQUIRE s.uid IS UNIQUE",
    "CREATE CONSTRAINT unresolved_rel_uid IF NOT EXISTS FOR (r:UnresolvedRel) REQUIRE r.uid IS UNIQUE",
    "CREATE CONSTRAINT code_link_uid IF NOT EXISTS FOR (l:CodeLink) REQUIRE l.uid IS UNIQUE",
    "CREATE CONSTRAINT indexed_file_uid IF NOT EXISTS FOR (f:IndexedFile) REQUIRE f.uid IS UNIQUE",
    "CREATE CONSTRAINT fragment_uid IF NOT EXISTS FOR (f:StructuralFragment) REQUIRE f.uid IS UNIQUE",
    "CREATE CONSTRAINT task_uid IF NOT EXISTS FOR (t:Task) REQUIRE t.uid IS UNIQUE",
    "CREATE CONSTRAINT event_uid IF NOT EXISTS FOR (e:Event) REQUIRE e.uid IS UNIQUE",
    "CREATE CONSTRAINT event_source_uid IF NOT EXISTS FOR (e:Event) REQUIRE e.ws_source_id IS UNIQUE",
    "CREATE CONSTRAINT evidence_uid IF NOT EXISTS FOR (ev:Evidence) REQUIRE ev.uid IS UNIQUE",
    "CREATE CONSTRAINT transcript_uid IF NOT EXISTS FOR (m:TranscriptMessage) REQUIRE m.uid IS UNIQUE",
    "CREATE CONSTRAINT transcript_source_uid IF NOT EXISTS FOR (m:TranscriptMessage) REQUIRE m.ws_source_id IS UNIQUE",
    "CREATE CONSTRAINT cursor_uid IF NOT EXISTS FOR (c:MonitorCursor) REQUIRE c.uid IS UNIQUE",
    "CREATE CONSTRAINT capture_policy_uid IF NOT EXISTS FOR (p:CapturePolicy) REQUIRE p.uid IS UNIQUE",
)

_INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX code_node_id IF NOT EXISTS FOR (n:CodeNode) ON (n.workspace_id, n.id)",
    "CREATE INDEX code_node_parent IF NOT EXISTS FOR (n:CodeNode) ON (n.workspace_id, n.parent_id)",
    "CREATE INDEX code_node_name IF NOT EXISTS FOR (n:CodeNode) ON (n.workspace_id, n.name)",
    "CREATE INDEX code_node_qname IF NOT EXISTS FOR (n:CodeNode) ON (n.workspace_id, n.qualified_name)",
    "CREATE INDEX code_node_path IF NOT EXISTS FOR (n:CodeNode) ON (n.workspace_id, n.path)",
    "CREATE INDEX symbol_lookup IF NOT EXISTS FOR (s:Symbol) ON (s.workspace_id, s.name)",
    "CREATE INDEX symbol_file IF NOT EXISTS FOR (s:Symbol) ON (s.workspace_id, s.file, s.line)",
    "CREATE INDEX unresolved_rel_lookup IF NOT EXISTS FOR (r:UnresolvedRel) ON (r.workspace_id, r.rel, r.dst)",
    "CREATE INDEX unresolved_rel_file IF NOT EXISTS FOR (r:UnresolvedRel) ON (r.workspace_id, r.file)",
    "CREATE INDEX code_link_target IF NOT EXISTS FOR (l:CodeLink) ON (l.workspace_id, l.target_file, l.source_file)",
    "CREATE INDEX task_lookup IF NOT EXISTS FOR (t:Task) ON (t.workspace_id, t.subsystem, t.title)",
    "CREATE INDEX event_scope IF NOT EXISTS FOR (e:Event) ON (e.workspace_id, e.id)",
    "CREATE INDEX event_type IF NOT EXISTS FOR (e:Event) ON (e.workspace_id, e.type)",
    "CREATE INDEX event_symbol IF NOT EXISTS FOR (e:Event) ON (e.workspace_id, e.symbol)",
    "CREATE INDEX event_file_norm IF NOT EXISTS FOR (e:Event) ON (e.workspace_id, e.file_norm, e.id)",
    "CREATE INDEX event_task IF NOT EXISTS FOR (e:Event) ON (e.workspace_id, e.task_id, e.id)",
    "CREATE INDEX evidence_event IF NOT EXISTS FOR (ev:Evidence) ON (ev.workspace_id, ev.event_id, ev.seq)",
    "CREATE INDEX evidence_git_path IF NOT EXISTS FOR (ev:Evidence) ON (ev.workspace_id, ev.git_path, ev.event_id)",
    "CREATE INDEX transcript_session IF NOT EXISTS FOR (m:TranscriptMessage) ON (m.workspace_id, m.session_id, m.id)",
    "CREATE INDEX transcript_ts IF NOT EXISTS FOR (m:TranscriptMessage) ON (m.workspace_id, m.timestamp)",
)

_FULLTEXT_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "symbols_fts": ("(s:Symbol)", ("name", "kind", "file", "signature", "word_splits")),
    "events_fts": ("(e:Event)", ("type", "symbol", "file", "payload_text", "aliases", "word_splits")),
    "transcript_messages_fts": ("(m:TranscriptMessage)", ("session_id", "role", "content", "aliases", "word_splits")),
}

_EXPECTED_CONSTRAINTS = frozenset({
    "workspace_meta_uid",
    "code_node_uid",
    "symbol_uid",
    "unresolved_rel_uid",
    "code_link_uid",
    "indexed_file_uid",
    "fragment_uid",
    "task_uid",
    "event_uid",
    "event_source_uid",
    "evidence_uid",
    "transcript_uid",
    "transcript_source_uid",
    "cursor_uid",
    "capture_policy_uid",
})

_EXPECTED_INDEXES = frozenset({
    "code_node_id",
    "code_node_parent",
    "code_node_name",
    "code_node_qname",
    "code_node_path",
    "symbol_lookup",
    "symbol_file",
    "unresolved_rel_lookup",
    "unresolved_rel_file",
    "code_link_target",
    "task_lookup",
    "event_scope",
    "event_type",
    "event_symbol",
    "event_file_norm",
    "event_task",
    "evidence_event",
    "evidence_git_path",
    "transcript_session",
    "transcript_ts",
})

_COUNTER_QUERIES: dict[str, str] = {
    "event": (
        "MERGE (w:WorkspaceMeta {uid: $ws}) "
        "ON CREATE SET w.workspace_id = $ws, w.schema_version = $schema_version, "
        "w.next_event_id = 1 + $count, w.next_message_id = 1, w.next_symbol_id = 1, w.next_rel_id = 1, w.updated_at = $ts "
        "ON MATCH SET w.next_event_id = coalesce(w.next_event_id, 1) + $count, w.updated_at = $ts "
        "RETURN w.next_event_id - $count AS start_id"
    ),
    "message": (
        "MERGE (w:WorkspaceMeta {uid: $ws}) "
        "ON CREATE SET w.workspace_id = $ws, w.schema_version = $schema_version, "
        "w.next_event_id = 1, w.next_message_id = 1 + $count, w.next_symbol_id = 1, w.next_rel_id = 1, w.updated_at = $ts "
        "ON MATCH SET w.next_message_id = coalesce(w.next_message_id, 1) + $count, w.updated_at = $ts "
        "RETURN w.next_message_id - $count AS start_id"
    ),
    "symbol": (
        "MERGE (w:WorkspaceMeta {uid: $ws}) "
        "ON CREATE SET w.workspace_id = $ws, w.schema_version = $schema_version, "
        "w.next_event_id = 1, w.next_message_id = 1, w.next_symbol_id = 1 + $count, w.next_rel_id = 1, w.updated_at = $ts "
        "ON MATCH SET w.next_symbol_id = coalesce(w.next_symbol_id, 1) + $count, w.updated_at = $ts "
        "RETURN w.next_symbol_id - $count AS start_id"
    ),
    "rel": (
        "MERGE (w:WorkspaceMeta {uid: $ws}) "
        "ON CREATE SET w.workspace_id = $ws, w.schema_version = $schema_version, "
        "w.next_event_id = 1, w.next_message_id = 1, w.next_symbol_id = 1, w.next_rel_id = 1 + $count, w.updated_at = $ts "
        "ON MATCH SET w.next_rel_id = coalesce(w.next_rel_id, 1) + $count, w.updated_at = $ts "
        "RETURN w.next_rel_id - $count AS start_id"
    ),
}

_COUNTER_FIELD_MAP: dict[str, str] = {
    "event": "next_event_id",
    "message": "next_message_id",
    "symbol": "next_symbol_id",
    "rel": "next_rel_id",
}


class StoreError(RuntimeError):
    """Base error raised by the Neo4j store layer."""


class StoreBusyError(StoreError):
    """Raised when Neo4j lock acquisition or transaction timeout expires."""


class StoreConnectionError(StoreError):
    """Raised when Neo4j is unreachable or authentication fails."""


class StoreManifestError(StoreError, ValueError):
    """Raised when a local TRACE store.json manifest is corrupt or invalid."""


class StoreNotFoundError(StoreError, FileNotFoundError):
    """Raised when opening a non-existent store manifest in read-only mode."""


class SearchQueryError(ValueError):
    """A search query that cannot be run (as opposed to one with no hits)."""


@dataclass(frozen=True)
class Neo4jConfig:
    """Resolved connection configuration for TRACE's Neo4j backend."""

    uri: str
    user: str
    password: str = field(repr=False)
    database: str = DEFAULT_NEO4J_DATABASE

    def __repr__(self) -> str:
        return (
            f"Neo4jConfig(uri={self.uri!r}, user={self.user!r}, "
            f"password='***', database={self.database!r})"
        )


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def register_connect_hook(hook: Callable[[str, Path], None]) -> Callable[[], None]:
    """Register a callback notified whenever connect() opens a workspace (used by test cleanup)."""
    _ACTIVE_CONNECT_HOOKS.append(hook)

    def _unregister() -> None:
        if hook in _ACTIVE_CONNECT_HOOKS:
            _ACTIVE_CONNECT_HOOKS.remove(hook)

    return _unregister


def _read_home_config(config_path: Path | None = None) -> dict[str, str]:
    if os.environ.get("TRACE_NEO4J_IGNORE_HOME_CONFIG") == "1":
        return {}
    target = config_path or USER_CONFIG_PATH
    try:
        if target.is_symlink():
            return {}
        info = target.lstat()
    except OSError:
        return {}
    if not stat.S_ISREG(info.st_mode):
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for key in ("uri", "user", "username", "password", "database"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip() if key != "password" else val
    return out


def load_neo4j_config(config_path: Path | None = None) -> Neo4jConfig:
    """Resolve Neo4j connection settings from env vars and optional user config."""
    home = _read_home_config(config_path)
    uri = (
        os.environ.get("TRACE_NEO4J_URI")
        or os.environ.get("NEO4J_URI")
        or home.get("uri")
        or DEFAULT_NEO4J_URI
    ).strip()
    user = (
        os.environ.get("TRACE_NEO4J_USER")
        or os.environ.get("NEO4J_USER")
        or os.environ.get("NEO4J_USERNAME")
        or home.get("user")
        or home.get("username")
        or DEFAULT_NEO4J_USER
    ).strip()
    password = (
        os.environ.get("TRACE_NEO4J_PASSWORD")
        if os.environ.get("TRACE_NEO4J_PASSWORD") is not None
        else os.environ.get("NEO4J_PASSWORD")
        if os.environ.get("NEO4J_PASSWORD") is not None
        else home.get("password", "")
    )
    database = (
        os.environ.get("TRACE_NEO4J_DATABASE")
        or os.environ.get("NEO4J_DATABASE")
        or home.get("database")
        or DEFAULT_NEO4J_DATABASE
    ).strip()
    return Neo4jConfig(uri=uri, user=user, password=password, database=database)


def mcp_environment(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return environment mapping for child MCP server processes."""
    env = dict(os.environ)
    cfg = load_neo4j_config()
    env["TRACE_NEO4J_URI"] = cfg.uri
    env["TRACE_NEO4J_USER"] = cfg.user
    env["TRACE_NEO4J_DATABASE"] = cfg.database
    if cfg.password:
        env["TRACE_NEO4J_PASSWORD"] = cfg.password
    if extra:
        env.update(extra)
    return env


def _scrub_secret(text: str, password: str) -> str:
    if password and password in text:
        return text.replace(password, "***")
    return text


def _translate_neo4j_error(exc: Exception, *, config: Neo4jConfig | None = None) -> StoreError:
    cfg = config or load_neo4j_config()
    msg = _scrub_secret(str(exc), cfg.password)
    code = getattr(exc, "code", "") or ""
    if isinstance(exc, TransientError):
        return StoreBusyError(f"Neo4j transaction busy or timed out ({code}): {msg}")
    if isinstance(exc, ClientError):
        if "TimedOut" in code or "Lock" in code or "timed out" in msg.lower():
            return StoreBusyError(f"Neo4j transaction timed out ({code}): {msg}")
        if "Unauthorized" in code or "Authentication" in code:
            return StoreConnectionError(
                f"Neo4j authentication failed for {cfg.uri} (user={cfg.user!r}). "
                "Configure TRACE_NEO4J_PASSWORD / NEO4J_PASSWORD or ~/.trace/neo4j.json."
            )
        return StoreError(f"Neo4j client error ({code}): {msg}")
    if isinstance(exc, AuthError):
        return StoreConnectionError(
            f"Neo4j authentication failed for {cfg.uri} (user={cfg.user!r}). "
            "Configure TRACE_NEO4J_PASSWORD / NEO4J_PASSWORD or ~/.trace/neo4j.json."
        )
    if isinstance(exc, (ServiceUnavailable, SessionExpired)):
        return StoreConnectionError(
            f"Unable to reach Neo4j at {cfg.uri}: {msg}. Ensure Neo4j 5 is running."
        )
    if isinstance(exc, Neo4jError):
        return StoreError(f"Neo4j error ({code}): {msg}")
    return StoreError(msg)


def _driver_key(cfg: Neo4jConfig) -> tuple[str, str, str]:
    pw_hash = hashlib.sha256(cfg.password.encode("utf-8")).hexdigest()
    return (cfg.uri, cfg.user, pw_hash)


def get_driver(cfg: Neo4jConfig | None = None) -> neo4j.Driver:
    """Return a shared pooled neo4j.Driver for the resolved configuration."""
    resolved = cfg or load_neo4j_config()
    key = _driver_key(resolved)
    with _DRIVER_LOCK:
        driver = _DRIVERS.get(key)
        if driver is not None:
            return driver
        try:
            auth = (resolved.user, resolved.password) if (resolved.user or resolved.password) else None
            driver = neo4j.GraphDatabase.driver(
                resolved.uri,
                auth=auth,
                connection_timeout=10.0,
                max_connection_pool_size=50,
                notifications_min_severity="OFF",
            )
        except Exception as exc:
            raise _translate_neo4j_error(exc, config=resolved) from exc
        _DRIVERS[key] = driver
        return driver


def shutdown_drivers() -> None:
    """Close all pooled Neo4j drivers cleanly (process shutdown / tests)."""
    with _DRIVER_LOCK:
        drivers = list(_DRIVERS.values())
        _DRIVERS.clear()
    with _SCHEMA_LOCK:
        _READY_SCHEMAS.clear()
    for driver in drivers:
        try:
            driver.close()
        except Exception:
            pass


atexit.register(shutdown_drivers)


def _atomic_write_text(path: Path, text: str, *, mode: int = 0o600) -> None:
    """Write text atomically to path while keeping POSIX permissions private."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
        if os.name == "posix":
            os.chmod(path, mode)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _new_manifest_dict(workspace_id: str | None = None, *, schema_version: int = SCHEMA_VERSION) -> dict[str, Any]:
    return {
        "version": MANIFEST_VERSION,
        "backend": MANIFEST_BACKEND,
        "workspace_id": workspace_id or uuid.uuid4().hex,
        "schema_version": schema_version,
    }


def _validate_manifest_dict(data: Any, path: Path) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise StoreManifestError(f"Corrupt TRACE store manifest at {path}: expected JSON object")
    if data.get("version") != MANIFEST_VERSION:
        raise StoreManifestError(
            f"Unsupported TRACE store manifest version at {path}: {data.get('version')!r}"
        )
    if data.get("backend") != MANIFEST_BACKEND:
        raise StoreManifestError(
            f"Unsupported TRACE store backend at {path}: {data.get('backend')!r}"
        )
    workspace_id = data.get("workspace_id")
    if not isinstance(workspace_id, str) or not _WORKSPACE_ID_RE.fullmatch(workspace_id):
        raise StoreManifestError(f"Invalid workspace_id in TRACE store manifest at {path}")
    schema_version = data.get("schema_version")
    if not isinstance(schema_version, int) or isinstance(schema_version, bool):
        raise StoreManifestError(f"Invalid schema_version in TRACE store manifest at {path}")
    return dict(data)


def read_manifest(store_path: Path, *, allow_empty: bool = False) -> dict[str, Any] | None:
    """Read and validate a TRACE store.json manifest."""
    if not store_path.exists():
        raise StoreNotFoundError(f"TRACE store manifest not found: {store_path}")
    try:
        raw = store_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise StoreManifestError(f"Failed to read TRACE store manifest {store_path}: {exc}") from exc
    if not raw.strip():
        if allow_empty:
            return None
        raise StoreManifestError(f"Empty TRACE store manifest at {store_path}")
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise StoreManifestError(f"Corrupt JSON in TRACE store manifest {store_path}: {exc}") from exc
    return _validate_manifest_dict(parsed, store_path)


def write_manifest(store_path: Path, data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and atomically write a TRACE store.json manifest."""
    validated = _validate_manifest_dict(dict(data), store_path)
    _atomic_write_text(store_path, json.dumps(validated, indent=2, sort_keys=True) + "\n")
    return validated


def ensure_store_file(store_path: Path) -> dict[str, Any]:
    """Ensure store_path exists with a valid Neo4j workspace manifest."""
    if store_path.exists():
        existing = read_manifest(store_path, allow_empty=True)
        if existing is not None:
            return existing
    manifest = _new_manifest_dict()
    return write_manifest(store_path, manifest)


def require_local_storage(root: Path, db: Path) -> Path:
    """Validate a project's store manifest file before opening it."""
    from memory.opencode_files import require_local_paths
    from trace_memory.project import TraceUserError

    require_local_paths(root, db)
    try:
        info = db.stat()
    except FileNotFoundError:
        return db
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise TraceUserError(
            f"refusing to open {db}",
            "TRACE memory must use regular project-local files without additional hard links.",
            "Use a separate workspace or restore a copy of a TRACE backup inside this project.",
        )
    return db


def _fulltext_ddl(name: str, fields: tuple[str, ...]) -> str:
    pattern, _ = _FULLTEXT_SPECS[name]
    var = pattern.split(":")[0][1:]
    props = ", ".join(f"{var}.{field}" for field in fields)
    return (
        f"CREATE FULLTEXT INDEX {name} IF NOT EXISTS "
        f"FOR {pattern} ON EACH [{props}] "
        "OPTIONS { indexConfig: { `fulltext.analyzer`: 'standard-no-stop-words' } }"
    )


def _fetch_fulltext_indexes(session: neo4j.Session) -> dict[str, list[str]]:
    records = session.run("SHOW FULLTEXT INDEXES YIELD name, properties")
    return {str(rec["name"]): list(rec["properties"] or ()) for rec in records}


def _fetch_schema_names(session: neo4j.Session) -> tuple[set[str], set[str], dict[str, list[str]], list[str]]:
    constraints = {str(rec["name"]) for rec in session.run("SHOW CONSTRAINTS YIELD name")}
    indexes = {str(rec["name"]) for rec in session.run("SHOW RANGE INDEXES YIELD name")}
    ft_indexes = _fetch_fulltext_indexes(session)
    populating = [
        str(rec["name"])
        for rec in session.run("SHOW INDEXES YIELD name, state WHERE state <> 'ONLINE'")
    ]
    return constraints, indexes, ft_indexes, populating


def _ensure_global_schema(driver: neo4j.Driver, cfg: Neo4jConfig, *, force: bool = False) -> bool:
    cache_key = (cfg.uri, cfg.database)
    with _SCHEMA_LOCK:
        if not force and cache_key in _READY_SCHEMAS:
            return False
        with driver.session(database=cfg.database) as session:
            constraints, indexes, ft_indexes, populating = _fetch_schema_names(session)
            missing_constraints = _EXPECTED_CONSTRAINTS - constraints
            missing_indexes = _EXPECTED_INDEXES - indexes
            need_ft: list[str] = []
            for ft_name, (_, expected_fields) in _FULLTEXT_SPECS.items():
                current_props = ft_indexes.get(ft_name)
                if current_props is None or list(expected_fields) != current_props:
                    need_ft.append(ft_name)

            if not missing_constraints and not missing_indexes and not need_ft and not populating:
                _READY_SCHEMAS.add(cache_key)
                return False

            statements: list[str] = []
            for ddl in _CONSTRAINT_DDL:
                statements.append(ddl)
            for ddl in _INDEX_DDL:
                statements.append(ddl)
            for ft_name in need_ft:
                if ft_name in ft_indexes:
                    session.run(f"DROP INDEX {ft_name} IF EXISTS").consume()
                statements.append(_fulltext_ddl(ft_name, _FULLTEXT_SPECS[ft_name][1]))

            for stmt in statements:
                for attempt in range(3):
                    try:
                        session.run(stmt).consume()
                        break
                    except (TransientError, ClientError) as exc:
                        code = getattr(exc, "code", "") or ""
                        if "EquivalentSchemaRuleAlreadyExists" in code or "AlreadyExists" in code:
                            break
                        if isinstance(exc, TransientError) and attempt < 2:
                            continue
                        raise
            session.run("CALL db.awaitIndexes(60)").consume()
            _READY_SCHEMAS.add(cache_key)
            return bool(need_ft)


@dataclass
class _SavepointSnapshot:
    name: str
    op_count: int
    events: dict[int, dict[str, Any]]
    event_sources: dict[str, int]
    transcripts: dict[int, dict[str, Any]]
    transcript_sources: dict[str, int]
    tasks: dict[str, dict[str, Any]]
    session_tasks: dict[str, str]
    cursors: dict[tuple[str, str], int]
    counters: dict[str, int]


class _BatchState:
    """In-memory savepoint-capable Unit-of-Work for autocommit=False batches."""

    def __init__(self, initial_counters: dict[str, int]) -> None:
        self.ops: list[tuple[str, dict[str, Any]]] = []
        self.events: dict[int, dict[str, Any]] = {}
        self.event_sources: dict[str, int] = {}
        self.transcripts: dict[int, dict[str, Any]] = {}
        self.transcript_sources: dict[str, int] = {}
        self.tasks: dict[str, dict[str, Any]] = {}
        self.session_tasks: dict[str, str] = {}
        self.cursors: dict[tuple[str, str], int] = {}
        self.base_counters: dict[str, int] = dict(initial_counters)
        self.counters: dict[str, int] = dict(initial_counters)
        self.savepoints: list[_SavepointSnapshot] = []

    def allocate_ids(self, counter: str, count: int) -> int:
        if count <= 0:
            return 0
        start = self.counters.get(counter, 1)
        self.counters[counter] = start + count
        return start

    def savepoint(self, name: str) -> None:
        self.savepoints.append(
            _SavepointSnapshot(
                name=name,
                op_count=len(self.ops),
                events={k: dict(v) for k, v in self.events.items()},
                event_sources=dict(self.event_sources),
                transcripts={k: dict(v) for k, v in self.transcripts.items()},
                transcript_sources=dict(self.transcript_sources),
                tasks={k: dict(v) for k, v in self.tasks.items()},
                session_tasks=dict(self.session_tasks),
                cursors=dict(self.cursors),
                counters=dict(self.counters),
            )
        )

    def release_savepoint(self, name: str) -> None:
        for idx in range(len(self.savepoints) - 1, -1, -1):
            if self.savepoints[idx].name == name:
                del self.savepoints[idx:]
                return

    def rollback_to(self, name: str) -> None:
        for idx in range(len(self.savepoints) - 1, -1, -1):
            snap = self.savepoints[idx]
            if snap.name == name:
                del self.ops[snap.op_count:]
                self.events = {k: dict(v) for k, v in snap.events.items()}
                self.event_sources = dict(snap.event_sources)
                self.transcripts = {k: dict(v) for k, v in snap.transcripts.items()}
                self.transcript_sources = dict(snap.transcript_sources)
                self.tasks = {k: dict(v) for k, v in snap.tasks.items()}
                self.session_tasks = dict(snap.session_tasks)
                self.cursors = dict(snap.cursors)
                self.counters = dict(snap.counters)
                del self.savepoints[idx + 1:]
                return
        raise StoreError(f"Unknown savepoint: {name!r}")


class StoreHandle:
    """Connection-like Neo4j workspace handle supporting direct tx and staged batches."""

    def __init__(
        self,
        store_path: Path,
        workspace_id: str,
        *,
        manifest: dict[str, Any],
        config: Neo4jConfig | None = None,
        read_only: bool = False,
    ) -> None:
        self.store_path = store_path
        self.workspace_id = workspace_id
        self.manifest = dict(manifest)
        self.config = config or load_neo4j_config()
        self.database = self.config.database
        self.read_only = read_only
        self.closed = False
        self._driver: neo4j.Driver | None = None
        self._session: neo4j.Session | None = None
        self._tx: neo4j.Transaction | None = None
        self._batch: _BatchState | None = None
        self._context_tx_stack: list[bool] = []
        self._fts_alias_cache: dict[str, bool] = {}

    @property
    def driver(self) -> neo4j.Driver:
        if self.closed:
            raise StoreError("Cannot operate on a closed TRACE store handle")
        if self._driver is None:
            self._driver = get_driver(self.config)
        return self._driver

    @property
    def in_transaction(self) -> bool:
        return self._tx is not None or self._batch is not None

    @property
    def in_batch(self) -> bool:
        return self._batch is not None

    @property
    def batch_state(self) -> _BatchState | None:
        return self._batch

    def __enter__(self) -> StoreHandle:
        if self.closed:
            raise StoreError("Cannot enter context on a closed StoreHandle")
        if not self.in_transaction and not self.read_only:
            self.begin_tx()
            self._context_tx_stack.append(True)
        else:
            self._context_tx_stack.append(False)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        started_here = self._context_tx_stack.pop() if self._context_tx_stack else False
        if not started_here:
            return
        if exc_type is not None:
            self.rollback()
        else:
            self.commit()

    def begin_tx(self, *, timeout: float | None = None) -> None:
        """Start an explicit Neo4j write transaction (direct tx mode)."""
        if self.closed:
            raise StoreError("Cannot begin transaction on a closed StoreHandle")
        if self.read_only:
            raise StoreError("Cannot start a write transaction on a read-only handle")
        if self._batch is not None:
            raise StoreError("Cannot start a direct transaction inside an active staged batch")
        if self._tx is not None:
            return
        try:
            session = self.driver.session(database=self.database)
            kwargs: dict[str, Any] = {}
            if timeout is not None:
                kwargs["timeout"] = timeout
            tx = session.begin_transaction(**kwargs)
            self._session = session
            self._tx = tx
        except Exception as exc:
            self._cleanup_direct_tx()
            raise _translate_neo4j_error(exc, config=self.config) from exc

    def begin_batch(self) -> None:
        """Start a savepoint-capable staged Unit-of-Work batch."""
        if self.closed:
            raise StoreError("Cannot begin batch on a closed StoreHandle")
        if self.read_only:
            raise StoreError("Cannot start a batch on a read-only handle")
        if self._tx is not None:
            raise StoreError("Cannot start a staged batch inside an active direct transaction")
        if self._batch is not None:
            return
        counters = self._read_counters()
        self._batch = _BatchState(counters)

    def ensure_batch(self) -> None:
        """Ensure an active savepoint-capable batch (or start one)."""
        if self._batch is None:
            self.begin_batch()

    def savepoint(self, name: str) -> None:
        if self._batch is None:
            raise StoreError(f"Cannot create savepoint {name!r} outside a staged batch")
        self._batch.savepoint(name)

    def release_savepoint(self, name: str) -> None:
        if self._batch is not None:
            self._batch.release_savepoint(name)

    def rollback_to(self, name: str) -> None:
        if self._batch is None:
            raise StoreError(f"Cannot roll back to savepoint {name!r} outside a staged batch")
        self._batch.rollback_to(name)

    def stage(self, cypher: str, parameters: dict[str, Any] | None = None) -> None:
        """Queue a Cypher mutation inside a staged batch or execute immediately in tx/autocommit."""
        if self.read_only:
            raise StoreError("Cannot stage write on a read-only handle")
        params = dict(parameters or {})
        if self._batch is not None:
            self._batch.ops.append((cypher, params))
            return
        self.execute_write(cypher, params)

    def commit(self) -> None:
        """Commit the active direct transaction or flush the staged batch atomically."""
        if self._tx is not None:
            try:
                self._tx.commit()
            except Exception as exc:
                raise _translate_neo4j_error(exc, config=self.config) from exc
            finally:
                self._cleanup_direct_tx()
            return
        if self._batch is not None:
            batch = self._batch
            ops = list(batch.ops)
            counter_updates = {
                _COUNTER_FIELD_MAP[k]: v
                for k, v in batch.counters.items()
                if v != batch.base_counters.get(k, 1)
            }
            if counter_updates:
                set_clauses = [f"w.{prop} = ${prop}" for prop in counter_updates]
                set_clauses.append("w.updated_at = $ts")
                counter_params: dict[str, Any] = {
                    "ws": self.workspace_id,
                    "schema_version": SCHEMA_VERSION,
                    "ts": _utc_now(),
                    **counter_updates,
                }
                for default_prop in ("next_event_id", "next_message_id", "next_symbol_id", "next_rel_id"):
                    counter_params.setdefault(default_prop, batch.counters.get(
                        {v: k for k, v in _COUNTER_FIELD_MAP.items()}[default_prop], 1
                    ))
                ops.append((
                    "MERGE (w:WorkspaceMeta {uid: $ws}) "
                    "ON CREATE SET w.workspace_id = $ws, w.schema_version = $schema_version, "
                    "w.next_event_id = $next_event_id, w.next_message_id = $next_message_id, "
                    "w.next_symbol_id = $next_symbol_id, w.next_rel_id = $next_rel_id, "
                    "w.updated_at = $ts "
                    f"ON MATCH SET {', '.join(set_clauses)}",
                    counter_params,
                ))
            try:
                if ops:
                    self._run_write_ops(ops)
            finally:
                self._batch = None
            return

    def rollback(self) -> None:
        """Roll back the active direct transaction or discard staged batch operations."""
        if self._tx is not None:
            try:
                self._tx.rollback()
            except Exception:
                pass
            finally:
                self._cleanup_direct_tx()
            return
        if self._batch is not None:
            self._batch = None

    def _cleanup_direct_tx(self) -> None:
        tx = self._tx
        session = self._session
        self._tx = None
        self._session = None
        if tx is not None:
            try:
                tx.close()
            except Exception:
                pass
        if session is not None:
            try:
                session.close()
            except Exception:
                pass

    def close(self) -> None:
        if self.closed:
            return
        try:
            self.rollback()
        finally:
            self._cleanup_direct_tx()
            self._context_tx_stack.clear()
            self.closed = True

    def execute_read(self, cypher: str, parameters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        if self.closed:
            raise StoreError("Cannot read from a closed StoreHandle")
        params = dict(parameters or {})
        if self._tx is not None:
            try:
                result = self._tx.run(cypher, params)
                return [dict(rec) for rec in result]
            except Exception as exc:
                raise _translate_neo4j_error(exc, config=self.config) from exc

        def _work(tx: neo4j.ManagedTransaction) -> list[dict[str, Any]]:
            return [dict(rec) for rec in tx.run(cypher, params)]

        try:
            with self.driver.session(database=self.database) as session:
                return session.execute_read(_work)
        except Exception as exc:
            raise _translate_neo4j_error(exc, config=self.config) from exc

    def execute_write(
        self,
        cypher: str,
        parameters: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        if self.closed:
            raise StoreError("Cannot write to a closed StoreHandle")
        if self.read_only:
            raise StoreError("Cannot write to a read-only StoreHandle")
        params = dict(parameters or {})
        if self._tx is not None:
            try:
                result = self._tx.run(cypher, params)
                return [dict(rec) for rec in result]
            except Exception as exc:
                raise _translate_neo4j_error(exc, config=self.config) from exc
        if self._batch is not None:
            self._batch.ops.append((cypher, params))
            return []

        if timeout is not None:
            try:
                with self.driver.session(database=self.database) as session:
                    with session.begin_transaction(timeout=timeout) as tx:
                        rows = [dict(rec) for rec in tx.run(cypher, params)]
                        tx.commit()
                        return rows
            except Exception as exc:
                raise _translate_neo4j_error(exc, config=self.config) from exc

        def _work(tx: neo4j.ManagedTransaction) -> list[dict[str, Any]]:
            return [dict(rec) for rec in tx.run(cypher, params)]

        try:
            with self.driver.session(database=self.database) as session:
                return session.execute_write(_work)
        except Exception as exc:
            raise _translate_neo4j_error(exc, config=self.config) from exc

    def execute_write_many(
        self,
        ops: Sequence[tuple[str, Mapping[str, Any]]],
        *,
        timeout: float | None = None,
    ) -> None:
        if self.closed:
            raise StoreError("Cannot write to a closed StoreHandle")
        if self.read_only:
            raise StoreError("Cannot write to a read-only StoreHandle")
        if not ops:
            return
        if self._tx is not None:
            try:
                for cypher, params in ops:
                    self._tx.run(cypher, dict(params)).consume()
                return
            except Exception as exc:
                raise _translate_neo4j_error(exc, config=self.config) from exc
        if self._batch is not None:
            for cypher, params in ops:
                self._batch.ops.append((cypher, dict(params)))
            return
        self._run_write_ops([(c, dict(p)) for c, p in ops], timeout=timeout)

    def _run_write_ops(
        self,
        ops: Sequence[tuple[str, dict[str, Any]]],
        *,
        timeout: float | None = None,
    ) -> None:
        if timeout is not None:
            try:
                with self.driver.session(database=self.database) as session:
                    with session.begin_transaction(timeout=timeout) as tx:
                        for cypher, params in ops:
                            tx.run(cypher, params).consume()
                        tx.commit()
                return
            except Exception as exc:
                raise _translate_neo4j_error(exc, config=self.config) from exc

        def _work(tx: neo4j.ManagedTransaction) -> None:
            for cypher, params in ops:
                tx.run(cypher, params).consume()

        try:
            with self.driver.session(database=self.database) as session:
                session.execute_write(_work)
        except Exception as exc:
            raise _translate_neo4j_error(exc, config=self.config) from exc

    def _read_counters(self) -> dict[str, int]:
        rows = self.execute_read(
            "MATCH (w:WorkspaceMeta {uid: $ws}) "
            "RETURN coalesce(w.next_event_id, 1) AS event, "
            "coalesce(w.next_message_id, 1) AS message, "
            "coalesce(w.next_symbol_id, 1) AS symbol, "
            "coalesce(w.next_rel_id, 1) AS rel",
            {"ws": self.workspace_id},
        )
        if not rows:
            return {"event": 1, "message": 1, "symbol": 1, "rel": 1}
        row = rows[0]
        return {k: int(row.get(k) or 1) for k in ("event", "message", "symbol", "rel")}

    def next_ids(self, counter_name: str, count: int = 1) -> int:
        """Allocate `count` sequential integer IDs for `counter_name`, returning the first ID."""
        if counter_name not in _COUNTER_QUERIES:
            raise ValueError(f"Unknown sequence counter: {counter_name!r}")
        if count <= 0:
            return 0
        if self._batch is not None:
            return self._batch.allocate_ids(counter_name, count)
        rows = self.execute_write(
            _COUNTER_QUERIES[counter_name],
            {
                "ws": self.workspace_id,
                "schema_version": SCHEMA_VERSION,
                "count": int(count),
                "ts": _utc_now(),
            },
        )
        return int(rows[0]["start_id"])

    def next_id(self, counter_name: str) -> int:
        return self.next_ids(counter_name, 1)

    def acquire_workspace_lock(self, *, timeout: float | None = None) -> None:
        """Touch WorkspaceMeta inside the active tx/call to enforce cross-connection lock semantics."""
        if self._tx is not None:
            self.execute_write(
                "MERGE (w:WorkspaceMeta {uid: $ws}) "
                "ON CREATE SET w.workspace_id = $ws, w.schema_version = $schema_version, "
                "w.next_event_id = 1, w.next_message_id = 1, w.next_symbol_id = 1, w.next_rel_id = 1, "
                "w.updated_at = $ts "
                "ON MATCH SET w.updated_at = $ts",
                {"ws": self.workspace_id, "schema_version": SCHEMA_VERSION, "ts": _utc_now()},
                timeout=timeout,
            )


def connect(db_path: Path, *, read_only: bool = False) -> StoreHandle:
    """Open a TRACE Neo4j store handle identified by a local store.json manifest."""
    path = Path(db_path)
    cfg = load_neo4j_config()
    if read_only:
        manifest = read_manifest(path, allow_empty=False)
        assert manifest is not None
    else:
        manifest = ensure_store_file(path)
    workspace_id = str(manifest["workspace_id"])
    handle = StoreHandle(path, workspace_id, manifest=manifest, config=cfg, read_only=read_only)
    for hook in list(_ACTIVE_CONNECT_HOOKS):
        try:
            hook(workspace_id, path)
        except Exception:
            pass
    return handle


def _identifier_parts(word: str) -> list[str]:
    return _CAMEL_BOUNDARY.sub(" ", word.replace("_", " ").replace("-", " ")).split()


def _identifier_aliases(*texts: str) -> str:
    aliases = dict.fromkeys(
        " ".join(parts).casefold()
        for text in texts
        for word in _IDENTIFIER.findall(str(text))
        if len(parts := _identifier_parts(word)) > 1
    )
    return " tracealiasboundary ".join(aliases)


def _snake_splits(*texts: str) -> str:
    """Split underscore-delimited tokens into space-separated words for Lucene standard analyzer."""
    chunks: list[str] = []
    seen: set[str] = set()
    for text in texts:
        if not text:
            continue
        for word in _IDENTIFIER.findall(str(text)):
            if "_" not in word:
                continue
            parts = [p for p in word.split("_") if p]
            if len(parts) > 1:
                joined = " ".join(parts).casefold()
                if joined not in seen:
                    seen.add(joined)
                    chunks.append(joined)
    return " ".join(chunks)


def init_schema(handle: StoreHandle, *, force_schema_check: bool = False) -> None:
    """Ensure Neo4j 5 Community constraints/indexes and upgrade workspace state to v2."""
    if handle.read_only:
        raise StoreError("Cannot initialize schema on a read-only StoreHandle")
    try:
        rebuilt_ft = _ensure_global_schema(handle.driver, handle.config, force=force_schema_check)
    except Exception as exc:
        if isinstance(exc, StoreError):
            raise
        raise _translate_neo4j_error(exc, config=handle.config) from exc

    handle._fts_alias_cache.clear()
    ws = handle.workspace_id
    ts = _utc_now()
    rows = handle.execute_read(
        "MATCH (w:WorkspaceMeta {uid: $ws}) RETURN coalesce(w.schema_version, 0) AS ver",
        {"ws": ws},
    )
    current_ver = int(rows[0]["ver"]) if rows else 0

    def _run_upgrade() -> None:
        handle.execute_write(
            "MERGE (w:WorkspaceMeta {uid: $ws}) "
            "ON CREATE SET w.workspace_id = $ws, w.schema_version = $ver, "
            "w.next_event_id = 1, w.next_message_id = 1, w.next_symbol_id = 1, w.next_rel_id = 1, w.updated_at = $ts "
            "ON MATCH SET w.schema_version = $ver, "
            "w.next_event_id = coalesce(w.next_event_id, 1), "
            "w.next_message_id = coalesce(w.next_message_id, 1), "
            "w.next_symbol_id = coalesce(w.next_symbol_id, 1), "
            "w.next_rel_id = coalesce(w.next_rel_id, 1), "
            "w.updated_at = $ts",
            {"ws": ws, "ver": SCHEMA_VERSION, "ts": ts},
        )
        if current_ver < SCHEMA_VERSION or rebuilt_ft or force_schema_check:
            _upgrade_workspace_v2(handle)

    if handle.in_transaction:
        _run_upgrade()
    else:
        with handle:
            _run_upgrade()

    if int(handle.manifest.get("schema_version", 0)) != SCHEMA_VERSION:
        updated = dict(handle.manifest)
        updated["schema_version"] = SCHEMA_VERSION
        handle.manifest = write_manifest(handle.store_path, updated)


def _upgrade_workspace_v2(handle: StoreHandle) -> None:
    """Backfill v2 properties (aliases, word_splits, ws_source_id, evidence reference) for a workspace."""
    ws = handle.workspace_id

    msg_rows = handle.execute_read(
        "MATCH (m:TranscriptMessage {workspace_id: $ws}) "
        "RETURN m.uid AS uid, m.id AS id, m.session_id AS session_id, m.role AS role, "
        "m.content AS content, m.metadata AS metadata, m.source_id AS source_id, "
        "m.aliases AS aliases, m.word_splits AS word_splits, m.ws_source_id AS ws_source_id, "
        "m.part_type AS part_type, m.incomplete AS incomplete "
        "ORDER BY m.id",
        {"ws": ws},
    )
    keep_sources: dict[str, int] = {}
    drop_msg_uids: list[str] = []
    msg_updates: list[dict[str, Any]] = []
    for row in msg_rows:
        try:
            meta = json.loads(row["metadata"]) if row.get("metadata") else {}
        except (TypeError, ValueError):
            meta = {}
        key = canonical_source_id(row.get("source_id"), row["session_id"], row["role"], row["content"], meta)
        if key:
            if key in keep_sources:
                drop_msg_uids.append(row["uid"])
                continue
            keep_sources[key] = int(row["id"])
        ws_src = f"{ws}::{key}" if key else None
        aliases = _identifier_aliases(row["session_id"], row["role"], row["content"])
        word_splits = _snake_splits(row["session_id"], row["role"], row["content"])
        part_type = row.get("part_type")
        if part_type is None and isinstance(meta, dict):
            pt = meta.get("part_type")
            part_type = str(pt) if pt is not None else ""
        incomplete = bool(row.get("incomplete")) or (
            isinstance(meta, dict) and str(meta.get("status") or "").lower() in {"running", "pending"}
        )
        msg_updates.append({
            "uid": row["uid"],
            "source_id": key,
            "ws_source_id": ws_src,
            "aliases": aliases,
            "word_splits": word_splits,
            "part_type": part_type or "",
            "incomplete": incomplete,
        })
    if drop_msg_uids:
        handle.execute_write(
            "UNWIND $uids AS uid MATCH (m:TranscriptMessage {uid: uid}) DETACH DELETE m",
            {"uids": drop_msg_uids},
        )
    if msg_updates:
        handle.execute_write(
            "UNWIND $rows AS row MATCH (m:TranscriptMessage {uid: row.uid}) "
            "SET m.source_id = row.source_id, m.ws_source_id = row.ws_source_id, "
            "m.aliases = row.aliases, m.word_splits = row.word_splits, "
            "m.part_type = row.part_type, m.incomplete = row.incomplete",
            {"rows": msg_updates},
        )

    evt_rows = handle.execute_read(
        "MATCH (e:Event {workspace_id: $ws}) "
        "RETURN e.uid AS uid, e.type AS type, e.symbol AS symbol, e.file AS file, "
        "e.payload AS payload, e.payload_text AS payload_text, e.source_id AS source_id "
        "ORDER BY e.id",
        {"ws": ws},
    )
    evt_updates: list[dict[str, Any]] = []
    for row in evt_rows:
        payload_text = row.get("payload_text")
        if payload_text is None:
            payload_text = str(row.get("payload") or "")
        sym = row.get("symbol") or ""
        fil = row.get("file") or ""
        file_norm = fil.replace("\\", "/") if fil else None
        src = row.get("source_id") or None
        evt_updates.append({
            "uid": row["uid"],
            "file_norm": file_norm,
            "payload_text": payload_text,
            "aliases": _identifier_aliases(row["type"], sym, fil, payload_text),
            "word_splits": _snake_splits(row["type"], sym, fil, payload_text),
            "ws_source_id": f"{ws}::{src}" if src else None,
        })
    if evt_updates:
        handle.execute_write(
            "UNWIND $rows AS row MATCH (e:Event {uid: row.uid}) "
            "SET e.file_norm = row.file_norm, e.payload_text = row.payload_text, "
            "e.aliases = row.aliases, e.word_splits = row.word_splits, "
            "e.ws_source_id = row.ws_source_id",
            {"rows": evt_updates},
        )

    sym_rows = handle.execute_read(
        "MATCH (s:Symbol {workspace_id: $ws}) WHERE s.word_splits IS NULL "
        "RETURN s.uid AS uid, s.name AS name, s.kind AS kind, s.file AS file, s.signature AS signature",
        {"ws": ws},
    )
    if sym_rows:
        sym_updates = [
            {
                "uid": r["uid"],
                "word_splits": _snake_splits(r.get("name") or "", r.get("kind") or "", r.get("file") or "", r.get("signature") or ""),
            }
            for r in sym_rows
        ]
        handle.execute_write(
            "UNWIND $rows AS row MATCH (s:Symbol {uid: row.uid}) SET s.word_splits = row.word_splits",
            {"rows": sym_updates},
        )

    evd_rows = handle.execute_read(
        "MATCH (ev:Evidence {workspace_id: $ws}) WHERE ev.reference IS NULL RETURN ev.uid AS uid",
        {"ws": ws},
    )
    if evd_rows:
        evd_updates = [
            {"uid": r["uid"], "reference": f"ev_{uuid.uuid4().hex}", "new_uid": None}
            for r in evd_rows
        ]
        for item in evd_updates:
            item["new_uid"] = f"{ws}::{item['reference']}"
        handle.execute_write(
            "UNWIND $rows AS row MATCH (ev:Evidence {uid: row.uid}) "
            "SET ev.reference = row.reference, ev.uid = row.new_uid",
            {"rows": evd_updates},
        )


def canonical_source_id(
    source_id: str | None,
    session_id: str,
    role: str,
    content: str,
    metadata: dict,
) -> str | None:
    """The one source-id format shared by schema upgrade and capture."""
    if source_id and ":" in source_id:
        return source_id
    meta = metadata if isinstance(metadata, dict) else {}
    if meta.get("part_id") and meta.get("part_type"):
        return f"part:{meta['part_id']}"
    if meta.get("message_id") and set(meta) == {"message_id"}:
        return f"message:{meta['message_id']}"
    if (
        role == "system"
        and meta.get("agent") == "opencode"
        and isinstance(content, str)
        and content.startswith("Session started")
    ):
        return f"session:{session_id}"
    return source_id or None


def has_search_aliases(conn: StoreHandle, index: str) -> bool:
    """Return True if fulltext index supports aliases and workspace rows have v2 aliases."""
    if index not in _FULLTEXT_SPECS:
        return False
    rows = conn.execute_read(
        "SHOW FULLTEXT INDEXES YIELD name, properties WHERE name = $name RETURN properties",
        {"name": index},
    )
    if not rows or "aliases" not in (rows[0].get("properties") or ()):
        return False
    meta = conn.execute_read(
        "MATCH (w:WorkspaceMeta {uid: $ws}) RETURN coalesce(w.schema_version, 0) AS ver",
        {"ws": conn.workspace_id},
    )
    return bool(meta and int(meta[0]["ver"]) >= SCHEMA_VERSION)


def search_aliases(conn: StoreHandle, index: str, *, natural: bool) -> bool:
    """Upgrade search aliases for an existing workspace when requested naturally."""
    cached = conn._fts_alias_cache.get(index)
    if cached:
        return True
    if has_search_aliases(conn, index):
        conn._fts_alias_cache[index] = True
        return True
    if not natural or conn.in_transaction or conn.read_only or not has_task_schema(conn):
        return False
    init_schema(conn, force_schema_check=True)
    conn._fts_alias_cache[index] = True
    return True


def has_task_schema(conn: StoreHandle) -> bool:
    rows = conn.execute_read(
        "MATCH (w:WorkspaceMeta {uid: $ws}) RETURN coalesce(w.schema_version, 0) AS ver",
        {"ws": conn.workspace_id},
    )
    return bool(rows and int(rows[0]["ver"]) >= SCHEMA_VERSION)


def ensure_task_schema(conn: StoreHandle) -> None:
    if not has_task_schema(conn):
        if conn.in_transaction:
            raise RuntimeError("initialize the task schema before starting a write transaction")
        init_schema(conn)


def has_session_bindings(conn: StoreHandle) -> bool:
    return has_task_schema(conn)


def ensure_capture_schema(conn: StoreHandle) -> None:
    if not has_session_bindings(conn):
        init_schema(conn)


def has_evidence_schema(conn: StoreHandle) -> bool:
    return has_task_schema(conn)


def ensure_evidence_schema(conn: StoreHandle) -> None:
    if not has_evidence_schema(conn):
        if conn.in_transaction:
            raise RuntimeError("initialize evidence references before starting a write transaction")
        init_schema(conn)


def _escape_lucene_quoted(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _escape_lucene_unquoted(text: str) -> str:
    return _LUCENE_SPECIAL_RE.sub(lambda m: "\\" + m.group(1), text)


def _format_literal_token(term: str, *, prefix: bool) -> str:
    """Format one single query term as safe Lucene, handling underscores and prefix '*'."""
    if prefix:
        parts = [p for p in re.split(r"[^\w]+", term) if any(ch.isalnum() for ch in p)]
        if not parts:
            return ""
        if "_" in term and len(parts) == 1:
            subparts = [sp for sp in term.split("_") if any(ch.isalnum() for ch in sp)]
            if len(subparts) > 1:
                prefix_full = _escape_lucene_unquoted(parts[0]) + "*"
                prefix_split = " AND ".join(
                    [_quote_literal(sp) for sp in subparts[:-1]] + [_escape_lucene_unquoted(subparts[-1]) + "*"]
                )
                return f"({prefix_full} OR ({prefix_split}))"
        if len(parts) == 1:
            return _escape_lucene_unquoted(parts[0]) + "*"
        head = " AND ".join(_quote_literal(p) for p in parts[:-1])
        tail = _escape_lucene_unquoted(parts[-1]) + "*"
        return f"({head} AND {tail})"
    return _quote_literal(term)


def _quote_literal(term: str) -> str:
    quoted = f'"{_escape_lucene_quoted(term)}"'
    if "_" in term:
        parts = [p for p in term.split("_") if p]
        if len(parts) > 1:
            spaced = f'"{_escape_lucene_quoted(" ".join(parts))}"'
            return f"({quoted} OR {spaced})"
    return quoted


def _tokenize_fts_ast(query: str) -> list[str]:
    """Parse user query into cleaned literal/operator tokens matching TRACE FTS rules."""
    tokens: list[str] = []
    for raw in _FTS_ATOM.findall(query or ""):
        if raw in _FTS_OPERATORS:
            tokens.append(raw)
            continue
        prefix = raw.endswith("*") and len(raw) > 1
        term = raw[:-1] if prefix else raw
        if len(term) >= 2 and term.startswith('"') and term.endswith('"'):
            term = term[1:-1].replace('""', '"')
        if not any(ch.isalnum() for ch in term):
            continue
        formatted = _format_literal_token(term, prefix=prefix)
        if not formatted:
            continue
        if tokens and tokens[-1] not in _FTS_OPERATORS:
            tokens.append("AND")
        tokens.append(formatted)

    cleaned: list[str] = []
    for tok in tokens:
        if tok in _FTS_OPERATORS and (not cleaned or cleaned[-1] in _FTS_OPERATORS):
            continue
        cleaned.append(tok)
    while cleaned and cleaned[-1] in _FTS_OPERATORS:
        cleaned.pop()
    if not cleaned:
        raise SearchQueryError(f"search query {query!r} has no searchable terms")
    return cleaned


def _scope_token(expr: str, fields: tuple[str, ...]) -> str:
    if expr in ("AND", "OR", "NOT"):
        return expr
    inner = expr[1:-1] if (expr.startswith("(") and expr.endswith(")")) else expr
    return "(" + " OR ".join(f"{field}:({inner})" for field in fields) + ")"


def _scope_ast(tokens: Sequence[str], fields: tuple[str, ...]) -> str:
    return " ".join(_scope_token(tok, fields) for tok in tokens)


def lucene_query(query: str) -> str:
    """Translate user text into an escaped literal Lucene query."""
    return " ".join(_tokenize_fts_ast(query))


def _word_forms(word: str) -> tuple[str, str]:
    if word.endswith("ies") and len(word) > 4:
        return word, word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses", "zes")):
        return word, word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word, word[:-1]
    if word.endswith("y") and word[-2] not in "aeiou":
        return word, word[:-1] + "ies"
    return word, word + ("es" if word.endswith(("s", "x", "z", "ch", "sh")) else "s")


@dataclass(frozen=True)
class LuceneSearchPlan:
    """Tiered Lucene queries for Cypher db.index.fulltext.queryNodes search."""

    index_name: str
    tiers: tuple[str, ...]
    exact_query: str


def _natural_word(word: str) -> str:
    word = word.replace("’", "'")
    lower = word.casefold()
    if lower.endswith(("n't", "'d", "'ll", "'m", "'re", "'ve")):
        return ""
    if lower.endswith("'s"):
        return word[:-2]
    return word.rstrip("'")


def build_lucene_search_plan(
    query: str,
    index: str,
    *,
    natural: bool,
    aliases: bool = False,
    required_content_query: str | None = None,
) -> LuceneSearchPlan:
    """Build single-tier or multi-tier natural Lucene query plan without leaking into aliases in exact tiers."""
    tokens = _tokenize_fts_ast(query)
    raw_exact = " ".join(tokens)
    non_alias = _NON_ALIAS_FIELDS.get(index) if aliases else None
    exact = _scope_ast(tokens, non_alias) if non_alias else raw_exact

    def _with_extra(q: str) -> str:
        if not required_content_query:
            return q
        return f"({q}) AND content:({required_content_query})"

    words = [word.strip(",!?;()").rstrip(".") for word in (query or "").split() if any(ch.isalnum() for ch in word)]
    if (
        not natural
        or len(query) > 512
        or any(mark in query for mark in '"*:')
        or any(word in _FTS_OPERATORS or not _NATURAL_ATOM.fullmatch(word) for word in words)
    ):
        scoped_exact = _with_extra(exact)
        return LuceneSearchPlan(index_name=index, tiers=(scoped_exact,), exact_query=scoped_exact)

    opener = _natural_word(words[0]).casefold() if words else ""
    question = opener in _QUESTION_OPENERS or (query or "").rstrip().endswith("?")
    terms: dict[str, str] = {}
    identifiers: list[str] = []
    paths: dict[str, str] = {}
    numbers: dict[str, str] = {}
    for raw in words:
        if len(terms) + len(paths) == 8:
            break
        word = _natural_word(raw)
        lower = word.casefold()
        if _DURATION.fullmatch(lower):
            if len(numbers) < 4:
                numbers.setdefault(lower, _quote_literal(lower))
            continue
        if len(lower) < 3 or lower in _QUERY_STOP:
            continue
        if "/" in word or "\\" in word:
            path = lower.replace("\\", "/")
            paths.setdefault(path, _quote_literal(path))
            continue
        parts = _identifier_parts(word)
        concept = next((group for group in _CONCEPTS if lower in group), ())
        forms = _word_forms(lower) if word.isalpha() else (lower,)
        variants = (*forms, *concept) if len(parts) == 1 else (lower, " ".join(parts).casefold())
        key = concept[0] if concept else min(forms, key=len)
        if question and key in _GENERIC_SINGLE_TOPICS:
            continue
        terms.setdefault(
            key,
            "("
            + " OR ".join(
                lucene_query(value) if " " not in value else f'"{_escape_lucene_quoted(value)}"'
                for value in dict.fromkeys(variants)
            )
            + ")",
        )
        if len(parts) > 1:
            identifiers.append(terms[key])

    groups = list(terms.values())
    if not groups and not paths:
        scoped_exact = _with_extra(exact)
        return LuceneSearchPlan(index_name=index, tiers=(scoped_exact,), exact_query=scoped_exact)
    if paths:
        required = list(paths.values())
        if groups:
            required.append("(" + " OR ".join(groups) + ")")
        relaxed = " AND ".join(required)
    elif len(groups) == 1:
        if len(words) > 1 and not (identifiers or opener in _LOOKUP_VERBS or question):
            scoped_exact = _with_extra(exact)
            return LuceneSearchPlan(index_name=index, tiers=(scoped_exact,), exact_query=scoped_exact)
        relaxed = groups[0]
    else:
        pairs = [f"({left} AND {right})" for left, right in combinations(groups, 2)]
        relaxed = " OR ".join([*identifiers, *pairs])

    phrase_text = " ".join(words)
    phrase_literal = f'"{_escape_lucene_quoted(phrase_text)}"'
    if "_" in phrase_text:
        phrase_spaced = f'"{_escape_lucene_quoted(phrase_text.replace("_", " "))}"'
        phrase_raw = f"({phrase_literal} OR {phrase_spaced})"
    else:
        phrase_raw = phrase_literal
    phrase = _scope_token(phrase_raw, non_alias) if non_alias else phrase_raw
    full = " AND ".join([*paths.values(), *groups])

    raw_tiers: list[str] = [phrase, exact]
    if numbers:
        raw_tiers.append(" AND ".join([full, *numbers.values()]))
    raw_tiers.extend((full, relaxed))
    tiers = tuple(_with_extra(q) for q in raw_tiers)
    return LuceneSearchPlan(index_name=index, tiers=tiers, exact_query=tiers[1])


def query_fulltext_nodes(
    conn: StoreHandle,
    plan: LuceneSearchPlan,
    *,
    where_clause: str,
    return_clause: str,
    params: Mapping[str, Any],
    limit: int,
    extra_order_by: str = "node.id DESC",
) -> list[dict[str, Any]]:
    """Execute single-tier or CALL UNION ALL multi-tier fulltext search scoped to workspace_id."""
    query_params = dict(params)
    query_params["ws"] = conn.workspace_id
    query_params["limit"] = int(limit)

    if len(plan.tiers) == 1:
        query_params["tier0"] = plan.tiers[0]
        cypher = (
            "CALL db.index.fulltext.queryNodes($index_name, $tier0) YIELD node, score "
            f"WHERE node.workspace_id = $ws AND ({where_clause}) "
            f"RETURN {return_clause}, 0 AS search_tier, score "
            f"ORDER BY score DESC, {extra_order_by} LIMIT $limit"
        )
    else:
        branches = []
        for idx, tier_q in enumerate(plan.tiers):
            key = f"tier{idx}"
            query_params[key] = tier_q
            branches.append(
                f"CALL db.index.fulltext.queryNodes($index_name, ${key}) YIELD node, score "
                f"WHERE node.workspace_id = $ws RETURN node, {idx} AS tier, score"
            )
        union_body = " UNION ALL ".join(branches)
        cypher = (
            f"CALL {{ {union_body} }} "
            "WITH node, min(tier) AS search_tier, max(score) AS score "
            f"WHERE ({where_clause}) "
            f"RETURN {return_clause}, search_tier, score "
            f"ORDER BY search_tier ASC, score DESC, {extra_order_by} LIMIT $limit"
        )

    query_params["index_name"] = plan.index_name
    try:
        return conn.execute_read(cypher, query_params)
    except StoreError as exc:
        raise SearchQueryError(f"fulltext search failed: {exc}") from exc


def clear(conn: StoreHandle) -> None:
    """Wipe structural nodes/edges for the workspace while preserving episodic/transcript memory."""
    ws = conn.workspace_id
    ops: list[tuple[str, dict[str, Any]]] = [
        ("MATCH (n:CodeNode {workspace_id: $ws}) DETACH DELETE n", {"ws": ws}),
        ("MATCH (n:Symbol {workspace_id: $ws}) DETACH DELETE n", {"ws": ws}),
        ("MATCH (n:UnresolvedRel {workspace_id: $ws}) DETACH DELETE n", {"ws": ws}),
        ("MATCH (n:CodeLink {workspace_id: $ws}) DETACH DELETE n", {"ws": ws}),
        ("MATCH (n:IndexedFile {workspace_id: $ws}) DETACH DELETE n", {"ws": ws}),
        ("MATCH (n:StructuralFragment {workspace_id: $ws}) DETACH DELETE n", {"ws": ws}),
        (
            "MATCH (w:WorkspaceMeta {uid: $ws}) "
            "SET w.git_tree_hash = null, w.file_mtimes = null, w.structural_updated_at = null, w.updated_at = $ts",
            {"ws": ws, "ts": _utc_now()},
        ),
    ]
    conn.execute_write_many(ops)


def clear_events(conn: StoreHandle) -> None:
    """Wipe episodic events and their attached evidence for the workspace."""
    ws = conn.workspace_id
    conn.execute_write(
        "MATCH (e:Event {workspace_id: $ws}) "
        "OPTIONAL MATCH (e)-[:HAS_EVIDENCE]->(ev:Evidence {workspace_id: $ws}) "
        "DETACH DELETE e, ev",
        {"ws": ws},
    )


def delete_workspace(conn: StoreHandle) -> None:
    """Delete every Neo4j node and relationship belonging to this workspace."""
    ws = conn.workspace_id
    conn.execute_write(
        "MATCH (n {workspace_id: $ws}) DETACH DELETE n",
        {"ws": ws},
    )


def insert_symbol(
    conn: StoreHandle,
    name: str,
    kind: str,
    file: str,
    line: int,
    signature: str,
) -> int:
    sym_id = conn.next_id("symbol")
    ws = conn.workspace_id
    word_splits = _snake_splits(name, kind, file, signature)
    conn.execute_write(
        "CREATE (s:Symbol {uid: $uid, workspace_id: $ws, id: $id, name: $name, "
        "kind: $kind, file: $file, line: $line, signature: $signature, word_splits: $word_splits})",
        {
            "uid": f"{ws}::sym::{sym_id}",
            "ws": ws,
            "id": sym_id,
            "name": name,
            "kind": kind,
            "file": file,
            "line": int(line),
            "signature": signature,
            "word_splits": word_splits,
        },
    )
    return sym_id


def insert_symbols_batch(
    conn: StoreHandle,
    rows: Sequence[tuple[str, str, str, int, str]],
) -> list[int]:
    if not rows:
        return []
    start_id = conn.next_ids("symbol", len(rows))
    ws = conn.workspace_id
    payload = []
    ids: list[int] = []
    for offset, (name, kind, file, line, signature) in enumerate(rows):
        sid = start_id + offset
        ids.append(sid)
        payload.append({
            "uid": f"{ws}::sym::{sid}",
            "ws": ws,
            "id": sid,
            "name": name,
            "kind": kind,
            "file": file,
            "line": int(line),
            "signature": signature,
            "word_splits": _snake_splits(name, kind, file, signature),
        })
    conn.execute_write(
        "UNWIND $rows AS row "
        "CREATE (s:Symbol {uid: row.uid, workspace_id: row.ws, id: row.id, "
        "name: row.name, kind: row.kind, file: row.file, line: row.line, "
        "signature: row.signature, word_splits: row.word_splits})",
        {"rows": payload},
    )
    return ids


def insert_relationship(
    conn: StoreHandle,
    src: str,
    rel: str,
    dst: str,
    file: str,
    line: int,
) -> None:
    rel_id = conn.next_id("rel")
    ws = conn.workspace_id
    conn.execute_write(
        "CREATE (r:UnresolvedRel {uid: $uid, workspace_id: $ws, id: $id, "
        "src: $src, rel: $rel, dst: $dst, file: $file, line: $line})",
        {
            "uid": f"{ws}::rel::{rel_id}",
            "ws": ws,
            "id": rel_id,
            "src": src,
            "rel": rel,
            "dst": dst,
            "file": file,
            "line": int(line),
        },
    )


def insert_relationships_batch(
    conn: StoreHandle,
    rows: Sequence[tuple[str, str, str, str, int]],
) -> None:
    if not rows:
        return
    start_id = conn.next_ids("rel", len(rows))
    ws = conn.workspace_id
    payload = [
        {
            "uid": f"{ws}::rel::{start_id + offset}",
            "ws": ws,
            "id": start_id + offset,
            "src": src,
            "rel": rel,
            "dst": dst,
            "file": file,
            "line": int(line),
        }
        for offset, (src, rel, dst, file, line) in enumerate(rows)
    ]
    conn.execute_write(
        "UNWIND $rows AS row "
        "CREATE (r:UnresolvedRel {uid: row.uid, workspace_id: row.ws, id: row.id, "
        "src: row.src, rel: row.rel, dst: row.dst, file: row.file, line: row.line})",
        {"rows": payload},
    )


def rebuild_fts(conn: StoreHandle) -> None:
    """Backfill word_splits and ensure Neo4j fulltext indexes are synchronized."""
    if not conn.read_only:
        _ensure_global_schema(conn.driver, conn.config)
        rows = conn.execute_read(
            "MATCH (s:Symbol {workspace_id: $ws}) WHERE s.word_splits IS NULL "
            "RETURN s.uid AS uid, s.name AS name, s.kind AS kind, s.file AS file, s.signature AS signature",
            {"ws": conn.workspace_id},
        )
        if rows:
            updates = [
                {
                    "uid": r["uid"],
                    "word_splits": _snake_splits(r.get("name") or "", r.get("kind") or "", r.get("file") or "", r.get("signature") or ""),
                }
                for r in rows
            ]
            conn.execute_write(
                "UNWIND $rows AS row MATCH (s:Symbol {uid: row.uid}) SET s.word_splits = row.word_splits",
                {"rows": updates},
            )


def get_structural_fingerprint(conn: StoreHandle) -> dict[str, Any] | None:
    rows = conn.execute_read(
        "MATCH (w:WorkspaceMeta {uid: $ws}) "
        "RETURN w.git_tree_hash AS git_tree_hash, w.file_mtimes AS file_mtimes, "
        "coalesce(w.structural_updated_at, w.updated_at) AS updated_at",
        {"ws": conn.workspace_id},
    )
    if not rows:
        return None
    row = rows[0]
    if row.get("git_tree_hash") is None and row.get("file_mtimes") is None:
        return None
    return {
        "git_tree_hash": row["git_tree_hash"],
        "file_mtimes": row["file_mtimes"],
        "updated_at": row["updated_at"],
    }


def set_structural_fingerprint(
    conn: StoreHandle,
    git_tree_hash: str | None,
    file_mtimes: str | None,
) -> None:
    updated_at = _utc_now()
    conn.execute_write(
        "MERGE (w:WorkspaceMeta {uid: $ws}) "
        "ON CREATE SET w.workspace_id = $ws, w.schema_version = $schema_version, "
        "w.next_event_id = 1, w.next_message_id = 1, w.next_symbol_id = 1, w.next_rel_id = 1, "
        "w.git_tree_hash = $git_tree_hash, w.file_mtimes = $file_mtimes, "
        "w.structural_updated_at = $ts, w.updated_at = $ts "
        "ON MATCH SET w.git_tree_hash = $git_tree_hash, w.file_mtimes = $file_mtimes, "
        "w.structural_updated_at = $ts, w.updated_at = $ts",
        {
            "ws": conn.workspace_id,
            "schema_version": SCHEMA_VERSION,
            "git_tree_hash": git_tree_hash,
            "file_mtimes": file_mtimes,
            "ts": updated_at,
        },
    )


def get_monitor_cursor(conn: StoreHandle, project_name: str, source_table: str) -> int:
    if conn.batch_state is not None and (project_name, source_table) in conn.batch_state.cursors:
        return conn.batch_state.cursors[(project_name, source_table)]
    rows = conn.execute_read(
        "MATCH (c:MonitorCursor {uid: $uid}) RETURN c.last_rowid AS last_rowid",
        {"uid": f"{conn.workspace_id}::{project_name}::{source_table}"},
    )
    return int(rows[0]["last_rowid"]) if rows else 0


def set_monitor_cursor(conn: StoreHandle, project_name: str, source_table: str, last_rowid: int) -> None:
    set_monitor_cursors(conn, project_name, {source_table: last_rowid})


def set_monitor_cursors(conn: StoreHandle, project_name: str, cursors: Mapping[str, Any]) -> None:
    ws = conn.workspace_id
    ts = _utc_now()
    payload = []
    for source_table, last_rowid in cursors.items():
        val = int(last_rowid)
        if conn.batch_state is not None:
            conn.batch_state.cursors[(project_name, source_table)] = val
        payload.append({
            "uid": f"{ws}::{project_name}::{source_table}",
            "ws": ws,
            "project_name": project_name,
            "source_table": source_table,
            "last_rowid": val,
            "updated_at": ts,
        })
    if payload:
        conn.execute_write(
            "UNWIND $rows AS row "
            "MERGE (c:MonitorCursor {uid: row.uid}) "
            "SET c.workspace_id = row.ws, c.project_name = row.project_name, "
            "c.source_table = row.source_table, c.last_rowid = row.last_rowid, c.updated_at = row.updated_at",
            {"rows": payload},
        )
    if conn.batch_state is not None:
        conn.commit()


def get_all_monitor_cursors(conn: StoreHandle, project_name: str) -> dict[str, int]:
    rows = conn.execute_read(
        "MATCH (c:MonitorCursor {workspace_id: $ws, project_name: $project_name}) "
        "RETURN c.source_table AS source_table, c.last_rowid AS last_rowid",
        {"ws": conn.workspace_id, "project_name": project_name},
    )
    out = {row["source_table"]: int(row["last_rowid"]) for row in rows}
    if conn.batch_state is not None:
        for (proj, table), val in conn.batch_state.cursors.items():
            if proj == project_name:
                out[table] = val
    return out


def find_definition(conn: StoreHandle, name: str, limit: int) -> list[dict[str, Any]]:
    if not name or not name.strip():
        return []
    return conn.execute_read(
        "MATCH (s:Symbol {workspace_id: $ws, name: $name}) "
        "RETURN s.name AS name, s.kind AS kind, s.file AS file, s.line AS line, s.signature AS signature "
        "ORDER BY s.file, s.line, s.id LIMIT $limit",
        {"ws": conn.workspace_id, "name": name.strip(), "limit": int(limit)},
    )


def find_callers(conn: StoreHandle, name: str, limit: int) -> list[dict[str, Any]]:
    if not name or not name.strip():
        return []
    return conn.execute_read(
        "MATCH (r:UnresolvedRel {workspace_id: $ws, rel: 'calls', dst: $name}) "
        "RETURN r.src AS caller, r.file AS file, r.line AS line "
        "ORDER BY r.file, r.line, r.id LIMIT $limit",
        {"ws": conn.workspace_id, "name": name.strip(), "limit": int(limit)},
    )


def search_symbols(conn: StoreHandle, query: str, limit: int) -> list[dict[str, Any]]:
    if not query or not query.strip():
        return []
    plan = build_lucene_search_plan(query, "symbols_fts", natural=False, aliases=False)
    rows = query_fulltext_nodes(
        conn,
        plan,
        where_clause="true",
        return_clause=(
            "node.name AS name, node.kind AS kind, node.file AS file, "
            "node.line AS line, node.signature AS signature"
        ),
        params={},
        limit=limit,
        extra_order_by="node.id ASC",
    )
    return [
        {
            "name": r["name"],
            "kind": r["kind"],
            "file": r["file"],
            "line": r["line"],
            "signature": r["signature"],
        }
        for r in rows
    ]


def check_connection(store_path: Path | None = None) -> dict[str, Any]:
    """Read-only Neo4j connectivity & schema readiness check (for trace doctor)."""
    cfg = load_neo4j_config()
    info: dict[str, Any] = {
        "uri": cfg.uri,
        "user": cfg.user,
        "database": cfg.database,
        "ok": False,
        "schema_ready": False,
        "workspace_id": None,
    }
    if store_path is not None and store_path.is_file():
        try:
            manifest = read_manifest(store_path, allow_empty=False)
            if manifest:
                info["workspace_id"] = manifest["workspace_id"]
        except StoreError as exc:
            info["error"] = str(exc)
            return info
    try:
        driver = get_driver(cfg)
        driver.verify_connectivity()
        with driver.session(database=cfg.database) as session:
            constraints, indexes, ft_indexes, populating = _fetch_schema_names(session)
            schema_ready = (
                _EXPECTED_CONSTRAINTS <= constraints
                and _EXPECTED_INDEXES <= indexes
                and all(name in ft_indexes for name in _FULLTEXT_SPECS)
                and not populating
            )
            info["ok"] = True
            info["schema_ready"] = schema_ready
            info["constraints"] = len(constraints)
            info["indexes"] = len(indexes)
            info["fulltext_indexes"] = sorted(ft_indexes)
    except Exception as exc:
        info["error"] = str(_translate_neo4j_error(exc, config=cfg))
    return info


def export_workspace_snapshot(conn: StoreHandle) -> dict[str, Any]:
    """Export the workspace subgraph as a portable trace-neo4j-backup-v1 JSON dict."""
    ws = conn.workspace_id

    def _read_all(tx: neo4j.ManagedTransaction) -> dict[str, Any]:
        meta_rows = [
            dict(r)
            for r in tx.run(
                "MATCH (w:WorkspaceMeta {uid: $ws}) "
                "RETURN w.schema_version AS schema_version, w.next_event_id AS next_event_id, "
                "w.next_message_id AS next_message_id, w.next_symbol_id AS next_symbol_id, "
                "w.next_rel_id AS next_rel_id, w.git_tree_hash AS git_tree_hash, "
                "w.file_mtimes AS file_mtimes, w.structural_updated_at AS structural_updated_at, "
                "w.updated_at AS updated_at",
                {"ws": ws},
            )
        ]
        meta = meta_rows[0] if meta_rows else {
            "schema_version": SCHEMA_VERSION,
            "next_event_id": 1,
            "next_message_id": 1,
            "next_symbol_id": 1,
            "next_rel_id": 1,
            "git_tree_hash": None,
            "file_mtimes": None,
            "updated_at": _utc_now(),
        }
        tasks = [
            dict(r)
            for r in tx.run(
                "MATCH (t:Task {workspace_id: $ws}) RETURN t.id AS id, t.title AS title, t.subsystem AS subsystem ORDER BY t.id",
                {"ws": ws},
            )
        ]
        events = [
            dict(r)
            for r in tx.run(
                "MATCH (e:Event {workspace_id: $ws}) "
                "OPTIONAL MATCH (e)-[:SUPERSEDES]->(old:Event {workspace_id: $ws}) "
                "RETURN e.id AS id, e.type AS type, e.timestamp AS timestamp, e.source AS source, "
                "e.repo AS repo, e.commit_sha AS commit_sha, e.file AS file, e.file_norm AS file_norm, "
                "e.symbol AS symbol, e.payload AS payload, e.payload_text AS payload_text, "
                "e.aliases AS aliases, e.word_splits AS word_splits, e.source_id AS source_id, "
                "e.task_id AS task_id, e.status AS status, e.payload_kind AS payload_kind, "
                "coalesce(e.has_failed_checks, false) AS has_failed_checks, old.id AS supersedes_id "
                "ORDER BY e.id",
                {"ws": ws},
            )
        ]
        evidence = [
            dict(r)
            for r in tx.run(
                "MATCH (ev:Evidence {workspace_id: $ws}) "
                "RETURN ev.reference AS reference, ev.event_id AS event_id, "
                "ev.transcript_id AS transcript_id, ev.git_commit AS git_commit, "
                "ev.git_path AS git_path, coalesce(ev.seq, 0) AS seq "
                "ORDER BY ev.event_id, ev.seq, ev.reference",
                {"ws": ws},
            )
        ]
        messages = [
            dict(r)
            for r in tx.run(
                "MATCH (m:TranscriptMessage {workspace_id: $ws}) "
                "RETURN m.id AS id, m.session_id AS session_id, m.role AS role, "
                "m.content AS content, m.timestamp AS timestamp, m.metadata AS metadata, "
                "m.part_type AS part_type, coalesce(m.incomplete, false) AS incomplete, "
                "m.aliases AS aliases, m.word_splits AS word_splits, m.source_id AS source_id "
                "ORDER BY m.id",
                {"ws": ws},
            )
        ]
        task_sessions = [
            dict(r)
            for r in tx.run(
                "MATCH (m:TranscriptMessage {workspace_id: $ws})-[:BOUND_TO_TASK]->(t:Task {workspace_id: $ws}) "
                "RETURN m.id AS transcript_id, t.id AS task_id ORDER BY m.id",
                {"ws": ws},
            )
        ]
        cursors = [
            dict(r)
            for r in tx.run(
                "MATCH (c:MonitorCursor {workspace_id: $ws}) "
                "RETURN c.project_name AS project_name, c.source_table AS source_table, "
                "c.last_rowid AS last_rowid, c.updated_at AS updated_at "
                "ORDER BY c.project_name, c.source_table",
                {"ws": ws},
            )
        ]
        policy_rows = [
            dict(r)
            for r in tx.run(
                "MATCH (p:CapturePolicy {workspace_id: $ws}) RETURN p.enabled_since_ms AS enabled_since_ms",
                {"ws": ws},
            )
        ]
        code_nodes = [
            dict(r)
            for r in tx.run(
                "MATCH (n:CodeNode {workspace_id: $ws}) "
                "RETURN n.id AS id, n.parent_id AS parent_id, n.kind AS kind, n.name AS name, "
                "n.qualified_name AS qualified_name, n.path AS path, n.language AS language, "
                "n.line AS line, n.byte_column AS byte_column, n.end_line AS end_line, "
                "n.end_byte_column AS end_byte_column "
                "ORDER BY n.id",
                {"ws": ws},
            )
        ]
        code_edges = [
            dict(r)
            for r in tx.run(
                "MATCH (a:CodeNode {workspace_id: $ws})-[r]->(b:CodeNode {workspace_id: $ws}) "
                "WHERE type(r) IN ['IMPORTS','RE_EXPORTS','CALLS','REFERENCES','EXTENDS','IMPLEMENTS','DEPENDS_ON'] "
                "RETURN a.id AS src_id, b.id AS dst_id, type(r) AS rel_type, "
                "r.id AS id, r.kind AS kind, r.confidence AS confidence, r.path AS path, "
                "r.line AS line, r.byte_column AS byte_column, r.label AS label "
                "ORDER BY r.kind, r.path, r.line, r.byte_column, r.id",
                {"ws": ws},
            )
        ]
        symbols = [
            dict(r)
            for r in tx.run(
                "MATCH (s:Symbol {workspace_id: $ws}) "
                "RETURN s.id AS id, s.name AS name, s.kind AS kind, s.file AS file, "
                "s.line AS line, s.signature AS signature, s.word_splits AS word_splits "
                "ORDER BY s.id",
                {"ws": ws},
            )
        ]
        unresolved_rels = [
            dict(r)
            for r in tx.run(
                "MATCH (r:UnresolvedRel {workspace_id: $ws}) "
                "RETURN r.id AS id, r.src AS src, r.rel AS rel, r.dst AS dst, "
                "r.file AS file, r.line AS line ORDER BY r.id",
                {"ws": ws},
            )
        ]
        code_links = [
            dict(r)
            for r in tx.run(
                "MATCH (l:CodeLink {workspace_id: $ws}) "
                "RETURN l.source_file AS source_file, l.target_file AS target_file, l.kind AS kind, "
                "l.source_line AS source_line, l.target_symbol AS target_symbol, l.target_line AS target_line "
                "ORDER BY l.source_file, l.source_line, l.target_file, l.target_symbol, l.target_line",
                {"ws": ws},
            )
        ]
        indexed_files = [
            str(r["file"])
            for r in tx.run(
                "MATCH (f:IndexedFile {workspace_id: $ws}) RETURN f.file AS file ORDER BY f.file",
                {"ws": ws},
            )
        ]
        fragments = [
            {
                "file": r["file"],
                "parser_version": r["parser_version"],
                "source_hash": r["source_hash"],
                "payload_b64": base64.b64encode(bytes(r["payload"])).decode("ascii"),
            }
            for r in tx.run(
                "MATCH (f:StructuralFragment {workspace_id: $ws}) "
                "RETURN f.file AS file, f.parser_version AS parser_version, "
                "f.source_hash AS source_hash, f.payload AS payload ORDER BY f.file",
                {"ws": ws},
            )
        ]
        return {
            "format": BACKUP_FORMAT,
            "schema_version": SCHEMA_VERSION,
            "exported_at": _utc_now(),
            "source_workspace_id": ws,
            "meta": meta,
            "tasks": tasks,
            "events": events,
            "evidence": evidence,
            "transcript_messages": messages,
            "task_sessions": task_sessions,
            "monitor_cursors": cursors,
            "capture_policy": policy_rows[0] if policy_rows else None,
            "code_nodes": code_nodes,
            "code_edges": code_edges,
            "symbols": symbols,
            "unresolved_rels": unresolved_rels,
            "code_links": code_links,
            "indexed_files": indexed_files,
            "fragments": fragments,
        }

    try:
        with conn.driver.session(database=conn.database) as session:
            return session.execute_read(_read_all)
    except Exception as exc:
        raise _translate_neo4j_error(exc, config=conn.config) from exc


def validate_snapshot(snapshot: Any) -> dict[str, Any]:
    if not isinstance(snapshot, dict) or snapshot.get("format") != BACKUP_FORMAT:
        raise StoreManifestError(f"Invalid TRACE backup format: expected {BACKUP_FORMAT!r}")
    return snapshot


def import_workspace_snapshot(conn: StoreHandle, snapshot: Mapping[str, Any]) -> None:
    """Import a trace-neo4j-backup-v1 snapshot into conn's workspace_id atomically."""
    if conn.read_only:
        raise StoreError("Cannot import snapshot into a read-only StoreHandle")
    snap = validate_snapshot(dict(snapshot))
    init_schema(conn)
    ws = conn.workspace_id
    meta = dict(snap.get("meta") or {})
    events = [dict(r) for r in (snap.get("events") or ())]
    messages = [dict(r) for r in (snap.get("transcript_messages") or ())]
    symbols = [dict(r) for r in (snap.get("symbols") or ())]
    rels = [dict(r) for r in (snap.get("unresolved_rels") or ())]
    tasks = [dict(r) for r in (snap.get("tasks") or ())]
    evidence = [dict(r) for r in (snap.get("evidence") or ())]
    task_sessions = [dict(r) for r in (snap.get("task_sessions") or ())]
    cursors = [dict(r) for r in (snap.get("monitor_cursors") or ())]
    policy = snap.get("capture_policy")
    code_nodes = [dict(r) for r in (snap.get("code_nodes") or ())]
    code_edges = [dict(r) for r in (snap.get("code_edges") or ())]
    code_links = [dict(r) for r in (snap.get("code_links") or ())]
    indexed_files = [str(f) for f in (snap.get("indexed_files") or ())]
    fragments = [dict(r) for r in (snap.get("fragments") or ())]

    next_event = max([int(meta.get("next_event_id") or 1), *(int(e["id"]) + 1 for e in events)])
    next_msg = max([int(meta.get("next_message_id") or 1), *(int(m["id"]) + 1 for m in messages)])
    next_sym = max([int(meta.get("next_symbol_id") or 1), *(int(s["id"]) + 1 for s in symbols)])
    next_rel = max([int(meta.get("next_rel_id") or 1), *(int(r["id"]) + 1 for r in rels)])

    ops: list[tuple[str, dict[str, Any]]] = [
        ("MATCH (n {workspace_id: $ws}) DETACH DELETE n", {"ws": ws}),
        (
            "CREATE (w:WorkspaceMeta {uid: $ws, workspace_id: $ws, schema_version: $ver, "
            "next_event_id: $ne, next_message_id: $nm, next_symbol_id: $ns, next_rel_id: $nr, "
            "git_tree_hash: $gth, file_mtimes: $fm, structural_updated_at: $sts, updated_at: $ts})",
            {
                "ws": ws,
                "ver": SCHEMA_VERSION,
                "ne": next_event,
                "nm": next_msg,
                "ns": next_sym,
                "nr": next_rel,
                "gth": meta.get("git_tree_hash"),
                "fm": meta.get("file_mtimes"),
                "sts": meta.get("structural_updated_at"),
                "ts": meta.get("updated_at") or _utc_now(),
            },
        ),
    ]

    if tasks:
        ops.append((
            "UNWIND $rows AS row "
            "CREATE (t:Task {uid: row.uid, workspace_id: $ws, id: row.id, title: row.title, subsystem: row.subsystem})",
            {
                "ws": ws,
                "rows": [
                    {
                        "uid": f"{ws}::{t['id']}",
                        "id": t["id"],
                        "title": t["title"],
                        "subsystem": t.get("subsystem"),
                    }
                    for t in tasks
                ],
            },
        ))

    if messages:
        msg_rows = []
        for m in messages:
            src = m.get("source_id") or None
            content = m.get("content") or ""
            sid = m["session_id"]
            role = m["role"]
            msg_rows.append({
                "uid": f"{ws}::{int(m['id'])}",
                "id": int(m["id"]),
                "session_id": sid,
                "role": role,
                "content": content,
                "timestamp": m["timestamp"],
                "metadata": m.get("metadata") or "{}",
                "part_type": m.get("part_type") or "",
                "incomplete": bool(m.get("incomplete")),
                "aliases": m.get("aliases") if m.get("aliases") is not None else _identifier_aliases(sid, role, content),
                "word_splits": m.get("word_splits") if m.get("word_splits") is not None else _snake_splits(sid, role, content),
                "source_id": src,
                "ws_source_id": f"{ws}::{src}" if src else None,
            })
        ops.append((
            "UNWIND $rows AS row "
            "CREATE (m:TranscriptMessage {uid: row.uid, workspace_id: $ws, id: row.id, "
            "session_id: row.session_id, role: row.role, content: row.content, "
            "timestamp: row.timestamp, metadata: row.metadata, part_type: row.part_type, "
            "incomplete: row.incomplete, aliases: row.aliases, word_splits: row.word_splits, "
            "source_id: row.source_id, ws_source_id: row.ws_source_id})",
            {"ws": ws, "rows": msg_rows},
        ))

    if events:
        evt_rows = []
        supersedes_pairs = []
        task_links = []
        for e in events:
            src = e.get("source_id") or None
            pt = e.get("payload_text") if e.get("payload_text") is not None else (e.get("payload") or "")
            sym = e.get("symbol") or ""
            fil = e.get("file") or ""
            evt_uid = f"{ws}::{int(e['id'])}"
            evt_rows.append({
                "uid": evt_uid,
                "id": int(e["id"]),
                "type": e["type"],
                "timestamp": e["timestamp"],
                "source": e["source"],
                "repo": e["repo"],
                "commit_sha": e.get("commit_sha"),
                "file": e.get("file"),
                "file_norm": e.get("file_norm") if e.get("file_norm") is not None else (fil.replace("\\", "/") if fil else None),
                "symbol": e.get("symbol"),
                "payload": e["payload"],
                "payload_text": pt,
                "aliases": e.get("aliases") if e.get("aliases") is not None else _identifier_aliases(e["type"], sym, fil, pt),
                "word_splits": e.get("word_splits") if e.get("word_splits") is not None else _snake_splits(e["type"], sym, fil, pt),
                "source_id": src,
                "ws_source_id": f"{ws}::{src}" if src else None,
                "task_id": e.get("task_id"),
                "status": e.get("status"),
                "payload_kind": e.get("payload_kind"),
                "has_failed_checks": bool(e.get("has_failed_checks")),
            })
            if e.get("supersedes_id") is not None:
                supersedes_pairs.append({"newer_uid": evt_uid, "old_uid": f"{ws}::{int(e['supersedes_id'])}"})
            if e.get("task_id"):
                task_links.append({"evt_uid": evt_uid, "task_uid": f"{ws}::{e['task_id']}"})
        ops.append((
            "UNWIND $rows AS row "
            "CREATE (e:Event {uid: row.uid, workspace_id: $ws, id: row.id, type: row.type, "
            "timestamp: row.timestamp, source: row.source, repo: row.repo, commit_sha: row.commit_sha, "
            "file: row.file, file_norm: row.file_norm, symbol: row.symbol, payload: row.payload, "
            "payload_text: row.payload_text, aliases: row.aliases, word_splits: row.word_splits, "
            "source_id: row.source_id, ws_source_id: row.ws_source_id, task_id: row.task_id, "
            "status: row.status, payload_kind: row.payload_kind, has_failed_checks: row.has_failed_checks})",
            {"ws": ws, "rows": evt_rows},
        ))
        if supersedes_pairs:
            ops.append((
                "UNWIND $rows AS row MATCH (n:Event {uid: row.newer_uid}), (o:Event {uid: row.old_uid}) "
                "CREATE (n)-[:SUPERSEDES]->(o)",
                {"rows": supersedes_pairs},
            ))
        if task_links:
            ops.append((
                "UNWIND $rows AS row MATCH (e:Event {uid: row.evt_uid}), (t:Task {uid: row.task_uid}) "
                "CREATE (e)-[:IN_TASK]->(t)",
                {"rows": task_links},
            ))

    if evidence:
        evd_rows = []
        evd_tx = []
        for idx, ev in enumerate(evidence):
            ref = ev["reference"]
            evd_uid = f"{ws}::{ref}"
            evd_rows.append({
                "uid": evd_uid,
                "evt_uid": f"{ws}::{int(ev['event_id'])}",
                "reference": ref,
                "event_id": int(ev["event_id"]),
                "transcript_id": int(ev["transcript_id"]) if ev.get("transcript_id") is not None else None,
                "git_commit": ev.get("git_commit"),
                "git_path": ev.get("git_path"),
                "seq": int(ev.get("seq") if ev.get("seq") is not None else idx),
            })
            if ev.get("transcript_id") is not None:
                evd_tx.append({"evd_uid": evd_uid, "msg_uid": f"{ws}::{int(ev['transcript_id'])}"})
        ops.append((
            "UNWIND $rows AS row "
            "MATCH (e:Event {uid: row.evt_uid}) "
            "CREATE (ev:Evidence {uid: row.uid, workspace_id: $ws, reference: row.reference, "
            "event_id: row.event_id, transcript_id: row.transcript_id, git_commit: row.git_commit, "
            "git_path: row.git_path, seq: row.seq}) "
            "CREATE (e)-[:HAS_EVIDENCE]->(ev)",
            {"ws": ws, "rows": evd_rows},
        ))
        if evd_tx:
            ops.append((
                "UNWIND $rows AS row MATCH (ev:Evidence {uid: row.evd_uid}), (m:TranscriptMessage {uid: row.msg_uid}) "
                "CREATE (ev)-[:ABOUT_TRANSCRIPT]->(m)",
                {"rows": evd_tx},
            ))

    if task_sessions:
        ops.append((
            "UNWIND $rows AS row "
            "MATCH (m:TranscriptMessage {uid: row.msg_uid}), (t:Task {uid: row.task_uid}) "
            "CREATE (m)-[:BOUND_TO_TASK]->(t)",
            {
                "rows": [
                    {"msg_uid": f"{ws}::{int(ts['transcript_id'])}", "task_uid": f"{ws}::{ts['task_id']}"}
                    for ts in task_sessions
                ]
            },
        ))

    if cursors:
        ops.append((
            "UNWIND $rows AS row "
            "CREATE (c:MonitorCursor {uid: row.uid, workspace_id: $ws, project_name: row.project_name, "
            "source_table: row.source_table, last_rowid: row.last_rowid, updated_at: row.updated_at})",
            {
                "ws": ws,
                "rows": [
                    {
                        "uid": f"{ws}::{c['project_name']}::{c['source_table']}",
                        "project_name": c["project_name"],
                        "source_table": c["source_table"],
                        "last_rowid": int(c["last_rowid"]),
                        "updated_at": c.get("updated_at") or _utc_now(),
                    }
                    for c in cursors
                ],
            },
        ))

    if isinstance(policy, dict) and policy.get("enabled_since_ms") is not None:
        ops.append((
            "CREATE (p:CapturePolicy {uid: $uid, workspace_id: $ws, enabled_since_ms: $ms})",
            {"uid": f"{ws}::policy", "ws": ws, "ms": int(policy["enabled_since_ms"])},
        ))

    if code_nodes:
        node_rows = [
            {
                "uid": f"{ws}::{n['id']}",
                "id": n["id"],
                "parent_id": n.get("parent_id"),
                "kind": n["kind"],
                "name": n["name"],
                "qualified_name": n["qualified_name"],
                "path": n["path"],
                "language": n.get("language"),
                "line": n.get("line"),
                "byte_column": n.get("byte_column"),
                "end_line": n.get("end_line"),
                "end_byte_column": n.get("end_byte_column"),
            }
            for n in code_nodes
        ]
        ops.append((
            "UNWIND $rows AS row "
            "CREATE (n:CodeNode {uid: row.uid, workspace_id: $ws, id: row.id, parent_id: row.parent_id, "
            "kind: row.kind, name: row.name, qualified_name: row.qualified_name, path: row.path, "
            "language: row.language, line: row.line, byte_column: row.byte_column, "
            "end_line: row.end_line, end_byte_column: row.end_byte_column})",
            {"ws": ws, "rows": node_rows},
        ))
        parent_map = {n["id"]: n["kind"] for n in code_nodes}
        contains_pairs = []
        defines_pairs = []
        for n in code_nodes:
            pid = n.get("parent_id")
            if not pid or pid not in parent_map:
                continue
            pair = {"p_uid": f"{ws}::{pid}", "c_uid": f"{ws}::{n['id']}"}
            if parent_map[pid] in {"repository", "directory", "package"} or n["kind"] == "module":
                contains_pairs.append(pair)
            else:
                defines_pairs.append(pair)
        if contains_pairs:
            ops.append((
                "UNWIND $rows AS row MATCH (p:CodeNode {uid: row.p_uid}), (c:CodeNode {uid: row.c_uid}) "
                "CREATE (p)-[:CONTAINS]->(c)",
                {"rows": contains_pairs},
            ))
        if defines_pairs:
            ops.append((
                "UNWIND $rows AS row MATCH (p:CodeNode {uid: row.p_uid}), (c:CodeNode {uid: row.c_uid}) "
                "CREATE (p)-[:DEFINES]->(c)",
                {"rows": defines_pairs},
            ))

    if code_edges:
        by_rel_type: dict[str, list[dict[str, Any]]] = {}
        for edge in code_edges:
            rel_type = str(edge.get("rel_type") or "")
            if rel_type not in ALLOWED_STRUCTURAL_RELS - {"CONTAINS", "DEFINES"}:
                raise StoreError(f"Disallowed structural relationship type in snapshot: {rel_type!r}")
            by_rel_type.setdefault(rel_type, []).append({
                "src_uid": f"{ws}::{edge['src_id']}",
                "dst_uid": f"{ws}::{edge['dst_id']}",
                "id": edge["id"],
                "kind": edge["kind"],
                "confidence": edge["confidence"],
                "path": edge["path"],
                "line": edge.get("line"),
                "byte_column": edge.get("byte_column"),
                "label": edge.get("label") or "",
            })
        for rel_type, erows in by_rel_type.items():
            ops.append((
                "UNWIND $rows AS row "
                "MATCH (a:CodeNode {uid: row.src_uid}), (b:CodeNode {uid: row.dst_uid}) "
                f"CREATE (a)-[:{rel_type} {{id: row.id, kind: row.kind, confidence: row.confidence, "
                "path: row.path, line: row.line, byte_column: row.byte_column, label: row.label}]->(b)",
                {"rows": erows},
            ))

    if symbols:
        ops.append((
            "UNWIND $rows AS row "
            "CREATE (s:Symbol {uid: row.uid, workspace_id: $ws, id: row.id, name: row.name, "
            "kind: row.kind, file: row.file, line: row.line, signature: row.signature, word_splits: row.word_splits})",
            {
                "ws": ws,
                "rows": [
                    {
                        "uid": f"{ws}::sym::{int(s['id'])}",
                        "id": int(s["id"]),
                        "name": s["name"],
                        "kind": s["kind"],
                        "file": s["file"],
                        "line": int(s["line"]),
                        "signature": s["signature"],
                        "word_splits": s.get("word_splits") if s.get("word_splits") is not None else _snake_splits(
                            s["name"], s["kind"], s["file"], s["signature"]
                        ),
                    }
                    for s in symbols
                ],
            },
        ))

    if rels:
        ops.append((
            "UNWIND $rows AS row "
            "CREATE (r:UnresolvedRel {uid: row.uid, workspace_id: $ws, id: row.id, "
            "src: row.src, rel: row.rel, dst: row.dst, file: row.file, line: row.line})",
            {
                "ws": ws,
                "rows": [
                    {
                        "uid": f"{ws}::rel::{int(r['id'])}",
                        "id": int(r["id"]),
                        "src": r["src"],
                        "rel": r["rel"],
                        "dst": r["dst"],
                        "file": r["file"],
                        "line": int(r["line"]),
                    }
                    for r in rels
                ],
            },
        ))

    if code_links:
        ops.append((
            "UNWIND $rows AS row "
            "CREATE (l:CodeLink {uid: row.uid, workspace_id: $ws, source_file: row.source_file, "
            "target_file: row.target_file, kind: row.kind, source_line: row.source_line, "
            "target_symbol: row.target_symbol, target_line: row.target_line})",
            {
                "ws": ws,
                "rows": [
                    {
                        "uid": (
                            f"{ws}::{cl['source_file']}::{cl['target_file']}::{cl['kind']}::"
                            f"{int(cl['source_line'])}::{cl.get('target_symbol') or ''}::{int(cl.get('target_line') or 0)}"
                        ),
                        "source_file": cl["source_file"],
                        "target_file": cl["target_file"],
                        "kind": cl["kind"],
                        "source_line": int(cl["source_line"]),
                        "target_symbol": cl.get("target_symbol") or "",
                        "target_line": int(cl.get("target_line") or 0),
                    }
                    for cl in code_links
                ],
            },
        ))

    if indexed_files:
        ops.append((
            "UNWIND $rows AS row CREATE (f:IndexedFile {uid: row.uid, workspace_id: $ws, file: row.file})",
            {
                "ws": ws,
                "rows": [{"uid": f"{ws}::{f}", "file": f} for f in indexed_files],
            },
        ))

    if fragments:
        ops.append((
            "UNWIND $rows AS row "
            "CREATE (f:StructuralFragment {uid: row.uid, workspace_id: $ws, file: row.file, "
            "parser_version: row.parser_version, source_hash: row.source_hash, payload: row.payload})",
            {
                "ws": ws,
                "rows": [
                    {
                        "uid": f"{ws}::{frag['file']}",
                        "file": frag["file"],
                        "parser_version": int(frag["parser_version"]),
                        "source_hash": frag["source_hash"],
                        "payload": base64.b64decode(frag["payload_b64"].encode("ascii")),
                    }
                    for frag in fragments
                ],
            },
        ))

    conn.execute_write_many(ops)


__all__ = [
    "ALLOWED_STRUCTURAL_RELS",
    "BACKUP_FORMAT",
    "DEFAULT_NEO4J_DATABASE",
    "DEFAULT_NEO4J_URI",
    "DEFAULT_NEO4J_USER",
    "LuceneSearchPlan",
    "MEMORY_DIRNAME",
    "Neo4jConfig",
    "SCHEMA_VERSION",
    "STORE_FILENAME",
    "SearchQueryError",
    "StoreBusyError",
    "StoreConnectionError",
    "StoreError",
    "StoreHandle",
    "StoreManifestError",
    "StoreNotFoundError",
    "USER_CONFIG_PATH",
    "_identifier_aliases",
    "_snake_splits",
    "build_lucene_search_plan",
    "canonical_source_id",
    "check_connection",
    "clear",
    "clear_events",
    "connect",
    "delete_workspace",
    "ensure_capture_schema",
    "ensure_evidence_schema",
    "ensure_store_file",
    "ensure_task_schema",
    "export_workspace_snapshot",
    "find_callers",
    "find_definition",
    "get_all_monitor_cursors",
    "get_driver",
    "get_monitor_cursor",
    "get_structural_fingerprint",
    "has_evidence_schema",
    "has_search_aliases",
    "has_session_bindings",
    "has_task_schema",
    "import_workspace_snapshot",
    "init_schema",
    "insert_relationship",
    "insert_relationships_batch",
    "insert_symbol",
    "insert_symbols_batch",
    "load_neo4j_config",
    "lucene_query",
    "mcp_environment",
    "query_fulltext_nodes",
    "read_manifest",
    "rebuild_fts",
    "register_connect_hook",
    "require_local_storage",
    "search_aliases",
    "search_symbols",
    "set_monitor_cursor",
    "set_monitor_cursors",
    "set_structural_fingerprint",
    "shutdown_drivers",
    "validate_snapshot",
    "write_manifest",
]
