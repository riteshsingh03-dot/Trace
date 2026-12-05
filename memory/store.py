"""Project-local Neo4j store wrapper: schema, manifests, symbols, cursors, and FTS."""

from __future__ import annotations

from typing import Any

from memory.neo4j_store import (
    ALLOWED_STRUCTURAL_RELS,
    BACKUP_FORMAT,
    MEMORY_DIRNAME,
    SCHEMA_VERSION,
    STORE_FILENAME,
    LuceneSearchPlan,
    Neo4jConfig,
    SearchQueryError,
    StoreBusyError,
    StoreConnectionError,
    StoreError,
    StoreHandle,
    StoreManifestError,
    StoreNotFoundError,
    _identifier_aliases,
    _snake_splits,
    build_lucene_search_plan,
    canonical_source_id,
    check_connection,
    clear,
    clear_events,
    connect,
    delete_workspace,
    ensure_capture_schema,
    ensure_evidence_schema,
    ensure_store_file,
    ensure_task_schema,
    export_workspace_snapshot,
    find_callers as _neo4j_find_callers,
    find_definition as _neo4j_find_definition,
    get_all_monitor_cursors,
    get_monitor_cursor,
    get_structural_fingerprint,
    has_evidence_schema,
    has_search_aliases,
    has_session_bindings,
    has_task_schema,
    import_workspace_snapshot,
    init_schema,
    insert_relationship,
    insert_relationships_batch,
    insert_symbol,
    insert_symbols_batch,
    load_neo4j_config,
    lucene_query,
    mcp_environment,
    query_fulltext_nodes,
    read_manifest,
    rebuild_fts,
    register_connect_hook,
    require_local_storage,
    search_aliases,
    search_symbols as _neo4j_search_symbols,
    set_monitor_cursor,
    set_monitor_cursors,
    set_structural_fingerprint,
    shutdown_drivers,
    validate_snapshot,
    write_manifest,
)

DEFAULT_LIMIT = 10
MAX_LIMIT = 50


def clamp_limit(limit: object) -> int:
    if isinstance(limit, bool):
        return DEFAULT_LIMIT
    try:
        value = int(limit)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_LIMIT
    return max(1, min(MAX_LIMIT, value))


def find_definition(conn: StoreHandle, name: str, limit: int = 10) -> list[dict[str, Any]]:
    """Exact-name definitions, ordered deterministically by file then line."""
    return _neo4j_find_definition(conn, name, clamp_limit(limit))


def find_callers(conn: StoreHandle, name: str, limit: int = 10) -> list[dict[str, Any]]:
    """Call sites of `name`: caller function, file, and line (bounded)."""
    return _neo4j_find_callers(conn, name, clamp_limit(limit))


def fts_query(query: str) -> str:
    """Turn user text into an escaped literal Lucene full-text query."""
    return lucene_query(query)


def fts_search(
    query: str,
    table: str,
    *,
    natural: bool,
    aliases: bool = False,
    required_content_query: str | None = None,
) -> LuceneSearchPlan:
    """Build a tiered Neo4j Lucene search plan matching TRACE's exact/natural FTS contract."""
    return build_lucene_search_plan(
        query,
        table,
        natural=natural,
        aliases=aliases,
        required_content_query=required_content_query,
    )


def search_symbols(conn: StoreHandle, query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Lexical search over name/kind/file/signature, best match first."""
    return _neo4j_search_symbols(conn, query, clamp_limit(limit))


__all__ = [
    "ALLOWED_STRUCTURAL_RELS",
    "BACKUP_FORMAT",
    "DEFAULT_LIMIT",
    "MAX_LIMIT",
    "MEMORY_DIRNAME",
    "SCHEMA_VERSION",
    "STORE_FILENAME",
    "LuceneSearchPlan",
    "Neo4jConfig",
    "SearchQueryError",
    "StoreBusyError",
    "StoreConnectionError",
    "StoreError",
    "StoreHandle",
    "StoreManifestError",
    "StoreNotFoundError",
    "_identifier_aliases",
    "_snake_splits",
    "build_lucene_search_plan",
    "canonical_source_id",
    "check_connection",
    "clamp_limit",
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
    "fts_query",
    "fts_search",
    "get_all_monitor_cursors",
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
