"""Project-local task identities and references to evidence already on disk."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from memory import redact, store

MAX_EVIDENCE = 10
TASK_BINDINGS_VERSION = "task-bindings.version"


def _label(value: str, field: str, limit: int) -> str:
    if isinstance(value, str):
        value = value.strip()
        if 0 < len(value) <= limit and value.isprintable():
            return redact.redact_text(value)
    raise ValueError(f"{field} must contain 1 to {limit} printable characters")


def create_task(conn: Any, title: str, subsystem: str | None = None) -> dict:
    task = {
        "id": uuid4().hex,
        "title": _label(title, "task title", 200),
        "subsystem": _label(subsystem, "subsystem", 80) if subsystem is not None else None,
    }
    store.ensure_task_schema(conn)
    ws = conn.workspace_id
    if conn.batch_state is not None:
        conn.batch_state.tasks[task["id"]] = dict(task)
    def _write() -> None:
        conn.execute_write(
            "CREATE (t:Task {uid: $uid, workspace_id: $ws, id: $id, title: $title, subsystem: $subsystem})",
            {"uid": f"{ws}::{task['id']}", "ws": ws, **task},
        )
    if conn.in_transaction:
        _write()
    else:
        with conn:
            _write()
    return task


def list_tasks(conn: Any, subsystem: str | None = None, limit: int = 10) -> list[dict]:
    store.ensure_task_schema(conn)
    ws = conn.workspace_id
    params: dict[str, Any] = {"ws": ws, "limit": store.clamp_limit(limit)}
    where = ""
    if subsystem is not None:
        where = " WHERE t.subsystem = $subsystem"
        params["subsystem"] = _label(subsystem, "subsystem", 80)
    return conn.execute_read(
        f"MATCH (t:Task {{workspace_id: $ws}}){where} "
        "RETURN t.id AS id, t.title AS title, t.subsystem AS subsystem "
        "ORDER BY t.subsystem, t.title, t.id LIMIT $limit",
        params,
    )


def get_task(conn: Any, task_id: str) -> dict:
    if not isinstance(task_id, str) or not re.fullmatch(r"[0-9a-f]{32}", task_id):
        raise ValueError("task ID must be a 32-character lowercase hexadecimal ID from this project")
    store.ensure_task_schema(conn)
    if conn.batch_state is not None and task_id in conn.batch_state.tasks:
        return dict(conn.batch_state.tasks[task_id])
    rows = conn.execute_read(
        "MATCH (t:Task {uid: $uid}) RETURN t.id AS id, t.title AS title, t.subsystem AS subsystem",
        {"uid": f"{conn.workspace_id}::{task_id}"},
    )
    if not rows:
        raise ValueError("task ID does not exist in this project")
    return dict(rows[0])


def link_event(conn: Any, task_id: str, event_id: int) -> dict:
    get_task(conn, task_id)
    _check_row_id(event_id, "event ID")
    ws = conn.workspace_id

    def _work() -> None:
        rows = conn.execute_read(
            "MATCH (e:Event {uid: $uid}) RETURN e.task_id AS task_id",
            {"uid": f"{ws}::{event_id}"},
        )
        if not rows:
            raise ValueError("event ID does not exist in this project")
        current = rows[0].get("task_id")
        if current is not None and current != task_id:
            raise ValueError("event already belongs to another task")
        conn.execute_write(
            "MATCH (e:Event {uid: $e_uid}), (t:Task {uid: $t_uid}) "
            "SET e.task_id = $task_id "
            "MERGE (e)-[:IN_TASK]->(t)",
            {"e_uid": f"{ws}::{event_id}", "t_uid": f"{ws}::{task_id}", "task_id": task_id},
        )

    if conn.in_transaction:
        _work()
    else:
        with conn:
            _work()
    return {"id": event_id, "task_id": task_id}


def bind_session(conn: Any, task_id: str, session_id: str) -> dict:
    get_task(conn, task_id)
    store.ensure_capture_schema(conn)
    if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", session_id):
        raise ValueError("use a session ID from 'trace transcript sessions'")
    ws = conn.workspace_id
    src = f"session:{session_id}"
    ws_src = f"{ws}::{src}"

    def _work() -> None:
        msg_uid: str | None = None
        if conn.batch_state is not None and ws_src in conn.batch_state.transcript_sources:
            mid = conn.batch_state.transcript_sources[ws_src]
            msg_uid = f"{ws}::{mid}"
            conn.batch_state.session_tasks[session_id] = task_id
        else:
            rows = conn.execute_read(
                "MATCH (m:TranscriptMessage {ws_source_id: $ws_src}) "
                "WHERE m.session_id = $sid AND m.role = 'system' "
                "RETURN m.uid AS uid LIMIT 1",
                {"ws_src": ws_src, "sid": session_id},
            )
            if rows:
                msg_uid = rows[0]["uid"]
                if conn.batch_state is not None:
                    conn.batch_state.session_tasks[session_id] = task_id
        if msg_uid is None:
            raise ValueError("session has not been captured in this project")
        conn.execute_write(
            "MATCH (m:TranscriptMessage {uid: $m_uid}), (t:Task {uid: $t_uid}) "
            "OPTIONAL MATCH (m)-[old:BOUND_TO_TASK]->(:Task) DELETE old "
            "CREATE (m)-[:BOUND_TO_TASK]->(t)",
            {"m_uid": msg_uid, "t_uid": f"{ws}::{task_id}"},
        )

    if conn.in_transaction:
        _work()
    else:
        with conn:
            _work()
    return {"session_id": session_id, "task_id": task_id}


def bound_task_id(conn: Any, session_id: str | None) -> str | None:
    if not session_id or not store.has_session_bindings(conn):
        return None
    if conn.batch_state is not None and session_id in conn.batch_state.session_tasks:
        return conn.batch_state.session_tasks[session_id]
    rows = conn.execute_read(
        "MATCH (m:TranscriptMessage {ws_source_id: $ws_src})-[:BOUND_TO_TASK]->(t:Task {workspace_id: $ws}) "
        "WHERE m.session_id = $sid AND m.role = 'system' "
        "RETURN t.id AS task_id LIMIT 1",
        {"ws": conn.workspace_id, "ws_src": f"{conn.workspace_id}::session:{session_id}", "sid": session_id},
    )
    return rows[0]["task_id"] if rows else None


def _check_row_id(value: int, field: str) -> None:
    if type(value) is not int or not 0 < value <= 2**63 - 1:
        raise ValueError(f"{field} must be a positive integer row ID")


def local_git(root: Path, *args: str, data: bytes | None = None, timeout: float = 5) -> bytes:
    # Ignore inherited Git repository overrides and avoid network access in partial clones.
    env = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith("GIT_")
    }
    env.update(GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1", GIT_ALLOW_PROTOCOL="")
    try:
        result = subprocess.run(
            ["git", *args], cwd=root, env=env, input=data,
            capture_output=True, timeout=timeout, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("could not verify Git evidence in the local repository") from exc
    return result.stdout


def is_commit(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", value) is not None


def is_git_path(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) <= 1024 and value.isprintable()
        and "\\" not in value and ":" not in value
        and not any(part.casefold() in ("", ".", "..", ".git") for part in value.split("/"))
    )


@dataclass(frozen=True)
class GitScope:
    """A local Git worktree and the TRACE project's prefix within it."""

    root: Path
    prefix: str

    def object_path(self, path: str) -> str:
        if not is_git_path(path):
            raise ValueError("Use a project-relative Git file path")
        return self.prefix + path

    def project_path(self, path: str) -> str | None:
        return path[len(self.prefix):] if path.startswith(self.prefix) else None


def git_scope(project: Path) -> GitScope | None:
    project = project.resolve()
    try:
        root = Path(os.fsdecode(local_git(project, "rev-parse", "--show-toplevel").rstrip(b"\r\n"))).resolve()
        relative = project.relative_to(root)
    except (ValueError, OSError, RuntimeError):
        return None
    return GitScope(root, "" if relative == Path(".") else relative.as_posix() + "/")


def task_context_file(file: str | None) -> str | None:
    if file is None:
        return None
    path = file.replace("\\", "/")
    if not is_git_path(path):
        raise ValueError("Use a repository-relative file path for task context")
    return path


def _git_file_exists(root: Path, commit: str, path: str) -> bool:
    lines = local_git(
        root, "cat-file", "--batch-check=%(objectname) %(objecttype)",
        data=f"{commit}\n{commit}:{path}\n".encode("utf-8"),
    ).splitlines()
    return (
        len(lines) == 2 and lines[0] == f"{commit} commit".encode("ascii")
        and lines[1].endswith(b" blob")
    )


def evidence_links(
    conn: Any,
    evidence: list[dict] | None,
    project_root: Path | None,
) -> list[tuple[int | None, str | None, str | None]]:
    """Validate references without reading transcript text or Git file contents."""
    if evidence is None:
        return []
    if not isinstance(evidence, list) or len(evidence) > MAX_EVIDENCE:
        raise ValueError(f"evidence must be a list of up to {MAX_EVIDENCE} references")
    links = {}
    scope = None
    ws = conn.workspace_id
    for entry in evidence:
        if not isinstance(entry, dict):
            raise ValueError("each evidence reference must be an object")
        kind = entry.get("type")
        if kind == "transcript" and entry.keys() == {"type", "message_id"}:
            message_id = entry["message_id"]
            _check_row_id(message_id, "transcript message ID")
            in_batch = conn.batch_state is not None and message_id in conn.batch_state.transcripts
            if not in_batch:
                exists = conn.execute_read(
                    "MATCH (m:TranscriptMessage {uid: $uid}) RETURN m.id AS id",
                    {"uid": f"{ws}::{message_id}"},
                )
                if not exists:
                    raise ValueError("transcript message ID does not exist in this project")
            links[(message_id, None, None)] = None
        elif kind == "git" and entry.keys() == {"type", "commit", "path"}:
            commit, path = entry["commit"], entry["path"]
            if not is_commit(commit):
                raise ValueError("Git evidence requires a full commit hash")
            if not is_git_path(path):
                raise ValueError("Git evidence requires a project-relative file path")
            if redact.redact_text(path) != path:
                raise ValueError("Git evidence path contains sensitive text")
            if scope is None and project_root is not None:
                scope = git_scope(project_root)
            if scope is None:
                raise ValueError("Git evidence requires the TRACE project to be in a Git worktree")
            commit = commit.lower()
            link = (None, commit, path)
            if link in links:
                continue
            if not _git_file_exists(scope.root, commit, scope.object_path(path)):
                raise ValueError("Git evidence file does not exist at that commit in this project")
            links[link] = None
        else:
            raise ValueError("evidence must be a transcript message ID or a Git commit and file path")
    return list(links)
