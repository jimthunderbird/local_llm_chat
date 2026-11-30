"""Browser-tab chat sessions.

Each tab in ``app/chat.html`` owns one :class:`ChatState`.  The state keeps its
own conversation, mode flags, scope, and answer cache, and persists its
conversation to ``.chat/session/<session_id>/context.json``.  Closing a tab
deletes that directory, which also clears the session context as required by
``prompts/chatgpt_like_experience.prompt``.
"""

from __future__ import annotations

from .core import *
from .state import ChatState, load_shared_global_corpus

SESSION_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

_SESSIONS_LOCK = threading.RLock()
_SESSIONS: dict[str, ChatState] = {}


def session_root() -> Path:
    return chat.CHAT_DIR / "session"


def valid_session_id(session_id: str) -> bool:
    return bool(SESSION_ID_PATTERN.fullmatch(str(session_id or "")))


def get_chat_session(
    session_id: str,
    *,
    max_context_tokens: int = chat.MAX_CONTEXT_TOKENS,
    progressive: bool = False,
    create: bool = True,
) -> ChatState:
    """Return the in-memory state for one browser tab.

    A new tab's state starts in Online mode with an empty conversation. Its
    saved conversation is restored when the directory already exists, so a
    page reload keeps each tab's independent context.
    """
    session_id = str(session_id or "").strip()
    if not valid_session_id(session_id):
        raise ValueError("Invalid chat session id")
    with _SESSIONS_LOCK:
        state = _SESSIONS.get(session_id)
        if state is not None:
            return state
        if not create and not (session_root() / session_id).is_dir():
            raise KeyError(session_id)
        state = ChatState(
            max_context_tokens=max_context_tokens,
            progressive=progressive,
            lazy_corpus=True,
            session_id=session_id,
        )
        state.load_session()
        state.save_session()
        _SESSIONS[session_id] = state
        return state


def close_chat_session(session_id: str) -> bool:
    """Drop one tab's state and delete its persisted conversation."""
    session_id = str(session_id or "").strip()
    if not valid_session_id(session_id):
        return False
    with _SESSIONS_LOCK:
        state = _SESSIONS.pop(session_id, None)
    if state is not None:
        with state.lock:
            state.delete_session()
            state.reset_conversation()
            state.cache.clear()
        return True
    directory = session_root() / session_id
    if directory.is_dir():
        shutil.rmtree(directory, ignore_errors=True)
        return True
    return False


def list_chat_sessions() -> list[dict]:
    """Describe the sessions currently saved on disk."""
    root = session_root()
    if not root.is_dir():
        return []
    sessions: list[dict] = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not valid_session_id(directory.name):
            continue
        entry: dict = {"session_id": directory.name}
        try:
            data = json.loads(
                (directory / "context.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            data = {}
        if isinstance(data, dict):
            conversation = data.get("conversation")
            if isinstance(conversation, list) and conversation:
                first = conversation[0]
                if isinstance(first, dict):
                    entry["title"] = str(
                        first.get("question") or ""
                    ).strip()[:80]
            entry["updated_at"] = str(data.get("updated_at") or "")
        try:
            entry["mtime"] = directory.stat().st_mtime
        except OSError:
            entry["mtime"] = 0
        sessions.append(entry)
    sessions.sort(key=lambda item: item.get("mtime", 0), reverse=True)
    return sessions


def ensure_session_corpus(state: ChatState) -> list[chat.Chunk]:
    """Load the shared global corpus for a session when Local mode needs it."""
    state.ensure_corpus()
    return state.chunks


__all__ = [
    "ChatState",
    "SESSION_ID_PATTERN",
    "close_chat_session",
    "ensure_session_corpus",
    "get_chat_session",
    "list_chat_sessions",
    "load_shared_global_corpus",
    "session_root",
    "valid_session_id",
]
