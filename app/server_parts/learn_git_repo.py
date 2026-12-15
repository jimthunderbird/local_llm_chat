"""Learn a git repository and answer questions with the pi agent.

``/learn_git_repo <url-or-path>`` keeps a shallow clone of a remote repository
under ``.chat/git_repos`` (a local repository is used in place) and opens a
dedicated chat modal. Every question is answered by running
``pi --model <selected-model>`` with the repository as its working directory;
the local qwen4:35b-a3b and ornith-1.5:35b and cloud mimo-v2.6-flash:cloud
models use identical
logic. Broad first questions are answered from the prepared overview without
tools through the same pi flow. No trunks, BM25 index, or sqlite index are
created for repository chats.
"""

from __future__ import annotations

import signal
import tempfile

from .core import *
from .state import ChatState

GIT_REPO_CACHE_DIR = SCRIPT_DIR / ".chat" / "git_repos"
GIT_REPO_STATES: dict[str, ChatState] = {}
GIT_REPO_LOCK = threading.RLock()
GIT_REPO_RECENT_PATH = GIT_REPO_CACHE_DIR / "recently_open_gits.json"
GIT_REPO_RECENT_BACKUP_PATH = GIT_REPO_RECENT_PATH.with_name(
    GIT_REPO_RECENT_PATH.name + ".bak"
)
GIT_REPO_RECENT_META_FILENAME = "repo_meta.json"
GIT_REPO_RECENT_LIST_LIMIT = 10
GIT_REPO_RECENT_LOCK = threading.RLock()
GIT_REPO_HISTORY_FILENAME = "chat_history.json"
GIT_REPO_HISTORY_LIMIT = 200
GIT_REPO_HISTORY_LOCK = threading.RLock()


def _read_json_file(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def _read_recent_index(path: Path) -> list[dict]:
    data = _read_json_file(path)
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def _recent_entry(item: dict) -> dict | None:
    """Normalize one stored recent-repository entry."""
    url = str(item.get("url") or "").strip()
    if not url:
        return None
    try:
        opened_at = float(item.get("opened_at") or 0.0)
    except (TypeError, ValueError):
        opened_at = 0.0
    return {
        "url": url,
        "title": str(item.get("title") or url).strip(),
        "path": str(item.get("path") or "").strip(),
        "local": bool(item.get("local")),
        "repo_id": str(item.get("repo_id") or git_repo_id(url)).strip(),
        "opened_at": opened_at,
    }


def _recent_meta_directories() -> list[Path]:
    try:
        return [path for path in GIT_REPO_CACHE_DIR.iterdir() if path.is_dir()]
    except OSError:
        return []


def _read_recent_git_repos() -> list[dict]:
    """Return the full recent-repository history, newest first.

    Entries are merged from the primary index, its backup, and each
    repository's own ``repo_meta.json`` mirror. Nothing is ever trimmed, so
    an entry survives even when one of those files is removed or rewritten.
    """
    items: list[dict] = []
    items.extend(_read_recent_index(GIT_REPO_RECENT_PATH))
    items.extend(_read_recent_index(GIT_REPO_RECENT_BACKUP_PATH))
    for directory in _recent_meta_directories():
        data = _read_json_file(directory / GIT_REPO_RECENT_META_FILENAME)
        if isinstance(data, dict):
            items.append(data)
    merged: dict[str, dict] = {}
    for item in items:
        entry = _recent_entry(item)
        if entry is None:
            continue
        previous = merged.get(entry["url"])
        if previous is None or entry["opened_at"] >= previous["opened_at"]:
            merged[entry["url"]] = entry
    return sorted(
        merged.values(), key=lambda entry: entry["opened_at"], reverse=True
    )


def _write_json_atomic(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def record_recent_git_repo(meta: dict) -> None:
    """Record one opened repository without ever dropping older entries."""
    url = str((meta or {}).get("url") or "").strip()
    if not url:
        return
    entry = _recent_entry(
        {
            "url": url,
            "title": str(meta.get("title") or url).strip(),
            "path": str(meta.get("path") or "").strip(),
            "local": bool(meta.get("local")),
            "repo_id": str(meta.get("repo_id") or git_repo_id(url)).strip(),
            "opened_at": time.time(),
        }
    )
    if entry is None:
        return
    with GIT_REPO_RECENT_LOCK:
        # Rebuild from every source before writing, so a stale or empty index
        # can never erase history that still exists in the backup or in a
        # repository metadata mirror.
        items = [
            item
            for item in _read_recent_git_repos()
            if item["url"] != url
        ]
        items.insert(0, entry)
        items.sort(key=lambda item: item["opened_at"], reverse=True)
        try:
            _write_json_atomic(GIT_REPO_RECENT_BACKUP_PATH, items)
            _write_json_atomic(GIT_REPO_RECENT_PATH, items)
        except OSError:
            pass
        # Mirror every entry, not only the new one, so the per-repository
        # metadata files are backfilled for histories created before this
        # mirror existed.
        for item in items:
            repo_id = str(item.get("repo_id") or "").strip()
            if not repo_id:
                continue
            try:
                _write_json_atomic(
                    GIT_REPO_CACHE_DIR
                    / repo_id
                    / GIT_REPO_RECENT_META_FILENAME,
                    item,
                )
            except OSError:
                pass


def list_recent_git_repos(
    limit: int | None = GIT_REPO_RECENT_LIST_LIMIT,
) -> list[dict]:
    """Return the most recently opened repositories, newest first.

    ``limit=None`` or a non-positive value returns the full history.
    """
    with GIT_REPO_RECENT_LOCK:
        items = _read_recent_git_repos()
    if limit is None:
        return items
    try:
        capped = int(limit)
    except (TypeError, ValueError):
        capped = GIT_REPO_RECENT_LIST_LIMIT
    if capped <= 0:
        return items
    return items[:capped]

GIT_REPO_CLONE_TIMEOUT = 300
GIT_REPO_PI_MODEL_QWEN4 = "qwen4:35b-a3b"
GIT_REPO_PI_MODEL_35B = "ornith-1.5:35b"
GIT_REPO_PI_MODEL_9B = "ornith-1.5:9b"
GIT_REPO_PI_CLOUD_MODEL = "mimo-v2.6-flash:cloud"
GIT_REPO_PI_MODEL = GIT_REPO_PI_MODEL_QWEN4
# The pi-backed local models share the senior-architect prompt variant.
GIT_REPO_LOCAL_PI_MODELS = (
    GIT_REPO_PI_MODEL_QWEN4,
    GIT_REPO_PI_MODEL_35B,
)
GIT_REPO_PI_MODELS = (
    GIT_REPO_PI_MODEL_QWEN4,
    GIT_REPO_PI_MODEL_35B,
    GIT_REPO_PI_MODEL_9B,
    GIT_REPO_PI_CLOUD_MODEL,
)
GIT_REPO_PI_THINKING = "off"
GIT_REPO_PI_TIMEOUT = 900
GIT_REPO_PI_MAX_QUESTION_CHARS = 20_000
GIT_REPO_PI_SESSION_DIRNAME = "pi_session"
GIT_REPO_OVERVIEW_FILENAME = "repo_overview.txt"
GIT_REPO_OVERVIEW_MAX_FILES = 80
GIT_REPO_OVERVIEW_FILE_EXCERPT_CHARS = 1_200
GIT_REPO_OVERVIEW_MAX_CHARS = 3_000
GIT_REPO_OVERVIEW_ANSWER_WORDS = 120
# Repository chat uses its own pi agent configuration so the model's real
# context window is respected. The local Ollama runner serves the Ornith
# models with a 32,768-token context, while the user's global models.json
# advertises 262,144 tokens. Without the override, a single long repository
# question can exhaust the runner's context window.
GIT_REPO_PI_AGENT_DIR = GIT_REPO_CACHE_DIR / "pi_agent"
GIT_REPO_PI_CONTEXT_WINDOW = 32_768
GIT_REPO_PI_CLOUD_CONTEXT_WINDOW = 1_048_576
GIT_REPO_PI_MAX_OUTPUT_TOKENS = 8_192
GIT_REPO_PI_CLOUD_MAX_OUTPUT_TOKENS = 16_384
GIT_REPO_PI_CONFIG_LOCK = threading.Lock()


def normalize_git_repo_model(value: str = "") -> str:
    """Return one of the repository answer models allowed by the modal."""
    model = str(value or "").strip()
    if not model:
        return GIT_REPO_PI_MODEL
    if model not in GIT_REPO_PI_MODELS:
        raise ValueError(f"Unsupported repository answer model: {model}")
    return model

# /learn_git_repo starts a brand-new pi session for every question and clears
# the previous one immediately, so pi never carries a long conversation.
# Instead, the last N question-answer pairs are written to
# .chat/git_repos/rolling_chat_context.json and prepended to each follow-up
# question. No separate rewrite model or context compaction is used.
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


# pi's bash tool has no default timeout. A recursive search over a large
# generated directory can otherwise run forever and make the modal look
# stuck, so the repo-scoped extension enforces a short default and a cap.
GIT_REPO_BASH_TIMEOUT_SECONDS = max(
    5, _env_int("OLLAMA_GIT_REPO_BASH_TIMEOUT", 120)
)
GIT_REPO_BASH_MAX_TIMEOUT_SECONDS = max(
    GIT_REPO_BASH_TIMEOUT_SECONDS,
    _env_int("OLLAMA_GIT_REPO_BASH_MAX_TIMEOUT", 300),
)


GIT_REPO_ROLLING_CONTEXT_N = max(
    1, _env_int("OLLAMA_GIT_REPO_ROLLING_CONTEXT_N", 3)
)
GIT_REPO_ROLLING_CONTEXT_DIR = GIT_REPO_CACHE_DIR
GIT_REPO_ROLLING_CONTEXT_PATH = (
    GIT_REPO_ROLLING_CONTEXT_DIR / "rolling_chat_context.json"
)
# Keep the serialized context small enough for the 20k-character question cap.
GIT_REPO_ROLLING_CONTEXT_MAX_CHARS = 18_000
GIT_REPO_ROLLING_CONTEXT_LOCK = threading.RLock()
GIT_REPO_ANSWER_PRELOAD_LOCK = threading.Lock()

# Follow-up questions carry only the ending words of the previous answer as
# conversational context, Gemini-style, so a new question starts a fresh
# thread instead of replaying the whole rolling question-answer history.
GIT_REPO_FOLLOW_UP_ANSWER_WORDS = 300

# Repository chat is research-only. The restriction is supplied as a pi
# system prompt for every turn instead of being prepended to each question.
GIT_REPO_SYSTEM_PROMPT = (
    "for the following conversation, please do a research only, do not invoke "
    "any code modification process. Use bounded searches and always pass a "
    "short timeout to bash commands; exclude huge or generated directories "
    "(such as temp, vendor, node_modules, .git, dist, and assets) unless the "
    "question specifically requires them."
)


def _strip_repo_argument(value: str) -> str:
    raw = " ".join(str(value or "").split())
    if not raw:
        raise ValueError("Usage: /learn_git_repo <git_repo_url_or_path>")
    if len(raw) > 500:
        raise ValueError("The repository address is too long")
    if raw[0] in {"'", '"'} and raw[-1] == raw[0]:
        raw = raw[1:-1].strip()
    if not raw:
        raise ValueError("Usage: /learn_git_repo <git_repo_url_or_path>")
    return raw


def _local_git_repo_path(value: str) -> Path | None:
    """Return an absolute path when ``value`` names a local git repository."""
    raw = _strip_repo_argument(value)
    if raw.startswith("file://"):
        parsed = urlparse(raw)
        raw = unquote(parsed.path or "")
        if not raw:
            return None
    elif (
        "://" in raw
        or re.match(r"^[^/@\s]+@[^:/\s]+:.+$", raw)
    ):
        return None
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    try:
        candidate = candidate.resolve()
    except OSError:
        return None
    if candidate.is_dir() and (candidate / ".git").exists():
        return candidate
    return None


def normalize_git_repo_url(value: str) -> str:
    """Return a canonical clone URL or an absolute local repository path."""
    raw = _strip_repo_argument(value)

    local = _local_git_repo_path(raw)
    if local is not None:
        return str(local)

    # scp-like SSH address: git@github.com:owner/repo.git
    if re.match(r"^[^/@\s]+@[^:/\s]+:.+$", raw):
        return raw.rstrip("/")
    if raw.startswith("ssh://"):
        return raw.rstrip("/")
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(
            "Use an http(s)/ssh git repository URL or a local git directory"
        )
    host = (parsed.hostname or "").casefold()
    if not host:
        raise ValueError("The repository URL has no host")
    path = parsed.path.rstrip("/")
    if path.endswith(".git"):
        path = path[:-4]
    parts = [part for part in path.split("/") if part]
    if not parts:
        raise ValueError("The repository URL has no repository name")
    if host in {"github.com", "www.github.com", "bitbucket.org", "www.bitbucket.org"}:
        # GitHub and Bitbucket repositories have exactly two path segments.
        # Accept /tree/<branch>/... and /blob/<branch>/... links.
        if len(parts) >= 2:
            parts = parts[:2]
    elif host in {"gitlab.com", "www.gitlab.com"}:
        # GitLab supports nested groups, so keep the full repository path and
        # only drop the web UI suffix (/-/tree/<branch>/...).
        if "-" in parts:
            parts = parts[: parts.index("-")]
        elif "tree" in parts:
            parts = parts[: parts.index("tree")]
        elif "blob" in parts:
            parts = parts[: parts.index("blob")]
        if len(parts) < 2:
            raise ValueError("The repository URL has no repository name")
    netloc = parsed.netloc.casefold()
    if parsed.scheme == "https" and parsed.port not in {None, 443}:
        netloc = f"{host}:{parsed.port}"
    return f"{parsed.scheme}://{netloc}/{'/'.join(parts)}"


def is_local_git_repo(value: str) -> bool:
    """Whether a user-supplied repository address is a local directory."""
    try:
        return _local_git_repo_path(value) is not None
    except ValueError:
        return False


def git_repo_title(value: str) -> str:
    """Return a short display title (the repository name)."""
    local = _local_git_repo_path(value)
    if local is not None:
        return local.name or "git repository"
    value = str(value or "").rstrip("/")
    if value.endswith(".git"):
        value = value[:-4]
    if "://" in value:
        path = urlparse(value).path
    elif ":" in value:
        path = value.split(":", 1)[1]
    else:
        path = value
    name = path.rstrip("/").rsplit("/", 1)[-1]
    return name or "git repository"


def git_repo_id(value: str) -> str:
    """Return the stable session/cache id for a normalized repository."""
    return "git_" + hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]


def _remote_repo_paths(url: str) -> tuple[str, Path, Path]:
    repo_id = git_repo_id(url)
    root = GIT_REPO_CACHE_DIR / repo_id
    return repo_id, root, root / "repo"


def _repo_dir_for_target(target: str) -> Path:
    local = _local_git_repo_path(target)
    if local is not None:
        return local
    _repo_id, _root, repo_dir = _remote_repo_paths(target)
    return repo_dir


def _pi_executable() -> str:
    """Return the pi CLI path, checking PATH and common install locations."""
    found = shutil.which("pi")
    if found:
        return found
    for candidate in (
        "/opt/homebrew/bin/pi",
        "/usr/local/bin/pi",
        str(Path.home() / ".local" / "bin" / "pi"),
    ):
        if Path(candidate).is_file():
            return candidate
    raise RuntimeError(
        "pi is not installed or is not on PATH; install pi to answer "
        "repository questions"
    )


def _pi_text_delta(event: dict) -> str:
    """Extract one streamed text delta from a pi JSON event."""
    if event.get("type") != "message_update":
        return ""
    update = event.get("assistantMessageEvent")
    if not isinstance(update, dict) or update.get("type") != "text_delta":
        return ""
    delta = update.get("delta")
    return delta if isinstance(delta, str) else ""


def _short_tool_args(args) -> str:
    if isinstance(args, dict):
        text = ""
        for key in ("command", "path", "pattern", "query", "url"):
            value = args.get(key)
            if value:
                text = str(value)
                break
        if not text:
            text = json.dumps(args, ensure_ascii=False)
    else:
        text = str(args or "")
    return " ".join(text.split())[:180]


def _pi_progress_message(event: dict, state: dict) -> str:
    """Turn pi activity events into short, immediate status text."""
    event_type = event.get("type")
    if event_type == "agent_start":
        return "pi started"
    if event_type == "turn_start":
        return "pi is working…"
    if event_type == "tool_execution_start":
        name = str(event.get("toolName") or "tool")
        args = _short_tool_args(event.get("args"))
        return f"pi is using {name}" + (f": {args}" if args else "")
    if event_type == "tool_execution_end":
        name = str(event.get("toolName") or "tool")
        snippet = ""
        result = event.get("result")
        if isinstance(result, dict):
            content = result.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        snippet = " ".join(
                            str(part.get("text") or "").split()
                        )
                        break
        return f"{name} finished" + (
            f": {snippet[:180]}" if snippet else ""
        )
    if event_type != "message_update":
        return ""
    update = event.get("assistantMessageEvent")
    if not isinstance(update, dict):
        return ""
    update_type = update.get("type")
    if update_type == "thinking_start":
        state["thinking"] = ""
        state["thinking_emitted"] = 0
        state["thinking_at"] = time.monotonic()
        return "pi is thinking…"
    if update_type == "thinking_delta":
        state["thinking"] = state.get("thinking", "") + str(
            update.get("delta") or ""
        )
        now = time.monotonic()
        length = len(state["thinking"])
        if (
            length - state.get("thinking_emitted", 0) >= 80
            or now - state.get("thinking_at", 0.0) >= 0.6
        ):
            state["thinking_emitted"] = length
            state["thinking_at"] = now
            preview = " ".join(state["thinking"].split())[-260:]
            return f"pi is thinking: {preview}"
        return ""
    if update_type == "thinking_end":
        return "pi finished thinking"
    if update_type == "text_start":
        return "pi is answering…"
    return ""


def _guarded_question(question: str) -> str:
    """Validate one user question without rewriting it."""
    prompt = str(question or "").strip()
    if not prompt:
        raise ValueError("The question is empty")
    if len(prompt) > GIT_REPO_PI_MAX_QUESTION_CHARS:
        raise ValueError("The question is too long")
    return prompt


def _truncate_text(text: str, limit: int) -> str:
    value = str(text or "").strip()
    if limit <= 0 or len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."


def _rolling_context_repo_id(session: ChatState | None) -> str:
    """Return the repository id that owns the current rolling context."""
    url = str(getattr(session, "git_repo_url", "") or "").strip()
    if not url:
        return ""
    try:
        return git_repo_id(normalize_git_repo_url(url))
    except ValueError:
        return ""


def _normalize_rolling_pair(pair: dict, index: int) -> dict:
    try:
        round_number = int(pair.get("round") or index)
    except (TypeError, ValueError):
        round_number = index
    return {
        "round": round_number,
        "question": str(pair.get("question") or "").strip(),
        "answer": str(pair.get("answer") or "").strip(),
    }


def _read_rolling_chat_context(repo_id: str = "") -> list[dict]:
    """Read the persisted rolling question-answer pairs.

    The file lives at .chat/git_repos/rolling_chat_context.json. It records
    the active repository id so opening a different repository starts a fresh
    conversation instead of mixing two repositories' context.
    """
    with GIT_REPO_ROLLING_CONTEXT_LOCK:
        data = _read_json_file(GIT_REPO_ROLLING_CONTEXT_PATH)
    if isinstance(data, dict):
        stored_repo = str(data.get("repo_id") or "").strip()
        if repo_id and stored_repo and stored_repo != repo_id:
            return []
        raw_pairs = data.get("pairs")
    else:
        raw_pairs = data
    if not isinstance(raw_pairs, list):
        return []
    pairs = [
        _normalize_rolling_pair(pair, index)
        for index, pair in enumerate(raw_pairs, 1)
        if isinstance(pair, dict)
    ]
    pairs = [pair for pair in pairs if pair["question"] or pair["answer"]]
    pairs.sort(key=lambda pair: pair["round"])
    return pairs[-GIT_REPO_ROLLING_CONTEXT_N:]


def _write_rolling_chat_context(repo_id: str, round_number: int, pairs: list[dict]) -> None:
    """Atomically persist the most recent N question-answer pairs."""
    payload = {
        "repo_id": repo_id,
        "round": int(round_number),
        "pairs": pairs[-GIT_REPO_ROLLING_CONTEXT_N:],
    }
    path = GIT_REPO_ROLLING_CONTEXT_PATH
    with GIT_REPO_ROLLING_CONTEXT_LOCK:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = path.with_name(path.name + ".tmp")
            temp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temp_path, path)
        except OSError:
            # A read-only checkout must not break repository chat.
            pass


def reset_rolling_chat_context(repo_id: str = "") -> None:
    """Forget the persisted context when the conversation is cleared."""
    with GIT_REPO_ROLLING_CONTEXT_LOCK:
        if repo_id:
            data = _read_json_file(GIT_REPO_ROLLING_CONTEXT_PATH)
            stored_repo = ""
            if isinstance(data, dict):
                stored_repo = str(data.get("repo_id") or "").strip()
            if stored_repo and stored_repo != repo_id:
                return
        try:
            GIT_REPO_ROLLING_CONTEXT_PATH.unlink(missing_ok=True)
        except OSError:
            pass


def reset_git_repo_rolling_context(session: ChatState) -> None:
    """Clear the persisted rolling context for one repository chat."""
    reset_rolling_chat_context(_rolling_context_repo_id(session))


def clear_rolling_chat_context_file() -> None:
    """Always delete the rolling context file when a repo is opened.

    The file holds a single active conversation, so opening any repository
    must start from a clean slate even if the file still belongs to the
    repository that was open before.
    """
    with GIT_REPO_ROLLING_CONTEXT_LOCK:
        try:
            GIT_REPO_ROLLING_CONTEXT_PATH.unlink(missing_ok=True)
        except OSError:
            pass


def _serialize_rolling_context(pairs: list[dict]) -> str:
    return json.dumps(pairs, ensure_ascii=False, indent=2)


def _fit_rolling_context(pairs: list[dict], budget: int) -> list[dict]:
    """Shrink stored pairs until the serialized context fits the budget."""
    fitted = [dict(pair) for pair in pairs[-GIT_REPO_ROLLING_CONTEXT_N:]]
    while len(fitted) > 1 and len(_serialize_rolling_context(fitted)) > budget:
        fitted.pop(0)
    if len(_serialize_rolling_context(fitted)) > budget:
        per_answer = max(120, (budget - 400) // max(1, len(fitted)))
        for pair in fitted:
            pair["answer"] = _truncate_text(pair.get("answer") or "", per_answer)
    while len(fitted) > 1 and len(_serialize_rolling_context(fitted)) > budget:
        fitted.pop(0)
    return fitted


def _answer_tail(text: str, word_limit: int = GIT_REPO_FOLLOW_UP_ANSWER_WORDS) -> str:
    """Return the ending ``word_limit`` words of one answer."""
    words = str(text or "").split()
    if not words:
        return ""
    limit = max(1, int(word_limit))
    return " ".join(words[-limit:])


GIT_REPO_CLOUD_PROMPT_PREFIX = (
    "Research on this codebase only! NO code changes!"
)
GIT_REPO_LOCAL_PROMPT_PREFIX = (
    "You are a senior software architecture who have deep expertise on code "
    "review. Research and explore the code in this codebase only! NO code "
    "changes! DO not try any script execution!"
)


def build_git_repo_question_prompt(
    question: str,
    *,
    session: ChatState | None = None,
    repo_id: str = "",
    pairs: list[dict] | None = None,
    model: str = "",
    history_entry_id: str = "",
) -> str:
    """Build the exact prompt sent to pi for one repository question.

    The first question has no context wrapper. Every later question is sent to
    pi in a brand-new session together with the ending 300 words of the most
    recent answer (Gemini-style follow-up context). When the question is a
    follow-up to a saved history entry, that entry's answer provides the tail
    instead of the rolling context. The local qwen4:35b-a3b and
    ornith-1.5:35b models use the
    senior-architect prompt variant; the cloud model keeps the original
    research-only prompt.
    """
    prompt = _guarded_question(question)
    owner_id = repo_id or _rolling_context_repo_id(session)
    # Only the tail of the previous answer is carried into the next question.
    context = ""
    saved_entry = _history_entry_by_id(owner_id, history_entry_id)
    if saved_entry is not None:
        context = _answer_tail(_history_entry_latest_answer(saved_entry))
    if not context:
        if pairs is None:
            pairs = _read_rolling_chat_context(owner_id)
        pairs = [
            pair for pair in pairs if isinstance(pair, dict)
        ][-GIT_REPO_ROLLING_CONTEXT_N:]
        if pairs:
            context = _answer_tail(pairs[-1].get("answer") or "")
    local_model = (
        str(model or "").strip() or GIT_REPO_PI_MODEL
    ) in GIT_REPO_LOCAL_PI_MODELS
    if not context:
        if local_model:
            return (
                f"{GIT_REPO_LOCAL_PROMPT_PREFIX} Respond to the following "
                f'user input: "{prompt}"'
            )
        return (
            f"{GIT_REPO_CLOUD_PROMPT_PREFIX} Respond to the following "
            f'user input: "{prompt}"'
        )
    budget = max(
        1_000,
        GIT_REPO_PI_MAX_QUESTION_CHARS - len(prompt) - 400,
    )
    context = _truncate_text(context, budget)
    if local_model:
        instruction = (
            f"{GIT_REPO_LOCAL_PROMPT_PREFIX} Respond to the following "
            f'user input: "{prompt}"'
        )
    else:
        instruction = (
            f"{GIT_REPO_CLOUD_PROMPT_PREFIX} Respond to the following "
            f'user input: "{prompt}"'
        )
    return "<context>\n" f"{context}\n" "</context>\n\n" f"{instruction}"


def build_code9b_question_prompt(
    question: str,
    *,
    session: ChatState | None = None,
    repo_id: str = "",
    pairs: list[dict] | None = None,
    history_entry_id: str = "",
) -> str:
    """Build a small prompt for the standalone 9b coding agent.

    The agent has its own system prompt and repository tools, so this only
    carries the ending 300 words of the previous answer as optional context.
    """
    prompt = _guarded_question(question)
    owner_id = repo_id or _rolling_context_repo_id(session)
    context = ""
    saved_entry = _history_entry_by_id(owner_id, history_entry_id)
    if saved_entry is not None:
        context = _answer_tail(_history_entry_latest_answer(saved_entry))
    if not context:
        if pairs is None:
            pairs = _read_rolling_chat_context(owner_id)
        pairs = [
            pair for pair in pairs if isinstance(pair, dict)
        ][-GIT_REPO_ROLLING_CONTEXT_N:]
        if pairs:
            context = _answer_tail(pairs[-1].get("answer") or "")
    if not context:
        return prompt
    budget = max(
        1_000,
        GIT_REPO_PI_MAX_QUESTION_CHARS - len(prompt) - 400,
    )
    context = _truncate_text(context, budget)
    return f"<context>\n{context}\n</context>\n\n{prompt}"


def record_git_repo_turn(
    session: ChatState,
    question: str,
    answer: str,
    history_entry_id: str = "",
) -> str:
    """Persist one completed turn as part of the rolling N-pair context.

    When ``history_entry_id`` names a saved entry, the turn is a follow-up to
    that entry: its question and answer are appended to the saved entry's text
    instead of creating a new item in the modal's question list. Returns the
    id of the saved entry that owns this turn.
    """
    turns = getattr(session, "git_repo_turns", None)
    if not isinstance(turns, list):
        turns = []
        session.git_repo_turns = turns
    repo_id = _rolling_context_repo_id(session)
    round_number = int(getattr(session, "git_repo_round", 0) or 0)
    if round_number <= 0:
        # Continue the round counter when the modal is reopened and the
        # rolling context file still belongs to the same repository.
        round_number = max(
            (
                int(pair.get("round") or 0)
                for pair in _read_rolling_chat_context(repo_id)
            ),
            default=0,
        )
    round_number += 1
    session.git_repo_round = round_number
    turns.append(
        {
            "round": round_number,
            "question": str(question or "").strip(),
            "answer": str(answer or "").strip(),
        }
    )
    # Keep the in-memory history bounded as well; the file only stores the
    # last N pairs but the modal's context view can show a little more.
    keep = max(1, GIT_REPO_ROLLING_CONTEXT_N * 2)
    if len(turns) > keep:
        del turns[: len(turns) - keep]

    pairs = [
        {
            "round": int(turn.get("round") or 0),
            "question": str(turn.get("question") or "").strip(),
            "answer": str(turn.get("answer") or "").strip(),
        }
        for turn in turns[-GIT_REPO_ROLLING_CONTEXT_N:]
    ]
    _write_rolling_chat_context(repo_id, round_number, pairs)
    if history_entry_id:
        appended = append_git_repo_history(
            session, history_entry_id, question, answer
        )
        if appended is not None:
            return str(appended.get("id") or "")
    entry = record_git_repo_history(session, question, answer)
    return str(entry.get("id") or "")


def _git_repo_history_path(repo_id: str) -> Path:
    return GIT_REPO_CACHE_DIR / repo_id / GIT_REPO_HISTORY_FILENAME


def _read_git_repo_history(repo_id: str) -> list[dict]:
    data = _read_json_file(_git_repo_history_path(repo_id))
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def _history_entry_by_id(repo_id: str, entry_id: str) -> dict | None:
    """Return the saved question-answer entry with ``entry_id``."""
    wanted = str(entry_id or "").strip()
    if not wanted:
        return None
    for entry in _read_git_repo_history(repo_id):
        if str(entry.get("id") or "") == wanted:
            return entry
    return None


def _history_entry_latest_answer(entry: dict | None) -> str:
    """Return the newest answer text in one saved thread entry."""
    if not isinstance(entry, dict):
        return ""
    follow_ups = entry.get("follow_ups")
    if isinstance(follow_ups, list):
        for item in reversed(follow_ups):
            if not isinstance(item, dict):
                continue
            answer = str(item.get("answer") or "").strip()
            if answer:
                return answer
    return str(entry.get("answer") or "").strip()


def record_git_repo_history(
    session: ChatState,
    question: str,
    answer: str,
) -> dict:
    """Append one completed question-answer pair to the repository history."""
    target = normalize_git_repo_url(getattr(session, "git_repo_url", ""))
    repo_id = git_repo_id(target)
    entry = {
        "id": f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:10]}",
        "question": str(question or "").strip(),
        "answer": str(answer or "").strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": str(getattr(session, "git_repo_model", "") or ""),
    }
    if not entry["question"]:
        return entry
    with GIT_REPO_HISTORY_LOCK:
        items = _read_git_repo_history(repo_id)
        items.append(entry)
        if len(items) > GIT_REPO_HISTORY_LIMIT:
            items = items[-GIT_REPO_HISTORY_LIMIT:]
        _write_json_atomic(_git_repo_history_path(repo_id), items)
    return entry


def append_git_repo_history(
    session: ChatState,
    entry_id: str,
    question: str,
    answer: str,
) -> dict | None:
    """Append one follow-up question and answer to an existing saved entry."""
    repo_id = git_repo_id(
        normalize_git_repo_url(getattr(session, "git_repo_url", ""))
    )
    wanted = str(entry_id or "").strip()
    follow_up_question = str(question or "").strip()
    follow_up_answer = str(answer or "").strip()
    if not wanted or not follow_up_question:
        return None
    with GIT_REPO_HISTORY_LOCK:
        items = _read_git_repo_history(repo_id)
        for entry in items:
            if str(entry.get("id") or "") != wanted:
                continue
            follow_ups = entry.get("follow_ups")
            if not isinstance(follow_ups, list):
                follow_ups = []
            follow_ups.append(
                {
                    "question": follow_up_question,
                    "answer": follow_up_answer,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "model": str(
                        getattr(session, "git_repo_model", "") or ""
                    ),
                }
            )
            entry["follow_ups"] = follow_ups
            entry["updated_at"] = datetime.now(timezone.utc).isoformat()
            entry["model"] = str(
                getattr(session, "git_repo_model", "")
                or entry.get("model")
                or ""
            )
            _write_json_atomic(_git_repo_history_path(repo_id), items)
            return entry
    return None


def list_git_repo_history(value: str) -> list[dict]:
    """Return saved questions for one repository, newest first."""
    target = normalize_git_repo_url(value)
    repo_id = git_repo_id(target)
    items = _read_git_repo_history(repo_id)
    items = sorted(
        items,
        key=lambda entry: str(entry.get("created_at") or ""),
        reverse=True,
    )
    return [
        {
            "id": str(entry.get("id") or ""),
            "question": str(entry.get("question") or ""),
            "created_at": str(entry.get("created_at") or ""),
            "model": str(entry.get("model") or ""),
        }
        for entry in items
    ]


def delete_git_repo_history(value: str, entry_ids) -> int:
    """Delete saved question threads by id and return the number removed."""
    target = normalize_git_repo_url(value)
    repo_id = git_repo_id(target)
    wanted = {
        str(entry_id or "").strip()
        for entry_id in (entry_ids or [])
        if str(entry_id or "").strip()
    }
    if not wanted:
        return 0
    with GIT_REPO_HISTORY_LOCK:
        items = _read_git_repo_history(repo_id)
        kept = [
            entry
            for entry in items
            if str(entry.get("id") or "") not in wanted
        ]
        removed = len(items) - len(kept)
        if removed:
            _write_json_atomic(_git_repo_history_path(repo_id), kept)
    return removed


def get_git_repo_history_entry(value: str, entry_id: str) -> dict | None:
    """Return one saved question-answer pair."""
    target = normalize_git_repo_url(value)
    repo_id = git_repo_id(target)
    wanted = str(entry_id or "").strip()
    if not wanted:
        return None
    for entry in _read_git_repo_history(repo_id):
        if str(entry.get("id") or "") == wanted:
            return entry
    return None


def is_repo_overview_question(question: str) -> bool:
    """Return True for broad first questions about the repository itself."""
    text = " ".join(str(question or "").casefold().split())
    if not text:
        return False
    phrases = (
        "what is this about",
        "what's this about",
        "what is this repo about",
        "what is this repository about",
        "what is this project about",
        "what is the repo about",
        "what is the repository about",
        "what does this repo do",
        "what does this repository do",
        "what does this project do",
        "what does the repo do",
        "what does the repository do",
        "what does the project do",
        "tell me about this repo",
        "tell me about this repository",
        "tell me about this project",
    )
    if any(phrase in text for phrase in phrases):
        return True
    if "overview" in text and any(
        word in text for word in ("repo", "repository", "project", "this")
    ):
        return True
    if any(word in text for word in ("summarize", "summary")) and any(
        word in text for word in ("repo", "repository", "project", "this")
    ):
        return True
    return False


def build_repo_overview(repo_dir: str | Path) -> str:
    """Build a small, cheap repository overview for the first question."""
    repo_path = Path(repo_dir)
    parts: list[str] = []
    for name in (
        "README.md",
        "README",
        "CLAUDE.md",
        "AGENTS.md",
        "package.json",
        "pyproject.toml",
        "go.mod",
        "Cargo.toml",
        "composer.json",
        "Makefile",
    ):
        path = repo_path / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        parts.append(
            f"--- {name} (excerpt) ---\n"
            f"{text[:GIT_REPO_OVERVIEW_FILE_EXCERPT_CHARS]}"
        )
    try:
        files = _run_git(["ls-files"], timeout=30, cwd=repo_path).splitlines()
    except Exception:
        files = []
    if files:
        parts.append(f"FILES ({len(files)}):")
        parts.extend(files[:GIT_REPO_OVERVIEW_MAX_FILES])
        if len(files) > GIT_REPO_OVERVIEW_MAX_FILES:
            parts.append(
                f"... {len(files) - GIT_REPO_OVERVIEW_MAX_FILES} more files"
            )
        directories = sorted(
            {item.split("/", 1)[0] for item in files if "/" in item}
        )
        if directories:
            parts.append("TOP-LEVEL DIRECTORIES: " + ", ".join(directories))
    return "\n".join(parts).strip()[:GIT_REPO_OVERVIEW_MAX_CHARS]


def write_repo_overview_file(session: ChatState, repo_dir: str | Path) -> Path | None:
    """Save the overview in the session directory for the fast first answer."""
    session_dir = getattr(session, "git_repo_pi_session_dir", "")
    if not session_dir:
        return None
    overview = build_repo_overview(repo_dir)
    if not overview:
        return None
    path = Path(session_dir) / GIT_REPO_OVERVIEW_FILENAME
    try:
        path.write_text(overview + "\n", encoding="utf-8")
    except OSError:
        return None
    session.git_repo_overview_path = str(path)
    return path


def _repo_overview_text(session: ChatState) -> str:
    path = str(getattr(session, "git_repo_overview_path", "") or "")
    if not path:
        session_dir = str(
            getattr(session, "git_repo_pi_session_dir", "") or ""
        )
        if session_dir:
            path = str(Path(session_dir) / GIT_REPO_OVERVIEW_FILENAME)
    if not path:
        return ""
    try:
        return Path(path).read_text(
            encoding="utf-8", errors="replace"
        ).strip()
    except OSError:
        return ""


def _terminate_process(process: subprocess.Popen | None) -> None:
    """Stop a pi subprocess, preferring a graceful Ctrl+C interrupt."""
    if process is None or process.poll() is not None:
        return
    # SIGINT matches the terminal Ctrl+C behaviour: pi aborts the active turn
    # and kills its tool process tree before exiting.
    try:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=3)
        return
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        process.terminate()
        process.wait(timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        try:
            process.kill()
        except OSError:
            pass


def _start_pi_session(repo_id: str) -> tuple[Path, str]:
    """Create a fresh pi session, clearing the previous one immediately.

    The prepared repository overview is kept in the same directory, so only
    pi conversation artifacts are removed here.
    """
    session_dir = GIT_REPO_CACHE_DIR / repo_id / GIT_REPO_PI_SESSION_DIRNAME
    if session_dir.is_dir():
        for pattern in ("*.jsonl", "current_question.txt"):
            for path in session_dir.glob(pattern):
                try:
                    path.unlink()
                except OSError:
                    pass
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir, f"repo_{uuid.uuid4().hex}"


def begin_git_repo_pi_turn(session: ChatState) -> tuple[str, str]:
    """Start a brand-new pi session for the next repository question."""
    target = normalize_git_repo_url(getattr(session, "git_repo_url", ""))
    repo_id = git_repo_id(target)
    with GIT_REPO_LOCK:
        session_dir, session_id = _start_pi_session(repo_id)
        session.git_repo_pi_session_dir = str(session_dir)
        session.git_repo_pi_session_id = session_id
        session.git_repo_pi_process = None
    return session_id, str(session_dir)


def _ensure_pi_agent_config() -> Path:
    """Write the repo-chat pi config with the real model context window.

    A dedicated ``PI_CODING_AGENT_DIR`` keeps this correction scoped to
    ``/learn_git_repo`` and avoids changing the user's global pi setup. pi
    reloads ``models.json`` at startup. Each question uses a fresh pi session,
    so pi's own compaction is disabled; the rolling context file is the only
    thing that carries context between questions.
    """
    models = {
        "providers": {
            "ollama": {
                "api": "openai-completions",
                "apiKey": "ollama",
                "baseUrl": "http://127.0.0.1:11434/v1",
                "models": [
                    {
                        "id": GIT_REPO_PI_MODEL_QWEN4,
                        "name": "Qwen4 35B A3B (Local, repository chat)",
                        "reasoning": True,
                        "thinkingLevelMap": {"off": "none"},
                        "input": ["text", "image"],
                        "contextWindow": GIT_REPO_PI_CONTEXT_WINDOW,
                        "maxTokens": GIT_REPO_PI_MAX_OUTPUT_TOKENS,
                        "compat": {
                            "supportsDeveloperRole": False,
                            "supportsReasoningEffort": True,
                        },
                    },
                    {
                        "id": GIT_REPO_PI_MODEL_35B,
                        "name": "Ornith 1.5 35B (Local, repository chat)",
                        "reasoning": True,
                        "input": ["text", "image"],
                        "contextWindow": GIT_REPO_PI_CONTEXT_WINDOW,
                        "maxTokens": GIT_REPO_PI_MAX_OUTPUT_TOKENS,
                        "compat": {
                            "supportsDeveloperRole": False,
                            "supportsReasoningEffort": False,
                        },
                    },
                    {
                        "id": GIT_REPO_PI_CLOUD_MODEL,
                        "name": "MiMo v2.6 Flash (Ollama Cloud, repository chat)",
                        "reasoning": True,
                        "thinkingLevelMap": {"off": "none"},
                        "input": ["text", "image"],
                        "contextWindow": GIT_REPO_PI_CLOUD_CONTEXT_WINDOW,
                        "maxTokens": GIT_REPO_PI_CLOUD_MAX_OUTPUT_TOKENS,
                        "compat": {
                            "supportsDeveloperRole": False,
                            "supportsReasoningEffort": True,
                        },
                    },
                ],
            }
        }
    }
    settings = {
        "compaction": {
            "enabled": False,
        }
    }
    with GIT_REPO_PI_CONFIG_LOCK:
        GIT_REPO_PI_AGENT_DIR.mkdir(parents=True, exist_ok=True)
        for name, payload in (
            ("models.json", models),
            ("settings.json", settings),
        ):
            path = GIT_REPO_PI_AGENT_DIR / name
            text = json.dumps(payload, indent=2) + "\n"
            try:
                if path.read_text() == text:
                    continue
            except OSError:
                pass
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(text)
            tmp.replace(path)
        # Auto-discovered from <agent dir>/extensions/*.ts. This scoped
        # extension only affects /learn_git_repo pi sessions and prevents a
        # single unbounded shell command from hanging the whole turn.
        extensions_dir = GIT_REPO_PI_AGENT_DIR / "extensions"
        extensions_dir.mkdir(parents=True, exist_ok=True)
        guard_path = extensions_dir / "repo_bash_guard.ts"
        guard_text = f'''// Generated by app/server_parts/learn_git_repo.py.
// Keep repository research commands from hanging forever.
const DEFAULT_BASH_TIMEOUT_SECONDS = {GIT_REPO_BASH_TIMEOUT_SECONDS};
const MAX_BASH_TIMEOUT_SECONDS = {GIT_REPO_BASH_MAX_TIMEOUT_SECONDS};

export default function (pi) {{
  pi.on("tool_call", async (event) => {{
    if (event.toolName !== "bash") return;
    const input = event.input;
    if (!input || typeof input !== "object") return;
    const requested = Number(input.timeout);
    if (!Number.isFinite(requested) || requested <= 0) {{
      input.timeout = DEFAULT_BASH_TIMEOUT_SECONDS;
    }} else if (requested > MAX_BASH_TIMEOUT_SECONDS) {{
      input.timeout = MAX_BASH_TIMEOUT_SECONDS;
    }}
  }});
}}
'''
        try:
            guard_changed = guard_path.read_text() != guard_text
        except OSError:
            guard_changed = True
        if guard_changed:
            tmp = guard_path.with_suffix(guard_path.suffix + ".tmp")
            tmp.write_text(guard_text)
            tmp.replace(guard_path)
    return GIT_REPO_PI_AGENT_DIR


def _pi_message_text(message: dict) -> str:
    """Extract the text blocks from one finalized pi message."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "text":
            continue
        text = part.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "".join(parts)


def _pi_payload_text(payload) -> str:
    """Extract the text content from one pi tool result payload."""
    if isinstance(payload, str):
        return payload
    if not isinstance(payload, dict):
        return ""
    content = payload.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "text":
            continue
        text = part.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "".join(parts)


PI_ACTIVITY_TEXT_LIMIT = 60_000


def _cap_pi_activity_text(text: str) -> str:
    """Keep one activity block bounded so SSE payloads stay manageable."""
    value = str(text or "")
    if len(value) <= PI_ACTIVITY_TEXT_LIMIT:
        return value
    return value[:PI_ACTIVITY_TEXT_LIMIT] + "\n… (truncated)"


def _pi_usage_tokens(message: dict) -> int:
    """Return the total context tokens reported for one assistant message."""
    usage = message.get("usage")
    if not isinstance(usage, dict):
        return 0
    for key in ("totalTokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, (int, float)):
            return int(value)
    input_tokens = usage.get("input", usage.get("inputTokens", 0)) or 0
    output_tokens = usage.get("output", usage.get("outputTokens", 0)) or 0
    try:
        return int(input_tokens) + int(output_tokens)
    except (TypeError, ValueError):
        return 0


def _pi_stderr_detail(lines: list[str]) -> str:
    """Drop harmless startup warnings before showing stderr to the user."""
    kept: list[str] = []
    for line in lines:
        text = line.strip()
        if not text:
            continue
        if text.startswith("Deprecation warning:"):
            continue
        if "registerProvider(" in text:
            continue
        kept.append(text)
    return " ".join(kept[-6:]).strip()


def stream_code9b_cli_answer(
    value: str,
    prompt: str,
    *,
    on_delta: Callable[[str], None] | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[str], None] | None = None,
    on_process: Callable[[subprocess.Popen | None], None] | None = None,
    timeout: int = GIT_REPO_PI_TIMEOUT,
) -> str:
    """Stream one answer from the standalone 9b coding agent.

    ``code9b_cli.py --question`` writes assistant text to stdout and tool
    progress to stderr, so stdout becomes answer deltas and stderr becomes
    status/log lines in the repository modal.
    """
    repo_dir = _repo_dir_for_target(normalize_git_repo_url(value))
    if not repo_dir.is_dir():
        raise RuntimeError(
            "This repository is not available. Run /learn_git_repo again."
        )
    script = SCRIPT_DIR / "code9b_cli.py"
    if not script.is_file():
        raise RuntimeError("code9b_cli.py is missing from the project root")
    prompt = _guarded_question(prompt)
    log = on_log or (lambda _line: None)
    if on_progress is not None:
        on_progress("code9b agent is working…")
    log("[learn_git_repo: answering with code9b_cli.py (ornith-1.5:9b)]")
    process = subprocess.Popen(
        [sys.executable, str(script), "--question", prompt, str(repo_dir)],
        cwd=str(repo_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    if on_process is not None:
        on_process(process)
    stderr_lines: list[str] = []

    def drain_stderr() -> None:
        assert process.stderr is not None
        for raw in process.stderr:
            text = raw.decode("utf-8", "replace").rstrip()
            if not text:
                continue
            stderr_lines.append(text)
            del stderr_lines[:-40]
            log(f"[code9b] {text}")

    stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
    stderr_thread.start()
    answer_parts: list[str] = []
    try:
        assert process.stdout is not None
        while True:
            chunk = os.read(process.stdout.fileno(), 4096)
            if not chunk:
                break
            text = chunk.decode("utf-8", "replace")
            answer_parts.append(text)
            if on_delta is not None:
                on_delta(text)
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _terminate_process(process)
        raise RuntimeError("code9b agent timed out") from exc
    except ClientDisconnected:
        _terminate_process(process)
        raise
    finally:
        stderr_thread.join(timeout=2)
    answer = "".join(answer_parts).strip()
    if returncode != 0:
        detail = "\n".join(stderr_lines[-8:]) or "no error output"
        raise RuntimeError(
            f"code9b agent exited with status {returncode}: {detail}"
        )
    if not answer:
        raise RuntimeError("code9b agent returned an empty answer")
    return answer


def stream_pi_git_repo_answer(
    value: str,
    question: str,
    *,
    on_delta: Callable[[str], None],
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[str], None] | None = None,
    on_activity: Callable[[str, dict], None] | None = None,
    timeout: int = GIT_REPO_PI_TIMEOUT,
    session_id: str = "",
    session_dir: str | Path | None = None,
    on_process: Callable[[subprocess.Popen | None], None] | None = None,
    fast_overview: bool = False,
    model: str = "",
) -> str:
    """Stream a repository answer from the selected model via pi.

    ``model`` must be one of ``GIT_REPO_PI_MODELS``; the default
    qwen4:35b-a3b local model is used when it is empty.

    pi runs inside the local repository or shallow clone and emits
    newline-delimited JSON events. Text deltas are forwarded through
    ``on_delta`` as they arrive. When ``session_id`` and ``session_dir`` are
    supplied, pi writes that one turn into the named session; callers start a
    fresh session for every question. Without them, a one-off ephemeral
    session is used. The final answer text is returned.

    ``on_progress`` receives immediate pi activity messages (thinking previews,
    tool starts/ends, and answer start) so the UI does not wait silently for
    the first answer token.

    ``on_activity`` receives every pi process event needed to reproduce the
    terminal experience: full thinking text, tool arguments, and streamed tool
    output. The callback is called as ``on_activity(kind, payload)`` where kind
    is one of ``status``, ``thinking_start``, ``thinking``, ``thinking_end``,
    ``tool_start``, ``tool_update``, or ``tool_end``. Tool payloads carry a
    stable ``id``, the tool ``name``, and either full ``args`` (start) or an
    output ``text``/``append`` pair (update/end).

    ``fast_overview`` answers a broad first question from the compact
    repository overview written at modal preparation time, without tools and
    with thinking disabled. This avoids the file-exploration pass that made
    "what is this about" slow.
    """
    log = on_log or (lambda _line: None)
    answer_model = normalize_git_repo_model(model)
    target = normalize_git_repo_url(value)
    repo_dir = _repo_dir_for_target(target)
    if not repo_dir.is_dir() or not (repo_dir / ".git").exists():
        raise RuntimeError(
            "This repository is not available. Run /learn_git_repo again."
        )
    prompt = _guarded_question(question)
    no_tools = False
    if fast_overview and session_dir:
        overview_path = Path(session_dir) / GIT_REPO_OVERVIEW_FILENAME
        try:
            overview = overview_path.read_text(
                encoding="utf-8", errors="replace"
            ).strip()
        except OSError:
            overview = ""
        if overview:
            prompt = (
                "<repository_overview>\n"
                f"{overview}\n"
                "</repository_overview>\n\n"
                f"{_guarded_question(question)}\n\n"
                "Answer in at most "
                f"{GIT_REPO_OVERVIEW_ANSWER_WORDS} words using the repository "
                "overview. Do not read any files."
            )
            no_tools = True
            log("[learn_git_repo: using the prepared repository overview]")

    prompt_file_to_remove: Path | None = None
    if session_id and session_dir:
        session_path = Path(session_dir)
        session_path.mkdir(parents=True, exist_ok=True)
        prompt_path = session_path / "current_question.txt"
        session_args = [
            "--session-dir",
            str(session_path),
            "--session-id",
            session_id,
        ]
        log(f"[learn_git_repo: continuing pi session {session_id}]")
    else:
        session_args = ["--no-session"]
        fd, temp_name = tempfile.mkstemp(
            prefix="pi_repo_question_", suffix=".txt"
        )
        os.close(fd)
        prompt_path = Path(temp_name)
        prompt_file_to_remove = prompt_path
    try:
        prompt_path.write_text(prompt, encoding="utf-8")
    except OSError as exc:
        if prompt_file_to_remove is not None:
            prompt_file_to_remove.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not prepare the question for pi: {exc}"
        ) from exc

    command = [
        _pi_executable(),
        "--mode",
        "json",
        *session_args,
        "--thinking",
        GIT_REPO_PI_THINKING,
        "--append-system-prompt",
        GIT_REPO_SYSTEM_PROMPT,
    ]
    if no_tools:
        command.append("--no-tools")
    command.extend(
        [
            "--model",
            answer_model,
            f"@{prompt_path}",
        ]
    )
    env = dict(os.environ)
    env["PI_CODING_AGENT_DIR"] = str(_ensure_pi_agent_config())
    log(f"[learn_git_repo: answering with pi --model {answer_model}]")
    process = subprocess.Popen(
        command,
        cwd=str(repo_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    if on_process is not None:
        on_process(process)

    stderr_lines: list[str] = []
    answer_parts: list[str] = []
    progress_state: dict = {}
    last_assistant_text = ""
    last_usage_tokens = 0
    stop_reason = ""
    process_error = ""
    timed_out = threading.Event()

    def stop_process() -> None:
        _terminate_process(process)

    def drain_stderr() -> None:
        try:
            assert process.stderr is not None
            for line in process.stderr:
                text = line.rstrip()
                if text:
                    stderr_lines.append(text)
        except (OSError, ValueError):
            pass

    def watchdog() -> None:
        timed_out.set()
        stop_process()

    stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
    stderr_thread.start()
    timer = threading.Timer(max(1, int(timeout)), watchdog)
    timer.daemon = True
    timer.start()

    activity_tool_text: dict[str, str] = {}
    thinking_block_id = ""
    thinking_block_seq = 0

    def emit_activity(kind: str, payload: dict) -> None:
        if on_activity is not None:
            on_activity(kind, payload)

    def emit_tool_activity(
        kind: str,
        tool_id: str,
        tool_name: str,
        text: str,
        *,
        is_error: bool = False,
    ) -> None:
        value = _cap_pi_activity_text(text)
        previous = activity_tool_text.get(tool_id, "")
        if value.startswith(previous):
            payload = {
                "id": tool_id,
                "tool": tool_name,
                "text": value[len(previous):],
                "append": True,
            }
        else:
            payload = {
                "id": tool_id,
                "tool": tool_name,
                "text": value,
                "append": False,
            }
        activity_tool_text[tool_id] = value
        if kind == "tool_end":
            payload["isError"] = bool(is_error)
        emit_activity(kind, payload)

    try:
        assert process.stdout is not None
        for line in process.stdout:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                event = json.loads(stripped)
            except (TypeError, ValueError):
                continue
            if not isinstance(event, dict):
                continue
            event_type = event.get("type")
            if event_type == "turn_start":
                emit_activity("status", {"text": "pi turn started"})
            elif event_type == "turn_end":
                emit_activity("status", {"text": "pi turn finished"})
            elif event_type == "message_update":
                update = event.get("assistantMessageEvent")
                if isinstance(update, dict):
                    update_type = update.get("type")
                    if update_type == "thinking_start":
                        thinking_block_seq += 1
                        thinking_block_id = f"thinking-{thinking_block_seq}"
                        emit_activity(
                            "thinking_start", {"id": thinking_block_id}
                        )
                    elif update_type == "thinking_delta":
                        if not thinking_block_id:
                            thinking_block_seq += 1
                            thinking_block_id = (
                                f"thinking-{thinking_block_seq}"
                            )
                            emit_activity(
                                "thinking_start", {"id": thinking_block_id}
                            )
                        emit_activity(
                            "thinking",
                            {
                                "id": thinking_block_id,
                                "text": str(update.get("delta") or ""),
                            },
                        )
                    elif update_type == "thinking_end":
                        if thinking_block_id:
                            emit_activity(
                                "thinking_end", {"id": thinking_block_id}
                            )
                            thinking_block_id = ""
            elif event_type == "tool_execution_start":
                tool_id = str(event.get("toolCallId") or "")
                tool_name = str(event.get("toolName") or "tool")
                activity_tool_text[tool_id] = ""
                emit_activity(
                    "tool_start",
                    {
                        "id": tool_id,
                        "tool": tool_name,
                        "args": event.get("args"),
                    },
                )
            elif event_type == "tool_execution_update":
                tool_id = str(event.get("toolCallId") or "")
                tool_name = str(event.get("toolName") or "tool")
                emit_tool_activity(
                    "tool_update",
                    tool_id,
                    tool_name,
                    _pi_payload_text(event.get("partialResult")),
                )
            elif event_type == "tool_execution_end":
                tool_id = str(event.get("toolCallId") or "")
                tool_name = str(event.get("toolName") or "tool")
                emit_tool_activity(
                    "tool_end",
                    tool_id,
                    tool_name,
                    _pi_payload_text(event.get("result")),
                    is_error=bool(event.get("isError")),
                )
            progress = _pi_progress_message(event, progress_state)
            if progress:
                (on_progress or log)(progress)
            if event_type == "compaction_end":
                compaction_error = event.get("errorMessage")
                if compaction_error:
                    process_error = str(compaction_error)
            if event_type == "message_update":
                update = event.get("assistantMessageEvent")
                if isinstance(update, dict) and update.get("type") == "error":
                    process_error = str(
                        update.get("message") or update.get("error") or ""
                    )
            if event_type == "message_end":
                message = event.get("message")
                if isinstance(message, dict) and message.get("role") == "assistant":
                    stop_reason = str(message.get("stopReason") or "")
                    text = _pi_message_text(message)
                    if text:
                        last_assistant_text = text
                    last_usage_tokens = max(
                        last_usage_tokens, _pi_usage_tokens(message)
                    )
                    if stop_reason == "error":
                        process_error = str(
                            message.get("errorMessage") or ""
                        )
            delta = _pi_text_delta(event)
            if not delta:
                continue
            answer_parts.append(delta)
            on_delta(delta)
        returncode = process.wait()
    except BaseException:
        stop_process()
        raise
    finally:
        timer.cancel()
        stop_process()
        stderr_thread.join(timeout=2)
        if on_process is not None:
            on_process(None)
        if prompt_file_to_remove is not None:
            prompt_file_to_remove.unlink(missing_ok=True)

    answer = "".join(answer_parts).strip()
    if not answer:
        answer = last_assistant_text.strip()
    if timed_out.is_set():
        raise RuntimeError(
            f"pi did not finish within {timeout}s; try a smaller question "
            "or a smaller repository"
        )
    if not answer:
        if stop_reason == "length":
            detail = (
                f" ({last_usage_tokens} tokens)"
                if last_usage_tokens
                else ""
            )
            raise RuntimeError(
                "pi reached the model context limit before answering"
                f"{detail}. Start a new question to use a fresh pi session."
            )
        detail = process_error or _pi_stderr_detail(stderr_lines)
        if detail:
            raise RuntimeError(f"pi did not return an answer: {detail[-800:]}")
        if returncode != 0:
            raise RuntimeError(f"pi exited with status {returncode}")
        raise RuntimeError("pi returned an empty answer")
    return answer


def get_git_repo_context_text(value: str) -> str:
    """Return the context used to answer repository questions."""
    target = normalize_git_repo_url(value)
    repo_id = git_repo_id(target)
    with GIT_REPO_LOCK:
        session = GIT_REPO_STATES.get(repo_id)

    selected_model = (
        str(getattr(session, "git_repo_model", "") or "").strip()
        if session is not None
        else ""
    ) or GIT_REPO_PI_MODEL
    lines = [
        f"Repository: {git_repo_title(target)}",
        f"URL/path: {target}",
        f"Answer model: {selected_model}",
        f"Available models: {', '.join(GIT_REPO_PI_MODELS)}",
        f"Rolling context: {GIT_REPO_ROLLING_CONTEXT_PATH}",
        f"Rolling context pairs: {GIT_REPO_ROLLING_CONTEXT_N}",
        f"Round: {int(getattr(session, 'git_repo_round', 0) or 0) if session else 0}",
        f"Thinking: {GIT_REPO_PI_THINKING}",
        f"System prompt: {GIT_REPO_SYSTEM_PROMPT}",
        "",
    ]
    if session is None:
        lines.append("No repository chat session is open. Ask a question first.")
        return "\n".join(lines)

    session_dir = str(
        getattr(session, "git_repo_pi_session_dir", "") or ""
    )
    session_id = str(
        getattr(session, "git_repo_pi_session_id", "") or ""
    )
    turns = getattr(session, "git_repo_turns", [])
    turns = [turn for turn in turns if isinstance(turn, dict)]

    rolling_pairs = _read_rolling_chat_context(repo_id)
    lines.append("=== FOLLOW-UP CONTEXT (ending 300 words of the last answer) ===")
    tail = _answer_tail(rolling_pairs[-1].get("answer") or "") if rolling_pairs else ""
    lines.append(tail or "(none)")
    lines.append("")
    lines.append("=== QUESTION-ANSWER CACHE ===")
    if not rolling_pairs:
        lines.append("(none)")
    else:
        lines.append(_serialize_rolling_context(rolling_pairs))

    if session_dir:
        lines.extend(
            [
                "",
                "=== CURRENT PI SESSION ===",
                f"Session id: {session_id or '(none)'}",
                f"Session directory: {session_dir}",
            ]
        )
        overview_path = Path(session_dir) / GIT_REPO_OVERVIEW_FILENAME
        if overview_path.is_file():
            try:
                overview = overview_path.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
            except OSError:
                overview = ""
            if overview:
                lines.extend(
                    [
                        "",
                        "=== PREPARED REPOSITORY OVERVIEW ===",
                        overview,
                    ]
                )
        prompt_path = Path(session_dir) / "current_question.txt"
        if prompt_path.is_file():
            try:
                last_prompt = prompt_path.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
            except OSError:
                last_prompt = ""
            if last_prompt:
                lines.extend(
                    ["", "=== LAST PI PROMPT ===", last_prompt]
                )

    return "\n".join(lines)


def preload_git_repo_answer_model(
    on_log: Callable[[str], None] | None = None,
) -> bool:
    """Warm the default repository answer model while the modal opens."""
    log = on_log or (lambda _line: None)
    model = GIT_REPO_PI_MODEL
    with GIT_REPO_ANSWER_PRELOAD_LOCK:
        log(f"[learn_git_repo: warming answer model {model}]")
        try:
            chat.generate_text(
                "Reply with OK",
                model=model,
                temperature=0.0,
                num_predict=4,
                num_ctx=GIT_REPO_PI_CONTEXT_WINDOW,
            )
        except Exception as exc:
            log(f"[learn_git_repo: answer model warmup failed: {exc}]")
            return False
        log(f"[learn_git_repo: answer model {model} is warm]")
        return True


def preload_git_repo_models() -> None:
    """Warm the answer model without blocking the modal."""
    preload_git_repo_answer_model()


def _run_git(
    args: list[str], *, timeout: int, cwd: str | Path | None = None
) -> str:
    """Run git without interactive prompts and return its stripped stdout."""
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "git is not installed or is not on PATH"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"git {args[0] if args else ''} timed out after {timeout}s"
        ) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            f"git {args[0] if args else ''} failed: {detail[-800:]}"
        )
    return result.stdout.strip()


def _ensure_clone(
    url: str,
    repo_dir: Path,
    *,
    refresh: bool,
    log: Callable[[str], None],
) -> None:
    if (repo_dir / ".git").exists() and not refresh:
        log("[learn_git_repo: reusing the cached clone]")
        return
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    log(f"[learn_git_repo: cloning {url} (shallow)]")
    _run_git(
        [
            "clone",
            "--depth",
            "1",
            "--single-branch",
            "--no-tags",
            url,
            str(repo_dir),
        ],
        timeout=GIT_REPO_CLONE_TIMEOUT,
    )


def _repo_commit(repo_dir: Path) -> tuple[str, str]:
    branch = ""
    commit = ""
    try:
        branch = _run_git(
            ["-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            timeout=30,
        )
    except RuntimeError:
        pass
    try:
        commit = _run_git(
            ["-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            timeout=30,
        )
    except RuntimeError:
        pass
    return branch, commit


def _public_git_repo_meta(meta: dict) -> dict:
    keys = (
        "url",
        "title",
        "repo_id",
        "path",
        "branch",
        "commit",
        "local",
        "prepared_at",
    )
    return {key: meta.get(key) for key in keys}


def prepare_git_repo(
    value: str,
    *,
    refresh: bool = False,
    on_log: Callable[[str], None] | None = None,
) -> dict:
    """Prepare a repository for pi chat without indexing its contents.

    Remote repositories are shallow-cloned. Local repositories are used in
    place. No trunks, BM25 rows, or RAG index are generated.
    """
    log = on_log or (lambda _line: None)
    target = normalize_git_repo_url(value)
    local = _local_git_repo_path(target)
    if local is not None:
        repo_dir = local
        log(f"[learn_git_repo: using local repository {repo_dir}]")
    else:
        _repo_id, _root, repo_dir = _remote_repo_paths(target)
        _ensure_clone(target, repo_dir, refresh=refresh, log=log)

    branch, commit = _repo_commit(repo_dir)
    meta = {
        "url": target,
        "title": git_repo_title(target),
        "repo_id": git_repo_id(target),
        "path": str(repo_dir),
        "branch": branch,
        "commit": commit,
        "local": local is not None,
        "prepared_at": time.time(),
    }
    log(
        f"[learn_git_repo: ready — {meta['title']} "
        f"({commit or 'unknown commit'})]"
    )
    return _public_git_repo_meta(meta)


def stop_git_repo_turn(value: str) -> bool:
    """Stop the running pi process and clear its session immediately.

    The modal session itself stays open so the user can ask another question;
    the next question starts a brand-new pi session.
    """
    target = normalize_git_repo_url(value)
    repo_id = git_repo_id(target)
    with GIT_REPO_LOCK:
        session = GIT_REPO_STATES.get(repo_id)
    if session is None:
        return False
    try:
        session.git_repo_cancel_requested = True
    except Exception:
        pass
    _terminate_process(getattr(session, "git_repo_pi_process", None))
    try:
        session.git_repo_pi_process = None
    except Exception:
        pass
    session_dir = str(getattr(session, "git_repo_pi_session_dir", "") or "")
    if session_dir:
        for pattern in ("*.jsonl", "current_question.txt"):
            for path in Path(session_dir).glob(pattern):
                try:
                    path.unlink()
                except OSError:
                    pass
    return True


def get_git_repo_chat_state(value: str) -> ChatState:
    """Return (creating if needed) the isolated chat session for a repository."""
    target = normalize_git_repo_url(value)
    repo_id = git_repo_id(target)
    with GIT_REPO_LOCK:
        session = GIT_REPO_STATES.get(repo_id)
        if session is not None:
            return session
        repo_dir = _repo_dir_for_target(target)
        if not repo_dir.is_dir() or not (repo_dir / ".git").exists():
            if _local_git_repo_path(target) is not None:
                raise RuntimeError(
                    "This local repository is no longer available. Run "
                    "/learn_git_repo again."
                )
            _ensure_clone(
                target,
                repo_dir,
                refresh=False,
                log=lambda _line: None,
            )
        session = ChatState(chunks=[])
        session.git_repo_url = target
        session.git_repo_title = git_repo_title(target)
        session_dir, session_id = _start_pi_session(repo_id)
        session.git_repo_pi_session_dir = str(session_dir)
        session.git_repo_pi_session_id = session_id
        session.git_repo_pi_process = None
        session.git_repo_turns = []
        session.git_repo_overview_path = ""
        session.git_repo_overview_used = False
        # Build a compact overview for the fast "what is this about" answer.
        write_repo_overview_file(session, repo_dir)
        # Warm the local answer model while the user reads the repository
        # information and types the first question.
        threading.Thread(
            target=preload_git_repo_models,
            name="learn-git-repo-model-warmup",
            daemon=True,
        ).start()
        # Repository chat must answer only by running pi inside the repository.
        # It must not inherit the main chat's Online mode or RAG corpus.
        session.use_scoped_corpus_mode()
        GIT_REPO_STATES[repo_id] = session
        return session


def forget_git_repo_chat_state(value: str) -> None:
    """Drop a cached repository chat session and close its pi conversation."""
    try:
        target = normalize_git_repo_url(value)
    except ValueError:
        return
    with GIT_REPO_LOCK:
        session = GIT_REPO_STATES.pop(git_repo_id(target), None)
        if session is None:
            return
        _terminate_process(getattr(session, "git_repo_pi_process", None))
        session_dir = getattr(session, "git_repo_pi_session_dir", "")
        if session_dir:
            shutil.rmtree(session_dir, ignore_errors=True)
