"""Learn a git repository and answer questions with the pi agent.

``/learn_git_repo <url-or-path>`` keeps a shallow clone of a remote repository
under ``.chat/git_repos`` (a local repository is used in place) and opens a
dedicated chat modal. Questions are answered only by running
``pi --model ornith-1.5:35b`` with the repository as its working
directory, so the agent reads the repository files directly. No trunks, BM25
index, or RAG pipeline are created for repository chats.
"""

from __future__ import annotations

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
GIT_REPO_PI_MODEL = "ornith-1.5:35b"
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
# context window is respected. The local Ollama runner serves
# ornith-1.5:35b with a 32,768-token context, while the user's global
# models.json advertises 262,144 tokens. Without the override, pi never
# compacts and the model can fail once the runner's context is exhausted.
GIT_REPO_PI_AGENT_DIR = GIT_REPO_CACHE_DIR / "pi_agent"
GIT_REPO_PI_CONTEXT_WINDOW = 32_768
GIT_REPO_PI_MAX_OUTPUT_TOKENS = 8_192
GIT_REPO_PI_COMPACTION_RESERVE_TOKENS = 12_288
GIT_REPO_PI_COMPACTION_KEEP_RECENT_TOKENS = 10_000
GIT_REPO_PI_CONFIG_LOCK = threading.Lock()

# /learn_git_repo keeps its own conversation context bounded. After every
# answer the pi session is checkpointed into a summary of at most 512 words;
# the next question continues the same pi session from that summary.  The
# checkpoint uses a small local model so it does not compete with the large
# repository answer model.
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


GIT_REPO_COMPACT_MODEL = os.environ.get(
    "OLLAMA_GIT_REPO_COMPACT_MODEL", "qwen3:1.7b"
)
GIT_REPO_COMPACT_MAX_WORDS = 512
GIT_REPO_COMPACT_MIN_WORDS = 200
GIT_REPO_COMPACT_TARGET_WORDS = 320
GIT_REPO_COMPACT_MAX_INPUT_CHARS = _env_int(
    "OLLAMA_GIT_REPO_COMPACT_MAX_INPUT_CHARS", 12_000
)
GIT_REPO_COMPACT_NUM_CTX = _env_int(
    "OLLAMA_GIT_REPO_COMPACT_NUM_CTX", 8_192
)
GIT_REPO_COMPACT_NUM_PREDICT = _env_int(
    "OLLAMA_GIT_REPO_COMPACT_NUM_PREDICT", 512
)
GIT_REPO_COMPACT_LOCK = threading.RLock()
GIT_REPO_COMPACT_PRELOAD_LOCK = threading.Lock()
GIT_REPO_ANSWER_PRELOAD_LOCK = threading.Lock()

# Repository chat is research-only. The restriction is supplied as a pi
# system prompt for every turn instead of being prepended to each question.
GIT_REPO_SYSTEM_PROMPT = (
    "for the following conversation, please do a research only, do not invoke "
    "any code modification process"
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


def _terminate_process(process: subprocess.Popen | None) -> None:
    """Stop a pi subprocess if it is still running."""
    if process is None or process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        try:
            process.kill()
        except OSError:
            pass


def _start_pi_session(repo_id: str) -> tuple[Path, str]:
    """Create a fresh pi session directory and id for one modal."""
    session_dir = GIT_REPO_CACHE_DIR / repo_id / GIT_REPO_PI_SESSION_DIRNAME
    shutil.rmtree(session_dir, ignore_errors=True)
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir, f"repo_{uuid.uuid4().hex}"


def _ensure_pi_agent_config() -> Path:
    """Write the repo-chat pi config with the real model context window.

    A dedicated ``PI_CODING_AGENT_DIR`` keeps this correction scoped to
    ``/learn_git_repo`` and avoids changing the user's global pi setup. pi
    reloads ``models.json`` at startup, and compaction is enabled with enough
    reserve that a long repository conversation is summarized before the
    Ollama runner's 32k context is exhausted.
    """
    models = {
        "providers": {
            "ollama": {
                "api": "openai-completions",
                "apiKey": "ollama",
                "baseUrl": "http://127.0.0.1:11434/v1",
                "models": [
                    {
                        "id": GIT_REPO_PI_MODEL,
                        "name": "Ornith 1.5 35B (Local, repository chat)",
                        "reasoning": True,
                        "input": ["text", "image"],
                        "contextWindow": GIT_REPO_PI_CONTEXT_WINDOW,
                        "maxTokens": GIT_REPO_PI_MAX_OUTPUT_TOKENS,
                        "compat": {
                            "supportsDeveloperRole": False,
                            "supportsReasoningEffort": False,
                        },
                    }
                ],
            }
        }
    }
    settings = {
        "compaction": {
            "enabled": True,
            "reserveTokens": GIT_REPO_PI_COMPACTION_RESERVE_TOKENS,
            "keepRecentTokens": GIT_REPO_PI_COMPACTION_KEEP_RECENT_TOKENS,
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


def stream_pi_git_repo_answer(
    value: str,
    question: str,
    *,
    on_delta: Callable[[str], None],
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[str], None] | None = None,
    timeout: int = GIT_REPO_PI_TIMEOUT,
    session_id: str = "",
    session_dir: str | Path | None = None,
    on_process: Callable[[subprocess.Popen | None], None] | None = None,
    fast_overview: bool = False,
) -> str:
    """Stream a repository answer from ``pi --model ornith-1.5:35b``.

    pi runs inside the local repository or shallow clone and emits
    newline-delimited JSON events. Text deltas are forwarded through
    ``on_delta`` as they arrive. When ``session_id`` and ``session_dir`` are
    supplied, every question continues the same pi conversation; otherwise a
    one-off ephemeral session is used. The final answer text is returned.

    ``on_progress`` receives immediate pi activity messages (thinking previews,
    tool starts/ends, and answer start) so the UI does not wait silently for
    the first answer token.

    ``fast_overview`` answers a broad first question from the compact
    repository overview written at modal preparation time, without tools and
    with thinking disabled. This avoids the file-exploration pass that made
    "what is this about" slow.
    """
    log = on_log or (lambda _line: None)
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
            GIT_REPO_PI_MODEL,
            f"@{prompt_path}",
        ]
    )
    env = dict(os.environ)
    env["PI_CODING_AGENT_DIR"] = str(_ensure_pi_agent_config())
    log(f"[learn_git_repo: answering with pi --model {GIT_REPO_PI_MODEL}]")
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
            progress = _pi_progress_message(event, progress_state)
            if progress:
                (on_progress or log)(progress)
            if event.get("type") == "compaction_end":
                compaction_error = event.get("errorMessage")
                if compaction_error:
                    process_error = str(compaction_error)
            if event.get("type") == "message_update":
                update = event.get("assistantMessageEvent")
                if isinstance(update, dict) and update.get("type") == "error":
                    process_error = str(
                        update.get("message") or update.get("error") or ""
                    )
            if event.get("type") == "message_end":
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
                f"{detail}. The next question will be answered after the "
                "repository session is compacted."
            )
        detail = process_error or _pi_stderr_detail(stderr_lines)
        if detail:
            raise RuntimeError(f"pi did not return an answer: {detail[-800:]}")
        if returncode != 0:
            raise RuntimeError(f"pi exited with status {returncode}")
        raise RuntimeError("pi returned an empty answer")
    return answer


def _git_repo_session_file(session_dir: str | Path, session_id: str) -> Path | None:
    """Return the JSONL file that stores one repository pi session."""
    directory = Path(session_dir)
    if not directory.is_dir():
        return None
    pattern = f"*_{session_id}.jsonl" if session_id else "*.jsonl"
    matches = sorted(directory.glob(pattern))
    return matches[-1] if matches else None


def _read_session_entries(path: Path) -> list[dict]:
    entries: list[dict] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                try:
                    entry = json.loads(text)
                except (TypeError, ValueError):
                    continue
                if isinstance(entry, dict):
                    entries.append(entry)
    except OSError:
        return []
    return entries


def _session_message_text(message: dict) -> str:
    """Extract readable text from one pi session message."""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        elif part.get("type") == "toolCall":
            name = str(part.get("name") or "")
            if name:
                parts.append(f"[used tool {name}]")
    return "\n".join(parts).strip()


def _repo_session_conversation(entries: list[dict]) -> tuple[str, str]:
    """Return the previous checkpoint plus messages added since it."""
    compaction_index = -1
    for index in range(len(entries) - 1, -1, -1):
        if entries[index].get("type") == "compaction":
            compaction_index = index
            break
    previous_summary = ""
    if compaction_index >= 0:
        previous_summary = str(
            entries[compaction_index].get("summary") or ""
        ).strip()

    turns: list[str] = []
    for entry in entries[compaction_index + 1:]:
        if entry.get("type") != "message":
            continue
        message = entry.get("message")
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role not in {"user", "assistant"}:
            continue
        text = _session_message_text(message)
        if not text:
            continue
        turns.append(f"{role.title()}: {text}")
    return previous_summary, "\n\n".join(turns)


def get_git_repo_context_text(value: str) -> str:
    """Return the raw conversation context currently used for one repository."""
    target = normalize_git_repo_url(value)
    repo_id = git_repo_id(target)
    session = None
    with GIT_REPO_LOCK:
        session = GIT_REPO_STATES.get(repo_id)
    session_dir = ""
    session_id = ""
    if session is not None:
        session_dir = str(
            getattr(session, "git_repo_pi_session_dir", "") or ""
        )
        session_id = str(
            getattr(session, "git_repo_pi_session_id", "") or ""
        )
        wait_for_git_repo_compaction(session, timeout=30)

    path: Path | None = None
    if session_dir:
        path = _git_repo_session_file(session_dir, session_id)
    if path is None:
        session_root = (
            GIT_REPO_CACHE_DIR / repo_id / GIT_REPO_PI_SESSION_DIRNAME
        )
        try:
            matches = sorted(
                session_root.glob("*.jsonl"),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            matches = []
        path = matches[0] if matches else None

    lines = [
        f"Repository: {git_repo_title(target)}",
        f"URL/path: {target}",
        f"Answer model: {GIT_REPO_PI_MODEL}",
        f"Thinking: {GIT_REPO_PI_THINKING}",
        f"System prompt: {GIT_REPO_SYSTEM_PROMPT}",
        "",
    ]
    if path is None:
        lines.append("No pi session context yet. Ask a question first.")
        return "\n".join(lines)

    entries = _read_session_entries(path)
    previous_summary, turns = _repo_session_conversation(entries)
    lines.extend(
        [
            "=== CHECKPOINT (previous summary) ===",
            previous_summary or "(none)",
            "",
            "=== TURNS SINCE CHECKPOINT ===",
            turns or "(none)",
        ]
    )

    if session_dir:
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


def _limit_summary_words(text: str, max_words: int = GIT_REPO_COMPACT_MAX_WORDS) -> str:
    """Enforce the compact checkpoint's hard word limit."""
    words = str(text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    if max_words <= 1:
        return "..."
    # Reserve one word so the ellipsis does not push the checkpoint over the
    # configured maximum.
    return " ".join(words[: max_words - 1]).rstrip() + " ..."


def _fallback_repo_summary(previous_summary: str, turns: str) -> str:
    """Deterministic checkpoint used when the summary model fails."""
    parts = []
    if previous_summary:
        parts.append(previous_summary)
    if turns:
        parts.append(turns)
    return _limit_summary_words("\n\n".join(parts))


def _summarize_repo_conversation(previous_summary: str, turns: str) -> str:
    """Update the repository chat checkpoint with the local helper model."""
    if not previous_summary and not turns:
        return ""
    if len(turns) > GIT_REPO_COMPACT_MAX_INPUT_CHARS:
        turns = turns[-GIT_REPO_COMPACT_MAX_INPUT_CHARS:]
    prompt = f"""You are a conversation checkpoint summarizer. Summarize the
repository chat below. Do not answer the user's questions and do not say that
information is missing.

Return only bullet points, with no preamble, headings, or commentary.
Write a detailed checkpoint of {GIT_REPO_COMPACT_MIN_WORDS} to
{GIT_REPO_COMPACT_TARGET_WORDS} words; do not write fewer than
{GIT_REPO_COMPACT_MIN_WORDS} words. Preserve:
- the user's goals and questions
- the repository files, functions, architecture, and facts that were discussed
- the answers and any follow-up context needed for the next question
- important details from the previous checkpoint

<previous_checkpoint>
{previous_summary or "(none)"}
</previous_checkpoint>

<new_turns>
{turns or "(none)"}
</new_turns>"""
    try:
        summary = chat.generate_text(
            prompt,
            model=GIT_REPO_COMPACT_MODEL,
            temperature=0.1,
            num_predict=GIT_REPO_COMPACT_NUM_PREDICT,
            num_ctx=GIT_REPO_COMPACT_NUM_CTX,
            stop=["</checkpoint>"],
        )
    except Exception:
        summary = ""
    summary = str(summary or "").strip()
    if not summary:
        return _fallback_repo_summary(previous_summary, turns)
    return _limit_summary_words(summary)


def _append_repo_compaction(
    path: Path, summary: str, tokens_before: int
) -> bool:
    """Append a checkpoint-only compaction entry to the pi session file."""
    entries = _read_session_entries(path)
    if not entries:
        return False
    if entries[-1].get("type") == "compaction":
        return False
    last_id = str(entries[-1].get("id") or "")
    if not last_id:
        return False

    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    marker_id = uuid.uuid4().hex[:8]
    compaction_id = uuid.uuid4().hex[:8]
    marker = {
        "type": "custom",
        "id": marker_id,
        "parentId": last_id,
        "timestamp": timestamp,
        "customType": "learn_git_repo_compact_marker",
        "data": {},
    }
    compaction = {
        "type": "compaction",
        "id": compaction_id,
        "parentId": marker_id,
        "timestamp": timestamp,
        "summary": summary,
        "firstKeptEntryId": marker_id,
        "tokensBefore": max(1, int(tokens_before)),
        "fromHook": True,
        "details": {"readFiles": [], "modifiedFiles": []},
    }
    try:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(marker, separators=(",", ":")) + "\n")
            handle.write(json.dumps(compaction, separators=(",", ":")) + "\n")
    except OSError:
        return False
    return True


def compact_git_repo_context(
    session_dir: str | Path,
    session_id: str,
    *,
    on_log: Callable[[str], None] | None = None,
) -> bool:
    """Checkpoint a repository conversation to at most 512 words.

    pi's session file is updated with a compaction entry whose summary becomes
    the context for the next question. A non-message marker is used as the
    ``firstKeptEntryId`` so the next turn starts from the summary alone instead
    of replaying the previous answer verbatim.
    """
    log = on_log or (lambda _line: None)
    with GIT_REPO_COMPACT_LOCK:
        path = _git_repo_session_file(session_dir, session_id)
        if path is None:
            log("[learn_git_repo: no pi session file to compact]")
            return False
        entries = _read_session_entries(path)
        previous_summary, turns = _repo_session_conversation(entries)
        if not previous_summary and not turns:
            return False
        log("[learn_git_repo: compacting the conversation context]")
        summary = _summarize_repo_conversation(previous_summary, turns)
        if not summary:
            log("[learn_git_repo: context compaction produced no summary]")
            return False
        tokens_before = max(1, len(previous_summary) + len(turns)) // 4
        if not _append_repo_compaction(path, summary, tokens_before):
            log("[learn_git_repo: could not write the compacted context]")
            return False
        words = len(summary.split())
        log(f"[learn_git_repo: context compacted to {words} word(s)]")
        return True


def preload_git_repo_answer_model(
    on_log: Callable[[str], None] | None = None,
) -> bool:
    """Warm the large repository answer model while the modal opens."""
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
    """Warm the checkpoint and answer models without blocking the modal."""
    preload_git_repo_compaction_model()
    preload_git_repo_answer_model()


def preload_git_repo_compaction_model(
    on_log: Callable[[str], None] | None = None,
) -> bool:
    """Warm the small checkpoint model so the first answer is not delayed."""
    log = on_log or (lambda _line: None)
    model = GIT_REPO_COMPACT_MODEL
    with GIT_REPO_COMPACT_PRELOAD_LOCK:
        log(f"[learn_git_repo: warming checkpoint model {model}]")
        try:
            chat.generate_text(
                "Reply with OK",
                model=model,
                temperature=0.0,
                num_predict=4,
                num_ctx=GIT_REPO_COMPACT_NUM_CTX,
            )
        except Exception as exc:
            log(f"[learn_git_repo: checkpoint model warmup failed: {exc}]")
            return False
        log(f"[learn_git_repo: checkpoint model {model} is warm]")
        return True


def wait_for_git_repo_compaction(
    session: ChatState, timeout: float | None = None
) -> bool:
    """Wait until the background checkpoint for ``session`` is finished."""
    event = getattr(session, "git_repo_compaction_event", None)
    if event is None:
        return True
    return bool(event.wait(timeout))


def start_git_repo_context_compaction(
    session: ChatState,
    *,
    on_log: Callable[[str], None] | None = None,
) -> threading.Event:
    """Run the 512-word checkpoint in the background for one answer.

    The next question calls :func:`wait_for_git_repo_compaction` before it
    starts pi, so a checkpoint is never lost and the session file is not read
    while it is being rewritten.
    """
    event = threading.Event()
    session.git_repo_compaction_event = event
    session_dir = getattr(session, "git_repo_pi_session_dir", "")
    session_id = getattr(session, "git_repo_pi_session_id", "")

    def run() -> None:
        try:
            compact_git_repo_context(
                session_dir,
                session_id,
                on_log=on_log,
            )
        except Exception as exc:
            log = on_log or (lambda _line: None)
            log(f"[learn_git_repo: background compaction failed: {exc}]")
        finally:
            if getattr(session, "git_repo_compaction_event", None) is event:
                session.git_repo_compaction_event = None
            event.set()

    thread = threading.Thread(
        target=run,
        name="learn-git-repo-compaction",
        daemon=True,
    )
    session.git_repo_compaction_thread = thread
    try:
        thread.start()
    except Exception:
        session.git_repo_compaction_event = None
        event.set()
        raise
    return event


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
        session.git_repo_compaction_event = None
        session.git_repo_compaction_thread = None
        session.git_repo_overview_path = ""
        session.git_repo_overview_used = False
        # Build a compact overview for the fast "what is this about" answer.
        write_repo_overview_file(session, repo_dir)
        # Warm both local models while the user reads the repository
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
        # Do not delete the session directory while a background checkpoint is
        # still appending to its JSONL file.
        wait_for_git_repo_compaction(session, timeout=30)
        _terminate_process(getattr(session, "git_repo_pi_process", None))
        session_dir = getattr(session, "git_repo_pi_session_dir", "")
        if session_dir:
            shutil.rmtree(session_dir, ignore_errors=True)
