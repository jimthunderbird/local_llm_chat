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
# models.json advertises 262,144 tokens. Without the override, a single long
# repository question can exhaust the runner's context window.
GIT_REPO_PI_AGENT_DIR = GIT_REPO_CACHE_DIR / "pi_agent"
GIT_REPO_PI_CONTEXT_WINDOW = 32_768
GIT_REPO_PI_MAX_OUTPUT_TOKENS = 8_192
GIT_REPO_PI_CONFIG_LOCK = threading.Lock()

# /learn_git_repo starts a brand-new pi session for every question and clears
# the previous one immediately, so pi never carries a long conversation. A
# small local model instead rewrites each follow-up into a standalone question
# using the in-memory turn history, and that rewritten question is what pi
# receives. No context compaction is performed.
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


GIT_REPO_REWRITE_MODEL = os.environ.get(
    "OLLAMA_GIT_REPO_REWRITE_MODEL",
    os.environ.get("OLLAMA_GIT_REPO_COMPACT_MODEL", "qwen3:1.7b"),
)
GIT_REPO_REWRITE_MAX_INPUT_CHARS = _env_int(
    "OLLAMA_GIT_REPO_REWRITE_MAX_INPUT_CHARS", 12_000
)
GIT_REPO_REWRITE_NUM_CTX = _env_int(
    "OLLAMA_GIT_REPO_REWRITE_NUM_CTX", 8_192
)
GIT_REPO_REWRITE_NUM_PREDICT = _env_int(
    "OLLAMA_GIT_REPO_REWRITE_NUM_PREDICT", 256
)
GIT_REPO_REWRITE_HISTORY_TURNS = 6
GIT_REPO_REWRITE_MAX_ANSWER_CHARS = 1_500
GIT_REPO_REWRITE_LOCK = threading.RLock()
GIT_REPO_REWRITE_PRELOAD_LOCK = threading.Lock()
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


def _truncate_text(text: str, limit: int) -> str:
    value = str(text or "").strip()
    if limit <= 0 or len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."


def _answer_excerpt_for_rewrite(text: str, limit: int) -> str:
    """Keep both ends of an answer so a trailing offer is not truncated."""
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    head = max(1, int(limit * 0.6))
    tail = max(1, limit - head)
    return value[:head].rstrip() + "\n...\n" + value[-tail:].lstrip()


_AFFIRMATIVE_REPLY_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|ok|okay|k|please|please do|do it|go ahead|go for it|"
    r"sounds good|absolutely|definitely|certainly|of course|correct|right|agreed|"
    r"let's do it|yes please|yes, please|yes do it|yes, do it|yes go ahead|"
    r"yes, go ahead)[.!]*$",
    re.I,
)


def _is_affirmative_reply(question: str) -> bool:
    """Return True for a short agreement such as "yes" or "go ahead"."""
    text = " ".join(str(question or "").split()).strip()
    return bool(text) and bool(_AFFIRMATIVE_REPLY_RE.match(text))


def _latest_pending_followup(turns: list[dict]) -> str:
    """Return a follow-up question from the immediately previous answer only.

    A short "yes" refers to what the user just read, so older turns are not
    searched. The question must come from that answer's pure assistant text,
    not from other conversation context.
    """
    recent = [turn for turn in turns if isinstance(turn, dict)]
    if not recent:
        return ""
    answer = str(recent[-1].get("answer") or "").strip()
    if not answer:
        return ""
    candidates: list[str] = []
    for line in answer.splitlines():
        line = re.sub(r"^\s*(?:[-*+>]|\d+[.)])\s*", "", line).strip()
        line = re.sub(r"[*_`]+", "", line).strip()
        if not line:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            candidate = " ".join(sentence.split())
            if candidate.endswith("?") and len(candidate) > 3:
                candidates.append(candidate)
    return candidates[-1] if candidates else ""


def _followup_to_request(pending: str) -> str:
    """Turn an assistant's offer/question into a standalone request."""
    text = str(pending or "").strip().rstrip("?").strip()
    lowered = text.casefold()
    for prefix in (
        "would you like me to ",
        "would you like to ",
        "do you want me to ",
        "do you want to ",
        "should i ",
        "shall i ",
        "can i ",
        "may i ",
    ):
        if lowered.startswith(prefix):
            rest = text[len(prefix):].strip()
            if rest:
                return "Please " + rest
    return "Please proceed with this follow-up: " + text


def _repo_history_for_rewrite(turns: list[dict]) -> str:
    """Format the recent repository turns for the rewrite model."""
    recent = [turn for turn in turns if isinstance(turn, dict)]
    recent = recent[-max(1, GIT_REPO_REWRITE_HISTORY_TURNS):]
    blocks: list[str] = []
    for turn in recent:
        question = str(turn.get("question") or "").strip()
        rewritten = str(turn.get("rewritten_question") or "").strip()
        answer = _answer_excerpt_for_rewrite(
            turn.get("answer") or "", GIT_REPO_REWRITE_MAX_ANSWER_CHARS
        )
        if not question and not answer:
            continue
        lines = [f"User: {question or '(none)'}"]
        if rewritten and rewritten != question:
            lines.append(f"Standalone question sent to pi: {rewritten}")
        if answer:
            lines.append(f"Assistant: {answer}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _clean_rewritten_question(text: str, fallback: str) -> str:
    """Normalize the rewrite model's output into one question."""
    value = str(text or "").strip()
    # qwen sometimes wraps the result in quotes or adds a short preamble.
    value = re.sub(r"^(?:rewritten question|standalone question)\s*:\s*", "", value, flags=re.I)
    value = value.strip().strip("`").strip()
    if len(value) >= 2 and value[0] in {"'", '"'} and value[-1] == value[0]:
        value = value[1:-1].strip()
    value = " ".join(value.split())
    if not value or len(value) > GIT_REPO_PI_MAX_QUESTION_CHARS:
        return fallback
    return value


def rewrite_repo_question(
    question: str,
    turns: list[dict],
    *,
    repo_title: str = "",
    on_log: Callable[[str], None] | None = None,
) -> str:
    """Rewrite a follow-up into a standalone question for a new pi session.

    Every repository question runs in a fresh pi session, so references such
    as "it", "that file", or "the previous answer" have to be resolved before
    pi sees the question. The small rewrite model only rewrites; it never
    answers. If there is no prior context or the model fails, the original
    question is used unchanged.
    """
    log = on_log or (lambda _line: None)
    prompt = _guarded_question(question)
    history = _repo_history_for_rewrite(turns)
    if not history:
        return prompt

    # "yes"/"sure" only makes sense against the follow-up question the
    # assistant asked at the end of its previous answer. Resolve that pending
    # question before asking the rewrite model to phrase a standalone request.
    pending_followup = ""
    if _is_affirmative_reply(prompt):
        pending_followup = _latest_pending_followup(turns)
    affirmative_context = ""
    if pending_followup:
        affirmative_context = f"""
<affirmative_context>
The latest user message is a short affirmative reply. It refers to this pending
follow-up question from the previous assistant turn:
{pending_followup}
Rewrite the user's agreement into the standalone request it implies. For
example, "yes" against "Would you like me to inspect the tests?" becomes
"Inspect the tests."
</affirmative_context>
"""

    rewrite_prompt = f"""You rewrite the latest question in an ongoing repository chat into a
standalone question. Use the previous turns only to resolve pronouns, implied
references, and missing nouns. Do not answer the question. Keep the user's
intent and language unchanged. If the latest question is already standalone,
return it unchanged.

Return only the rewritten question, with no preamble, quotes, or commentary.

<repository>
{repo_title or "(unnamed repository)"}
</repository>

<conversation>
{history}
</conversation>
{affirmative_context}
<latest_question>
{prompt}
</latest_question>"""
    if len(rewrite_prompt) > GIT_REPO_REWRITE_MAX_INPUT_CHARS:
        rewrite_prompt = rewrite_prompt[-GIT_REPO_REWRITE_MAX_INPUT_CHARS:]
    with GIT_REPO_REWRITE_LOCK:
        try:
            rewritten = chat.generate_text(
                rewrite_prompt,
                model=GIT_REPO_REWRITE_MODEL,
                temperature=0.1,
                num_predict=GIT_REPO_REWRITE_NUM_PREDICT,
                num_ctx=GIT_REPO_REWRITE_NUM_CTX,
            )
        except Exception as exc:
            log(f"[learn_git_repo: question rewrite failed: {exc}]")
            if pending_followup:
                return _clean_rewritten_question(
                    _followup_to_request(pending_followup), prompt
                )
            return prompt
    rewritten = _clean_rewritten_question(rewritten, prompt)
    # If the tiny model kept the bare agreement, fall back to the pending
    # assistant question instead of sending "yes" to a fresh pi session.
    if pending_followup and (
        _is_affirmative_reply(rewritten)
        or rewritten.strip().casefold() == prompt.strip().casefold()
    ):
        rewritten = _clean_rewritten_question(
            _followup_to_request(pending_followup), prompt
        )
    if rewritten != prompt:
        log(f"[learn_git_repo: rewritten question: {rewritten}]")
    return rewritten


def record_git_repo_turn(
    session: ChatState,
    question: str,
    rewritten_question: str,
    answer: str,
) -> None:
    """Remember one completed turn for the next standalone rewrite."""
    turns = getattr(session, "git_repo_turns", None)
    if not isinstance(turns, list):
        turns = []
        session.git_repo_turns = turns
    turns.append(
        {
            "question": str(question or "").strip(),
            "rewritten_question": str(rewritten_question or "").strip(),
            "answer": str(answer or "").strip(),
        }
    )
    # Keep the in-memory history bounded; pi sessions are fresh anyway and the
    # rewrite model only needs the most recent turns.
    if len(turns) > max(1, GIT_REPO_REWRITE_HISTORY_TURNS * 2):
        del turns[: len(turns) - GIT_REPO_REWRITE_HISTORY_TURNS * 2]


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
    so pi's own compaction is disabled; the external rewrite step is the only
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
    supplied, pi writes that one turn into the named session; callers start a
    fresh session for every question. Without them, a one-off ephemeral
    session is used. The final answer text is returned.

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
    """Return the context used to rewrite and answer repository questions."""
    target = normalize_git_repo_url(value)
    repo_id = git_repo_id(target)
    with GIT_REPO_LOCK:
        session = GIT_REPO_STATES.get(repo_id)

    lines = [
        f"Repository: {git_repo_title(target)}",
        f"URL/path: {target}",
        f"Answer model: {GIT_REPO_PI_MODEL}",
        f"Rewrite model: {GIT_REPO_REWRITE_MODEL}",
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

    lines.append("=== CONVERSATION HISTORY (used to rewrite questions) ===")
    if not turns:
        lines.append("(none)")
    else:
        for index, turn in enumerate(turns, 1):
            lines.extend(
                [
                    f"--- Turn {index} ---",
                    f"User: {str(turn.get('question') or '').strip()}",
                    "Rewritten question sent to pi: "
                    + str(turn.get("rewritten_question") or "").strip(),
                    "Assistant: "
                    + _truncate_text(
                        turn.get("answer") or "",
                        GIT_REPO_REWRITE_MAX_ANSWER_CHARS,
                    ),
                ]
            )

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
    """Warm the rewrite and answer models without blocking the modal."""
    preload_git_repo_rewrite_model()
    preload_git_repo_answer_model()


def preload_git_repo_rewrite_model(
    on_log: Callable[[str], None] | None = None,
) -> bool:
    """Warm the small rewrite model so the first follow-up is not delayed."""
    log = on_log or (lambda _line: None)
    model = GIT_REPO_REWRITE_MODEL
    with GIT_REPO_REWRITE_PRELOAD_LOCK:
        log(f"[learn_git_repo: warming rewrite model {model}]")
        try:
            chat.generate_text(
                "Reply with OK",
                model=model,
                temperature=0.0,
                num_predict=4,
                num_ctx=GIT_REPO_REWRITE_NUM_CTX,
            )
        except Exception as exc:
            log(f"[learn_git_repo: rewrite model warmup failed: {exc}]")
            return False
        log(f"[learn_git_repo: rewrite model {model} is warm]")
        return True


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
        session.git_repo_turns = []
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
        _terminate_process(getattr(session, "git_repo_pi_process", None))
        session_dir = getattr(session, "git_repo_pi_session_dir", "")
        if session_dir:
            shutil.rmtree(session_dir, ignore_errors=True)
