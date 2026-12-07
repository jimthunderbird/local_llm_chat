"""Learn a git repository and answer questions with the pi agent.

``/learn_git_repo <url-or-path>`` keeps a shallow clone of a remote repository
under ``.chat/git_repos`` (a local repository is used in place) and opens a
dedicated chat modal. Questions are answered by running
``pi --model ornith-1.5:35b`` with the repository as its working directory, so
the agent reads the repository files directly. No trunks, BM25 index, or RAG
pipeline are created for repository chats.

Each repository also gets a code-review graph built by
`code-review-graph <https://github.com/tirth8205/code-review-graph>`__ under
``.chat/git_repos/<repo_id>/graph``. The graph is queried before every question
and its matching symbols, files, and architecture overview are added to the pi
prompt so the agent can read only the parts of the repository that matter.
"""

from __future__ import annotations

from .core import *
from .state import ChatState

GIT_REPO_CACHE_DIR = SCRIPT_DIR / ".chat" / "git_repos"
GIT_REPO_STATES: dict[str, ChatState] = {}
GIT_REPO_LOCK = threading.RLock()

GIT_REPO_CLONE_TIMEOUT = 300
GIT_REPO_PI_MODEL = "ornith-1.5:35b"
GIT_REPO_PI_TIMEOUT = 900
GIT_REPO_PI_MAX_QUESTION_CHARS = 20_000

# The code-review graph lives next to each repository's shallow clone. It is
# always kept in CRG_DATA_DIR (graph.db plus artefacts) so a local repository
# is never polluted with .code-review-graph/ files.
GIT_REPO_GRAPH_BUILD_TIMEOUT = 1800
GIT_REPO_GRAPH_UPDATE_TIMEOUT = 600
GIT_REPO_GRAPH_QUERY_TIMEOUT = 90
GIT_REPO_GRAPH_SEARCH_LIMIT = 8
GIT_REPO_GRAPH_MAX_CONTEXT_CHARS = 6_000
GIT_REPO_GRAPH_LOCK = threading.RLock()
GIT_REPO_GRAPH_ERRORS: dict[str, str] = {}

# Every repository question is forced into research mode. The repository may
# be someone else's working tree, so the agent must explain it rather than
# editing files.
GIT_REPO_QUESTION_GUARDRAIL = (
    "research only, do not have any code modification: "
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


def _crg_executable() -> str | None:
    """Return the code-review-graph CLI path, or None when it is not installed."""
    found = shutil.which("code-review-graph")
    if found:
        return found
    uv_tools = Path.home() / ".local" / "share" / "uv" / "tools"
    for candidate in (
        Path.home() / ".local" / "bin" / "code-review-graph",
        "/opt/homebrew/bin/code-review-graph",
        "/usr/local/bin/code-review-graph",
        uv_tools / "code-review-graph" / "bin" / "code-review-graph",
    ):
        if Path(candidate).is_file():
            return str(candidate)
    return None


def git_repo_graph_dir(value: str) -> Path:
    """Return the code-review graph directory for a normalized repository."""
    return GIT_REPO_CACHE_DIR / git_repo_id(value) / "graph"


def _crg_env(graph_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["CRG_DATA_DIR"] = str(graph_dir)
    env.setdefault("NO_COLOR", "1")
    return env


def _run_crg(
    args: list[str],
    *,
    cwd: Path,
    graph_dir: Path,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    """Run one code-review-graph command against this repository's graph."""
    executable = _crg_executable()
    if executable is None:
        raise RuntimeError(
            "code-review-graph is not installed; run "
            "`uv tool install code-review-graph` to enable graph-assisted "
            "repository answers"
        )
    graph_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [executable, *args],
        cwd=str(cwd),
        env=_crg_env(graph_dir),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _crg_error_detail(result: subprocess.CompletedProcess[str]) -> str:
    detail = (result.stderr or result.stdout or "").strip()
    lines = [line.strip() for line in detail.splitlines() if line.strip()]
    return " ".join(lines[-4:])[-800:]


def _read_graph_status(
    repo_dir: Path, graph_dir: Path
) -> dict | None:
    """Return the graph status JSON, or None when there is no usable graph."""
    if not (graph_dir / "graph.db").is_file():
        return None
    try:
        result = _run_crg(
            ["status", "--json"],
            cwd=repo_dir,
            graph_dir=graph_dir,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired, RuntimeError):
        return None
    if result.returncode != 0:
        return None
    try:
        data = json.loads(result.stdout)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _pi_text_delta(event: dict) -> str:
    """Extract one streamed text delta from a pi JSON event."""
    if event.get("type") != "message_update":
        return ""
    update = event.get("assistantMessageEvent")
    if not isinstance(update, dict) or update.get("type") != "text_delta":
        return ""
    delta = update.get("delta")
    return delta if isinstance(delta, str) else ""


def _guarded_question(question: str) -> str:
    prompt = str(question or "").strip()
    if not prompt:
        raise ValueError("The question is empty")
    if len(prompt) > GIT_REPO_PI_MAX_QUESTION_CHARS:
        raise ValueError("The question is too long")
    if prompt.casefold().startswith(
        GIT_REPO_QUESTION_GUARDRAIL.casefold()
    ):
        return prompt
    return GIT_REPO_QUESTION_GUARDRAIL + prompt


def _relative_repo_path(path_value: object, repo_dir: Path) -> str:
    raw = str(path_value or "")
    if not raw:
        return ""
    try:
        candidate = Path(raw)
        if candidate.is_absolute():
            return str(candidate.resolve().relative_to(repo_dir.resolve()))
        return str(candidate)
    except (OSError, ValueError):
        return raw


def _graph_search_context(
    repo_dir: Path, graph_dir: Path, question: str
) -> str:
    """Return a compact prompt section with graph hits for ``question``."""
    try:
        result = _run_crg(
            [
                "search",
                question,
                "--limit",
                str(GIT_REPO_GRAPH_SEARCH_LIMIT),
            ],
            cwd=repo_dir,
            graph_dir=graph_dir,
            timeout=GIT_REPO_GRAPH_QUERY_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired, RuntimeError):
        return ""
    if result.returncode != 0:
        return ""
    try:
        data = json.loads(result.stdout)
    except (TypeError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    rows = data.get("results")
    if not isinstance(rows, list) or not rows:
        return ""

    lines: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        kind = str(row.get("kind") or "Symbol").strip()
        file_path = _relative_repo_path(row.get("file_path"), repo_dir)
        line_start = row.get("line_start")
        location = file_path
        if file_path and line_start:
            location = f"{file_path}:{line_start}"
        signature = str(row.get("signature") or "").strip()
        entry = f"- {name} ({kind})"
        if location:
            entry += f" at {location}"
        if signature and signature != name:
            entry += f" — {signature}"
        lines.append(entry)
    if not lines:
        return ""
    header = (
        "Repository graph matches for the question "
        "(from code-review-graph; open these files to verify):"
    )
    return header + "\n" + "\n".join(lines)


def _graph_architecture_context(
    repo_dir: Path, graph_dir: Path
) -> str:
    """Return a compact architecture overview for broad questions."""
    try:
        result = _run_crg(
            ["architecture", "--detail-level", "minimal"],
            cwd=repo_dir,
            graph_dir=graph_dir,
            timeout=GIT_REPO_GRAPH_QUERY_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired, RuntimeError):
        return ""
    if result.returncode != 0:
        return ""
    try:
        data = json.loads(result.stdout)
    except (TypeError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    communities = data.get("communities")
    if not isinstance(communities, list) or not communities:
        return ""
    lines: list[str] = []
    for row in communities[:12]:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        size = row.get("size")
        language = str(row.get("dominant_language") or "").strip()
        entry = f"- {name}"
        if size:
            entry += f" ({size} nodes"
            if language:
                entry += f", {language}"
            entry += ")"
        lines.append(entry)
    if not lines:
        return ""
    summary = str(data.get("summary") or "").strip()
    header = "Repository architecture overview (from code-review-graph)"
    if summary:
        header += f": {summary}"
    return header + "\n" + "\n".join(lines)


def _graph_context(
    value: str, repo_dir: Path, question: str
) -> str:
    """Build the graph context prepended to one pi repository question."""
    target = normalize_git_repo_url(value)
    graph_dir = git_repo_graph_dir(target)
    if not (graph_dir / "graph.db").is_file():
        return ""
    sections: list[str] = []
    search_context = _graph_search_context(repo_dir, graph_dir, question)
    if search_context:
        sections.append(search_context)
    broad_question = re.search(
        r"\b(architecture|overview|structure|entry\s*points?|design|"
        r"modules?|flows?|how\s+does\s+.*\bwork)\b",
        question,
        re.IGNORECASE,
    )
    if broad_question:
        architecture_context = _graph_architecture_context(
            repo_dir, graph_dir
        )
        if architecture_context:
            sections.append(architecture_context)
    if not sections:
        return ""
    context = "\n\n".join(sections)
    return context[:GIT_REPO_GRAPH_MAX_CONTEXT_CHARS]


def ensure_git_repo_graph(
    value: str,
    *,
    refresh: bool = False,
    on_log: Callable[[str], None] | None = None,
) -> Path | None:
    """Build or incrementally update a repository's code-review graph.

    The graph is stored under ``.chat/git_repos/<repo_id>/graph`` and is
    queried later by :func:`stream_pi_git_repo_answer`. When
    ``code-review-graph`` is not installed the chat still works without graph
    context; a log line explains how to enable it.
    """
    log = on_log or (lambda _line: None)
    target = normalize_git_repo_url(value)
    repo_dir = _repo_dir_for_target(target)
    if not repo_dir.is_dir() or not (repo_dir / ".git").exists():
        return None
    graph_dir = git_repo_graph_dir(target)
    executable = _crg_executable()
    if executable is None:
        log(
            "[learn_git_repo: code-review-graph is not installed; "
            "install it with `uv tool install code-review-graph` to "
            "enable graph-assisted answers]"
        )
        return None

    with GIT_REPO_GRAPH_LOCK:
        _branch, commit = _repo_commit(repo_dir)
        status = _read_graph_status(repo_dir, graph_dir)
        built_at = str((status or {}).get("built_at_commit") or "")
        graph_is_current = bool(
            commit
            and built_at
            and (built_at.startswith(commit) or commit.startswith(built_at))
        )
        try:
            if (
                status
                and not refresh
                and not status.get("build_incomplete")
                and graph_is_current
            ):
                log("[learn_git_repo: code-review graph is up to date]")
                GIT_REPO_GRAPH_ERRORS.pop(target, None)
                return graph_dir

            if status is not None:
                log("[learn_git_repo: updating the code-review graph]")
                result = _run_crg(
                    ["update", "--wait", "-q"],
                    cwd=repo_dir,
                    graph_dir=graph_dir,
                    timeout=GIT_REPO_GRAPH_UPDATE_TIMEOUT,
                )
                if result.returncode == 0:
                    log("[learn_git_repo: code-review graph updated]")
                    GIT_REPO_GRAPH_ERRORS.pop(target, None)
                    return graph_dir
                detail = _crg_error_detail(result)
                log(
                    "[learn_git_repo: graph update failed; rebuilding "
                    f"({detail})]"
                )

            log("[learn_git_repo: building the code-review graph]")
            result = _run_crg(
                ["build", "--wait", "-q"],
                cwd=repo_dir,
                graph_dir=graph_dir,
                timeout=GIT_REPO_GRAPH_BUILD_TIMEOUT,
            )
            if result.returncode != 0:
                detail = _crg_error_detail(result)
                GIT_REPO_GRAPH_ERRORS[target] = detail
                log(
                    "[learn_git_repo: could not build the code-review graph; "
                    f"answering without graph context ({detail})]"
                )
                return None
            log("[learn_git_repo: code-review graph built]")
            GIT_REPO_GRAPH_ERRORS.pop(target, None)
            return graph_dir
        except (OSError, subprocess.TimeoutExpired) as exc:
            GIT_REPO_GRAPH_ERRORS[target] = str(exc)
            log(
                "[learn_git_repo: code-review graph step failed; "
                f"answering without graph context ({exc})]"
            )
            return None


def stream_pi_git_repo_answer(
    value: str,
    question: str,
    *,
    on_delta: Callable[[str], None],
    on_log: Callable[[str], None] | None = None,
    timeout: int = GIT_REPO_PI_TIMEOUT,
) -> str:
    """Stream a repository answer from ``pi --model ornith-1.5:35b``.

    pi runs inside the local repository or shallow clone and emits
    newline-delimited JSON events. Text deltas are forwarded through
    ``on_delta`` as they arrive. The final answer text is returned.
    """
    log = on_log or (lambda _line: None)
    target = normalize_git_repo_url(value)
    repo_dir = _repo_dir_for_target(target)
    if not repo_dir.is_dir() or not (repo_dir / ".git").exists():
        raise RuntimeError(
            "This repository is not available. Run /learn_git_repo again."
        )
    prompt = _guarded_question(question)
    graph_context = _graph_context(value, repo_dir, question)
    if graph_context:
        prompt += (
            "\n\nUse this repository graph context to target your reading, "
            "but verify it against the actual files:\n"
            + graph_context
        )
        log(
            "[learn_git_repo: using the code-review graph "
            f"({len(graph_context)} chars of context)]"
        )
    elif GIT_REPO_GRAPH_ERRORS.get(normalize_git_repo_url(value)):
        log("[learn_git_repo: answering without graph context]")

    command = [
        _pi_executable(),
        "--mode",
        "json",
        "--no-session",
        "--model",
        GIT_REPO_PI_MODEL,
        prompt,
    ]
    log(f"[learn_git_repo: answering with pi --model {GIT_REPO_PI_MODEL}]")
    process = subprocess.Popen(
        command,
        cwd=str(repo_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    stderr_lines: list[str] = []
    answer_parts: list[str] = []
    process_error = ""
    timed_out = threading.Event()

    def stop_process() -> None:
        if process.poll() is not None:
            return
        try:
            process.terminate()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                process.kill()
            except OSError:
                pass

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
            if event.get("type") == "message_end":
                message = event.get("message")
                if (
                    isinstance(message, dict)
                    and message.get("role") == "assistant"
                    and message.get("stopReason") == "error"
                ):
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

    answer = "".join(answer_parts).strip()
    if timed_out.is_set():
        raise RuntimeError(
            f"pi did not finish within {timeout}s; try a smaller question "
            "or a smaller repository"
        )
    if not answer:
        detail = process_error or " ".join(stderr_lines[-6:]).strip()
        if detail:
            raise RuntimeError(f"pi did not return an answer: {detail[-800:]}")
        if returncode != 0:
            raise RuntimeError(f"pi exited with status {returncode}")
        raise RuntimeError("pi returned an empty answer")
    return answer


def _run_git(args: list[str], *, timeout: int) -> str:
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
    """Prepare a repository for pi chat and build its code-review graph.

    Remote repositories are shallow-cloned. Local repositories are used in
    place. No trunks, BM25 rows, or RAG index are generated; the separate
    code-review graph only supplies symbol/file hints for the pi prompt.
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
        "branch": branch,
        "commit": commit,
        "local": local is not None,
        "prepared_at": time.time(),
    }
    ensure_git_repo_graph(target, refresh=refresh, on_log=log)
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
        # Repository chat must answer only by running pi inside the repository.
        # It must not inherit the main chat's Online mode or RAG corpus.
        session.use_scoped_corpus_mode()
        GIT_REPO_STATES[repo_id] = session
        return session


def forget_git_repo_chat_state(value: str) -> None:
    """Drop a cached repository chat session."""
    try:
        target = normalize_git_repo_url(value)
    except ValueError:
        return
    with GIT_REPO_LOCK:
        GIT_REPO_STATES.pop(git_repo_id(target), None)
