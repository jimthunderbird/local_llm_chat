"""Learn a remote git repository and answer questions with the pi agent.

``/learn_git_repo <url>`` clones a shallow copy under ``.chat/git_repos`` and
opens a dedicated chat modal. Questions are no longer answered by the
trunks/RAG pipeline: the server runs ``pi --model ornith-1.5:35b`` with the
cloned repository as its working directory and streams the agent's text
deltas back to the browser, so the model can inspect the repository files
directly.
"""

from __future__ import annotations

from .core import *
from .state import ChatState

GIT_REPO_CACHE_DIR = SCRIPT_DIR / ".chat" / "git_repos"
GIT_REPO_STATES: dict[str, ChatState] = {}
GIT_REPO_LOCK = threading.RLock()

GIT_REPO_CLONE_TIMEOUT = 300
GIT_REPO_MAX_FILE_BYTES = 750_000
GIT_REPO_MAX_TOTAL_CHARS = 24_000_000
GIT_REPO_MAX_CHUNK_CHARS = 1_800
GIT_REPO_MIN_CHUNK_CHARS = 40
GIT_REPO_MAX_CHUNKS = 30_000
GIT_REPO_MAX_LISTED_FILES = 400
GIT_REPO_ID_RE = re.compile(r"^git_[0-9a-f]{16}$")

# Repository chat streams answers from the pi agent instead of the RAG
# pipeline. pi runs inside the shallow clone, so the model can read the
# repository with its own tools.
GIT_REPO_PI_MODEL = "ornith-1.5:35b"
GIT_REPO_PI_TIMEOUT = 900
GIT_REPO_PI_MAX_QUESTION_CHARS = 20_000

# Directories that never contain useful documentation or source pages and can
# be very large in monorepos. Paths inside .github are kept because they often
# contain project documentation and contribution guides.
GIT_REPO_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "bower_components",
    "vendor",
    "dist",
    "build",
    "builds",
    "target",
    "out",
    "coverage",
    ".next",
    ".nuxt",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "Pods",
    "DerivedData",
    ".idea",
    ".vscode",
}


def normalize_git_repo_url(value: str) -> str:
    """Return a canonical clone URL for a user-supplied repository address."""
    raw = " ".join(str(value or "").split())
    if not raw:
        raise ValueError("Usage: /learn_git_repo <git_repo_url>")
    if len(raw) > 500:
        raise ValueError("The repository URL is too long")
    if raw[0] in {"'", '"'} and raw[-1] == raw[0]:
        raw = raw[1:-1].strip()
    if not raw:
        raise ValueError("Usage: /learn_git_repo <git_repo_url>")

    # scp-like SSH address: git@github.com:owner/repo.git
    if re.match(r"^[^/@\s]+@[^:/\s]+:.+$", raw):
        return raw.rstrip("/")
    if raw.startswith("ssh://"):
        return raw.rstrip("/")
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Use an http(s) or ssh git repository URL")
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


def git_repo_title(url: str) -> str:
    """Return a short display title (the repository name) for a clone URL."""
    value = str(url or "").rstrip("/")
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


def git_repo_id(url: str) -> str:
    """Return the stable cache id for a normalized clone URL."""
    return "git_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def _git_repo_paths(url: str) -> tuple[str, str, Path, Path, Path, Path]:
    repo_id = git_repo_id(url)
    root = GIT_REPO_CACHE_DIR / repo_id
    return (
        repo_id,
        url,
        root,
        root / "repo",
        root / "trunks",
        root / "meta.json",
    )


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


def stream_pi_git_repo_answer(
    value: str,
    question: str,
    *,
    on_delta: Callable[[str], None],
    on_log: Callable[[str], None] | None = None,
    timeout: int = GIT_REPO_PI_TIMEOUT,
) -> str:
    """Stream a repository answer from ``pi --model ornith-1.5:35b``.

    pi runs with the cloned repository as its working directory and emits
    newline-delimited JSON events. Text deltas are forwarded through
    ``on_delta`` as they arrive. The final answer text is returned.
    """
    log = on_log or (lambda _line: None)
    url = normalize_git_repo_url(value)
    _repo_id, _url, _root, repo_dir, _trunks_dir, _meta_path = (
        _git_repo_paths(url)
    )
    if not (repo_dir / ".git").is_dir():
        raise RuntimeError(
            "This repository has not been cloned yet. Run "
            "/learn_git_repo again."
        )
    prompt = str(question or "").strip()
    if not prompt:
        raise ValueError("The question is empty")
    if len(prompt) > GIT_REPO_PI_MAX_QUESTION_CHARS:
        raise ValueError("The question is too long")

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


def _read_repo_meta(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_meta(path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _public_git_repo_meta(meta: dict) -> dict:
    keys = (
        "url",
        "title",
        "repo_id",
        "branch",
        "commit",
        "file_count",
        "chunk_count",
        "total_chars",
        "prepared_at",
    )
    return {key: meta.get(key) for key in keys}


def _ensure_clone(
    url: str, repo_dir: Path, *, refresh: bool, log: Callable[[str], None]
) -> None:
    if (repo_dir / ".git").is_dir() and not refresh:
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


def _is_binary(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return True
    sample = data[:8192]
    if not sample:
        return True
    # A small number of control bytes can occur in text, but a high ratio is
    # characteristic of images, archives, and compiled files.
    control = sum(
        1
        for byte in sample
        if byte < 9 or (13 < byte < 32) or byte == 127
    )
    return control > max(8, len(sample) * 0.02)


def _read_text_file(path: Path) -> str | None:
    try:
        if path.stat().st_size > GIT_REPO_MAX_FILE_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if not data or _is_binary(data):
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
    if not text.strip():
        return None
    replacements = text.count("\ufffd")
    if replacements > max(4, len(text) * 0.01):
        return None
    return text


def _iter_text_pages(repo_dir: Path):
    """Yield (relative path, UTF-8 text) for every readable repository page."""
    for root, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = sorted(
            name for name in dirnames if name not in GIT_REPO_SKIP_DIRS
        )
        for filename in sorted(filenames):
            path = Path(root) / filename
            text = _read_text_file(path)
            if text is None:
                continue
            relative = path.relative_to(repo_dir).as_posix()
            yield relative, text


def _split_long_block(block: str) -> list[str]:
    if len(block) <= GIT_REPO_MAX_CHUNK_CHARS:
        return [block]
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for line in block.split("\n"):
        if (
            current
            and size + len(line) + 1 > GIT_REPO_MAX_CHUNK_CHARS
        ):
            parts.append("\n".join(current).strip())
            current = []
            size = 0
        if len(line) > GIT_REPO_MAX_CHUNK_CHARS:
            # Minified source or a very long line: slice it so one line cannot
            # create an enormous trunk.
            if current:
                parts.append("\n".join(current).strip())
                current = []
                size = 0
            for start in range(0, len(line), GIT_REPO_MAX_CHUNK_CHARS):
                parts.append(line[start : start + GIT_REPO_MAX_CHUNK_CHARS])
            continue
        current.append(line)
        size += len(line) + 1
    if current:
        parts.append("\n".join(current).strip())
    return [part for part in parts if part]


def _text_blocks(text: str) -> list[str]:
    """Split one file into paragraph or code-block sized pieces."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[str] = []
    buffer: list[str] = []
    in_fence = False
    fence_re = re.compile(r"^\s*(```|~~~)")
    for line in lines:
        if fence_re.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if buffer:
                block = "\n".join(buffer).strip()
                if block:
                    blocks.append(block)
                buffer = []
            continue
        buffer.append(line.rstrip())
    if buffer:
        block = "\n".join(buffer).strip()
        if block:
            blocks.append(block)

    pieces: list[str] = []
    for block in blocks:
        pieces.extend(_split_long_block(block))
    return [
        piece
        for piece in pieces
        if len(piece) >= GIT_REPO_MIN_CHUNK_CHARS
    ]


def _write_trunk(path: Path, title: str, body: str) -> None:
    path.write_text(
        "<article><title>"
        + xml_escape(title)
        + "</title><paragraph>"
        + xml_escape(body)
        + "</paragraph></article>\n",
        encoding="utf-8",
    )


def _overview_text(
    url: str,
    title: str,
    branch: str,
    commit: str,
    files: list[str],
    readme: str,
) -> str:
    top_level: dict[str, int] = {}
    for relative in files:
        head = relative.split("/", 1)[0]
        top_level[head] = top_level.get(head, 0) + 1
    listing = "\n".join(
        f"- {relative}" for relative in files[:GIT_REPO_MAX_LISTED_FILES]
    )
    if len(files) > GIT_REPO_MAX_LISTED_FILES:
        listing += (
            f"\n- ... and {len(files) - GIT_REPO_MAX_LISTED_FILES} "
            "more files"
        )
    directories = "\n".join(
        f"- {name} ({count} readable file(s))"
        for name, count in sorted(top_level.items())
    )
    parts = [
        f"Repository: {title}",
        f"URL: {url}",
        f"Default branch: {branch or 'unknown'}",
        f"Commit: {commit or 'unknown'}",
        f"Readable text files indexed: {len(files)}",
        "Top-level entries:",
        directories or "- (empty)",
        "File list:",
        listing or "- (empty)",
    ]
    if readme:
        parts.extend(["README excerpt:", readme[:6_000]])
    return "\n\n".join(parts)


def _index_repo(
    repo_dir: Path,
    repo_id: str,
    url: str,
    title: str,
    trunks_dir: Path,
    *,
    log: Callable[[str], None],
) -> dict:
    branch, commit = _repo_commit(repo_dir)
    log("[learn_git_repo: reading text files from the working tree]")

    pages: list[tuple[str, str]] = []
    total_chars = 0
    skipped_large = 0
    for relative, text in _iter_text_pages(repo_dir):
        if total_chars + len(text) > GIT_REPO_MAX_TOTAL_CHARS:
            skipped_large += 1
            continue
        pages.append((relative, text))
        total_chars += len(text)

    if not pages:
        raise RuntimeError(
            "The repository has no readable text files to learn"
        )

    def page_order(item: tuple[str, str]) -> tuple[int, str]:
        relative = item[0].casefold()
        base = relative.rsplit("/", 1)[-1]
        is_readme = (
            base in {"readme.md", "readme.rst", "readme.txt"}
            or base.startswith("readme.")
        )
        return (0 if is_readme else 1, relative)

    pages.sort(key=page_order)
    files = [relative for relative, _text in pages]
    readme = ""
    for relative, text in pages:
        base = relative.rsplit("/", 1)[-1].casefold()
        if base.startswith("readme."):
            readme = text
            break

    log(
        f"[learn_git_repo: indexing {len(pages)} text file(s), "
        f"{total_chars:,} character(s)]"
        + (
            f" ({skipped_large} file(s) skipped after the size cap)"
            if skipped_large
            else ""
        )
    )

    trunks_dir.mkdir(parents=True, exist_ok=True)
    old_chunks: list[chat.Chunk] = []
    old_pattern = re.compile(rf"^{re.escape(repo_id)}\.(\d+)\.trunk$")
    for old in trunks_dir.glob(f"{repo_id}.*.trunk"):
        match = old_pattern.fullmatch(old.name)
        if match is None:
            continue
        old_chunks.append(
            chat.Chunk(
                video_id=repo_id,
                index=int(match.group(1)),
                trunk_path=old,
            )
        )
    if old_chunks:
        # Remove the old scope rows before replacing the trunk files so a
        # re-learn with fewer chunks cannot leave stale searchable rows.
        try:
            old_keys = [chat.chunk_key(chunk) for chunk in old_chunks]
            chat.delete_chunks_in_sqlite(
                old_keys,
                corpus_key=chat._bm25_corpus_key(old_chunks, old_keys),
            )
        except Exception:
            pass
    for old in trunks_dir.glob(f"{repo_id}.*.trunk"):
        try:
            old.unlink()
        except OSError:
            pass

    _write_trunk(
        trunks_dir / f"{repo_id}.0.trunk",
        title,
        _overview_text(url, title, branch, commit, files, readme),
    )

    chunk_index = 0
    truncated = False
    for relative, text in pages:
        for block in _text_blocks(text):
            if chunk_index >= GIT_REPO_MAX_CHUNKS:
                truncated = True
                break
            chunk_index += 1
            _write_trunk(
                trunks_dir / f"{repo_id}.{chunk_index}.trunk",
                relative,
                block,
            )
        if truncated:
            break

    if truncated:
        log(
            "[learn_git_repo: the repository exceeded the chunk limit; "
            f"indexed the first {chunk_index} chunks]"
        )

    return {
        "url": url,
        "title": title,
        "repo_id": repo_id,
        "branch": branch,
        "commit": commit,
        "file_count": len(pages),
        "chunk_count": chunk_index + 1,
        "total_chars": total_chars,
        "prepared_at": time.time(),
    }


def prepare_git_repo(
    value: str,
    *,
    refresh: bool = False,
    on_log: Callable[[str], None] | None = None,
) -> dict:
    """Clone (if needed) and index a repository, returning public metadata."""
    log = on_log or (lambda _line: None)
    url = normalize_git_repo_url(value)
    title = git_repo_title(url)
    repo_id, url, root, repo_dir, trunks_dir, meta_path = _git_repo_paths(url)
    with GIT_REPO_LOCK:
        if not refresh:
            meta = _read_repo_meta(meta_path)
            if (
                meta
                and (repo_dir / ".git").is_dir()
                and int(meta.get("chunk_count") or 0) > 0
            ):
                log("[learn_git_repo: using the cached repository index]")
                return _public_git_repo_meta(meta)
        _ensure_clone(url, repo_dir, refresh=refresh, log=log)
        meta = _index_repo(
            repo_dir,
            repo_id,
            url,
            title,
            trunks_dir,
            log=log,
        )
        _write_meta(meta_path, meta)
        GIT_REPO_STATES.pop(repo_id, None)
        try:
            chunks = _load_git_repo_chunks(meta)
            if chunks:
                keys = [chat.chunk_key(chunk) for chunk in chunks]
                chat.index_chunks_in_sqlite(
                    chunks,
                    corpus_key=chat._bm25_corpus_key(chunks, keys),
                )
        except Exception:
            # Indexing is best-effort; the first question rebuilds lazily.
            pass
        log(
            f"[learn_git_repo: ready — {meta['file_count']} file(s), "
            f"{meta['chunk_count']} chunk(s)]"
        )
        return _public_git_repo_meta(meta)


def _load_git_repo_chunks(meta: dict) -> list[chat.Chunk]:
    repo_id = str(meta.get("repo_id") or "")
    if not GIT_REPO_ID_RE.fullmatch(repo_id):
        return []
    _repo_id, _url, _root, _repo_dir, trunks_dir, _meta_path = (
        _git_repo_paths(str(meta.get("url") or ""))
    )
    chunks: list[chat.Chunk] = []
    pattern = re.compile(rf"^{re.escape(repo_id)}\.(\d+)\.trunk$")
    try:
        paths = list(trunks_dir.glob(f"{repo_id}.*.trunk"))
    except OSError:
        return []
    for path in paths:
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        chunks.append(
            chat.Chunk(
                video_id=repo_id,
                index=int(match.group(1)),
                trunk_path=path,
            )
        )
    chunks.sort(key=lambda chunk: chunk.index)
    return chunks


def get_git_repo_chat_state(value: str) -> ChatState:
    """Return (creating if needed) the isolated chat session for a repository."""
    url = normalize_git_repo_url(value)
    repo_id = git_repo_id(url)
    with GIT_REPO_LOCK:
        session = GIT_REPO_STATES.get(repo_id)
        if session is not None:
            return session
        _repo_id, _url, _root, _repo_dir, _trunks_dir, meta_path = (
            _git_repo_paths(url)
        )
        meta = _read_repo_meta(meta_path)
        if not meta:
            meta = prepare_git_repo(url)
        chunks = _load_git_repo_chunks(meta)
        if not chunks:
            raise RuntimeError(
                "This repository has not been learned yet. Run "
                "/learn_git_repo again."
            )
        session = ChatState(chunks=chunks)
        session.git_repo_url = str(meta.get("url") or url)
        session.git_repo_title = str(
            meta.get("title") or git_repo_title(url)
        )
        session.global_chunks = chunks
        # Repository chat must answer only from the repository corpus; it must
        # not inherit the main chat's Online mode.
        session.use_scoped_corpus_mode()
        GIT_REPO_STATES[repo_id] = session
        return session


def forget_git_repo_chat_state(value: str) -> None:
    """Drop a cached repository chat session."""
    try:
        url = normalize_git_repo_url(value)
    except ValueError:
        return
    with GIT_REPO_LOCK:
        GIT_REPO_STATES.pop(git_repo_id(url), None)
