"""Local code knowledge graph for /code_review_graph.

The command chooses a repository, builds a code-review-graph database in an
isolated directory under ``.chat``, and answers questions from the graph plus
focused source snippets. The graph is served through the package's official
MCP server.
"""

from __future__ import annotations

from .core import *

CODE_REVIEW_GRAPH_COMMAND = ["uvx", "code-review-graph"]
# The prompt file names flint:40b as the answer model for this command. Keep an
# environment override so machines without that model can still use the
# command, but default to the requested model.
CODE_REVIEW_GRAPH_MODEL = os.environ.get(
    "OLLAMA_CODE_REVIEW_GRAPH_MODEL", "flint:40b"
)
CODE_REVIEW_GRAPH_BUILD_TIMEOUT = 900.0
CODE_REVIEW_GRAPH_MCP_TIMEOUT = 240.0
CODE_REVIEW_GRAPH_BROWSE_LIMIT = 400
CODE_REVIEW_GRAPH_SOURCE_FILES = 4
CODE_REVIEW_GRAPH_SOURCE_CHARS = 16_000
CODE_REVIEW_GRAPH_CONTEXT_CHARS = 24_000
CODE_REVIEW_GRAPH_HISTORY_TURNS = 8
CODE_REVIEW_GRAPH_HISTORY_CHARS = 6_000

CODE_REVIEW_GRAPH_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".next",
    ".cache",
    "dist",
    "build",
}

CODE_REVIEW_GRAPH_PROMPT = """You are a codebase analyst with access to a local
code knowledge graph built by code-review-graph.

Answer the user's question about the repository at {repo_path}. Use the graph
context and source snippets below. Cite file paths and line numbers when they
help. If the context is insufficient, say exactly what is missing instead of
inventing code, APIs, or behavior. Keep the answer focused and practical.

<graph_context>
{context}
</graph_context>

<source_snippets>
{snippets}
</source_snippets>

<conversation>
{history}
</conversation>

Question: {question}
Answer:"""


class CodeReviewGraphError(RuntimeError):
    """A build, configuration, transport, or tool error."""


def _resolve_repo(path: str) -> Path:
    value = str(path or "").strip()
    if not value:
        raise ValueError("Missing codebase folder")
    repo = Path(value).expanduser()
    if not repo.is_absolute():
        repo = Path.home() / repo
    repo = repo.resolve()
    if not repo.exists():
        raise ValueError(f"Folder not found: {repo}")
    if not repo.is_dir():
        raise ValueError(f"Not a folder: {repo}")
    return repo


def _graph_data_dir(repo: Path) -> Path:
    digest = hashlib.sha1(str(repo).encode("utf-8")).hexdigest()[:16]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", repo.name).strip("-")[:40]
    data_dir = (
        SCRIPT_DIR
        / ".chat"
        / "code_review_graph"
        / f"{slug or 'repo'}-{digest}"
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def _graph_env(repo: Path) -> dict:
    env = dict(os.environ)
    env["CRG_DATA_DIR"] = str(_graph_data_dir(repo))
    return env


def browse_directories(path: str = "", show_all: bool = False) -> dict:
    """List child directories for the codebase chooser."""
    value = str(path or "").strip()
    if value:
        target = Path(value).expanduser()
        if not target.is_absolute():
            target = Path.home() / target
        target = target.resolve()
    else:
        target = Path.home().resolve()
    if not target.exists():
        raise ValueError(f"Folder not found: {target}")
    if not target.is_dir():
        raise ValueError(f"Not a folder: {target}")
    try:
        entries = list(os.scandir(target))
    except OSError as exc:
        raise ValueError(f"Cannot read {target}: {exc}") from exc

    directories: list[dict] = []
    for entry in entries:
        name = entry.name
        if not show_all and (
            name.startswith(".") or name in CODE_REVIEW_GRAPH_SKIP_DIRS
        ):
            continue
        try:
            if not entry.is_dir(follow_symlinks=True):
                continue
        except OSError:
            continue
        directories.append(
            {
                "name": name,
                "path": str((target / name).resolve()),
            }
        )
    directories.sort(key=lambda item: item["name"].casefold())
    total = len(directories)
    directories = directories[:CODE_REVIEW_GRAPH_BROWSE_LIMIT]

    shortcuts: list[dict] = []
    for label, candidate in (
        ("Home", Path.home()),
        ("Project", SCRIPT_DIR),
        ("Airesearch", Path.home() / "airesearch"),
        ("/tmp", Path("/tmp")),
    ):
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            continue
        if not resolved.is_dir():
            continue
        if any(item["path"] == str(resolved) for item in shortcuts):
            continue
        shortcuts.append({"name": label, "path": str(resolved)})

    return {
        "path": str(target),
        "parent": (
            str(target.parent) if target.parent != target else ""
        ),
        "directories": directories,
        "shortcuts": shortcuts,
        "truncated": total > len(directories),
        "total": total,
        "show_all": bool(show_all),
    }


def _run_graph_cli(
    args: list[str],
    repo: Path,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            [*CODE_REVIEW_GRAPH_COMMAND, *args],
            cwd=str(repo),
            env=_graph_env(repo),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CodeReviewGraphError(
            f"Could not run code-review-graph: {exc}"
        ) from exc


def graph_status(repo_path: str) -> dict:
    """Return the graph statistics, or an empty status when none exists."""
    repo = _resolve_repo(repo_path)
    completed = _run_graph_cli(
        ["status", "--repo", str(repo), "--json"], repo
    )
    if completed.returncode == 0:
        for line in reversed(completed.stdout.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
    return {"nodes": 0, "edges": 0, "files": 0, "build_incomplete": False}


def build_graph_stream(repo_path: str, on_log) -> dict:
    """Build or incrementally update the graph, streaming CLI output."""
    repo = _resolve_repo(repo_path)
    env = _graph_env(repo)
    command = [*CODE_REVIEW_GRAPH_COMMAND, "build", "--repo", str(repo)]
    try:
        process = subprocess.Popen(
            command,
            cwd=str(repo),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except OSError as exc:
        raise CodeReviewGraphError(
            f"Could not start code-review-graph build: {exc}"
        ) from exc

    timer = threading.Timer(
        CODE_REVIEW_GRAPH_BUILD_TIMEOUT, process.kill
    )
    timer.daemon = True
    timer.start()
    last_lines: list[str] = []
    try:
        if process.stdout is not None:
            for raw in process.stdout:
                line = re.sub(r"\x1b\[[0-9;]*m", "", raw.rstrip())
                if not line:
                    continue
                last_lines.append(line)
                if len(last_lines) > 20:
                    last_lines.pop(0)
                on_log(line)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    finally:
        timer.cancel()
        if process.poll() is None:
            process.kill()

    if process.returncode != 0:
        detail = "\n".join(last_lines[-5:]) or (
            f"exit code {process.returncode}"
        )
        raise CodeReviewGraphError(f"Code graph build failed: {detail}")
    return graph_status(str(repo))


def ensure_graph(repo_path: str, on_log=None) -> dict:
    """Return a ready graph, building it only when the database is empty."""
    repo = _resolve_repo(repo_path)
    stats = graph_status(str(repo))
    if int(stats.get("nodes") or 0) > 0 and not stats.get(
        "build_incomplete"
    ):
        return stats
    return build_graph_stream(str(repo), on_log or (lambda line: None))


def _new_graph_client(repo: Path):
    from .robinhood import _RobinhoodMCPClient

    return _RobinhoodMCPClient(
        {
            "command": [
                *CODE_REVIEW_GRAPH_COMMAND,
                "serve",
                "--repo",
                str(repo),
            ],
            "env": _graph_env(repo),
        },
        timeout=CODE_REVIEW_GRAPH_MCP_TIMEOUT,
        label="code-review-graph",
        error_type=CodeReviewGraphError,
        allow_no_token=True,
    )


def _content_text(result: dict) -> str:
    content = result.get("content") if isinstance(result, dict) else None
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        text = block.get("text")
        if isinstance(text, str) and text.strip():
            parts.append(text)
    return "\n".join(parts).strip()


def _tool_json(client, name: str, arguments: dict) -> dict:
    try:
        result = client.call_tool(name, arguments)
    except Exception as exc:
        raise CodeReviewGraphError(
            f"code-review-graph tool {name} failed: {exc}"
        ) from exc
    text = _content_text(result)
    if isinstance(result, dict) and result.get("isError"):
        raise CodeReviewGraphError(
            text or f"code-review-graph tool {name} returned an error."
        )
    if not text:
        return {}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {"text": text}
    return payload if isinstance(payload, dict) else {"results": payload}


def _clip(text: str, limit: int) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[:limit].rsplit(" ", 1)[0].rstrip() + "…"


def _format_history(value) -> str:
    if not isinstance(value, list):
        return "(none)"
    turns: list[str] = []
    used = 0
    for item in reversed(value[-CODE_REVIEW_GRAPH_HISTORY_TURNS:]):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        label = "User" if role == "user" else "Assistant"
        line = f"{label}: {_clip(content, 1200)}"
        if turns and used + len(line) > CODE_REVIEW_GRAPH_HISTORY_CHARS:
            break
        turns.append(line)
        used += len(line) + 1
    turns.reverse()
    return "\n".join(turns) or "(none)"


def _source_snippets(repo: Path, nodes: list[dict]) -> list[dict]:
    snippets: list[dict] = []
    seen: set[str] = set()
    used = 0
    for node in nodes:
        if not isinstance(node, dict):
            continue
        raw_path = str(node.get("file_path") or "").strip()
        if not raw_path or raw_path in seen:
            continue
        path = Path(raw_path)
        if not path.is_absolute():
            path = repo / path
        try:
            path = path.resolve()
            path.relative_to(repo)
        except (OSError, ValueError):
            continue
        if not path.is_file():
            continue
        try:
            lines = path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except OSError:
            continue
        if not lines:
            continue
        start = int(node.get("line_start") or 1)
        end = int(node.get("line_end") or start)
        start = max(1, min(start - 20, len(lines)))
        end = max(start, min(end + 20, len(lines)))
        if end - start + 1 > 240:
            end = start + 239
        body = "\n".join(
            f"{line_no:>4}  {lines[line_no - 1]}"
            for line_no in range(start, end + 1)
        )
        if used + len(body) > CODE_REVIEW_GRAPH_SOURCE_CHARS:
            break
        snippets.append(
            {
                "file": str(path),
                "start": start,
                "end": end,
                "body": body,
            }
        )
        seen.add(raw_path)
        used += len(body)
        if len(snippets) >= CODE_REVIEW_GRAPH_SOURCE_FILES:
            break
    return snippets


def _format_snippets(snippets: list[dict]) -> str:
    if not snippets:
        return "(no source snippets)"
    blocks = []
    for item in snippets:
        blocks.append(
            f'<file path="{item["file"]}" lines="{item["start"]}-'
            f'{item["end"]}">\n{item["body"]}\n</file>'
        )
    return "\n\n".join(blocks)


def answer_codebase_question(
    repo_path: str,
    question: str,
    history=None,
    *,
    on_delta=None,
    on_log=None,
) -> dict:
    """Answer one question from graph context and focused source snippets."""
    repo = _resolve_repo(repo_path)
    question = str(question or "").strip()
    if not question:
        raise ValueError("Missing question")
    notify = on_log or (lambda line: None)
    stats = ensure_graph(str(repo), notify)

    client = _new_graph_client(repo)
    try:
        client.connect()
        notify("[code_review_graph: querying the knowledge graph]")
        context: dict = {
            "stats": _tool_json(
                client,
                "list_graph_stats_tool",
                {"repo_root": str(repo)},
            ),
            "minimal": _tool_json(
                client,
                "get_minimal_context_tool",
                {"task": question, "repo_root": str(repo)},
            ),
        }
        search = _tool_json(
            client,
            "semantic_search_nodes_tool",
            {
                "query": question,
                "repo_root": str(repo),
                "limit": 10,
            },
        )
        context["search"] = search
        context["architecture"] = _tool_json(
            client,
            "get_architecture_overview_tool",
            {"repo_root": str(repo), "detail_level": "minimal"},
        )
        context["flows"] = _tool_json(
            client,
            "list_flows_tool",
            {
                "repo_root": str(repo),
                "detail_level": "minimal",
                "limit": 8,
            },
        )

        nodes = (
            search.get("results")
            if isinstance(search, dict)
            else []
        ) or []
        relationships: dict = {}
        for node in nodes:
            if len(relationships) >= 2:
                break
            if not isinstance(node, dict):
                continue
            if str(node.get("kind") or "") not in {
                "Function",
                "Class",
                "Test",
            }:
                continue
            target = str(
                node.get("qualified_name") or node.get("name") or ""
            ).strip()
            if not target:
                continue
            relation: dict = {}
            for pattern in ("callers_of", "callees_of"):
                try:
                    relation[pattern] = _tool_json(
                        client,
                        "query_graph_tool",
                        {
                            "pattern": pattern,
                            "target": target,
                            "repo_root": str(repo),
                            "detail_level": "minimal",
                            "max_results": 20,
                        },
                    )
                except CodeReviewGraphError:
                    pass
            if relation:
                relationships[target] = relation
        context["relationships"] = relationships

        lowered = question.casefold()
        if any(
            word in lowered
            for word in (
                "change",
                "diff",
                "review",
                "impact",
                "risk",
                "test",
                "regression",
            )
        ):
            try:
                context["changes"] = _tool_json(
                    client,
                    "detect_changes_tool",
                    {
                        "repo_root": str(repo),
                        "base": "HEAD~1",
                        "detail_level": "minimal",
                        "max_results": 10,
                    },
                )
            except CodeReviewGraphError as exc:
                context["changes_error"] = str(exc)
    finally:
        client.close()

    snippets = _source_snippets(repo, nodes)
    prompt = CODE_REVIEW_GRAPH_PROMPT.format(
        repo_path=str(repo),
        context=_clip(
            json.dumps(context, ensure_ascii=False, indent=1),
            CODE_REVIEW_GRAPH_CONTEXT_CHARS,
        ),
        snippets=_format_snippets(snippets),
        history=_format_history(history),
        question=question,
    )
    answer = chat.stream_answer(
        prompt,
        model=CODE_REVIEW_GRAPH_MODEL,
        think=False,
        emit=on_delta,
    )
    return {"answer": answer, "stats": stats}
