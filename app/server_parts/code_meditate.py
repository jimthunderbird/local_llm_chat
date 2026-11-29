"""Code-tree meditation mode for the /code_meditate chat command.

The source tree named in ``prompts/code_meditate.prompt`` is split into
retrievable code trunks under ``.chat/code_meditate``.  The trunks are plain
files with the repository path and line range in the body, so BM25 retrieval
can point the answer model at the right implementation without loading the
whole tree into one prompt.  ``chat.py`` is included because the app server
imports it for the model constants, retrieval code, and answer prompts.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re

from .core import *

CODE_MEDITATE_MODEL = "flint:40b"
CODE_MEDITATE_NUM_CTX = chat.ANSWER_NUM_CTX
CODE_MEDITATE_DEPTH = 14
CODE_MEDITATE_CONTEXT_TOKENS = 12_000
CODE_MEDITATE_DIR = SCRIPT_DIR / ".chat" / "code_meditate"
CODE_MEDITATE_MANIFEST = CODE_MEDITATE_DIR / "manifest.json"
CODE_MEDITATE_MAX_CHUNK_LINES = 90
CODE_MEDITATE_OVERLAP_LINES = 15

CODE_MEDITATE_PROMPT_PREFIX = """### CODE MEDITATION MODE
The context below contains retrievable chunks from this repository's source
tree:
- app/chat.html
- app/chat_server.py
- app/server_parts/*.py
- chat.py (imported by the app server for models and retrieval)

Each chunk begins with its file path and line range. The code excerpts ARE
the authoritative evidence. Read the implementation directly: when a
function, branch, route, or assignment appears in the context, explain what
it does even if no prose or comment describes it. Synthesize the answer from
the code and cite the file path and line range or the function/class name you
used. Do not reply that the context is insufficient merely because the
evidence is source code. Only report missing information when the relevant
command, handler, or function is genuinely absent from the retrieved chunks;
then name the files that should be inspected next. Never invent code,
functions, or behavior that the context does not contain.
"""

CODE_MEDITATE_PROMPT_SUFFIX = """
### CODE MEDITATION OVERRIDE
The <context> above is source code and is sufficient evidence when the
relevant function, class, route, or branch is present. Read the implementation
and explain it. Do not use the "provided context does not contain sufficient
information" refusal when the relevant implementation is present. Answer the
question now.
"""

_MANIFEST_VERSION = 1
_CODE_MEDITATE_LOCK = threading.Lock()
_CODE_MEDITATE_CACHE: dict[str, object] = {"signature": "", "chunks": []}


def code_meditate_sources() -> list[Path]:
    """Return the source files that make up the meditation context tree."""
    files: list[Path] = []
    chat_html = SCRIPT_DIR / "app" / "chat.html"
    server_entry = SCRIPT_DIR / "app" / "chat_server.py"
    chat_module = SCRIPT_DIR / "chat.py"
    if chat_html.is_file():
        files.append(chat_html)
    if server_entry.is_file():
        files.append(server_entry)
    if chat_module.is_file():
        files.append(chat_module)
    parts_dir = SCRIPT_DIR / "app" / "server_parts"
    if parts_dir.is_dir():
        files.extend(sorted(parts_dir.glob("*.py")))
    return files


def _relative_source(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(SCRIPT_DIR.resolve()))
    except ValueError:
        return str(path)


def _source_signature(files: list[Path]) -> str:
    digest = hashlib.sha1()
    for path in files:
        try:
            stat = path.stat()
            mtime_ns = stat.st_mtime_ns
            size = stat.st_size
        except OSError:
            mtime_ns = 0
            size = 0
        digest.update(_relative_source(path).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(mtime_ns).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def code_meditate_signature() -> str:
    """Return the current source-tree signature used by answer caching."""
    return _source_signature(code_meditate_sources())


def _slug(relative_path: str) -> str:
    return "cm_" + hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:16]


def _escape_paragraph_tags(text: str) -> str:
    """Keep literal <paragraph> strings in source code from breaking trunks."""
    return re.sub(
        r"</?paragraph>",
        lambda match: match.group(0).replace("<", "&lt;").replace(">", "&gt;"),
        text,
        flags=re.IGNORECASE,
    )


def _write_trunk(
    trunk_path: Path,
    relative_path: str,
    label: str,
    body: str,
) -> None:
    header = f"# FILE: {relative_path}\n# {label}\n\n"
    content = _escape_paragraph_tags(header + body.rstrip())
    title = xml_escape(f"{relative_path} — {label}")
    trunk_path.write_text(
        f"<article><title>{title}</title><paragraph>{content}"
        "</paragraph></article>\n",
        encoding="utf-8",
    )


def _line_windows(
    text: str,
    max_lines: int = CODE_MEDITATE_MAX_CHUNK_LINES,
    overlap: int = CODE_MEDITATE_OVERLAP_LINES,
) -> list[tuple[int, int, str]]:
    """Split text into overlapping line windows aligned to blank lines."""
    lines = text.splitlines()
    if not lines:
        return []
    windows: list[tuple[int, int, str]] = []
    total = len(lines)
    start = 0
    while start < total:
        end = min(total, start + max_lines)
        if end < total:
            # Prefer a blank-line boundary close to the window end, but do not
            # shrink the chunk below roughly two-thirds of its budget.
            earliest = max(start + max_lines // 2, end - 25)
            for candidate in range(end - 1, earliest - 1, -1):
                if not lines[candidate].strip():
                    end = candidate + 1
                    break
        body = "\n".join(lines[start:end]).rstrip()
        if body.strip():
            windows.append((start + 1, end, body))
        if end >= total:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = start + max(1, max_lines // 2)
        start = next_start
    return windows


def _python_outline(relative_path: str, text: str) -> str:
    """Describe a Python module's docstring and top-level definitions."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return f"# FILE: {relative_path}\n# Python source (unparsed outline)"

    lines = [f"# FILE: {relative_path}"]
    docstring = ast.get_docstring(tree)
    if docstring:
        lines.append(docstring.strip())
    entries: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            entries.append(f"def {node.name} — line {node.lineno}")
        elif isinstance(node, ast.ClassDef):
            entries.append(f"class {node.name} — line {node.lineno}")
        elif isinstance(node, ast.Assign):
            names = [
                target.id
                for target in node.targets
                if isinstance(target, ast.Name) and target.id.isupper()
            ]
            if names:
                entries.append(
                    f"constant {', '.join(names)} — line {node.lineno}"
                )
    if entries:
        lines.append("Top-level definitions:")
        lines.extend(f"- {entry}" for entry in entries)
    return "\n".join(lines)


def _html_outline(relative_path: str, text: str) -> str:
    """Describe an HTML page's JavaScript functions and main sections."""
    lines = [f"# FILE: {relative_path}"]
    title_match = re.search(
        r"<title>(.*?)</title>", text, re.IGNORECASE | re.DOTALL
    )
    if title_match:
        lines.append(f"Page title: {html.unescape(title_match.group(1).strip())}")
    functions = re.findall(
        r"(?m)^\s*(?:async\s+)?function\s+([A-Za-z_$][\w$]*)",
        text,
    )
    classes = re.findall(
        r"(?m)^\s*class\s+([A-Za-z_$][\w$]*)",
        text,
    )
    if functions:
        lines.append("JavaScript functions:")
        lines.append(", ".join(functions[:500]))
    if classes:
        lines.append("JavaScript classes:")
        lines.append(", ".join(classes[:200]))
    return "\n".join(lines)


def _outline_for(path: Path, relative_path: str, text: str) -> str:
    if path.suffix.lower() == ".py":
        return _python_outline(relative_path, text)
    return _html_outline(relative_path, text)


def _remove_old_trunks() -> None:
    try:
        for path in CODE_MEDITATE_DIR.glob("*.trunk"):
            path.unlink(missing_ok=True)
    except OSError:
        pass


def _build_code_meditate_trunks(
    files: list[Path], signature: str
) -> None:
    CODE_MEDITATE_DIR.mkdir(parents=True, exist_ok=True)
    _remove_old_trunks()
    sources: list[dict[str, object]] = []
    for path in files:
        relative_path = _relative_source(path)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        slug = _slug(relative_path)
        index = 1
        outline = _outline_for(path, relative_path, text)
        if outline.strip():
            _write_trunk(
                CODE_MEDITATE_DIR / f"{slug}.{index}.trunk",
                relative_path,
                "outline",
                outline,
            )
            index += 1
        for start, end, body in _line_windows(text):
            _write_trunk(
                CODE_MEDITATE_DIR / f"{slug}.{index}.trunk",
                relative_path,
                f"lines {start}-{end}",
                body,
            )
            index += 1
        sources.append(
            {
                "path": relative_path,
                "slug": slug,
                "trunks": index - 1,
            }
        )
    manifest = {
        "version": _MANIFEST_VERSION,
        "signature": signature,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
    }
    temp_path = CODE_MEDITATE_MANIFEST.with_suffix(".json.tmp")
    temp_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(CODE_MEDITATE_MANIFEST)


def _load_manifest_chunks(signature: str) -> list[chat.Chunk] | None:
    try:
        manifest = json.loads(
            CODE_MEDITATE_MANIFEST.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return None
    if (
        manifest.get("version") != _MANIFEST_VERSION
        or manifest.get("signature") != signature
    ):
        return None
    chunks: list[chat.Chunk] = []
    for source in manifest.get("sources", []):
        if not isinstance(source, dict):
            return None
        relative_path = str(source.get("path", ""))
        slug = str(source.get("slug", ""))
        try:
            trunk_count = int(source.get("trunks", 0))
        except (TypeError, ValueError):
            return None
        if not relative_path or not slug or trunk_count < 1:
            return None
        for index in range(1, trunk_count + 1):
            trunk_path = CODE_MEDITATE_DIR / f"{slug}.{index}.trunk"
            if not trunk_path.is_file():
                return None
            chunks.append(
                chat.Chunk(
                    video_id=relative_path,
                    index=index,
                    trunk_path=trunk_path,
                )
            )
    return chunks or None


def code_meditate_chunks(force: bool = False) -> list[chat.Chunk]:
    """Return the current code-tree chunks, rebuilding them when stale.

    The source-tree signature includes each file's mtime and size, so editing
    ``app/chat.html`` or any server component triggers a rebuild on the next
    time the mode is entered.  Trunks are written under
    ``.chat/code_meditate`` as required by the prompt.
    """
    files = code_meditate_sources()
    signature = _source_signature(files)
    with _CODE_MEDITATE_LOCK:
        cached_signature = str(_CODE_MEDITATE_CACHE.get("signature", ""))
        cached_chunks = _CODE_MEDITATE_CACHE.get("chunks", [])
        if (
            not force
            and cached_signature == signature
            and isinstance(cached_chunks, list)
            and cached_chunks
        ):
            return list(cached_chunks)

        chunks = None if force else _load_manifest_chunks(signature)
        if chunks is None:
            _build_code_meditate_trunks(files, signature)
            chunks = _load_manifest_chunks(signature) or []
            # A rebuilt corpus must not reuse a BM25 index keyed by old chunk
            # ids or stale source text, and the paragraph text cache is keyed
            # by trunk path, so clear it when the same paths are rewritten.
            chat.clear_bm25_cache()
            if hasattr(chat, "_read_paragraph_cached"):
                chat._read_paragraph_cached.cache_clear()
        _CODE_MEDITATE_CACHE["signature"] = signature
        _CODE_MEDITATE_CACHE["chunks"] = chunks
        return list(chunks)
