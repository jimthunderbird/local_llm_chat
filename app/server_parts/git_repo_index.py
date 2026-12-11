"""Lightweight repository index and retrieval for /learn_git_repo fast answers.

The index is intentionally cheap to build and to load. It stores file paths,
path/symbol tokens, manifest excerpts, and a README excerpt under
``.chat/git_repos/<repo_id>/index/repo_index.json``. Retrieval scores files by
path and symbol overlap, then reads only the most relevant line windows from
disk. This lets the backend answer common repository questions from injected
context without starting an exploratory pi tool loop.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

INDEX_VERSION = 1
MAX_INDEXED_FILE_BYTES = 4_000_000
MAX_INDEXED_FILES = 12_000
MAX_SYMBOLS_PER_FILE = 120
MAX_KEYWORDS_PER_FILE = 320
MANIFEST_EXCERPT_CHARS = 1_800
README_EXCERPT_CHARS = 2_400
MAX_SNIPPET_CHARS = 1_800
MAX_CONTEXT_CHARS = 7_000
MAX_RETRIEVED_FILES = 6

MANIFEST_NAMES = {
    "readme",
    "readme.md",
    "readme.txt",
    "agents.md",
    "claude.md",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "requirements.txt",
    "pipfile",
    "poetry.lock",
    "cargo.toml",
    "cargo.lock",
    "go.mod",
    "go.sum",
    "makefile",
    "composer.json",
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "cmakelists.txt",
    "tsconfig.json",
    "vite.config.js",
    "vite.config.ts",
    "next.config.js",
    "next.config.mjs",
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do",
    "does", "for", "from", "give", "has", "have", "how", "i", "in", "into",
    "is", "it", "its", "me", "my", "of", "on", "one", "or", "please", "show",
    "tell", "that", "the", "their", "them", "then", "there", "these", "this",
    "to", "use", "used", "using", "was", "we", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your", "about",
    "codebase", "repo", "repository", "project", "code", "file", "files",
    "work", "works", "working", "thing",
    "things", "sentence", "briefly", "explain", "describe", "list",
}

# Small query expansion table for words that do not appear literally in code.
SYNONYMS = {
    "chooser": ("dropdown", "select", "picker", "menu"),
    "dropdown": ("chooser", "select", "menu"),
    "picker": ("chooser", "select", "dropdown"),
    "stored": ("store", "save", "write", "persist"),
    "written": ("write", "save", "persist"),
    "repositories": ("repository", "repo"),
    "recently": ("recent", "history"),
    "css": ("style", "stylesheet"),
    "config": ("configuration", "setting", "settings"),
    "settings": ("config", "configuration"),
}

SYMBOL_PATTERNS = (
    re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*class\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_]\w*)\s*="),
    re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:pub\s+)?(?:struct|enum|trait|impl|type)\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:public|private|protected|static|final|abstract)\s+[\w<>\[\], ?]+\s+([A-Za-z_]\w*)\s*\("),
    re.compile(r"^\s*function\s+([A-Za-z_]\w*)\s*\("),
    re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_]\w*)"),
)


def _run_git(args: list[str], cwd: str | Path, timeout: int = 30) -> str:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if result.returncode != 0:
        return ""
    return result.stdout


def _safe_read_text(path: Path, max_bytes: int) -> str:
    try:
        data = path.read_bytes()[:max_bytes]
    except OSError:
        return ""
    if b"\x00" in data[:4096]:
        return ""
    return data.decode("utf-8", errors="replace")


def _identifier_tokens(value: str) -> list[str]:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(value or ""))
    parts = re.split(r"[^A-Za-z0-9]+", value)
    return [part.lower() for part in parts if len(part) >= 2]


def _tokenize(value: str, max_tokens: int = 48) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_./-]*", str(value or "")):
        candidates = [raw.lower()]
        candidates.extend(_identifier_tokens(raw))
        for candidate in candidates:
            if len(candidate) < 2 or candidate in STOPWORDS:
                continue
            if candidate in seen:
                continue
            seen.add(candidate)
            tokens.append(candidate)
            if max_tokens > 0 and len(tokens) >= max_tokens:
                return tokens
    return tokens


def _expand_query_tokens(tokens: list[str]) -> list[str]:
    """Add simple synonyms, plurals, and stemmed variants for retrieval."""
    expanded: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        candidates = [token, *SYNONYMS.get(token, ())]
        if token.endswith("ies") and len(token) > 4:
            candidates.append(token[:-3] + "y")
        elif token.endswith("s") and len(token) > 3:
            candidates.append(token[:-1])
        for candidate in candidates:
            if len(candidate) < 2 or candidate in seen:
                continue
            seen.add(candidate)
            expanded.append(candidate)
    return expanded


def _content_keywords(text: str, limit: int = MAX_KEYWORDS_PER_FILE) -> list[str]:
    """Return the most frequent content tokens for one file."""
    counts: Counter[str] = Counter()
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_./-]*", str(text or "")):
        for candidate in [raw.lower(), *_identifier_tokens(raw)]:
            if len(candidate) < 2 or candidate in STOPWORDS:
                continue
            counts[candidate] += 1
    return [token for token, _count in counts.most_common(limit)]


def _extract_symbols(text: str) -> list[str]:
    symbols: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        for pattern in SYMBOL_PATTERNS:
            match = pattern.match(line)
            if not match:
                continue
            symbol = match.group(1)
            if len(symbol) < 2 or symbol in seen:
                break
            seen.add(symbol)
            symbols.append(symbol)
            if len(symbols) >= MAX_SYMBOLS_PER_FILE:
                return symbols
            break
    return symbols


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temp_path, path)


def build_repo_index(repo_dir: str | Path, output_path: str | Path) -> dict:
    """Build and persist a lightweight repository index."""
    repo_path = Path(repo_dir)
    output = Path(output_path)
    file_list = _run_git(["ls-files"], repo_path)
    entries: list[dict] = []
    manifests: list[dict] = []
    readme: dict | None = None
    for rel in file_list.splitlines():
        rel = rel.strip()
        if not rel:
            continue
        if len(entries) >= MAX_INDEXED_FILES:
            break
        path = repo_path / rel
        try:
            stat = path.stat()
        except OSError:
            continue
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        entry = {
            "path": rel,
            "ext": suffix,
            "size": int(stat.st_size),
            "lines": 0,
            "symbols": [],
            "keywords": [],
        }
        if stat.st_size <= MAX_INDEXED_FILE_BYTES:
            text = _safe_read_text(path, MAX_INDEXED_FILE_BYTES)
            if text:
                entry["lines"] = text.count("\n") + 1
                entry["symbols"] = _extract_symbols(text)
                keywords = _content_keywords(text)
                if suffix in {".html", ".htm", ".css", ".scss", ".sass", ".less"}:
                    keywords = list(dict.fromkeys([*keywords, "css", "style", "stylesheet", "html"]))
                elif suffix in {".js", ".mjs", ".cjs", ".ts", ".tsx"}:
                    keywords = list(dict.fromkeys([*keywords, "javascript", "script", "frontend"]))
                entry["keywords"] = keywords
                lower_name = path.name.lower()
                if lower_name in MANIFEST_NAMES and len(manifests) < 12:
                    manifests.append(
                        {
                            "path": rel,
                            "text": text[:MANIFEST_EXCERPT_CHARS],
                        }
                    )
                if (
                    readme is None
                    and lower_name.startswith("readme")
                ):
                    readme = {
                        "path": rel,
                        "text": text[:README_EXCERPT_CHARS],
                    }
        entries.append(entry)

    top_dirs: dict[str, int] = {}
    for entry in entries:
        rel = entry["path"]
        if "/" in rel:
            top = rel.split("/", 1)[0]
            top_dirs[top] = top_dirs.get(top, 0) + 1
    payload = {
        "version": INDEX_VERSION,
        "repo_dir": str(repo_path),
        "built_at": time.time(),
        "file_count": len(entries),
        "files": entries,
        "manifests": manifests,
        "readme": readme,
        "top_level_dirs": [
            {"name": name, "files": count}
            for name, count in sorted(top_dirs.items())
        ],
    }
    _atomic_write_json(output, payload)
    return payload


def load_repo_index(path: str | Path) -> dict | None:
    """Load an index and add runtime token sets used by retrieval."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict) or data.get("version") != INDEX_VERSION:
        return None
    files = data.get("files")
    if not isinstance(files, list):
        return None
    for entry in files:
        if not isinstance(entry, dict):
            continue
        path_value = str(entry.get("path") or "")
        entry["_path_tokens"] = set(
            _tokenize(path_value)
        )
        entry["_symbol_tokens"] = set(
            _tokenize(" ".join(entry.get("symbols") or []), max_tokens=0)
        )
        entry["_keyword_tokens"] = set(entry.get("keywords") or [])
    return data


def _repo_map(index: dict, max_chars: int = 1_200) -> str:
    lines = [f"Repository files: {int(index.get('file_count') or 0)}"]
    dirs = index.get("top_level_dirs") or []
    if dirs:
        lines.append(
            "Top-level directories: "
            + ", ".join(
                f"{item.get('name')} ({item.get('files')})"
                for item in dirs[:20]
                if isinstance(item, dict)
            )
        )
    readme = index.get("readme")
    if isinstance(readme, dict) and readme.get("text"):
        lines.append(
            f"--- {readme.get('path')} (excerpt) ---\n"
            f"{readme.get('text')}"
        )
    for item in index.get("manifests") or []:
        if not isinstance(item, dict) or not item.get("text"):
            continue
        lines.append(
            f"--- {item.get('path')} (excerpt) ---\n"
            f"{item.get('text')}"
        )
    return "\n".join(lines)[:max_chars].rstrip()


def _score_entry(entry: dict, query_tokens: list[str], raw_query: str) -> float:
    path_value = str(entry.get("path") or "")
    path_lower = path_value.lower()
    path_tokens = entry.get("_path_tokens") or set()
    symbol_tokens = entry.get("_symbol_tokens") or set()
    keyword_tokens = entry.get("_keyword_tokens") or set()
    symbols_lower = [
        str(symbol).lower() for symbol in (entry.get("symbols") or [])
    ]
    score = 0.0
    for token in query_tokens:
        if token in path_tokens:
            score += 5.0
        elif token in path_lower:
            score += 2.0
        if token in symbol_tokens:
            score += 4.0
        elif any(token in symbol for symbol in symbols_lower):
            score += 1.0
        if token in keyword_tokens:
            score += 1.5
    base_name = path_lower.rsplit("/", 1)[-1]
    if base_name and base_name in raw_query:
        score += 14.0
    for token in query_tokens:
        if token in {"python", "py"} and path_lower.endswith(".py"):
            score += 1.0
        elif token in {"javascript", "js", "node"} and path_lower.endswith(
            (".js", ".mjs", ".cjs")
        ):
            score += 1.0
        elif token in {"typescript", "ts"} and path_lower.endswith(
            (".ts", ".tsx")
        ):
            score += 1.0
        elif token in {"go", "golang"} and path_lower.endswith(".go"):
            score += 1.0
        elif token in {"rust", "rs"} and path_lower.endswith(".rs"):
            score += 1.0
        elif token in {"php"} and path_lower.endswith(".php"):
            score += 1.0
    return score


def _line_windows(
    lines: list[str],
    query_tokens: list[str],
    primary_tokens: list[str] | None = None,
    radius: int = 4,
) -> list[tuple[int, int]]:
    """Pick high-signal line windows, preferring lines with multiple tokens."""
    windows: list[tuple[int, int]] = []
    lowered = [line.lower() for line in lines]

    def add_window(index: int) -> None:
        start = max(0, index - radius)
        end = min(len(lines), index + radius + 1)
        for pos, (old_start, old_end) in enumerate(windows):
            if end < old_start or start > old_end:
                continue
            windows[pos] = (min(start, old_start), max(end, old_end))
            return
        windows.append((start, end))

    primary = set(primary_tokens or query_tokens)
    multi: list[tuple[float, int]] = []
    single: list[tuple[str, list[int]]] = []
    for index, line in enumerate(lowered):
        hits = [token for token in query_tokens if token in line]
        if len(hits) >= 2:
            score = sum(2.0 if token in primary else 1.0 for token in hits)
            multi.append((score, index))
    for _score, index in sorted(multi, reverse=True)[:10]:
        add_window(index)
    for token in query_tokens:
        indices = [
            index for index, line in enumerate(lowered) if token in line
        ]
        if indices:
            single.append((token, indices))
    for _token, indices in single:
        for index in indices[:6]:
            add_window(index)
    if not windows:
        return [(0, min(len(lines), 80))]
    return windows


def _file_snippet(
    repo_dir: Path,
    entry: dict,
    query_tokens: list[str],
    max_chars: int,
    primary_tokens: list[str] | None = None,
) -> str:
    path = repo_dir / str(entry.get("path") or "")
    text = _safe_read_text(path, MAX_INDEXED_FILE_BYTES)
    if not text:
        return ""
    lines = text.splitlines()
    pieces: list[str] = []
    used = 0
    for start, end in _line_windows(lines, query_tokens, primary_tokens):
        header = (
            f"--- {entry.get('path')} (lines {start + 1}-{end}) ---\n"
        )
        body_lines = [
            f"{line_no}: {lines[line_no - 1]}"
            for line_no in range(start + 1, end + 1)
        ]
        block = header + "\n".join(body_lines) + "\n"
        if used + len(block) > max_chars:
            remaining = max_chars - used
            if remaining <= len(header) + 80:
                break
            block = block[:remaining].rstrip() + "\n"
        pieces.append(block)
        used += len(block)
        if used >= max_chars:
            break
    return "".join(pieces)


def retrieve_repo_context(
    index: dict,
    repo_dir: str | Path,
    question: str,
    *,
    max_chars: int = MAX_CONTEXT_CHARS,
    max_files: int = MAX_RETRIEVED_FILES,
) -> dict:
    """Return repository context, a confidence score, and selected files."""
    repo_path = Path(repo_dir)
    base_tokens = _tokenize(question)
    query_tokens = _expand_query_tokens(base_tokens)
    if not query_tokens:
        return {
            "context": "",
            "confidence": 0.0,
            "files": [],
            "tokens": [],
        }
    raw_query = str(question or "").lower()
    scored: list[tuple[float, dict]] = []
    for entry in index.get("files") or []:
        if not isinstance(entry, dict):
            continue
        score = _score_entry(entry, query_tokens, raw_query)
        if score > 0:
            scored.append((score, entry))
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return {
            "context": "",
            "confidence": 0.0,
            "files": [],
            "tokens": query_tokens,
        }

    top_score = scored[0][0]
    confidence = min(
        1.0,
        top_score / max(4.0, 4.0 * min(len(base_tokens), 6)),
    )
    map_text = _repo_map(index)
    remaining = max(0, max_chars - len(map_text) - 2)
    snippets: list[str] = []
    selected: list[str] = []
    for _score, entry in scored[: max(1, max_files)]:
        if remaining <= 200:
            break
        snippet = _file_snippet(
            repo_path,
            entry,
            query_tokens,
            min(MAX_SNIPPET_CHARS, remaining),
            base_tokens,
        )
        if not snippet:
            continue
        snippets.append(snippet)
        selected.append(str(entry.get("path") or ""))
        remaining -= len(snippet)
    context = "\n".join(part for part in (map_text, *snippets) if part)
    if not snippets:
        confidence = min(confidence, 0.2)
    snippet_text = "\n".join(snippets)
    return {
        "context": context[:max_chars].rstrip(),
        "map": map_text,
        "snippets": snippet_text[:max_chars].rstrip(),
        "confidence": round(confidence, 3),
        "files": selected,
        "tokens": query_tokens,
    }
