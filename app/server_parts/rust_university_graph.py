"""Rust documentation knowledge graph for /rust_university.

The graph is built from the official Rust documentation tree
(https://doc.rust-lang.org/stable/) and stored under
``.chat/rust_university/knowledge_graph/rust_doc``.  Nodes are documentation
pages and edges are documentation links between those pages.  A question is
answered with documentation chunks that are first ranked directly and then
expanded through graph neighbours, so the model receives related Rust context
without adding a system prompt.
"""

from __future__ import annotations

import sys
from collections import defaultdict

from .core import *

SCRIPT_DIR_STR = str(SCRIPT_DIR)
if SCRIPT_DIR_STR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR_STR)

try:
    import rust_doc_search as _rust_docs
except Exception as _exc:  # pragma: no cover - optional documentation crawler
    _rust_docs = None
    _RUST_DOC_IMPORT_ERROR = str(_exc)
else:
    _RUST_DOC_IMPORT_ERROR = ""

RUST_GRAPH_DIR = (
    SCRIPT_DIR / ".chat" / "rust_university" / "knowledge_graph" / "rust_doc"
)
RUST_GRAPH_PATH = RUST_GRAPH_DIR / "graph.json"
RUST_GRAPH_VERSION = 2
RUST_GRAPH_MAX_AGE_SECONDS = 7 * 24 * 60 * 60
RUST_GRAPH_SOURCE = "https://doc.rust-lang.org/stable/"
RUST_GRAPH_TOP_CHUNKS = 4
RUST_GRAPH_NEIGHBOUR_CHUNKS = 2
RUST_GRAPH_NEIGHBOUR_PAGES = 12

_GRAPH_CACHE_LOCK = threading.Lock()
_GRAPH_CACHE_MTIME = 0.0
_GRAPH_CACHE_DATA: dict | None = None
_GRAPH_CACHE_CHUNKS: list[dict] | None = None
_GRAPH_CACHE_TOKENIZED: list[list[str]] | None = None
_GRAPH_CACHE_BM25 = None


def _rust_docs_module():
    if _rust_docs is None:
        raise RuntimeError(
            "rust_doc_search.py is unavailable"
            + (f": {_RUST_DOC_IMPORT_ERROR}" if _RUST_DOC_IMPORT_ERROR else "")
        )
    return _rust_docs


def _load_pages_from_cache() -> list[dict]:
    docs = _rust_docs_module()
    cache_root = Path(
        os.environ.get("RUST_DOC_SEARCH_CACHE", "~/.cache/rust_doc_search")
    ).expanduser()
    payload = docs.load_cache(docs.cache_path(cache_root))
    if payload and isinstance(payload.get("pages"), list):
        return payload["pages"]
    return []


RUST_RELEASE_TOML_URL = "https://static.rust-lang.org/dist/channel-rust-stable.toml"
RUST_RELEASE_NODE_ID = RUST_RELEASE_TOML_URL


def _fetch_rust_release(log: Callable[[str], None]) -> dict | None:
    """Fetch the authoritative current stable Rust version for the graph."""
    try:
        response = requests.get(
            RUST_RELEASE_TOML_URL,
            timeout=(5, 30),
            headers={"User-Agent": "personal-chatbot/1.0"},
        )
        response.raise_for_status()
        text = response.text
    except requests.RequestException as exc:
        log(f"[rust_university: could not fetch the Rust release channel: {exc}]")
        return None
    version_match = re.search(
        r"^\[pkg\.rust\]\s*\nversion\s*=\s*\"([^\"]+)\"",
        text,
        re.MULTILINE,
    )
    date_match = re.search(
        r'^date\s*=\s*"([^"]+)"', text, re.MULTILINE
    )
    if not version_match:
        return None
    version = version_match.group(1).strip()
    release_date = date_match.group(1).strip() if date_match else ""
    summary = (
        f"Current stable Rust version: {version}. "
        + (f"Stable release date: {release_date}. " if release_date else "")
        + "This is the latest stable version of Rust from the official Rust "
        "release channel. Use this current version when answering questions "
        "about the latest or current Rust release."
    )
    return {
        "version": version,
        "date": release_date,
        "source": RUST_RELEASE_TOML_URL,
        "summary": summary,
    }


def build_rust_university_knowledge_graph(
    log: Callable[[str], None] | None = None,
    *,
    refresh: bool = False,
) -> dict:
    """Build and save the Rust documentation knowledge graph.

    The existing rust_doc_search index is reused when available; otherwise the
    official documentation tree is crawled with the same bounded crawler.
    """
    docs = _rust_docs_module()
    log = log or (lambda _text: None)
    pages = [] if refresh else _load_pages_from_cache()
    if not pages:
        log("[rust_university: crawling Rust documentation for the knowledge graph]")
        pages = docs.crawl_docs(docs.DEFAULT_MAX_PAGES)
    if not pages:
        raise RuntimeError("Could not load Rust documentation pages")
    node_urls = {
        str(page.get("url") or "") for page in pages if page.get("url")
    }
    release = _fetch_rust_release(log)
    if release:
        node_urls.add(RUST_RELEASE_NODE_ID)
    edges: list[dict] = []
    seen_edges: set[tuple[str, str]] = set()
    for page in pages:
        source = str(page.get("url") or "").strip()
        if not source:
            continue
        for raw_target in page.get("links") or []:
            target = str(raw_target or "").strip()
            if not target or target not in node_urls or target == source:
                continue
            key = (source, target)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            edges.append({"source": source, "target": target, "weight": 1})
    nodes = []
    for page in pages:
        url = str(page.get("url") or "").strip()
        if not url:
            continue
        nodes.append(
            {
                "id": url,
                "url": url,
                "title": str(page.get("title") or url).strip(),
                "section": docs.section_for_url(url),
                "text": str(page.get("text") or ""),
            }
        )
    if release:
        nodes.append(
            {
                "id": RUST_RELEASE_NODE_ID,
                "url": RUST_RELEASE_NODE_ID,
                "title": "Current stable Rust release",
                "section": "release",
                "text": release["summary"],
            }
        )
        edges.append(
            {
                "source": RUST_RELEASE_NODE_ID,
                "target": "https://doc.rust-lang.org/book/ch01-01-installation.html",
                "weight": 2,
            }
        )
    payload = {
        "version": RUST_GRAPH_VERSION,
        "source": RUST_GRAPH_SOURCE,
        "built_at": time.time(),
        "release": release or {},
        "nodes": nodes,
        "edges": edges,
    }
    RUST_GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    temporary = RUST_GRAPH_PATH.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary.replace(RUST_GRAPH_PATH)
    log(
        f"[rust_university: saved knowledge graph with {len(nodes)} nodes and "
        f"{len(edges)} edges to {RUST_GRAPH_PATH}]"
    )
    return payload


def ensure_rust_university_knowledge_graph(
    log: Callable[[str], None] | None = None,
) -> dict:
    """Load the graph, rebuilding it when missing or older than a week."""
    if RUST_GRAPH_PATH.is_file():
        try:
            age = time.time() - RUST_GRAPH_PATH.stat().st_mtime
            data = json.loads(RUST_GRAPH_PATH.read_text(encoding="utf-8"))
            if (
                age <= RUST_GRAPH_MAX_AGE_SECONDS
                and int(data.get("version") or 0) == RUST_GRAPH_VERSION
            ):
                return data
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return build_rust_university_knowledge_graph(log)


def _load_graph() -> tuple[dict, list[dict], list[list[str]], object | None]:
    global _GRAPH_CACHE_MTIME, _GRAPH_CACHE_DATA, _GRAPH_CACHE_CHUNKS
    global _GRAPH_CACHE_TOKENIZED, _GRAPH_CACHE_BM25
    with _GRAPH_CACHE_LOCK:
        try:
            mtime = RUST_GRAPH_PATH.stat().st_mtime
        except OSError:
            mtime = 0.0
        if (
            _GRAPH_CACHE_DATA is not None
            and _GRAPH_CACHE_CHUNKS is not None
            and _GRAPH_CACHE_TOKENIZED is not None
            and mtime == _GRAPH_CACHE_MTIME
        ):
            return (
                _GRAPH_CACHE_DATA,
                _GRAPH_CACHE_CHUNKS,
                _GRAPH_CACHE_TOKENIZED,
                _GRAPH_CACHE_BM25,
            )
        if not RUST_GRAPH_PATH.is_file():
            ensure_rust_university_knowledge_graph()
        data = json.loads(RUST_GRAPH_PATH.read_text(encoding="utf-8"))
        pages = [
            {
                "url": node.get("url") or node.get("id"),
                "title": node.get("title") or node.get("url"),
                "text": node.get("text") or "",
            }
            for node in data.get("nodes") or []
            if isinstance(node, dict) and (node.get("url") or node.get("id"))
        ]
        docs = _rust_docs_module()
        chunks = docs.chunk_pages(pages)
        # Tokenize the whole corpus and build BM25 once per graph version.
        # Recomputing this for every question was the dominant retrieval cost.
        tokenized = [
            docs.tokenize(
                str(chunk.get("text") or "")
                + " "
                + str(chunk.get("title") or "")
            )
            for chunk in chunks
        ]
        bm25 = None
        if docs.BM25Okapi is not None and tokenized:
            bm25 = docs.BM25Okapi(tokenized)
        _GRAPH_CACHE_MTIME = RUST_GRAPH_PATH.stat().st_mtime
        _GRAPH_CACHE_DATA = data
        _GRAPH_CACHE_CHUNKS = chunks
        _GRAPH_CACHE_TOKENIZED = tokenized
        _GRAPH_CACHE_BM25 = bm25
        return data, chunks, tokenized, bm25


def _query_tokens(question: str) -> list[str]:
    docs = _rust_docs_module()
    tokens = docs.tokenize(question)
    return tokens or [str(question or "").strip().lower()]


def _rank_chunks(
    question: str,
    chunks: list[dict],
    limit: int,
    *,
    tokenized: list[list[str]] | None = None,
    bm25: object | None = None,
) -> list[tuple[float, dict]]:
    docs = _rust_docs_module()
    tokens = _query_tokens(question)
    if tokenized is None or len(tokenized) != len(chunks):
        tokenized = [
            docs.tokenize(
                str(chunk.get("text") or "")
                + " "
                + str(chunk.get("title") or "")
            )
            for chunk in chunks
        ]
        bm25 = None
    if not any(tokenized):
        return []
    if bm25 is not None:
        scores = list(bm25.get_scores(tokens))
    elif docs.BM25Okapi is not None:
        scores = list(docs.BM25Okapi(tokenized).get_scores(tokens))
    else:  # simple fallback used only when rank-bm25 is unavailable
        query_counts = _counts(tokens)
        scores = []
        for chunk_tokens in tokenized:
            chunk_counts = _counts(chunk_tokens)
            scores.append(
                sum(
                    chunk_counts.get(token, 0) * weight
                    for token, weight in query_counts.items()
                )
            )
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    selected = []
    seen_pages: dict[str, int] = {}
    for index in order:
        if len(selected) >= limit:
            break
        score = scores[index]
        if score <= 0:
            continue
        chunk = chunks[index]
        url = str(chunk.get("url") or "")
        if seen_pages.get(url, 0) >= 2:
            continue
        seen_pages[url] = seen_pages.get(url, 0) + 1
        selected.append((score, chunk))
    return selected


def _counts(tokens: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def _is_version_question(question: str) -> bool:
    lowered = str(question or "").lower()
    if "version" not in lowered:
        return False
    return "rust" in lowered or any(
        word in lowered
        for word in ("current", "latest", "newest", "stable", "release")
    )


def related_rust_context(question: str, *, max_chars: int = 8_000) -> str:
    """Return graph-expanded Rust documentation context for one question."""
    question = " ".join(str(question or "").split())
    if not question:
        return ""
    try:
        graph, chunks, tokenized, bm25 = _load_graph()
    except Exception:
        return ""
    if not chunks:
        return ""
    direct = _rank_chunks(
        question,
        chunks,
        RUST_GRAPH_TOP_CHUNKS,
        tokenized=tokenized,
        bm25=bm25,
    )
    if not direct:
        return ""
    direct_urls = {
        str(chunk.get("url") or "") for _score, chunk in direct
    }
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in graph.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if source and target:
            adjacency[source].add(target)
            adjacency[target].add(source)
    neighbour_urls: set[str] = set()
    for url in direct_urls:
        for neighbour in adjacency.get(url, set()):
            if neighbour not in direct_urls:
                neighbour_urls.add(neighbour)
            if len(neighbour_urls) >= RUST_GRAPH_NEIGHBOUR_PAGES:
                break
        if len(neighbour_urls) >= RUST_GRAPH_NEIGHBOUR_PAGES:
            break
    neighbour_chunks = [
        chunk for chunk in chunks if str(chunk.get("url") or "") in neighbour_urls
    ]
    neighbour = _rank_chunks(question, neighbour_chunks, RUST_GRAPH_NEIGHBOUR_CHUNKS)
    selected: list[tuple[float, dict]] = []
    seen: set[tuple[str, str]] = set()
    for score, chunk in [*direct, *neighbour]:
        key = (
            str(chunk.get("url") or ""),
            str(chunk.get("text") or "")[:160],
        )
        if key in seen:
            continue
        seen.add(key)
        selected.append((score, chunk))
    parts: list[str] = []
    used = 0
    release = graph.get("release") if isinstance(graph, dict) else None
    if _is_version_question(question) and isinstance(release, dict):
        release_block = (
            f"Source: {release.get('source') or RUST_RELEASE_TOML_URL}\n"
            "Title: Current stable Rust release\n"
            f"{release.get('summary') or ''}"
        ).strip()
        if release_block:
            parts.append(release_block)
            used += len(release_block)
    for _score, chunk in selected:
        if (
            isinstance(release, dict)
            and str(chunk.get("url") or "") == RUST_RELEASE_NODE_ID
        ):
            continue
        block = (
            f"Source: {chunk.get('url') or ''}\n"
            f"Title: {chunk.get('title') or ''}\n"
            f"{chunk.get('text') or ''}"
        ).strip()
        if not block:
            continue
        if used + len(block) > max_chars:
            remaining = max(0, max_chars - used)
            if remaining:
                parts.append(block[:remaining])
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


__all__ = [
    "RUST_GRAPH_DIR",
    "RUST_GRAPH_PATH",
    "RUST_RELEASE_TOML_URL",
    "build_rust_university_knowledge_graph",
    "ensure_rust_university_knowledge_graph",
    "related_rust_context",
]
