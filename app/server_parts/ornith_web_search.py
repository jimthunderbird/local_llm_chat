"""Ollama native web search for /ornith_web_search.

The command invokes Ollama's built-in web-search capability and streams a
summary from ornith-1.5:35b with thinking disabled.  The number of sources,
the per-source excerpt length, and the summary length can be configured
inside the question.
"""

from __future__ import annotations

import json

import requests

from .core import *

ORNITH_WEB_SEARCH_MODEL = "ornith-1.5:35b"
ORNITH_WEB_SEARCH_SUMMARY_MODEL = "ornith-1.5:35b"
ORNITH_WEB_SEARCH_MAX_RESULTS = 3
ORNITH_WEB_SEARCH_CONTENT_WORDS = 400
ORNITH_WEB_SEARCH_SUMMARY_WORDS = 255
ORNITH_WEB_SEARCH_SOURCES_RANGE = (1, 10)
ORNITH_WEB_SEARCH_SOURCE_WORDS_RANGE = (20, 2_000)
ORNITH_WEB_SEARCH_SUMMARY_WORDS_RANGE = (30, 1_000)
ORNITH_WEB_SEARCH_CACHE_TTL = 300.0
_ORNITH_WEB_SEARCH_CACHE: dict[str, tuple[float, dict]] = {}
_ORNITH_WEB_SEARCH_CACHE_LOCK = threading.Lock()


class OrnithWebSearchError(RuntimeError):
    """An Ollama web-search API error."""


def _search_api_key() -> str:
    return (
        os.environ.get("OLLAMA_CLOUD_API_KEY")
        or os.environ.get("OLLAMA_API_KEY")
        or ""
    ).strip()


_WORD_COSTS: dict[str, int] | None = None
_WORD_COSTS_LOCK = threading.Lock()
_SPLIT_CACHE: dict[str, str] = {}
_SPLIT_CACHE_LOCK = threading.Lock()
_LONG_TOKEN_MIN = 32
_LONG_TOKEN_MAX_WORD = 24
_CHUNK_COST = 1_000_000


def _load_word_costs() -> dict[str, int]:
    """Load the English Corner frequency list as word-cost ranks."""
    global _WORD_COSTS
    with _WORD_COSTS_LOCK:
        if _WORD_COSTS is not None:
            return _WORD_COSTS
        costs: dict[str, int] = {}
        path = SCRIPT_DIR / "englishcorner" / "corpus" / "50k_english_words.txt"
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                for rank, line in enumerate(handle, 1):
                    word = line.strip().casefold()
                    if word and word not in costs:
                        costs[word] = rank
        except OSError:
            costs = {}
        _WORD_COSTS = costs
        return costs


def _split_segment(segment: str) -> list[str]:
    if len(segment) < _LONG_TOKEN_MIN or not re.search(r"[A-Za-z]", segment):
        return [segment]
    costs = _load_word_costs()
    if not costs or segment.casefold() in costs:
        return [segment]
    length = len(segment)
    inf = 10**12
    best: list[int] = [inf] * (length + 1)
    back: list[int] = [-1] * (length + 1)
    best[0] = 0
    for start in range(length):
        if best[start] >= inf:
            continue
        for end in range(
            min(length, start + _LONG_TOKEN_MAX_WORD), start, -1
        ):
            piece = segment[start:end]
            key = piece.casefold()
            if piece.isdigit():
                word_cost = 1
            else:
                word_cost = costs.get(key)
                if word_cost is None:
                    continue
            candidate = best[start] + word_cost + _CHUNK_COST
            if candidate < best[end]:
                best[end] = candidate
                back[end] = start
    if best[length] >= inf:
        return [segment]
    pieces: list[str] = []
    cursor = length
    while cursor > 0:
        previous = back[cursor]
        if previous < 0:
            return [segment]
        pieces.append(segment[previous:cursor])
        cursor = previous
    pieces.reverse()
    if len(pieces) < 2:
        return [segment]
    return pieces


def _repair_token(token: str) -> str:
    if len(token) < _LONG_TOKEN_MIN:
        return token
    if any(char in token for char in "/:@#_=\\"):
        return token
    if not re.search(r"[A-Za-z]", token):
        return token
    with _SPLIT_CACHE_LOCK:
        cached = _SPLIT_CACHE.get(token)
        if cached is not None:
            return cached
    pieces = re.split(r"([.!?;:]+)", token)
    output: list[str] = []
    for piece in pieces:
        if not piece:
            continue
        if re.fullmatch(r"[.!?;:]+", piece):
            output.append(piece)
            continue
        prefix_match = re.match(r"^([^A-Za-z0-9]+)(.*?)([^A-Za-z0-9]+)$", piece, re.S)
        if prefix_match:
            prefix, core, suffix = prefix_match.groups()
            split = _split_segment(core)
            output.append(prefix + " ".join(split) + suffix)
        else:
            output.append(" ".join(_split_segment(piece)))
    repaired = "".join(output)
    with _SPLIT_CACHE_LOCK:
        if len(_SPLIT_CACHE) >= 512:
            _SPLIT_CACHE.clear()
        _SPLIT_CACHE[token] = repaired
    return repaired


def _sanitize_text(text: str) -> str:
    """Repair rare model outputs that concatenate many words without spaces."""
    return re.sub(r"\S+", lambda match: _repair_token(match.group(0)), text)


class _StreamingWordSanitizer:
    """Buffer streamed text to a word boundary, then repair long tokens."""

    def __init__(self, on_delta: Callable[[str], None]) -> None:
        self.on_delta = on_delta
        self.buffer = ""
        self.text = ""

    def _emit(self, text: str) -> None:
        if not text:
            return
        self.text += text
        self.on_delta(text)

    def push(self, text: str) -> None:
        self.buffer += text
        cut = max(
            self.buffer.rfind(" "),
            self.buffer.rfind("\n"),
            self.buffer.rfind("\t"),
            self.buffer.rfind("\r"),
        )
        if cut < 0:
            return
        complete = self.buffer[: cut + 1]
        self.buffer = self.buffer[cut + 1 :]
        self._emit(_sanitize_text(complete))

    def flush(self) -> None:
        if self.buffer:
            self._emit(_sanitize_text(self.buffer))
            self.buffer = ""


def _summary_stream(
    messages: list[dict],
    on_delta: Callable[[str], None],
    num_predict: int,
) -> str:
    """Stream a summary from the summary model with thinking disabled."""
    payload = {
        "model": ORNITH_WEB_SEARCH_SUMMARY_MODEL,
        "messages": messages,
        "stream": True,
        "think": False,
        "keep_alive": chat.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": 0.0,
            "num_ctx": 8192,
            "num_predict": num_predict,
        },
    }
    sanitizer = _StreamingWordSanitizer(on_delta)
    try:
        with requests.post(
            f"{chat.OLLAMA_HOST}/api/chat",
            json=payload,
            timeout=(10, 240),
            stream=True,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue
                if data.get("error"):
                    raise OrnithWebSearchError(
                        f"Ollama summary error: {data['error']}"
                    )
                message = data.get("message")
                content = (
                    str(message.get("content") or "")
                    if isinstance(message, dict)
                    else ""
                )
                if content:
                    sanitizer.push(content)
                if data.get("done"):
                    break
    except requests.RequestException as exc:
        raise OrnithWebSearchError(
            f"Could not reach Ollama at {chat.OLLAMA_HOST}: {exc}"
        ) from exc
    sanitizer.flush()
    return sanitizer.text.strip()


_OPTION_FLAG_RE = re.compile(
    r"(?i)(?:^|\s)--(sources|source[-_]words|words[-_]per[-_]source|"
    r"summary[-_]words)\s+(\d+)\b"
)
_OPTION_KEY_RE = re.compile(
    r"(?i)\b(sources|source_count|num_sources|results|source_words|"
    r"words_per_source|excerpt_words|per_source_words|summary_words|summary)"
    r"\s*=\s*(\d+)\b"
)
_OPTION_NATURAL_PATTERNS = (
    (
        "sources",
        re.compile(
            r"(?i)\b(?:top|first|get|fetch|return|with|use|take)\s+"
            r"(\d+)\s+(?:sources?|results?)\b"
        ),
    ),
    (
        "sources",
        re.compile(r"(?i)\b(\d+)\s+(?:sources?|results?)\b"),
    ),
    (
        "source_words",
        re.compile(
            r"(?i)\b(\d+)\s+words?\s+(?:per|each|for each)\s+"
            r"(?:source|result|excerpt)s?\b"
        ),
    ),
    (
        "source_words",
        re.compile(r"(?i)\b(\d+)\s+words?\s+each\b"),
    ),
    (
        "source_words",
        re.compile(
            r"(?i)\b(?:source|result|excerpt)\s+words?\s*"
            r"(?:[:=]|of|at)?\s*(\d+)\b"
        ),
    ),
    (
        "source_words",
        re.compile(
            r"(?i)\b(?:source|result|excerpt)s?\s+(?:of|at|with)?\s*"
            r"(\d+)\s+words?\b"
        ),
    ),
    (
        "source_words",
        re.compile(
            r"(?i)\b(\d+)[- ]word\s+(?:source|result|excerpt)s?\b"
        ),
    ),
    (
        "summary_words",
        re.compile(
            r"(?i)\b(?:summary|summarize|summarise)\b[^0-9]{0,40}"
            r"(\d+)\s*words?\b"
        ),
    ),
    (
        "summary_words",
        re.compile(r"(?i)\b(\d+)[- ]word\s+summary\b"),
    ),
    (
        "summary_words",
        re.compile(r"(?i)\b(\d+)\s+words?\s+summary\b"),
    ),
)
_OPTION_FLAG_KEYS = {
    "sources": "sources",
    "source-words": "source_words",
    "source_words": "source_words",
    "words-per-source": "source_words",
    "words_per_source": "source_words",
    "summary-words": "summary_words",
    "summary_words": "summary_words",
}
_OPTION_KEY_KEYS = {
    "sources": "sources",
    "source_count": "sources",
    "num_sources": "sources",
    "results": "sources",
    "source_words": "source_words",
    "words_per_source": "source_words",
    "excerpt_words": "source_words",
    "per_source_words": "source_words",
    "summary_words": "summary_words",
    "summary": "summary_words",
}


def _clamp_option(value: int, limits: tuple[int, int], default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(limits[0], min(number, limits[1]))


def parse_search_options(text: str) -> tuple[str, dict]:
    """Extract per-query search configuration and return the clean keyword.

    Supported forms include ``--sources 5``, ``sources=5``,
    ``--source-words 200``, ``summary_words=150``, and natural phrases such as
    “top 5 sources”, “200 words per source”, and “summary in 150 words”.
    """
    original = " ".join(str(text or "").split())
    options = {
        "sources": ORNITH_WEB_SEARCH_MAX_RESULTS,
        "source_words": ORNITH_WEB_SEARCH_CONTENT_WORDS,
        "summary_words": ORNITH_WEB_SEARCH_SUMMARY_WORDS,
    }
    spans: list[tuple[int, int]] = []

    def add_span(start: int, end: int) -> bool:
        if any(start < right and end > left for left, right in spans):
            return False
        spans.append((start, end))
        return True

    for match in _OPTION_FLAG_RE.finditer(original):
        key = _OPTION_FLAG_KEYS.get(match.group(1).casefold())
        if key and add_span(match.start(), match.end()):
            options[key] = int(match.group(2))
    for match in _OPTION_KEY_RE.finditer(original):
        key = _OPTION_KEY_KEYS.get(match.group(1).casefold())
        if key and add_span(match.start(), match.end()):
            options[key] = int(match.group(2))
    for key, pattern in _OPTION_NATURAL_PATTERNS:
        for match in pattern.finditer(original):
            if add_span(match.start(), match.end()):
                options[key] = int(match.group(1))

    options["sources"] = _clamp_option(
        options["sources"], ORNITH_WEB_SEARCH_SOURCES_RANGE,
        ORNITH_WEB_SEARCH_MAX_RESULTS,
    )
    options["source_words"] = _clamp_option(
        options["source_words"], ORNITH_WEB_SEARCH_SOURCE_WORDS_RANGE,
        ORNITH_WEB_SEARCH_CONTENT_WORDS,
    )
    options["summary_words"] = _clamp_option(
        options["summary_words"], ORNITH_WEB_SEARCH_SUMMARY_WORDS_RANGE,
        ORNITH_WEB_SEARCH_SUMMARY_WORDS,
    )

    parts: list[str] = []
    cursor = 0
    for start, end in sorted(spans):
        parts.append(original[cursor:start])
        cursor = end
    parts.append(original[cursor:])
    keyword = " ".join(" ".join(parts).split()).strip(" ,;:-")
    return keyword, options


def ollama_web_search(
    query: str, max_results: int, content_words: int = ORNITH_WEB_SEARCH_CONTENT_WORDS
) -> list[dict]:
    """Execute Ollama's built-in web_search tool through ollama.com."""
    query = " ".join(str(query or "").split())
    if not query:
        return []
    key = _search_api_key()
    if not key:
        raise OrnithWebSearchError(
            "Ollama web search is unavailable: set OLLAMA_CLOUD_API_KEY or "
            "OLLAMA_API_KEY."
        )
    max_results = max(
        1, min(int(max_results or ORNITH_WEB_SEARCH_MAX_RESULTS), 10)
    )
    try:
        response = requests.post(
            "https://ollama.com/api/web_search",
            json={"query": query, "max_results": max_results},
            headers={"Authorization": f"Bearer {key}"},
            timeout=(10, 45),
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise OrnithWebSearchError(
            f"Ollama web search failed: {exc}"
        ) from exc
    except ValueError as exc:
        raise OrnithWebSearchError(
            "Ollama web search returned invalid JSON."
        ) from exc
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        return []
    cards: list[dict] = []
    for item in results[:max_results]:
        if not isinstance(item, dict):
            continue
        title = " ".join(str(item.get("title") or "").split())
        url = str(item.get("url") or "").strip()
        content = " ".join(str(item.get("content") or "").split())
        words = content.split()
        if len(words) > content_words:
            content = " ".join(words[: content_words - 1]) + " ..."
        if title or url or content:
            cards.append({"title": title, "url": url, "content": content})
    return cards


def format_web_search_results(query: str, results: list[dict]) -> str:
    lines = [f'Search results for "{query}":']
    for index, card in enumerate(results, 1):
        title = str(card.get("title") or "").strip()
        url = str(card.get("url") or "").strip()
        content = str(card.get("content") or "").strip()
        lines.append(f"{index}. {title or url or 'Result'}")
        if url:
            lines.append(f"URL: {url}")
        if content:
            lines.append(f"Content: {content}")
        lines.append("")
    return "\n".join(lines).strip() or "No web search results were found."


def format_source_list(results: list[dict]) -> str:
    """List the source URLs for the returned results."""
    urls: list[str] = []
    seen: set[str] = set()
    for card in results:
        url = str(card.get("url") or "").strip()
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    if not urls:
        return ""
    return "Sources:\n" + "\n".join(f"- {url}" for url in urls)


def _cache_key(keyword: str, options: dict, include_sources: bool) -> str:
    return "|".join(
        (
            keyword.casefold(),
            str(options["sources"]),
            str(options["source_words"]),
            str(options["summary_words"]),
            "sources" if include_sources else "summary-only",
        )
    )


def _cached_result(
    keyword: str, options: dict, include_sources: bool
) -> dict | None:
    key = _cache_key(keyword, options, include_sources)
    now = time.time()
    with _ORNITH_WEB_SEARCH_CACHE_LOCK:
        cached = _ORNITH_WEB_SEARCH_CACHE.get(key)
        if cached is None:
            return None
        saved_at, result = cached
        if now - saved_at > ORNITH_WEB_SEARCH_CACHE_TTL:
            _ORNITH_WEB_SEARCH_CACHE.pop(key, None)
            return None
        return dict(result)


def _save_cached_result(
    keyword: str, options: dict, include_sources: bool, result: dict
) -> None:
    key = _cache_key(keyword, options, include_sources)
    with _ORNITH_WEB_SEARCH_CACHE_LOCK:
        if len(_ORNITH_WEB_SEARCH_CACHE) >= 32:
            oldest = min(
                _ORNITH_WEB_SEARCH_CACHE,
                key=lambda item: _ORNITH_WEB_SEARCH_CACHE[item][0],
            )
            _ORNITH_WEB_SEARCH_CACHE.pop(oldest, None)
        _ORNITH_WEB_SEARCH_CACHE[key] = (time.time(), dict(result))


def ornith_web_search(
    keyword: str,
    on_progress: Callable[[str], None] | None = None,
    on_delta: Callable[[str], None] | None = None,
    *,
    include_sources: bool = True,
) -> dict:
    """Search Ollama's web_search results and stream a 255-word summary."""
    keyword, options = parse_search_options(keyword)
    if not keyword:
        raise OrnithWebSearchError("Missing search keyword.")
    on_progress = on_progress or (lambda _text: None)
    on_delta = on_delta or (lambda _text: None)
    cached = _cached_result(keyword, options, include_sources)
    if cached is not None:
        on_progress("[ornith_web_search: returning cached results]")
        on_delta(str(cached.get("answer") or ""))
        return cached

    on_progress(
        "[ornith_web_search: config "
        f"sources={options['sources']} "
        f"source_words={options['source_words']} "
        f"summary_words={options['summary_words']}]"
    )
    on_progress(f"[ornith_web_search: searching the web for {keyword!r}]")
    results = ollama_web_search(
        keyword, options["sources"], options["source_words"]
    )
    if not results:
        raise OrnithWebSearchError(
            "Ollama's web_search tool returned no usable results."
        )
    on_progress(f"[ornith_web_search: received {len(results)} result(s)]")
    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "Use only the supplied web search results. Write one "
                f"factual summary of exactly {options['summary_words']} "
                "words. Organize it into 2-4 short paragraphs separated by "
                "blank lines. Use normal spaces between every word and never "
                "concatenate words. Do not exceed the limit. No preamble or "
                "headings."
            ),
        },
        {
            "role": "user",
            "content": (
                f"<search_results>\n"
                f"{format_web_search_results(keyword, results)}\n"
                f"</search_results>\n\n"
                f"Write a {options['summary_words']}-word summary "
                f"that answers: {keyword}. Use 2-4 short paragraphs "
                "separated by blank lines."
            ),
        },
    ]
    on_progress(
        "[ornith_web_search: summarizing with "
        f"{ORNITH_WEB_SEARCH_SUMMARY_MODEL}]"
    )
    num_predict = max(
        128, min(1_800, int(options["summary_words"] * 1.3) + 48)
    )
    answer = _summary_stream(messages, on_delta, num_predict)
    if not answer:
        raise OrnithWebSearchError(
            "The summary model returned an empty summary."
        )
    if include_sources:
        sources = format_source_list(results)
        if sources:
            block = "\n\n" + sources
            on_delta(block)
            answer = answer.rstrip() + block
    result = {
        "answer": answer,
        "results": results,
        "queries": [keyword],
        "options": dict(options),
        "model": ORNITH_WEB_SEARCH_SUMMARY_MODEL,
    }
    _save_cached_result(keyword, options, include_sources, result)
    return result


__all__ = [
    "ORNITH_WEB_SEARCH_MODEL",
    "ORNITH_WEB_SEARCH_SUMMARY_MODEL",
    "OrnithWebSearchError",
    "format_source_list",
    "format_web_search_results",
    "ollama_web_search",
    "ornith_web_search",
]
