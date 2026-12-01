"""Bright Data MCP web search for the /brightdata_search command."""

from __future__ import annotations

from .core import *
from .brightdata_image_search import (
    BrightDataImageSearchError,
    _brightdata_call_tool,
    _redact_secret,
    _tool_payload,
)

BRIGHTDATA_SEARCH_RESULTS = 10
BRIGHTDATA_SEARCH_SOURCE_LABEL = "Bright Data search summary"
BRIGHTDATA_SEARCH_FEED = "https://brightdata.com"
BRIGHTDATA_OVERVIEW_MAX_CHARS = 8_000
BRIGHTDATA_SEARCH_ANSWER_MODEL = chat.ANSWER_MODEL
BRIGHTDATA_SEARCH_CONTEXT_CHARS = 12_000
BRIGHTDATA_OVERVIEW_STOP_MARKERS = (
    "show allshow less",
    "show more",
    "people also ask",
    "## web results",
    "## top stories",
    "## videos",
    "## images",
    "related searches",
    "what people are saying",
    "discover more",
    "more results",
)


BRIGHTDATA_SEARCH_SUMMARY_PROMPT = """You are a research assistant summarizing fresh Bright Data web search results.

Use only the excerpts below as evidence. Answer the search query in one concise
summary, roughly 100-180 words, using short paragraphs or bullets. Prefer the
most important current facts and avoid repeating the source list. Do not invent
facts, URLs, or products. If the excerpts are insufficient, say what is missing.

<search_results>
{context}
</search_results>

Search query: {question}

Answer:"""


class BrightDataSearchError(RuntimeError):
    """A Bright Data MCP search configuration or response error."""


BRIGHTDATA_GOOGLE_SEARCH_HOSTS = (
    ("www.google.com", "us"),
    ("www.google.co.uk", "uk"),
    ("www.google.ca", "ca"),
)


def _google_search_url(keyword: str, host: str, gl: str) -> str:
    return (
        f"https://{host}/search?q="
        + quote_plus(" ".join(str(keyword or "").split()))
        + f"&hl=en&gl={gl}"
    )


def _clean_ai_overview(content: str) -> str:
    """Extract the Google AI Overview block from fetched markdown."""
    text = str(content or "").replace("\r\n", "\n").replace("\r", "\n")
    lowered = text.casefold()
    marker_positions = [
        pos
        for pos in (
            lowered.find("**ai overview**"),
            lowered.find("ai mode replied:"),
        )
        if pos >= 0
    ]
    if not marker_positions:
        return ""
    start = min(marker_positions)
    section = text[start:]
    section_lower = section.casefold()
    stop_positions = [
        section_lower.find(marker)
        for marker in BRIGHTDATA_OVERVIEW_STOP_MARKERS
        if section_lower.find(marker) >= 0
    ]
    if stop_positions:
        section = section[: min(stop_positions)]

    lines: list[str] = []
    skip_source_block = False
    for raw in section.splitlines():
        line = raw.strip()
        if skip_source_block:
            if line:
                continue
            skip_source_block = False
            continue
        if line.startswith("* []("):
            skip_source_block = True
            continue
        line = re.sub(r"^\*?\s*\*\*AI Overview\*\*\s*$", "", line, flags=re.I)
        line = re.sub(r"^#+\s*AI Mode replied:\s*$", "", line, flags=re.I)
        line = re.sub(r"^Search Results\s*$", "", line, flags=re.I)
        line = re.sub(r"\\?\[Highlight (?:start|end)\\?\]", "", line, flags=re.I)
        line = re.sub(r"^(?:Show allShow less|Show more|Show all|Show less)$", "", line, flags=re.I)
        # Convert Google redirect markdown links to their visible label.
        line = re.sub(
            r"\[([^\]]*)\]\((?:/url\?|/goto\?|https?://)[^)]*\)",
            lambda match: match.group(1),
            line,
        )
        line = re.sub(r"\[\]\([^)]*\)", "", line)
        # A line that is only a source label with a citation count, such as
        # "Wikipedia +1", is UI chrome rather than overview prose.
        if re.fullmatch(r"[A-Z][\w .&'’()-]{0,80}\s+\+\d+", line):
            continue
        line = re.sub(r"\s+\+\d+\b", "", line)
        line = re.sub(r"\s+", " ", line).strip()
        line = re.sub(r"\s+([.,;:!?])", r"\1", line)
        if not line:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        lines.append(line)
    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if len(cleaned) > BRIGHTDATA_OVERVIEW_MAX_CHARS:
        cleaned = cleaned[:BRIGHTDATA_OVERVIEW_MAX_CHARS].rsplit(" ", 1)[0].rstrip() + "..."
    return cleaned


def brightdata_ai_overview(
    keyword: str,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Fetch the Google AI Overview for a query through Bright Data MCP."""
    keyword = " ".join(str(keyword or "").split())
    if not keyword:
        raise BrightDataSearchError("Missing search keyword.")
    on_progress = on_progress or (lambda _text: None)
    last_error = "Bright Data returned no Google AI Overview."
    for host, gl in BRIGHTDATA_GOOGLE_SEARCH_HOSTS:
        url = _google_search_url(keyword, host, gl)
        on_progress(
            f"[brightdata_search: fetching the Google AI Overview for "
            f"{keyword!r} through Bright Data MCP ({host})]"
        )
        try:
            result = _brightdata_call_tool(
                "web_fetch", {"url": url, "format": "markdown"}
            )
            payload, _raw = _tool_payload(result)
        except BrightDataImageSearchError as exc:
            last_error = _redact_secret(str(exc))
            if host != BRIGHTDATA_GOOGLE_SEARCH_HOSTS[-1][0]:
                on_progress(
                    "[brightdata_search: fetch failed; trying another "
                    "Google domain]"
                )
            continue
        except Exception as exc:
            last_error = _redact_secret(
                f"Bright Data Google AI Overview fetch failed: {exc}"
            )
            continue

        content = str(payload.get("content") or "")
        overview = _clean_ai_overview(content)
        if not overview:
            last_error = (
                "Bright Data returned the Google page but no AI Overview "
                "block was found for this query."
            )
            continue
        on_progress(
            f"[brightdata_search: extracted {len(overview):,} characters "
            "of Google AI Overview]"
        )
        return {
            "keyword": keyword,
            "url": url,
            "title": str(payload.get("title") or "").strip(),
            "overview": overview,
            "content_chars": len(content),
        }
    raise BrightDataSearchError(last_error)


def brightdata_search_summary_prompt(
    keyword: str, cards: list[dict]
) -> str:
    """Build a grounded, concise summary prompt from top search cards."""
    blocks: list[str] = []
    used = 0
    for index, card in enumerate(cards[:3], 1):
        block = (
            f"[{index}] {card.get('title', '')}\n"
            f"URL: {card.get('link', '')}\n"
            f"Site: {card.get('site', '')}\n"
            f"Excerpt: {card.get('summary', '')}"
        )
        if used + len(block) > BRIGHTDATA_SEARCH_CONTEXT_CHARS:
            break
        blocks.append(block)
        used += len(block)
    return BRIGHTDATA_SEARCH_SUMMARY_PROMPT.format(
        context="\n\n".join(blocks) or "(no search results)",
        question=" ".join(str(keyword or "").split()),
    )


def _result_cards(payload: dict, limit: int) -> list[dict]:
    raw_results = payload.get("organic")
    if not isinstance(raw_results, list):
        raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        return []
    cards: list[dict] = []
    seen: set[str] = set()
    for raw in raw_results:
        if not isinstance(raw, dict):
            continue
        link = str(
            raw.get("link") or raw.get("url") or raw.get("href") or ""
        ).strip()
        if not link.startswith(("http://", "https://")) or link in seen:
            continue
        seen.add(link)
        title = " ".join(
            str(raw.get("title") or raw.get("name") or link).split()
        )
        summary = " ".join(
            str(
                raw.get("description")
                or raw.get("snippet")
                or raw.get("summary")
                or ""
            ).split()
        )
        cards.append(
            {
                "title": title,
                "link": link,
                "site": urlparse(link).netloc,
                "summary": summary,
            }
        )
        if len(cards) >= limit:
            break
    return cards


def brightdata_web_search(
    keyword: str,
    num_results: int = BRIGHTDATA_SEARCH_RESULTS,
    on_progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Search Bing or Google through Bright Data's ``search_engine`` tool."""
    keyword = " ".join(str(keyword or "").split())
    if not keyword:
        return []
    num_results = max(1, min(int(num_results), 20))
    on_progress = on_progress or (lambda _text: None)
    last_error = "Bright Data returned no search results."

    for engine in ("google", "bing"):
        on_progress(
            f"[brightdata_search: searching {engine} for {keyword!r}]"
        )
        try:
            result = _brightdata_call_tool(
                "search_engine",
                {"query": keyword, "engine": engine},
            )
            payload, _raw = _tool_payload(result)
        except BrightDataImageSearchError as exc:
            last_error = str(exc)
            if engine == "bing":
                on_progress(
                    "[brightdata_search: Bing failed; trying Google]"
                )
                continue
            break
        cards = _result_cards(payload, num_results)
        if cards:
            on_progress(
                f"[brightdata_search: received {len(cards)} result(s) "
                f"from {engine}]"
            )
            return cards
        last_error = f"Bright Data {engine} returned no usable results."
        if engine == "bing":
            on_progress(
                "[brightdata_search: Bing returned no results; trying Google]"
            )

    raise BrightDataSearchError(last_error)
