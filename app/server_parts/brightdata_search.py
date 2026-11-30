"""Bright Data MCP web search for the /brightdata_search command."""

from __future__ import annotations

from .core import *
from .brightdata_image_search import (
    BrightDataImageSearchError,
    _brightdata_call_tool,
    _tool_payload,
)

BRIGHTDATA_SEARCH_RESULTS = 10
BRIGHTDATA_SEARCH_SOURCE_LABEL = "Bright Data Search"
BRIGHTDATA_SEARCH_FEED = "https://brightdata.com"


class BrightDataSearchError(RuntimeError):
    """A Bright Data MCP search configuration or response error."""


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

    for engine in ("bing", "google"):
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
