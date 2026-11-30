"""The /brightdata_search command."""

from __future__ import annotations

from .core import *
from .brightdata_search import (
    BRIGHTDATA_SEARCH_FEED,
    BRIGHTDATA_SEARCH_SOURCE_LABEL,
    BrightDataSearchError,
    brightdata_web_search,
)


class HandlerBrightDataSearchMixin:
    def _command_brightdata_search(self, argument: str) -> None:
        """Search the web through the Bright Data MCP server."""
        keyword = " ".join(str(argument or "").split())
        if not keyword:
            self._sse_text(
                "output",
                "\nUsage: /brightdata_search <keyword>\n"
                "Example: /brightdata_search python asyncio\n"
                "Example: /brightdata_search rust ownership\n",
            )
            return

        self._sse_text(
            "log",
            f"[brightdata_search: searching the web for {keyword!r}]",
        )
        try:
            results = brightdata_web_search(
                keyword,
                on_progress=lambda text: self._sse_text("log", text),
            )
        except BrightDataSearchError as exc:
            self._sse_text("log", f"[brightdata_search: {exc}]")
            search_url = (
                "https://www.bing.com/search?q=" + quote_plus(keyword)
            )
            self._sse(
                "news",
                {
                    "type": "start",
                    "source": BRIGHTDATA_SEARCH_SOURCE_LABEL,
                    "feed": BRIGHTDATA_SEARCH_FEED,
                    "sources": [BRIGHTDATA_SEARCH_SOURCE_LABEL],
                    "docs": True,
                    "docs_label": BRIGHTDATA_SEARCH_SOURCE_LABEL,
                },
            )
            message = (
                "Bright Data search did not return results. Open the live "
                "Bing results page for this query."
            )
            self._sse(
                "news",
                {
                    "type": "item",
                    "index": 1,
                    "title": f"Bing Search: {keyword}",
                    "link": search_url,
                    "source": "Bing",
                    "summary": message,
                    "docs": True,
                    "docs_label": BRIGHTDATA_SEARCH_SOURCE_LABEL,
                },
            )
            self._sse(
                "news",
                {"type": "paragraph", "index": 1, "text": message},
            )
            self._sse("news", {"type": "item_end", "index": 1})
            self._sse("news", {"type": "done"})
            self._sse_text(
                "output",
                "\n/brightdata_search: direct search failed; the Bing "
                "results URL was returned instead.\n",
            )
            return

        sites = sorted(
            {
                str(result.get("site") or "").strip()
                for result in results
                if str(result.get("site") or "").strip()
            }
        )
        self._sse(
            "news",
            {
                "type": "start",
                "source": BRIGHTDATA_SEARCH_SOURCE_LABEL,
                "feed": BRIGHTDATA_SEARCH_FEED,
                "sources": sites or [BRIGHTDATA_SEARCH_SOURCE_LABEL],
                "docs": True,
                "docs_label": BRIGHTDATA_SEARCH_SOURCE_LABEL,
            },
        )
        for index, result in enumerate(results, 1):
            source = str(result.get("site") or "").strip()
            source = source or BRIGHTDATA_SEARCH_SOURCE_LABEL
            self._sse(
                "news",
                {
                    "type": "item",
                    "index": index,
                    "title": result["title"],
                    "link": result["link"],
                    "source": source,
                    "summary": result["summary"],
                    "docs": True,
                    "docs_label": BRIGHTDATA_SEARCH_SOURCE_LABEL,
                },
            )
            if result["summary"]:
                self._sse(
                    "news",
                    {
                        "type": "paragraph",
                        "index": index,
                        "text": result["summary"],
                    },
                )
            self._sse("news", {"type": "item_end", "index": index})
        self._sse("news", {"type": "done"})
