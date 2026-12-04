"""Command handler for /web_fetch_mcp."""

from __future__ import annotations

from .core import *
from .retrieval import news_id_for_item, news_is_learned
from .web_fetch_mcp import (
    WebFetchMCPError,
    build_web_fetch_item,
    fetch_web_page_markdown,
)


class HandlerWebFetchMCPMixin:
    def _command_web_fetch_mcp(self, argument: str) -> None:
        """Fetch a URL through the Fetch MCP server and open the reader modal."""
        raw = str(argument or "").strip()
        if (
            len(raw) >= 2
            and raw[0] == raw[-1]
            and raw[0] in {"'", '"'}
        ):
            raw = raw[1:-1]
        if not raw or not re.match(r"^https?://", raw, re.IGNORECASE):
            self._sse_text(
                "output",
                "\nUsage: /web_fetch_mcp <web_url>\n"
                "Fetches the page through the official Fetch MCP server and "
                "opens it in the article reader.\n",
            )
            return
        self._sse_text("log", f"[web_fetch_mcp: fetching {raw}]")
        try:
            markdown = fetch_web_page_markdown(raw)
        except (WebFetchMCPError, ValueError, RuntimeError) as exc:
            self._sse_text("error", f"\n/web_fetch_mcp: {exc}\n")
            return
        if not markdown.strip():
            self._sse_text(
                "output",
                "\n/web_fetch_mcp: the page returned no readable content.\n",
            )
            return
        item = build_web_fetch_item(raw, markdown)
        try:
            news_id = news_id_for_item(item)
        except ValueError:
            news_id = ""
        item["news_id"] = news_id
        item["learned"] = bool(news_id and news_is_learned(news_id))
        self._sse("article", {"item": item})
