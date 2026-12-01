"""The /brightdata_search command."""

from __future__ import annotations

from .core import *
from .brightdata_search import (
    BRIGHTDATA_SEARCH_ANSWER_MODEL,
    BRIGHTDATA_SEARCH_SOURCE_LABEL,
    BrightDataSearchError,
    brightdata_search_summary_prompt,
    brightdata_web_search,
)


class HandlerBrightDataSearchMixin:
    def _command_brightdata_search(self, argument: str) -> None:
        """Summarize the top Bright Data search results for a keyword."""
        keyword = " ".join(str(argument or "").split())
        if not keyword:
            self._sse_text(
                "output",
                "\nUsage: /brightdata_search <keyword>\n"
                "Example: /brightdata_search what is the capital of japan\n"
                "Example: /brightdata_search rust ownership\n"
                "Returns a concise summary of the top 3 Bright Data search "
                "results, followed by their URLs and excerpts.\n",
            )
            return
        self._run_brightdata_search(keyword)

    def _run_brightdata_search(self, keyword: str) -> None:
        state = self.state
        self._sse_text(
            "log",
            f"[brightdata_search: searching for {keyword!r} through "
            "Bright Data MCP]",
        )
        try:
            results = brightdata_web_search(
                keyword,
                num_results=3,
                on_progress=lambda text: self._sse_text("log", text),
            )
        except BrightDataSearchError as exc:
            message = f"Bright Data search failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(
                f"/brightdata_search {keyword}",
                f"/brightdata_search {keyword}",
                message,
                engine="brightdata_search",
            )
            return

        results = [card for card in results if isinstance(card, dict)][:3]
        if not results:
            message = "Bright Data returned no usable search results."
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(
                f"/brightdata_search {keyword}",
                f"/brightdata_search {keyword}",
                message,
                engine="brightdata_search",
            )
            return

        prompt = brightdata_search_summary_prompt(keyword, results)
        self._sse_answer_source(
            source="brightdata_search",
            label=BRIGHTDATA_SEARCH_SOURCE_LABEL,
            model=BRIGHTDATA_SEARCH_ANSWER_MODEL,
            detail=(
                "Concise summary of the top 3 Bright Data search results"
            ),
        )
        metrics: dict = {}
        try:
            summary = chat.stream_answer(
                prompt,
                model=BRIGHTDATA_SEARCH_ANSWER_MODEL,
                metrics=metrics,
                emit=lambda text: self._sse_text("delta", text),
                think=False,
            )
        except Exception as exc:
            message = f"Bright Data search summary failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(
                f"/brightdata_search {keyword}",
                f"/brightdata_search {keyword}",
                message,
                engine="brightdata_search",
            )
            return

        sources_block = self._brightdata_sources_block(results)
        self._sse_text("delta", "\n\n" + sources_block + "\n")
        answer = summary.rstrip() + "\n\n" + sources_block
        state.latest_answer = answer
        state.latest_sources = []
        metrics["context_tokens"] = chat.estimate_tokens(prompt)
        metrics["trunks"] = len(results)
        metrics["candidates"] = len(results)
        state.latest_benchmark = metrics
        state.record_turn(
            f"/brightdata_search {keyword}",
            f"/brightdata_search {keyword}",
            answer,
            engine="brightdata_search",
        )

    @staticmethod
    def _brightdata_sources_block(results: list[dict]) -> str:
        count = len(results)
        lines = [f"### Top {count} source{'s' if count != 1 else ''}"]
        for index, card in enumerate(results, 1):
            title = " ".join(str(card.get("title") or "Source").split())
            title = title.replace("[", "(").replace("]", ")")
            link = str(card.get("link") or "").strip()
            excerpt = " ".join(str(card.get("summary") or "").split())
            if len(excerpt) > 280:
                excerpt = excerpt[:280].rstrip() + "..."
            if link:
                lines.append(f"{index}. [{title}]({link})")
            else:
                lines.append(f"{index}. {title}")
            if excerpt:
                lines.append(f"   {excerpt}")
        return "\n".join(lines)
