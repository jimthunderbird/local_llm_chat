"""The /ornith_web_search command."""

from __future__ import annotations

from .core import *
from .ornith_web_search import (
    ORNITH_WEB_SEARCH_SUMMARY_MODEL,
    OrnithWebSearchError,
    ornith_web_search,
)


class HandlerOrnithWebSearchMixin:
    def _command_ornith_web_search(self, argument: str) -> None:
        """Search with Ornith's web_search tool and summarize with 35b."""
        keyword = " ".join(str(argument or "").split())
        if not keyword:
            self._sse_text(
                "output",
                "\nUsage: /ornith_web_search <keyword>\n"
                "Examples:\n"
                "  /ornith_web_search latest ollama release\n"
                "  /ornith_web_search rust ownership sources=5 "
                "source_words=200 summary_words=150\n"
                "  /ornith_web_search top 5 sources, 200 words each, "
                "summary in 150 words: rust ownership\n"
                "Uses Ornith's built-in web_search tool, streams a summary "
                "from ornith-1.5:35b, and lists the source URLs.\n",
            )
            return

        state = self.state
        source_sent = False

        def emit_answer(text: str) -> None:
            nonlocal source_sent
            if not text:
                return
            if not source_sent:
                self._sse_answer_source(
                    source="ornith_web_search",
                    label="Ornith web search summary",
                    model=ORNITH_WEB_SEARCH_SUMMARY_MODEL,
                    detail=(
                        "Configured summary from ornith-1.5:35b over Ollama's "
                        "native web_search results, with source URLs"
                    ),
                )
                source_sent = True
            self._sse_text("delta", text)

        try:
            result = ornith_web_search(
                keyword,
                on_progress=lambda text: self._sse_text("log", text),
                on_delta=emit_answer,
            )
        except OrnithWebSearchError as exc:
            message = f"Ornith web search failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(
                f"/ornith_web_search {keyword}",
                f"/ornith_web_search {keyword}",
                message,
                engine="ornith_web_search",
            )
            return

        answer = str(result.get("answer") or "").strip()
        if not answer:
            message = "Ornith web search returned an empty summary."
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(
                f"/ornith_web_search {keyword}",
                f"/ornith_web_search {keyword}",
                message,
                engine="ornith_web_search",
            )
            return

        if not source_sent:
            self._sse_answer_source(
                source="ornith_web_search",
                label="Ornith web search summary",
                model=ORNITH_WEB_SEARCH_SUMMARY_MODEL,
                detail=(
                    "Configured summary from ornith-1.5:35b over Ollama's "
                    "native web_search results, with source URLs"
                ),
            )
            self._sse_text("delta", answer + "\n")
        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = {
            "model": ORNITH_WEB_SEARCH_SUMMARY_MODEL,
            "context_tokens": chat.estimate_tokens(answer),
            "trunks": len(result.get("results") or []),
            "candidates": len(result.get("results") or []),
        }
        state.record_turn(
            f"/ornith_web_search {keyword}",
            f"/ornith_web_search {keyword}",
            answer,
            engine="ornith_web_search",
        )
