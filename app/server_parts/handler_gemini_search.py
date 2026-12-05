"""The /gemini_search command."""

from __future__ import annotations

from .core import *
from .gemini_search import (
    GEMINI_MODEL,
    GeminiSearchError,
    gemini_search,
    gemini_usage_report,
    gemini_usage_today,
)


class HandlerGeminiSearchMixin:
    def _command_gemini_search(self, argument: str) -> None:
        question = " ".join(str(argument or "").split())
        if not question or question.casefold() in {
            "help",
            "--help",
            "-h",
            "usage",
            "--usage",
            "status",
        }:
            used, limit, today = gemini_usage_today()
            self._sse_text(
                "output",
                "\nUsage: /gemini_search <question>\n"
                "Sends the question to Google Gemini "
                f"{GEMINI_MODEL} (free tier) and streams its answer.\n"
                "Usage: /gemini_search usage\n"
                f"Today ({today}, Pacific Time): {used}/{limit} searches.\n"
                + ("\n" + gemini_usage_report() + "\n"
                   if question.casefold() in {"usage", "--usage", "status"}
                   else ""),
            )
            return

        self._sse_answer_source(
            source="gemini_search",
            label="Google Gemini",
            model=GEMINI_MODEL,
            detail="Answer streamed directly from the Google Gemini API",
        )
        self._sse_text(
            "log",
            f"[gemini_search: asking {GEMINI_MODEL}]",
        )
        try:
            result = gemini_search(
                question,
                emit=lambda text: self._sse_text("delta", text),
            )
        except (GeminiSearchError, ValueError) as exc:
            self._sse_text("error", f"\n/gemini_search: {exc}\n")
            return

        answer = str(result.get("answer") or "").strip()
        if not answer:
            self._sse_text(
                "error", "\n/gemini_search: Gemini returned no answer.\n"
            )
            return
        actual_model = str(result.get("model") or "").strip()
        if actual_model and actual_model != GEMINI_MODEL:
            self._sse_text(
                "log",
                f"[gemini_search: {GEMINI_MODEL} was unavailable; "
                f"answered by {actual_model}]",
            )
        self._sse_text(
            "log",
            "[gemini_search: used "
            f"{result.get('used')}/{result.get('limit')} today "
            f"({result.get('date')}, Pacific Time)]",
        )
        self.state.latest_answer = answer
        self.state.latest_sources = []
        self.state.latest_benchmark = None
        self.state.record_turn(
            question,
            question,
            answer,
            engine="gemini_search",
        )
