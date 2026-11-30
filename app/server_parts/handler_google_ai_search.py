"""The /google_ai_search command."""

from __future__ import annotations

from .core import *
from .google_ai_search import google_ai_search


class HandlerGoogleAISearchMixin:
    def _command_google_ai_search(self, argument: str) -> None:
        question = " ".join(str(argument or "").split())
        if not question:
            self._sse_text(
                "output",
                "\nUsage: /google_ai_search <question>\n"
                "Opens Google AI Mode in a headless browser, asks the "
                "question directly, and displays the full answer text.\n"
                "Follow-up questions continue the current AI Mode thread. "
                "Use new <question> to start a fresh thread.\n",
            )
            return
        self._sse_text(
            "log",
            "[google_ai_search: asking Google AI Mode for the full answer]",
        )
        try:
            result = google_ai_search(
                question, log=lambda text: self._sse_text("log", text)
            )
        except (ValueError, RuntimeError, OSError) as exc:
            self._sse_text("error", f"\n/google_ai_search: {exc}\n")
            return

        answer = str(result.get("answer") or "").strip()
        screenshot = str(result.get("screenshot") or "").strip()
        if screenshot:
            self._sse_text("log", f"[google_ai_search: saved {screenshot}]")
        if not answer:
            reason = str(
                result.get("reason")
                or "AI Mode did not return any answer text"
            )
            self._sse_text(
                "output",
                f"\nGoogle AI Mode: {reason}\n",
            )
            return
        self._sse_text("delta", answer + "\n")
        images = result.get("images")
        if isinstance(images, list) and images:
            self._sse("gallery", {"items": images})
            self._sse_text(
                "log",
                f"[google_ai_search: {len(images)} carousel image(s)]",
            )
        self.state.latest_answer = answer
        self.state.latest_sources = []
