"""The /google_ai_search command."""

from __future__ import annotations

from .core import *
from .conversation import (
    build_context_envelope,
    format_envelope_memory,
    format_envelope_query_context,
)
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
        state = self.state
        force_new = bool(
            re.match(r"(?i)^(?:--new|new)(?:[:\s]+|$)", question)
        )
        reset_only = question.casefold() in {"new", "reset"}
        resolved = question
        if not force_new and not reset_only and state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[google_ai_search: interpreting the follow-up as: "
                    f"{resolution.question}]",
                )
                resolved = resolution.question
        envelope = build_context_envelope(
            state,
            question,
            resolved,
            turn_id=state.turn_seq + 1,
            previous_turn_id=state.turn_seq,
            revision=state.conversation_revision,
        )
        allow_native = bool(
            state.can_continue_native("google_ai_mode")
            and not force_new
            and not reset_only
        )
        if reset_only:
            # "new"/"reset" clears the provider thread but does not commit a
            # turn, so drop the app fence too.
            state.engine_threads.pop("google_ai_mode", None)
        memory = (
            ""
            if force_new or reset_only
            else format_envelope_query_context(envelope)
        )
        self._sse_text(
            "log",
            "[google_ai_search: asking Google AI Mode for the full answer]",
        )
        try:
            result = google_ai_search(
                resolved,
                log=lambda text: self._sse_text("log", text),
                session_id=state.session_id,
                allow_native=allow_native,
                context=memory,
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
        state.engine_cooldowns.pop("google_ai_mode", None)
        state.latest_answer = answer
        state.latest_sources = []
        if not reset_only:
            state.record_turn(
                question,
                resolved,
                answer,
                engine="google_ai_mode",
                attempts=[
                    {
                        "engine": "google_ai_mode",
                        "outcome": "answered",
                        "native_thread": bool(result.get("followup")),
                    }
                ],
            )
