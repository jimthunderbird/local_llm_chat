"""The /local_llm_chat command: answers directly from the local model."""

from __future__ import annotations

import re

from .core import *
from .local_llm_chat import (
    LOCAL_LLM_CHAT_MODEL,
    RELATED_VIDEO_TIMEOUT_SECONDS,
    ROLLING_CONTEXT_WORDS,
    answer_direct,
    build_rolling_context,
)


_UNRESOLVED_REFERENCE = re.compile(
    r"\b(?:it|its|this|that|these|those|they|them|their|former|latter)\b",
    re.IGNORECASE,
)


def _previous_question(turns: list[dict]) -> str:
    """Return the most recent user question carried in the conversation."""
    for turn in reversed(turns or []):
        candidate = " ".join(
            str(
                turn.get("resolved_question") or turn.get("question") or ""
            ).split()
        )
        if candidate:
            return candidate
    return ""


class HandlerLocalLLMChatMixin:
    def _command_local_llm_chat(self, argument: str) -> None:
        """Start, stop, or query the local-model chat mode."""
        state = self.state
        value = " ".join(argument.split())
        normalized = value.casefold()
        if normalized in {"off", "stop", "exit", "disable", "disabled"}:
            if not state.local_llm_chat_mode:
                self._sse_text(
                    "output",
                    "\n/local_llm_chat mode is already off; normal chat "
                    "is active.\n",
                )
                return
            state.local_llm_chat_mode = False
            state.clear_context()
            self._sse("meta", state.snapshot())
            self._sse_text(
                "output",
                "\n/local_llm_chat mode is off; normal chat is back.\n",
            )
            return
        if normalized in {"", "on", "start", "enable", "enabled"}:
            if state.local_llm_chat_mode:
                self._sse_text(
                    "output",
                    "\n/local_llm_chat mode is already on. Ask a question "
                    "to get an answer from the local chat model.\n",
                )
                return
            self._enter_local_llm_chat_mode()
            self._sse("meta", state.snapshot())
            self._sse_text(
                "output",
                "\n/local_llm_chat mode is on. Every question is answered "
                f"directly by {LOCAL_LLM_CHAT_MODEL} without retrieval. "
                "Use /local_llm_chat off to return to normal chat.\n",
            )
            return

        was_on = state.local_llm_chat_mode
        if not was_on:
            self._enter_local_llm_chat_mode()
            self._sse("meta", state.snapshot())
        self._run_local_llm_chat_question(value)

    def _enter_local_llm_chat_mode(self) -> None:
        """Switch to the local-model mode and clear prior context."""
        state = self.state
        state.sat_mode = False
        state.moonbit_mode = False
        state.claude_university_mode = False
        state.code_meditate_mode = False
        state.anthem_mode = False
        state.united_healthcare_mode = False
        state.research_with_news_mode = False
        state.exa_mode = False
        state.local_llm_chat_mode = True
        # A previous Rust/Go/PHP answer may have left a documentation
        # language on the session. Local answers are not documentation
        # backed: keeping that value makes the browser hide the local
        # progress logs and show a "thinking..." indicator instead.
        state.code_language = ""
        state.clear_context()

    def _run_local_llm_chat_question(self, question: str) -> None:
        """Answer one question directly from the local model."""
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output",
                "\nAsk a question to get an answer from the local chat "
                "model.\n",
            )
            return

        resolved = question
        if state.conversation:
            try:
                resolution = state.resolve_question(question)
            except Exception as exc:
                # Follow-up resolution is an optimization. A failure must not
                # prevent the local model from answering the original text.
                self._sse_text(
                    "log",
                    "[/local_llm_chat: could not resolve the follow-up "
                    f"context ({exc}); using the question as written]",
                )
            else:
                if resolution.question != question:
                    self._sse_text(
                        "log",
                        "[/local_llm_chat: interpreting the follow-up as: "
                        f"{resolution.question}]",
                    )
                    resolved = resolution.question

        # prompts/local_llm_chat.prompt task.small_rolling_context: keep the
        # last 400 words spoken before this question as rolling context.
        rolling_context = build_rolling_context(
            state.conversation, state.conversation_summary
        )
        if rolling_context:
            self._sse_text(
                "log",
                "[/local_llm_chat: carrying the last "
                f"{min(ROLLING_CONTEXT_WORDS, len(rolling_context.split()))} "
                "word(s) of the conversation as rolling context]",
            )

        self._sse_text(
            "log",
            f"[/local_llm_chat: answering from {LOCAL_LLM_CHAT_MODEL} "
            "without retrieval]",
        )
        try:
            answer = answer_direct(
                resolved,
                lambda text: self._sse_text("delta", text),
                context=rolling_context,
            )
        except Exception as exc:
            answer = f"Local chat model answer failed: {exc}"
            self._sse_text("delta", answer)

        answer = (answer or "").strip()
        if not answer:
            # Never finish with an empty entry: the browser would keep the
            # answer blank and can keep its progress indicator visible.
            answer = (
                "The local model returned an empty answer. "
                "Please try rephrasing the question."
            )
            self._sse_text("delta", answer)
        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = None
        previous_question = _previous_question(state.conversation)
        state.record_turn(
            question,
            resolved,
            answer,
            engine="local_llm_chat",
        )
        self._suggest_related_videos(resolved, previous_question)

    def _suggest_related_videos(
        self, question: str, previous_question: str = ""
    ) -> None:
        """Show four relevant YouTube videos below a local-model answer.

        prompts/local_llm_chat.prompt task.youtube_video_after_answer: each
        answer is followed by four videos. Every card carries a Learn button,
        and clicking it opens the player modal whose right column offers
        Learn, Chat, and the Realtime Transcript (live caption) switch.

        ``question`` is the standalone (follow-up-resolved) question, so a
        follow-up such as "what is its usage" searches for the resolved topic
        instead of the bare pronoun. If resolution still left a pronoun, the
        previous turn's question is prepended for extra context.
        """
        keyword = " ".join(str(question or "").split())[:160]
        if not keyword:
            return
        if _UNRESOLVED_REFERENCE.search(keyword):
            previous = " ".join(str(previous_question or "").split())
            if previous and previous.casefold() != keyword.casefold():
                keyword = f"{previous} {keyword}"[:160]
                self._sse_text(
                    "log",
                    "[/local_llm_chat: anchoring related-video search to "
                    f"the previous question: {keyword}]",
                )
        try:
            videos = self._cached_youtube_search(
                keyword,
                4,
                timeout=RELATED_VIDEO_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            self._sse_text(
                "log",
                "[/local_llm_chat: could not load related YouTube videos: "
                f"{exc}]",
            )
            return
        items = list(videos[:4])
        if not items:
            return
        self._sse(
            "videos",
            {
                "keyword": keyword,
                "items": items,
                "has_more": False,
                "pending": False,
                "heading": "YouTube videos · related to your question",
                "note": (
                    f"{len(items)} result"
                    f"{'' if len(items) == 1 else 's'} · click a video to "
                    "learn, chat, or read its live caption"
                ),
            },
        )
