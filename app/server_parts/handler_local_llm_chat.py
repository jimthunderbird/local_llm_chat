"""The /local_llm_chat command: four answers per question."""

from __future__ import annotations

from .core import *
from .local_llm_chat import (
    ARTICLE_SECTION_TITLE,
    BOOK_SECTION_TITLE,
    DIRECT_SECTION_TITLE,
    ELECTRICIAN_SECTION_TITLE,
    LOCAL_LLM_CHAT_MODEL,
    answer_direct,
    answer_from_articles,
    answer_from_books,
    answer_from_electrician,
)


class HandlerLocalLLMChatMixin:
    def _command_local_llm_chat(self, argument: str) -> None:
        """Start, stop, or query the four-section local chat mode."""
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
                    "to get all four answers.\n",
                )
                return
            self._enter_local_llm_chat_mode()
            self._sse("meta", state.snapshot())
            self._sse_text(
                "output",
                "\n/local_llm_chat mode is on. Every question now returns "
                f"four sections: {DIRECT_SECTION_TITLE} "
                f"({LOCAL_LLM_CHAT_MODEL}), {BOOK_SECTION_TITLE} "
                "(.chat/pdf_books/trunks), "
                f"{ELECTRICIAN_SECTION_TITLE} "
                "(.chat/electrician_university/knowlege), and "
                f"{ARTICLE_SECTION_TITLE} (.chat/articles_cache). "
                "Use /local_llm_chat off to return to normal chat.\n",
            )
            return

        was_on = state.local_llm_chat_mode
        if not was_on:
            self._enter_local_llm_chat_mode()
            self._sse("meta", state.snapshot())
        self._run_local_llm_chat_question(value)

    def _enter_local_llm_chat_mode(self) -> None:
        """Switch to the four-section mode and clear prior context."""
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
        state.clear_context()

    def _section_text(self, title: str, body: str) -> str:
        """Return one section's final Markdown (its body was already streamed)."""
        return f"## {title}\n\n{body}\n\n"

    def _run_local_llm_chat_question(self, question: str) -> None:
        """Answer one question with the four required sections."""
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output",
                "\nAsk a question to get answers from the local chat model, "
                "book knowledge, electrician university knowledge, and "
                "article knowledge.\n",
            )
            return

        resolved = question
        if state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[/local_llm_chat: interpreting the follow-up as: "
                    f"{resolution.question}]",
                )
                resolved = resolution.question

        emit = lambda text: self._sse_text("delta", text)
        parts: list[str] = []

        self._sse_text("delta", f"## {DIRECT_SECTION_TITLE}\n\n")
        self._sse_text(
            "log",
            f"[/local_llm_chat: answering from {LOCAL_LLM_CHAT_MODEL} "
            "without retrieval]",
        )
        try:
            direct = answer_direct(resolved, emit)
        except Exception as exc:
            direct = f"Local chat model answer failed: {exc}"
            self._sse_text("delta", direct)
        parts.append(self._section_text(DIRECT_SECTION_TITLE, direct))

        self._sse_text("delta", f"\n## {BOOK_SECTION_TITLE}\n\n")
        self._sse_text(
            "log",
            "[/local_llm_chat: searching .chat/pdf_books/trunks]",
        )
        try:
            books = answer_from_books(resolved, emit) or (
                "The book knowledge did not produce an answer for this "
                "question."
            )
        except Exception as exc:
            books = f"Book knowledge answer failed: {exc}"
            self._sse_text("delta", books)
        parts.append(self._section_text(BOOK_SECTION_TITLE, books))

        self._sse_text("delta", f"\n## {ELECTRICIAN_SECTION_TITLE}\n\n")
        self._sse_text(
            "log",
            "[/local_llm_chat: searching "
            ".chat/electrician_university/knowlege]",
        )
        try:
            electrician = answer_from_electrician(resolved, emit) or (
                "The electrician university knowledge did not produce an "
                "answer for this question."
            )
        except Exception as exc:
            electrician = f"Electrician university knowledge answer failed: {exc}"
            self._sse_text("delta", electrician)
        parts.append(
            self._section_text(ELECTRICIAN_SECTION_TITLE, electrician)
        )

        self._sse_text("delta", f"\n## {ARTICLE_SECTION_TITLE}\n\n")
        self._sse_text(
            "log",
            "[/local_llm_chat: searching .chat/articles_cache]",
        )
        try:
            articles = answer_from_articles(resolved, emit) or (
                "The article knowledge did not produce an answer for this "
                "question."
            )
        except Exception as exc:
            articles = f"Article knowledge answer failed: {exc}"
            self._sse_text("delta", articles)
        parts.append(self._section_text(ARTICLE_SECTION_TITLE, articles))

        answer = "".join(parts).strip()
        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = None
        state.record_turn(
            question,
            resolved,
            answer,
            engine="local_llm_chat",
        )
