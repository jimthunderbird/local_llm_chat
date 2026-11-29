"""Code-tree meditation mode for the /code_meditate command."""

from __future__ import annotations

from .core import *
from .code_meditate import (
    CODE_MEDITATE_CONTEXT_TOKENS,
    CODE_MEDITATE_DEPTH,
    CODE_MEDITATE_MODEL,
    CODE_MEDITATE_PROMPT_PREFIX,
    CODE_MEDITATE_PROMPT_SUFFIX,
    code_meditate_chunks,
    code_meditate_signature,
)


class HandlerCodeMeditateMixin:
    def _command_code_meditate(self, argument: str) -> None:
        """Start, stop, or query the repository code meditation mode."""
        state = self.state
        value = " ".join(argument.split())
        normalized = value.casefold()
        if normalized in {"off", "stop", "exit", "disable", "disabled"}:
            if not state.code_meditate_mode:
                self._sse_text(
                    "output",
                    "\nCode meditation mode is already off; normal chat "
                    "is active.\n",
                )
                return
            state.code_meditate_mode = False
            self._reset_code_meditate_context()
            self._sse("meta", state.snapshot())
            self._sse_text(
                "output",
                "\nCode meditation mode is off; normal chat is back.\n",
            )
            return
        if normalized in {"", "on", "start", "enable", "enabled"}:
            if state.code_meditate_mode:
                self._sse_text(
                    "output",
                    "\nCode meditation mode is already on. Ask a question "
                    "about the app source tree.\n",
                )
                return
            if not self._enter_code_meditate_mode():
                return
            self._sse("meta", state.snapshot())
            self._sse_text(
                "output",
                "\nCode meditation mode is on. Ask about app/chat.html, "
                "app/chat_server.py, app/server_parts/*.py, or chat.py; "
                "answers use the indexed source trunks under "
                ".chat/code_meditate. Use /code_meditate off to return to "
                "normal chat.\n",
            )
            return

        was_on = state.code_meditate_mode
        if not was_on and not self._enter_code_meditate_mode():
            return
        self._sse("meta", state.snapshot())
        self._run_code_meditate_question(value)

    def _enter_code_meditate_mode(self) -> bool:
        state = self.state
        # Entering the mode is a fresh context, and it must take precedence
        # over the other dedicated modes until it is turned off.
        state.sat_mode = False
        state.moonbit_mode = False
        state.claude_university_mode = False
        state.anthem_mode = False
        state.united_healthcare_mode = False
        state.exa_mode = False
        state.clear_context()
        self._sse_text(
            "log",
            "[code_meditate: indexing app/chat.html, app/chat_server.py, "
            "app/server_parts/*.py, and chat.py]",
        )
        try:
            chunks = code_meditate_chunks()
        except Exception as exc:
            message = f"Code meditation indexing failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            return False
        if not chunks:
            self._sse_text(
                "output",
                "\nNo code trunks were created from the app source tree.\n",
            )
            return False
        state.code_meditate_chunks = chunks
        state.code_meditate_mode = True
        state.cache.clear()
        self._sse_text(
            "log",
            f"[code_meditate: {len(chunks):,} code trunk(s) indexed under "
            ".chat/code_meditate]",
        )
        return True

    def _leave_code_meditate_mode(self) -> None:
        """Leave code meditation when another chat scope takes over."""
        state = self.state
        if state.code_meditate_mode:
            state.code_meditate_mode = False
            state.code_meditate_chunks = []

    def _reset_code_meditate_context(self) -> None:
        state = self.state
        state.code_meditate_chunks = []
        state.clear_context()

    def _run_code_meditate_question(self, question: str) -> None:
        """Answer one question from the indexed repository code trunks."""
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output",
                "\nAsk a question about the app source tree, such as "
                "\"how does /refresh clear context?\" or "
                "\"where is the /news handler?\"\n",
            )
            return

        chunks = state.code_meditate_chunks
        if not chunks:
            try:
                chunks = code_meditate_chunks()
            except Exception as exc:
                message = f"Code meditation indexing failed: {exc}"
                self._sse_text("output", f"\n{message}\n")
                state.latest_answer = message
                state.latest_sources = []
                state.latest_benchmark = None
                state.record_turn(question, question, message)
                return
            state.code_meditate_chunks = chunks

        resolved = question
        if state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[code_meditate: interpreting the follow-up as: "
                    f"{resolution.question}]",
                )
                resolved = resolution.question

        self._sse_text(
            "log",
            f"[code_meditate: searching {len(chunks):,} code trunk(s) from "
            "the app source tree]",
        )
        stats: dict = {}
        cache_key = (
            "code_meditate",
            code_meditate_signature(),
            resolved,
            state.conversation_revision,
            state.depth,
            state.max_context_tokens,
        )
        try:
            answer, sources = chat.answer(
                resolved,
                chunks,
                depth=CODE_MEDITATE_DEPTH,
                max_context_tokens=CODE_MEDITATE_CONTEXT_TOKENS,
                cache=state.cache,
                cache_key=cache_key,
                stats=stats,
                model=CODE_MEDITATE_MODEL,
                think=False,
                prompt_prefix=CODE_MEDITATE_PROMPT_PREFIX,
                prompt_suffix=CODE_MEDITATE_PROMPT_SUFFIX,
                disable_filter=True,
                emit=lambda text: self._sse_text("delta", text),
                log=lambda text: self._sse_text("log", text),
            )
        except Exception as exc:
            message = f"Code meditation answer failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message)
            return

        if not answer:
            message = (
                "I could not find matching code in app/chat.html, "
                "app/chat_server.py, or app/server_parts/*.py. Try naming "
                "a command, handler, endpoint, function, or file."
            )
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message)
            return

        state.latest_answer = answer
        state.latest_sources = sources
        state.latest_benchmark = stats
        state.record_turn(question, resolved, answer)
