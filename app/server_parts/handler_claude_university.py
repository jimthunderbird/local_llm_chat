"""claude.com chat mode for the /claude_university command."""

from __future__ import annotations

from .core import *
from .conversation import format_conversation
from .claude_university import (
    CLAUDE_UNIVERSITY_MODEL,
    CLAUDE_UNIVERSITY_NUM_CTX,
    claude_university_answer_prompt,
    claude_university_context,
)


class HandlerClaudeUniversityMixin:
    def _command_claude_university(self, argument: str) -> None:
        """Start, stop, or query the claude.com knowledge mode."""
        state = self.state
        value = " ".join(argument.split())
        normalized = value.casefold()
        if normalized in {"off", "stop", "exit", "disable", "disabled"}:
            if not state.claude_university_mode:
                self._sse_text(
                    "output",
                    "\nClaude University mode is already off; normal chat "
                    "is active.\n",
                )
                return
            state.claude_university_mode = False
            self._reset_claude_university_context()
            self._sse("meta", state.snapshot())
            self._sse_text(
                "output",
                "\nClaude University mode is off; normal chat is back.\n",
            )
            return
        if normalized in {"", "on", "start", "enable", "enabled"}:
            if state.claude_university_mode:
                self._sse_text(
                    "output",
                    "\nClaude University mode is already on. Ask a question "
                    "about Claude.\n",
                )
                return
            self._enter_claude_university_mode()
            self._sse("meta", state.snapshot())
            self._sse_text(
                "output",
                "\nClaude University mode is on. Ask about Claude, Claude "
                "Code, Cowork, Skills, pricing, the Claude Platform, or "
                "Claude Academy; answers use https://claude.com/ and "
                "https://academy.claude.com/ as the source of truth. "
                "Use /claude_university off to return to normal chat.\n",
            )
            return

        was_on = state.claude_university_mode
        if not was_on:
            self._enter_claude_university_mode()
        self._sse("meta", state.snapshot())
        self._run_claude_university_question(value)

    def _enter_claude_university_mode(self) -> None:
        state = self.state
        if state.sat_mode:
            state.sat_mode = False
            self._reset_sat_context()
        if state.moonbit_mode:
            state.moonbit_mode = False
            self._reset_moonbit_context()
        if state.anthem_mode:
            state.anthem_mode = False
            self._reset_anthem_context()
        if state.united_healthcare_mode:
            state.united_healthcare_mode = False
            self._reset_united_healthcare_context()
        state.claude_university_mode = True
        self._reset_claude_university_context()

    def _reset_claude_university_context(self) -> None:
        state = self.state
        state.reset_conversation()
        state.cache.clear()
        state.latest_answer = None
        state.latest_sources = []
        state.latest_benchmark = None
        state.code_language = ""

    def _run_claude_university_question(self, question: str) -> None:
        """Answer one question from claude.com pages."""
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output",
                "\nAsk a question about Claude, Claude Code, Cowork, Skills, "
                "pricing, or the Claude Platform.\n",
            )
            return

        resolved = question
        if state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[claude_university: interpreting the follow-up as: "
                    f"{resolution.question}]",
                )
                resolved = resolution.question

        self._sse_text(
            "log",
            "[claude_university: searching claude.com and "
            "academy.claude.com for relevant pages]",
        )
        try:
            context, sources = claude_university_context(resolved)
        except Exception as exc:
            message = f"Claude University source search failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message)
            return

        if not context:
            message = (
                "I could not find a matching page on claude.com or "
                "academy.claude.com. Try rephrasing with a Claude product "
                "name such as Claude Code, Cowork, Skills, pricing, the "
                "Claude Platform, or Claude Academy."
            )
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message)
            return

        for source in sources:
            self._sse_text(
                "log",
                f"[claude_university: {source['title']} — {source['url']}]",
            )

        conversation = ""
        if state.conversation:
            conversation = format_conversation(
                state.conversation,
                state.conversation_summary,
                limit=4,
            )
        prompt = claude_university_answer_prompt(
            resolved, context, conversation
        )
        answer = self._stream_claude_university_answer(prompt)
        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = None
        state.record_turn(question, resolved, answer)

    def _stream_claude_university_answer(self, prompt: str) -> str:
        payload = {
            "model": CLAUDE_UNIVERSITY_MODEL,
            "prompt": prompt,
            "stream": True,
            "think": False,
            "keep_alive": chat.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": 0.2,
                "num_ctx": CLAUDE_UNIVERSITY_NUM_CTX,
            },
        }
        parts: list[str] = []
        try:
            with requests.post(
                f"{chat.OLLAMA_HOST}/api/generate",
                json=payload,
                stream=True,
                timeout=(10, 900),
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("error"):
                        raise RuntimeError(f"Ollama error: {event['error']}")
                    token = event.get("response", "")
                    if token:
                        parts.append(token)
                        self._sse_text("delta", token)
                    if event.get("done"):
                        break
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {chat.OLLAMA_HOST}. "
                f"Is it running? ({exc})"
            ) from exc
        return "".join(parts)
