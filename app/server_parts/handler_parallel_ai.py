"""The /parallel_ai command backed by the keyless Parallel AI MCP server."""

from __future__ import annotations

from .core import *
from .conversation import build_context_envelope, format_envelope_memory
from .parallel_ai import (
    PARALLEL_AI_ANSWER_MODEL,
    PARALLEL_AI_SEARCH_RESULTS,
    ParallelAIMCPError,
    parallel_ai_answer_prompt,
    parallel_ai_web_search,
)


class HandlerParallelAIMixin:
    def _command_parallel_ai(self, argument: str) -> None:
        """Answer a question from fresh Parallel AI web-search results."""
        value = " ".join(str(argument or "").split())
        ask_match = re.match(r"(?i)^ask(?:\s+(.*))?$", value)
        if ask_match:
            question = (ask_match.group(1) or "").strip()
        elif value and not re.match(
            r"(?i)^(help|usage|off|stop|on|start)$", value
        ):
            # A plain question is treated as ``ask`` so the command stays
            # usable without repeating the subcommand.
            question = value
        else:
            question = ""

        if not question:
            self._sse_text(
                "output",
                "\nUsage: /parallel_ai ask <question>\n"
                "Example: /parallel_ai ask what changed in the latest "
                "Python release?\n"
                "Uses the keyless Parallel AI MCP web_search tool and "
                "streams a grounded answer.\n",
            )
            return

        self._run_parallel_ai_ask(question)

    def _run_parallel_ai_ask(self, question: str) -> None:
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output", "\nUsage: /parallel_ai ask <question>\n"
            )
            return

        resolved = question
        if state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[parallel_ai: interpreting the follow-up as: "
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
        memory = format_envelope_memory(envelope)
        stop_progress = threading.Event()

        def report_progress() -> None:
            seconds = 0
            while not stop_progress.wait(3.0):
                seconds += 3
                self._sse_text(
                    "log",
                    f"[parallel_ai: still extracting sources… {seconds}s]",
                )

        progress_thread = threading.Thread(
            target=report_progress, daemon=True
        )
        progress_thread.start()
        try:
            cards = parallel_ai_web_search(
                resolved,
                num_results=PARALLEL_AI_SEARCH_RESULTS,
                on_progress=lambda text: self._sse_text("log", text),
                context=memory,
            )
        except ParallelAIMCPError as exc:
            message = f"Parallel AI search failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message, engine="parallel_ai")
            return
        finally:
            stop_progress.set()
            progress_thread.join(timeout=0.2)

        if not cards:
            message = (
                "Parallel AI returned no web results for this question. "
                "Try rephrasing it."
            )
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message, engine="parallel_ai")
            return

        for card in cards:
            self._sse_text(
                "log",
                f"[parallel_ai: {card.get('title', '')} — "
                f"{card.get('link', '')}]",
            )

        prompt = parallel_ai_answer_prompt(resolved, cards, memory=memory)
        self._sse_answer_source(
            source="parallel_ai",
            label="Parallel AI web search",
            model=PARALLEL_AI_ANSWER_MODEL,
            detail="Answer produced from fresh Parallel AI web results",
        )
        metrics: dict = {}
        try:
            answer = chat.stream_answer(
                prompt,
                model=PARALLEL_AI_ANSWER_MODEL,
                metrics=metrics,
                emit=lambda text: self._sse_text("delta", text),
                think=False,
            )
        except Exception as exc:
            message = f"Parallel AI answer generation failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message, engine="parallel_ai")
            return

        state.latest_answer = answer
        state.latest_sources = []
        metrics["context_tokens"] = chat.estimate_tokens(prompt)
        metrics["trunks"] = len(cards)
        metrics["candidates"] = len(cards)
        state.latest_benchmark = metrics
        state.record_turn(question, resolved, answer, engine="parallel_ai")
