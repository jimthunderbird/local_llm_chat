"""The /caesar_mcp_search command backed by Caesar's remote MCP server."""

from __future__ import annotations

from .core import *
from .caesar_mcp import (
    CAESAR_MCP_ANSWER_MODEL,
    CAESAR_MCP_SEARCH_RESULTS,
    CaesarMCPError,
    caesar_mcp_answer_prompt,
    caesar_mcp_web_search,
)
from .exa import (
    ExaMCPError,
    exa_answer_prompt,
    exa_answer_search,
)
from .parallel_ai import (
    ParallelAIMCPError,
    parallel_ai_answer_prompt,
    parallel_ai_web_search,
)


def _brief_error(exc: Exception, limit: int = 400) -> str:
    """Keep transport errors readable in progress logs and chat output."""
    return " ".join(str(exc).split())[:limit]


class HandlerCaesarMCPMixin:
    def _command_caesar_mcp_search(self, argument: str) -> None:
        """Answer a question from fresh Caesar web-search results."""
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
                "\nUsage: /caesar_mcp_search <question>\n"
                "Example: /caesar_mcp_search what changed in the latest "
                "Python release?\n"
                "Uses the Caesar MCP web_search tool and streams a grounded "
                "answer. If Caesar is unreachable, falls back to Parallel AI "
                "and then Exa.\n",
            )
            return

        self._run_caesar_mcp_search(question)

    def _run_caesar_mcp_search(self, question: str) -> None:
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output", "\nUsage: /caesar_mcp_search <question>\n"
            )
            return

        resolved = question
        if state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[caesar_mcp_search: interpreting the follow-up as: "
                    f"{resolution.question}]",
                )
                resolved = resolution.question

        stop_progress = threading.Event()

        def report_progress() -> None:
            seconds = 0
            while not stop_progress.wait(3.0):
                seconds += 3
                self._sse_text(
                    "log",
                    "[caesar_mcp_search: still extracting sources… "
                    f"{seconds}s]",
                )

        progress_thread = threading.Thread(
            target=report_progress, daemon=True
        )
        progress_thread.start()
        cards: list[dict] = []
        caesar_failure = ""
        fallback_error = ""
        fallback_source = ""
        fallback_label = ""

        def fallback_search() -> list[dict]:
            """Try the other keyless web-search providers in order."""
            nonlocal fallback_error, fallback_source, fallback_label
            errors: list[str] = []

            self._sse_text(
                "log",
                "[caesar_mcp_search: Caesar is unreachable; trying "
                "Parallel AI web search]",
            )
            try:
                fallback_cards = parallel_ai_web_search(
                    resolved,
                    num_results=CAESAR_MCP_SEARCH_RESULTS,
                    on_progress=lambda text: self._sse_text("log", text),
                )
            except ParallelAIMCPError as exc:
                errors.append(f"Parallel AI: {_brief_error(exc)}")
            else:
                if fallback_cards:
                    fallback_source = "parallel_ai"
                    fallback_label = "Parallel AI web search"
                    return fallback_cards
                errors.append("Parallel AI returned no web results")

            self._sse_text(
                "log",
                "[caesar_mcp_search: Parallel AI failed; trying Exa "
                "web search]",
            )
            try:
                fallback_cards = exa_answer_search(
                    resolved,
                    num_results=CAESAR_MCP_SEARCH_RESULTS,
                    on_progress=lambda text: self._sse_text("log", text),
                )
            except ExaMCPError as exc:
                errors.append(f"Exa: {_brief_error(exc)}")
            else:
                if fallback_cards:
                    fallback_source = "exa"
                    fallback_label = "Exa web search"
                    return fallback_cards
                errors.append("Exa returned no web results")

            fallback_error = "; ".join(errors)
            return []

        try:
            try:
                cards = caesar_mcp_web_search(
                    resolved,
                    num_results=CAESAR_MCP_SEARCH_RESULTS,
                    on_progress=lambda text: self._sse_text("log", text),
                )
            except CaesarMCPError as exc:
                caesar_failure = _brief_error(exc)
                self._sse_text(
                    "log",
                    "[caesar_mcp_search: Caesar MCP failed: "
                    f"{caesar_failure}] Trying fallback web searches.",
                )
                cards = fallback_search()
        finally:
            stop_progress.set()
            progress_thread.join(timeout=0.2)

        if not cards:
            if caesar_failure:
                message = (
                    "Caesar MCP search is unavailable "
                    f"({caesar_failure}). Web-search fallback failed: "
                    f"{fallback_error or 'no results were returned'}"
                )
            else:
                message = (
                    "Caesar returned no web results for this question. "
                    "Try rephrasing it."
                )
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message)
            return

        for card in cards:
            self._sse_text(
                "log",
                f"[caesar_mcp_search: {card.get('title', '')} — "
                f"{card.get('link', '')}]",
            )

        if fallback_source == "parallel_ai":
            prompt = parallel_ai_answer_prompt(resolved, cards)
        elif fallback_source == "exa":
            prompt = exa_answer_prompt(resolved, cards)
        else:
            prompt = caesar_mcp_answer_prompt(resolved, cards)

        if fallback_source:
            self._sse_answer_source(
                source=fallback_source,
                label=f"{fallback_label} (Caesar unavailable)",
                model=CAESAR_MCP_ANSWER_MODEL,
                detail=(
                    "Caesar MCP was unreachable; answer produced from "
                    f"fresh {fallback_label} results"
                ),
            )
        else:
            self._sse_answer_source(
                source="caesar_mcp_search",
                label="Caesar web search",
                model=CAESAR_MCP_ANSWER_MODEL,
                detail="Answer produced from fresh Caesar web results",
            )
        metrics: dict = {}
        try:
            answer = chat.stream_answer(
                prompt,
                model=CAESAR_MCP_ANSWER_MODEL,
                metrics=metrics,
                emit=lambda text: self._sse_text("delta", text),
                think=False,
            )
        except Exception as exc:
            message = (
                f"{fallback_label or 'Caesar'} answer generation "
                f"failed: {exc}"
            )
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message)
            return

        state.latest_answer = answer
        state.latest_sources = []
        metrics["context_tokens"] = chat.estimate_tokens(prompt)
        metrics["trunks"] = len(cards)
        metrics["candidates"] = len(cards)
        state.latest_benchmark = metrics
        state.record_turn(question, resolved, answer)
