"""The /keenable command and direct Keenable-backed Online answers."""

from __future__ import annotations

from .core import *
from .conversation import build_context_envelope, format_envelope_memory
from .keenable import (
    KEENABLE_ANSWER_MODEL,
    KEENABLE_CHAT_SEARCH_RESULTS,
    KEENABLE_SEARCH_RESULTS,
    KeenableMCPError,
    keenable_answer_prompt,
    keenable_web_search,
)


def _keenable_web_sources(cards: list[dict]) -> list[dict]:
    """Normalize Keenable cards for the interactive source list."""
    items: list[dict] = []
    for index, card in enumerate(cards, 1):
        link = str(card.get("link") or "").strip()
        details = str(card.get("details") or "").strip()
        if not details:
            details = str(card.get("summary") or "").strip()
        paragraphs = [
            " ".join(paragraph.split())
            for paragraph in re.split(r"\n\s*\n+", details)
            if paragraph.strip()
        ]
        if not paragraphs and details:
            paragraphs = [" ".join(details.split())]
        items.append(
            {
                "index": index,
                "title": " ".join(str(card.get("title") or "Source").split()),
                "link": link,
                "site": str(card.get("site") or "").strip(),
                "published": str(card.get("published") or "").strip(),
                "summary": " ".join(
                    str(card.get("summary") or "").split()
                ),
                "paragraphs": paragraphs,
            }
        )
    return items


class HandlerKeenableMixin:
    def _command_keenable(self, argument: str) -> None:
        """Answer a question from fresh Keenable web-search results."""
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
                "\nUsage: /keenable ask <question>\n"
                "Example: /keenable ask what changed in the latest "
                "Python release?\n"
                "Uses the Keenable MCP search_web_pages tool and streams a "
                "grounded answer.\n",
            )
            return

        self._run_keenable_ask(question)

    def _run_keenable_chat_answer(self, question: str) -> None:
        """Answer an ordinary Online question directly from Keenable.

        prompts/chatgpt_like_experience.prompt:
        - compare each question with the previous one;
        - rewrite a follow-up into a standalone question using the context;
        - reset to the current question's own context when it is unrelated;
        - keep Keenable as the single source of truth and stream only the
          answer, without a progress log.
        """
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            return
        resolved = question
        if state.conversation:
            # resolve_question() compares the new question with the previous
            # turns, rewrites follow-ups, and clears stale context when the
            # new question belongs to a different topic.
            resolved = state.resolve_question(question).question
        self._stream_keenable_answer(
            question,
            resolved,
            "",
            num_results=KEENABLE_CHAT_SEARCH_RESULTS,
            show_progress=False,
            show_cards=False,
            show_source_log=False,
        )

    def _run_keenable_ask(self, question: str) -> None:
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output", "\nUsage: /keenable ask <question>\n"
            )
            return

        resolved = question
        if state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[keenable: interpreting the follow-up as: "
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
        self._stream_keenable_answer(question, resolved, memory)

    def _stream_keenable_answer(
        self,
        question: str,
        resolved: str,
        memory: str,
        *,
        num_results: int = KEENABLE_SEARCH_RESULTS,
        show_progress: bool = True,
        show_cards: bool = True,
        show_source_log: bool = True,
    ) -> None:
        """Search Keenable and stream one grounded answer."""
        state = self.state
        stop_progress = threading.Event()

        def report_progress() -> None:
            if not show_progress:
                return
            seconds = 0
            while not stop_progress.wait(3.0):
                seconds += 3
                self._sse_text(
                    "log",
                    f"[keenable: still extracting sources… {seconds}s]",
                )

        progress_thread = threading.Thread(
            target=report_progress, daemon=True
        )
        progress_thread.start()
        try:
            cards = keenable_web_search(
                resolved,
                num_results=num_results,
                on_progress=(
                    (lambda text: self._sse_text("log", text))
                    if show_progress
                    else None
                ),
            )
        except KeenableMCPError as exc:
            message = f"Keenable search failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message, engine="keenable")
            return
        finally:
            stop_progress.set()
            progress_thread.join(timeout=0.2)

        if not cards:
            message = (
                "Keenable returned no web results for this question. "
                "Try rephrasing it."
            )
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message, engine="keenable")
            return

        if show_cards:
            for card in cards:
                self._sse_text(
                    "log",
                    f"[keenable: {card.get('title', '')} — "
                    f"{card.get('link', '')}]",
                )

        prompt = keenable_answer_prompt(resolved, cards, memory=memory)
        self._sse_answer_source(
            source="keenable",
            label="Keenable web search",
            model=KEENABLE_ANSWER_MODEL,
            detail="Answer produced from fresh Keenable web results",
            log=show_source_log,
        )
        metrics: dict = {}
        try:
            answer = chat.stream_answer(
                prompt,
                model=KEENABLE_ANSWER_MODEL,
                metrics=metrics,
                emit=lambda text: self._sse_text("delta", text),
                think=False,
            )
        except Exception as exc:
            message = f"Keenable answer generation failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(question, resolved, message, engine="keenable")
            return

        web_sources = _keenable_web_sources(cards)
        if web_sources:
            self._sse("web_sources", {"items": web_sources})
        state.latest_answer = answer
        state.latest_sources = []
        metrics["context_tokens"] = chat.estimate_tokens(prompt)
        metrics["trunks"] = len(cards)
        metrics["candidates"] = len(cards)
        state.latest_benchmark = metrics
        state.record_turn(question, resolved, answer, engine="keenable")
