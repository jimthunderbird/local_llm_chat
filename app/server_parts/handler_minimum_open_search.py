"""The /minimum_open_search command.

The command is a keyless open-source answer engine:

* Google News RSS plus article extraction for current events (up to three
  article bodies);
* Wikipedia and Wikidata for knowledge and exact facts;
* OpenStreetMap Nominatim and Overpass for nearby places.

Retrieval lives in ``minimum_open_search.py``; this handler owns the SSE
streaming and conversation bookkeeping.
"""

from __future__ import annotations

from .core import *
from .conversation import build_context_envelope, format_envelope_memory
from .minimum_open_search import (
    MINIMUM_OPEN_SEARCH_ANSWER_MODEL,
    gather_evidence,
)


def _strip_sources_block(answer: str) -> str:
    """Drop a model-written Sources section before appending the canonical one."""
    value = re.split(
        r"\n\s*Sources:\s*\n", str(answer or ""), maxsplit=1, flags=re.IGNORECASE
    )[0]
    return value.rstrip()


class HandlerMinimumOpenSearchMixin:
    def _command_minimum_open_search(self, argument: str) -> None:
        """Answer a question from free open sources."""
        question = " ".join(str(argument or "").split())
        if not question:
            self._sse_text(
                "output",
                "\nUsage: /minimum_open_search <question>\n"
                "Examples:\n"
                "  /minimum_open_search tell me in detail Jensen Huang's "
                "congress hearing\n"
                "  /minimum_open_search what is a black hole?\n"
                "  /minimum_open_search what is Elon Musk's birthday?\n"
                "  /minimum_open_search find a place to work with my laptop "
                "near Chase Center, San Francisco\n"
                "Uses Google News RSS, article extraction, Wikipedia, "
                "Wikidata, and OpenStreetMap. No API key is required.\n",
            )
            return
        self._run_minimum_open_search(question)

    def _run_minimum_open_search(self, question: str) -> None:
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output", "\nUsage: /minimum_open_search <question>\n"
            )
            return

        resolved = question
        if state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[minimum_open_search: interpreting the follow-up as: "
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

        try:
            result = gather_evidence(
                resolved,
                memory=memory,
                on_progress=lambda text: self._sse_text("log", text),
            )
        except Exception as exc:
            message = f"Minimum open search failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(
                question,
                resolved,
                message,
                engine="minimum_open_search",
            )
            return

        evidence = result.get("evidence") or []
        if not evidence:
            self._sse_text(
                "log",
                "[minimum_open_search: open sources found no evidence; "
                "falling back to the Online engines]",
            )
            fallback = getattr(self, "_run_exa_question", None)
            if callable(fallback):
                fallback(resolved)
                return
            message = (
                "Minimum open search found no usable evidence for this "
                "question. Try rephrasing it or use /keenable, "
                "/ornith_web_search, or /parallel_ai."
            )
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(
                question,
                resolved,
                message,
                engine="minimum_open_search",
            )
            return

        route = result.get("route") or {}
        self._sse_text(
            "log",
            "[minimum_open_search: "
            f"{len(evidence)} evidence item(s) · intent "
            f"{route.get('intent', 'unknown')}]",
        )
        self._sse_answer_source(
            source="minimum_open_search",
            label="Minimum open search",
            model=MINIMUM_OPEN_SEARCH_ANSWER_MODEL,
            detail=(
                "Answer produced from Google News RSS + article extraction, "
                "Wikipedia/Wikidata, and OpenStreetMap"
            ),
        )

        metrics: dict = {}
        try:
            answer = chat.stream_answer(
                result["prompt"],
                model=MINIMUM_OPEN_SEARCH_ANSWER_MODEL,
                metrics=metrics,
                emit=lambda text: self._sse_text("delta", text),
                think=False,
            )
        except Exception as exc:
            message = f"Minimum open search answer generation failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(
                question,
                resolved,
                message,
                engine="minimum_open_search",
            )
            return

        answer = _strip_sources_block(answer)
        sources_block = str(result.get("sources") or "").strip()
        if sources_block:
            self._sse_text("delta", "\n\n" + sources_block + "\n")
            answer = (answer + "\n\n" + sources_block).strip()

        state.latest_answer = answer
        state.latest_sources = []
        metrics["model"] = MINIMUM_OPEN_SEARCH_ANSWER_MODEL
        metrics["context_tokens"] = chat.estimate_tokens(result["prompt"])
        metrics["trunks"] = len(evidence)
        metrics["candidates"] = len(evidence)
        state.latest_benchmark = metrics
        state.record_turn(
            question,
            resolved,
            answer,
            engine="minimum_open_search",
        )
