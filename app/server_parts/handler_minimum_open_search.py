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
from .conversation import (
    build_context_envelope,
    clean_standalone_question,
    format_envelope_memory,
)
from .minimum_open_search import (
    MINIMUM_OPEN_SEARCH_ANSWER_MODEL,
    MINIMUM_OPEN_SEARCH_SUPPLEMENTAL_NEWS,
    PROGRAMMING_COLLECTION_HINTS,
    _latest_google_news_evidence,
    gather_evidence,
)
from .config import PROGRAMMING_MODEL
from .programming import (
    detect_code_language,
    explicit_code_request,
    programming_tutorial_request,
)
from .programming_docs import (
    answer_is_insufficient,
    documentation_code_request,
    documentation_descriptor,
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

    def _minimum_open_search_documentation(self, question: str) -> dict | None:
        """Return the official-docs descriptor for a tutorial/code request."""
        language = detect_code_language(question)
        descriptor = documentation_descriptor(language)
        if descriptor is None:
            return None
        tutorial = programming_tutorial_request(question)
        explicit_code = explicit_code_request(question)
        collection_question = any(
            hint in str(question or "").casefold()
            for hint in PROGRAMMING_COLLECTION_HINTS
        )
        if collection_question and not tutorial and not explicit_code:
            # Framework/library overview questions are better answered by the
            # full open-search context (official docs excerpts + Wikipedia +
            # news), not by a docs-only response.
            return None
        codeish = bool(
            re.search(
                r"(?i)(?:\b(?:code|snippet|examples?|sample|implement|"
                r"implementation|demo|usage|write|cli|script|program|"
                r"function|class|api|query)\b|how\s+do\s+i\s+use)",
                question,
            )
        )
        if tutorial or (codeish and documentation_code_request(language, question)):
            return descriptor
        # General programming questions are answered from the full
        # docs + news + Wikipedia context instead of a docs-only response.
        return None

    def _run_open_search_documentation(
        self, question: str, resolved: str, descriptor: dict
    ) -> bool:
        """Answer a programming tutorial/code request from official docs."""
        state = self.state
        source_label = str(descriptor.get("source_label") or "official docs")
        source_name = str(
            descriptor.get("source_name") or "Official documentation"
        )
        self._sse_text(
            "log",
            "[minimum_open_search: "
            f"{source_label} tutorial/code request]",
        )
        self._sse_answer_source(
            source="minimum_open_search",
            label=source_name,
            model=PROGRAMMING_MODEL,
            detail=f"Answer produced from the official {source_label} documentation",
        )
        answer, error = descriptor["runner"](
            resolved,
            log=lambda text: self._sse_text("log", text),
            emit=lambda text: self._sse_text("delta", text),
        )
        if not answer:
            self._sse_text(
                "log",
                "[minimum_open_search: documentation lookup failed"
                + (f": {error}" if error else "")
                + "; continuing with open sources]",
            )
            return False

        try:
            news_items = _latest_google_news_evidence(
                resolved,
                lambda text: self._sse_text("log", text),
                MINIMUM_OPEN_SEARCH_SUPPLEMENTAL_NEWS,
            )
        except Exception as exc:
            news_items = []
            self._sse_text(
                "log",
                f"[minimum_open_search: latest news lookup failed: {exc}]",
            )
        if news_items:
            news_lines = ["", "", "### Latest related news"]
            for item in news_items:
                title = " ".join(str(item.get("title") or "").split())
                link = str(item.get("url") or "").strip()
                if not title or not link:
                    continue
                news_lines.append(f"- [{title}]({link})")
            news_block = "\n".join(news_lines)
            self._sse_text("delta", news_block + "\n")
            answer = answer.rstrip() + news_block + "\n"
            self._sse_text(
                "log",
                f"[minimum_open_search: appended {len(news_items)} latest "
                "news item(s)]",
            )

        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = {
            "model": PROGRAMMING_MODEL,
            "context_tokens": 0,
            "trunks": 0,
            "candidates": 0,
        }
        state.record_turn(
            question,
            resolved,
            answer,
            engine="minimum_open_search_documentation",
        )
        return True

    def _minimum_open_search_answer_attempt(
        self,
        query: str,
        memory: str,
        on_progress: Callable[[str], None],
    ) -> dict | None:
        """Gather evidence and generate one buffered answer attempt."""
        result = gather_evidence(
            query,
            memory=memory,
            on_progress=on_progress,
        )
        evidence = result.get("evidence") or []
        if not evidence:
            return None
        metrics: dict = {}
        answer = chat.stream_answer(
            result["prompt"],
            model=MINIMUM_OPEN_SEARCH_ANSWER_MODEL,
            metrics=metrics,
            emit=None,
            think=False,
        )
        answer = _strip_sources_block(answer)
        sources_block = str(result.get("sources") or "").strip()
        if sources_block:
            answer = (answer + "\n\n" + sources_block).strip()
        metrics["model"] = MINIMUM_OPEN_SEARCH_ANSWER_MODEL
        metrics["context_tokens"] = chat.estimate_tokens(result["prompt"])
        metrics["trunks"] = len(evidence)
        metrics["candidates"] = len(evidence)
        return {
            "query": query,
            "answer": answer,
            "result": result,
            "evidence": evidence,
            "metrics": metrics,
        }

    @staticmethod
    def _answer_has_good_information(answer: str) -> bool:
        """Return True when a buffered answer looks substantive."""
        text = str(answer or "").strip()
        if len(text) < 160 or answer_is_insufficient(text):
            return False
        lowered = text.casefold()
        opening = lowered[:600]
        if any(
            phrase in opening
            for phrase in (
                "does not contain",
                "does not identify",
                "does not clearly identify",
                "does not clearly state",
                "does not specify",
                "does not support",
                "not supported by the evidence",
                "no relevant information",
                "no information",
                "cannot answer",
                "cannot definitively answer",
                "cannot give a definitive answer",
                "cannot determine",
                "unable to determine",
                "not possible to determine",
                "cannot give a verified answer",
                "cannot provide a verified answer",
                "cannot confirm",
                "unable to confirm",
                "no verified answer",
                "insufficient evidence",
                "not enough information",
                "unable to answer",
            )
        ):
            return False
        if re.search(r"\[\d+\]", text) or "\nSources:" in text:
            return True
        return len(text) >= 500

    def _generate_related_search_question(
        self, original_question: str, query: str, answer: str
    ) -> str:
        """Ask the main chat model for a better follow-up search question."""
        prompt = (
            "A web search did not produce a good answer. Generate one "
            "alternative search question that is more specific and likely to "
            "find the missing information. Output only the question.\n\n"
            f"Original question: {original_question}\n"
            f"Previous search question: {query}\n"
            f"Previous answer: {str(answer or '')[:700]}\n\n"
            "Alternative search question:"
        )
        self._sse_text(
            "log",
            "[minimum_open_search: analyzing the insufficient answer and "
            "generating a related question...]",
        )
        streamed: list[str] = []
        last_logged = 0

        def stream_draft(text: str) -> None:
            nonlocal last_logged
            streamed.append(str(text))
            partial = " ".join("".join(streamed).split())
            if partial and len(partial) - last_logged >= 24:
                self._sse_text(
                    "log",
                    f"[minimum_open_search: related-question draft: {partial}]",
                )
                last_logged = len(partial)

        try:
            response = chat.stream_answer(
                prompt,
                model=chat.ANSWER_MODEL,
                emit=stream_draft,
                think=False,
            )
        except Exception:
            return ""
        cleaned = clean_standalone_question(response) or ""
        if not cleaned or len(cleaned) > 300:
            return ""
        self._sse_text(
            "log",
            f"[minimum_open_search: related question asked: {cleaned}]",
        )
        return cleaned

    def _run_minimum_open_search(self, question: str) -> None:
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output", "\nUsage: /minimum_open_search <question>\n"
            )
            return

        resolved = question
        self._sse_text(
            "log",
            f"[minimum_open_search: question asked: {question}]",
        )
        if state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[minimum_open_search: interpreting the follow-up as: "
                    f"{resolution.question}]",
                )
                resolved = resolution.question

        documentation = self._minimum_open_search_documentation(resolved)
        if documentation is not None and self._run_open_search_documentation(
            question, resolved, documentation
        ):
            return

        envelope = build_context_envelope(
            state,
            question,
            resolved,
            turn_id=state.turn_seq + 1,
            previous_turn_id=state.turn_seq,
            revision=state.conversation_revision,
        )
        memory = format_envelope_memory(envelope)

        attempts: list[dict] = []
        seen_queries = {resolved.casefold()}
        current_query = resolved
        best_attempt: dict | None = None
        for attempt_index in range(1, 6):
            self._sse_text(
                "log",
                "[minimum_open_search: smart attempt "
                f"{attempt_index}/5 - question asked: {current_query!r}]",
            )
            try:
                attempt = self._minimum_open_search_answer_attempt(
                    current_query,
                    memory,
                    lambda text: self._sse_text("log", text),
                )
            except Exception as exc:
                attempt = None
                self._sse_text(
                    "log",
                    f"[minimum_open_search: attempt {attempt_index} failed: {exc}]",
                )
            if attempt is not None:
                attempts.append(
                    {
                        "query": current_query,
                        "good": self._answer_has_good_information(
                            attempt["answer"]
                        ),
                        "chars": len(attempt["answer"]),
                    }
                )
                if (
                    best_attempt is None
                    or len(attempt["answer"]) > len(best_attempt["answer"])
                ):
                    best_attempt = attempt
                if self._answer_has_good_information(attempt["answer"]):
                    best_attempt = attempt
                    break
                self._sse_text(
                    "log",
                    "[minimum_open_search: answer did not contain good "
                    "information; generating a related question]",
                )
                previous_answer = attempt["answer"]
            else:
                previous_answer = ""
            next_query = self._generate_related_search_question(
                resolved, current_query, previous_answer
            )
            if not next_query or next_query.casefold() in seen_queries:
                next_query = f"{resolved} details"
                if next_query.casefold() in seen_queries:
                    break
            seen_queries.add(next_query.casefold())
            current_query = next_query

        if best_attempt is None:
            message = (
                "Minimum open search found no usable evidence for this "
                "question after 5 attempts. Try rephrasing it."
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

        answer = best_attempt["answer"]
        self._sse_text(
            "log",
            "[minimum_open_search: using answer from query "
            f"{best_attempt['query']!r} after {len(attempts)} attempt(s)]",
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
        for block in re.split(r"(\n\n+)", answer):
            if block:
                self._sse_text("delta", block)
        self._sse_text("delta", "\n")

        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = best_attempt["metrics"]
        state.record_turn(
            question,
            best_attempt["query"],
            answer,
            engine="minimum_open_search",
            attempts=attempts,
        )
