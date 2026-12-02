"""Exa web-search mode for the /exa command."""

from __future__ import annotations

import random

from .core import *
from .conversation import (
    CONTEXT_ONLY_ANSWER_PROMPT,
    build_context_envelope,
    format_envelope_memory,
    is_context_only_follow_up,
)
from .google_ai_search import google_ai_search
from .ornith_web_search import (
    ORNITH_WEB_SEARCH_SUMMARY_MODEL,
    OrnithWebSearchError,
    ornith_web_search,
)
from .exa import (
    EXA_ANSWER_MODEL,
    EXA_SEARCH_RESULTS,
    ExaMCPError,
    amazon_product_links,
    exa_answer_prompt,
    exa_answer_search,
    exa_result_images,
    exa_result_videos,
    exa_web_search,
    is_amazon_product_question,
    is_exa_limit_error,
    is_image_question,
    is_youtube_video_question,
)
from .parallel_ai import (
    PARALLEL_AI_ANSWER_MODEL,
    PARALLEL_AI_SEARCH_RESULTS,
    ParallelAIMCPError,
    parallel_ai_answer_prompt,
    parallel_ai_web_search,
)
from .keenable import (
    KEENABLE_ANSWER_MODEL,
    KEENABLE_SEARCH_RESULTS,
    KeenableMCPError,
    keenable_answer_prompt,
    keenable_web_search,
)


ONLINE_SOURCE_LABELS = {
    "ornith_web_search": "Ornith web search",
    "google_ai_mode": "Google AI Mode",
    "exa": "Exa",
    "parallel_ai": "Parallel AI",
    "keenable": "Keenable",
}
# prompts/chatgpt_like_experience.prompt: each ordinary Online question picks
# a primary engine using these weights.  If that engine cannot answer, the
# source-specific fallback order below is used.
ONLINE_SOURCE_WEIGHTS = (
    ("google_ai_mode", 0.50),
    ("keenable", 0.20),
    ("parallel_ai", 0.10),
    ("exa", 0.10),
    ("ornith_web_search", 0.10),
)
ONLINE_FALLBACK_ORDER = {
    "ornith_web_search": ("google_ai_mode", "keenable", "parallel_ai", "exa"),
    "google_ai_mode": ("keenable", "parallel_ai", "exa", "ornith_web_search"),
    "exa": ("google_ai_mode", "parallel_ai", "keenable", "ornith_web_search"),
    "parallel_ai": ("google_ai_mode", "exa", "keenable", "ornith_web_search"),
    "keenable": ("google_ai_mode", "parallel_ai", "exa", "ornith_web_search"),
}


class HandlerExaMixin:
    def _command_exa(self, argument: str) -> None:
        """Turn Exa web-search mode on/off or run /exa search <keyword>."""
        state = self.state
        value = " ".join(argument.split())
        normalized = value.casefold()

        if normalized in {"off", "stop", "exit", "disable", "disabled"}:
            if not state.exa_mode and not state.research_with_news_mode:
                self._sse_text(
                    "output",
                    "\nExa mode is already off; local chat is active.\n",
                )
                return
            # Online runs /exa by default, so turning Exa off also leaves an
            # explicit /research_with_the_news session and returns to the
            # local corpus.
            state.research_with_news_mode = False
            self._reset_exa_context()
            self._sse("meta", state.snapshot())
            self._sse_text(
                "output",
                "\nOnline mode is off; local chat is back.\n",
            )
            return

        search_match = re.match(r"(?i)^search(?:\s+(.*))?$", value)
        if search_match:
            keyword = (search_match.group(1) or "").strip()
            if not keyword:
                self._sse_text(
                    "output",
                    "\nUsage: /exa search <keyword>\n"
                    "Example: /exa search latest rust release notes\n",
                )
                return
            if not state.exa_mode:
                self._enter_exa_mode()
            self._sse("meta", state.snapshot())
            self._run_exa_search(keyword)
            return

        ask_match = re.match(r"(?i)^ask(?:\s+(.*))?$", value)
        if ask_match:
            question = (ask_match.group(1) or "").strip()
            if not question:
                self._sse_text(
                    "output",
                    "\nUsage: /exa ask <question>\n"
                    "Example: /exa ask what changed in the latest Python release?\n",
                )
                return
            if not state.exa_mode:
                self._enter_exa_mode()
            self._sse("meta", state.snapshot())
            self._run_exa_ask(question)
            return

        if normalized in {"", "on", "start", "enable", "enabled"}:
            if state.exa_mode:
                self._sse_text(
                    "output",
                    "\nExa mode is already on. Ask a question or use "
                    "/exa search <keyword> or /exa ask <question>.\n",
                )
                return
            self._enter_exa_mode()
            self._sse("meta", state.snapshot())
            self._sse_text(
                "output",
                "\nOnline mode is on. Each ordinary question picks "
                "Google AI Mode 50%, Keenable 20%, Parallel AI 10%, "
                "Exa 10%, or Ornith web search 10% first, then falls back "
                "through the other engines. "
                "/exa search <keyword> and /exa ask <question> still use "
                "Exa directly. Use /exa off to return to local chat.\n",
            )
            return

        self._sse_text(
            "output",
            "\nUsage: /exa\n"
            "       /exa search <keyword>\n"
            "       /exa ask <question>\n"
            "       /exa off\n",
        )

    def _enter_exa_mode(self) -> None:
        state = self.state
        # Exa is a dedicated mode, so it takes precedence over the other
        # provider/agent modes until /exa off is entered.
        state.sat_mode = False
        state.moonbit_mode = False
        state.claude_university_mode = False
        state.anthem_mode = False
        state.united_healthcare_mode = False
        state.code_meditate_mode = False
        state.code_meditate_chunks = []
        # /exa is the default Online path, so it also takes over from an
        # explicit /research_with_the_news session while it is active.
        state.research_with_news_mode = False
        state.exa_mode = True
        # prompts/exa.prompt: entering clears all existing chat context and
        # switches to the Exa context.
        state.clear_context()
        self._sse_text(
            "log",
            "[online: primary weights 50% Google AI Mode / 20% Keenable / "
            "10% Parallel AI / 10% Exa / 10% Ornith web search]",
        )

    def _reset_exa_context(self) -> None:
        state = self.state
        state.exa_mode = False
        state.clear_context()

    def _leave_exa_mode(self) -> None:
        """Leave Exa when another chat scope takes over."""
        self.state.exa_mode = False

    def _fallback_to_research_with_news(self, question: str) -> bool:
        """Answer online when Exa's rate/quota allowance is exhausted.

        This mirrors entering ``/research_with_the_news <question>``: the
        Exa mode is left, the news-research mode is enabled, and the question
        is researched directly. Returns False when there is no question.
        """
        question = " ".join(str(question or "").split())
        if not question:
            return False
        state = self.state
        was_on = bool(state.research_with_news_mode)
        self._sse_text(
            "log",
            "[exa: rate/quota limit reached; falling back to "
            f"/research_with_the_news {question!r}]",
        )
        state.exa_mode = False
        state.research_with_news_mode = True
        self._leave_code_meditate_mode()
        self._sse("meta", state.snapshot())
        if not was_on:
            self._reset_research_with_the_news_context()
        self._run_research_with_the_news(question, initial=True)
        return True

    def _run_exa_search(self, keyword: str) -> None:
        self._sse_text(
            "log", f"[exa: searching the web for {keyword!r} with web_search_exa]"
        )
        try:
            cards = exa_web_search(
                keyword,
                num_results=EXA_SEARCH_RESULTS,
                objective=(
                    "Find authoritative, current web pages that directly "
                    f"answer or describe: {keyword}"
                ),
            )
        except ExaMCPError as exc:
            if is_exa_limit_error(exc):
                self._fallback_to_research_with_news(keyword)
                return
            self._sse_text("error", f"\n/exa: {exc}\n")
            return

        sites = sorted(
            {
                str(card.get("site") or "").strip()
                for card in cards
                if str(card.get("site") or "").strip()
            }
        )
        self._sse(
            "news",
            {
                "type": "start",
                "source": "Exa",
                "feed": "https://exa.ai",
                "sources": sites or ["Exa"],
                "docs": True,
                "docs_label": "Exa",
            },
        )
        for index, card in enumerate(cards, 1):
            source = str(card.get("site") or "").strip() or "Exa"
            self._sse(
                "news",
                {
                    "type": "item",
                    "index": index,
                    "title": card.get("title", ""),
                    "link": card.get("link", ""),
                    "source": source,
                    "summary": card.get("summary", ""),
                    "published": card.get("published", ""),
                    "docs": True,
                    "docs_label": "Exa",
                },
            )
            if card.get("summary"):
                self._sse(
                    "news",
                    {
                        "type": "paragraph",
                        "index": index,
                        "text": card["summary"],
                    },
                )
            self._sse("news", {"type": "item_end", "index": index})
        self._sse("news", {"type": "done"})
        if not cards:
            self._sse_text(
                "output", f"\n/exa: no web results matched {keyword!r}.\n"
            )

    def _try_ornith_web_search_answer(
        self,
        question: str,
        resolved: str,
        envelope: dict,
        memory: str,
        attempts: list[dict],
    ) -> tuple[bool, str]:
        """Answer with /ornith_web_search's summary and source list."""
        state = self.state
        self._sse_text("log", "[online: trying Ornith web search]")
        source_sent = False

        def emit_answer(text: str) -> None:
            nonlocal source_sent
            if not text:
                return
            if not source_sent:
                self._sse_answer_source(
                    source="ornith_web_search",
                    label="Ornith web search summary",
                    model=ORNITH_WEB_SEARCH_SUMMARY_MODEL,
                    detail=(
                        "Summary and source list from Ornith's web_search "
                        "results"
                    ),
                )
                source_sent = True
            self._sse_text("delta", text)

        try:
            result = ornith_web_search(
                resolved,
                on_progress=lambda text: self._sse_text("log", text),
                on_delta=emit_answer,
            )
        except OrnithWebSearchError as exc:
            attempts.append(
                {
                    "engine": "ornith_web_search",
                    "outcome": "failed",
                    "reason": str(exc),
                }
            )
            self._sse_text(
                "log",
                f"[online: Ornith web search failed: {exc}; trying the "
                "other online source]",
            )
            return False, f"Ornith web search failed: {exc}"

        answer = str(result.get("answer") or "").strip()
        if not answer:
            attempts.append(
                {
                    "engine": "ornith_web_search",
                    "outcome": "empty",
                    "reason": "empty summary",
                }
            )
            return False, "Ornith web search returned an empty summary."
        if not source_sent:
            emit_answer(answer + "\n")
        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = {
            "model": ORNITH_WEB_SEARCH_SUMMARY_MODEL,
            "context_tokens": chat.estimate_tokens(answer),
            "trunks": len(result.get("results") or []),
            "candidates": len(result.get("results") or []),
        }
        attempts.append(
            {"engine": "ornith_web_search", "outcome": "answered"}
        )
        state.record_turn(
            question,
            resolved,
            answer,
            engine="ornith_web_search",
            attempts=attempts,
        )
        return True, ""

    def _google_cooldown_remaining(self) -> float:
        return max(
            0.0,
            float(self.state.engine_cooldowns.get("google_ai_mode") or 0)
            - time.time(),
        )

    def _cool_down_google(self, reason: str, seconds: int) -> None:
        self.state.engine_cooldowns["google_ai_mode"] = (
            time.time() + max(1, int(seconds))
        )
        self._sse_text(
            "log",
            "[online: pausing Google AI Mode for "
            f"{max(1, int(seconds)) // 60 or 1} minute(s) after {reason}]",
        )

    def _try_google_ai_mode_answer(
        self,
        question: str,
        resolved: str,
        envelope: dict,
        memory: str,
        attempts: list[dict],
    ) -> bool:
        """Try Google AI Mode when selected; return False to use fallback.

        The app-owned fence decides whether the stored browser thread may be
        continued.  When it fails, Google receives the canonical conversation
        memory and starts a fresh thread instead of silently reusing a page
        from another session or an abandoned engine.
        """
        state = self.state
        cooldown = self._google_cooldown_remaining()
        if cooldown > 0:
            reason = (
                "recent Google AI Mode failure; "
                f"{int(cooldown)}s cooldown remaining"
            )
            attempts.append(
                {
                    "engine": "google_ai_mode",
                    "outcome": "cooldown",
                    "reason": reason,
                }
            )
            self._sse_text("log", f"[online: skipping Google AI Mode ({reason})]")
            return False
        allow_native = state.can_continue_native("google_ai_mode")
        self._sse_text(
            "log",
            "[online: trying Google AI Mode"
            + ("" if allow_native else "; native thread fence changed")
            + "]",
        )
        try:
            result = google_ai_search(
                resolved,
                log=lambda text: self._sse_text("log", text),
                session_id=state.session_id,
                allow_native=allow_native,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            attempts.append(
                {
                    "engine": "google_ai_mode",
                    "outcome": "failed",
                    "reason": str(exc),
                }
            )
            self._cool_down_google("an exception", 60)
            self._sse_text(
                "log",
                "[online: Google AI Mode failed: "
                f"{exc}; trying the other online source]",
            )
            return False

        answer = str(result.get("answer") or "").strip()
        complete = result.get("complete") is not False
        if not answer or not complete:
            reason = str(
                result.get("reason")
                or "Google AI Mode returned no complete answer"
            )
            attempts.append(
                {
                    "engine": "google_ai_mode",
                    "outcome": "no_complete_answer",
                    "reason": reason,
                }
            )
            lowered = reason.casefold()
            if any(
                marker in lowered
                for marker in (
                    "robot",
                    "unusual",
                    "unavailable",
                    "timed out",
                    "timeout",
                    "uncaught",
                    "cdp",
                    "not available",
                )
            ):
                self._cool_down_google("a provider failure", 300)
            else:
                self._cool_down_google("an incomplete answer", 60)
            self._sse_text(
                "log",
                "[online: Google AI Mode did not return a complete answer "
                f"({reason}); trying the other online source]",
            )
            return False

        self._sse_answer_source(
            source="google_ai_mode",
            label="Google AI Mode",
            model="",
            detail="Answer produced from the Google AI Mode session",
        )
        self._sse_text("delta", answer + "\n")
        images = result.get("images")
        if isinstance(images, list) and images:
            self._sse("gallery", {"items": images})
        state.engine_cooldowns.pop("google_ai_mode", None)
        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = None
        attempts.append(
            {
                "engine": "google_ai_mode",
                "outcome": "answered",
                "native_thread": bool(result.get("followup")),
            }
        )
        state.record_turn(
            question,
            resolved,
            answer,
            engine="google_ai_mode",
            attempts=attempts,
        )
        return True

    def _pick_online_source(self) -> str:
        """Pick the primary Online source using the configured weights."""
        roll = random.random()
        cumulative = 0.0
        for source, weight in ONLINE_SOURCE_WEIGHTS:
            cumulative += weight
            if roll < cumulative:
                return source
        return ONLINE_SOURCE_WEIGHTS[-1][0]

    def _try_online_source(
        self,
        source: str,
        question: str,
        resolved: str,
        envelope: dict,
        memory: str,
        attempts: list[dict],
    ) -> tuple[bool, str]:
        """Try one Online source; return (answered, error_message)."""
        if source == "ornith_web_search":
            return self._try_ornith_web_search_answer(
                question, resolved, envelope, memory, attempts
            )
        if source == "google_ai_mode":
            if self._try_google_ai_mode_answer(
                question, resolved, envelope, memory, attempts
            ):
                return True, ""
            return False, "Google AI Mode did not return a complete answer."
        if source == "exa":
            return self._try_exa_answer(
                question, resolved, envelope, memory, attempts
            )
        if source == "keenable":
            return self._try_keenable_answer(
                question, resolved, envelope, memory, attempts
            )
        return self._try_parallel_ai_answer(
            question, resolved, envelope, memory, attempts
        )

    def _context_envelope(self, question: str, resolved: str) -> dict:
        state = self.state
        return build_context_envelope(
            state,
            question,
            resolved,
            turn_id=state.turn_seq + 1,
            previous_turn_id=state.turn_seq,
            revision=state.conversation_revision,
        )

    def _try_context_only_answer(
        self, question: str, resolved: str, memory: str
    ) -> bool:
        """Answer a transformation/deictic follow-up from committed context.

        This avoids both a rewrite call and a fresh web search when the user
        only asks to summarize, rewrite, translate, or otherwise transform the
        previous answer.  If the main model says the context is insufficient,
        the normal Online path continues.
        """
        state = self.state
        if not str(memory or "").strip():
            return False
        self._sse_text(
            "log",
            "[online: answering from committed session context with "
            f"{chat.ANSWER_MODEL}]",
        )
        prompt = CONTEXT_ONLY_ANSWER_PROMPT.format(
            context=memory,
            question=resolved,
        )
        try:
            answer = chat.generate_text(
                prompt,
                model=chat.ANSWER_MODEL,
                temperature=0.0,
                num_predict=512,
                num_ctx=chat.ANSWER_NUM_CTX,
                stop=["</answer>"],
            )
        except Exception as exc:
            self._sse_text(
                "log",
                f"[online: context-only answer failed: {exc}; falling back "
                "to web search]",
            )
            return False
        answer = re.sub(
            r"^(?:final\s+)?answer\s*[:]\s*", "", str(answer or "").strip(),
            flags=re.IGNORECASE,
        ).strip()
        lowered = answer.casefold()
        if (
            not answer
            or "insufficient_context" in lowered
            or "insufficient context" in lowered
            or "not enough information" in lowered
            or "does not contain" in lowered
        ):
            self._sse_text(
                "log",
                "[online: session context was insufficient; falling back "
                "to web search]",
            )
            return False
        self._sse_answer_source(
            source="session_context",
            label="Session context (main chat model)",
            model=chat.ANSWER_MODEL,
            detail="Answer generated from the committed conversation context",
        )
        self._sse_text("delta", answer + "\n")
        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = {
            "model": chat.ANSWER_MODEL,
            "context_tokens": chat.estimate_tokens(prompt),
            "trunks": 0,
            "candidates": 0,
        }
        state.record_turn(
            question,
            resolved,
            answer,
            engine="session_context",
            attempts=[
                {
                    "engine": "session_context",
                    "outcome": "answered",
                    "model": chat.ANSWER_MODEL,
                }
            ],
        )
        return True

    def _run_exa_question(self, question: str) -> None:
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output",
                "\nAsk a question to search the web through Exa, or use "
                "/exa search <keyword>.\n",
            )
            return

        # Context-only transformations do not need a rewrite or a web search.
        # This check is deliberately before resolve_question() so even the
        # small rewrite model is skipped.
        if state.conversation and is_context_only_follow_up(
            question, state.conversation
        ):
            envelope = self._context_envelope(question, question)
            memory = format_envelope_memory(envelope)
            if self._try_context_only_answer(question, question, memory):
                return

        resolved = question
        if state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[exa: interpreting the follow-up as: "
                    f"{resolution.question}]",
                )
                resolved = resolution.question

        envelope = self._context_envelope(question, resolved)
        memory = format_envelope_memory(envelope)
        self._sse_text(
            "log",
            "[online: canonical context turn "
            f"{envelope['turn_id']} revision {envelope['revision']}; "
            f"previous engine {envelope['previous_engine'] or 'none'}]",
        )

        primary = self._pick_online_source()
        sources = (primary,) + ONLINE_FALLBACK_ORDER[primary]
        fallback_labels = ", ".join(
            ONLINE_SOURCE_LABELS[item]
            for item in ONLINE_FALLBACK_ORDER[primary]
        )
        self._sse_text(
            "log",
            "[online: weighted selection chose "
            f"{ONLINE_SOURCE_LABELS[primary]} first; fallback order: "
            f"{fallback_labels}]",
        )
        errors: list[str] = []
        attempts: list[dict] = []
        for index, source in enumerate(sources):
            ok, error = self._try_online_source(
                source, question, resolved, envelope, memory, attempts
            )
            if ok:
                return
            if error:
                errors.append(error)
            if index + 1 < len(sources):
                next_source = sources[index + 1]
                self._sse_text(
                    "log",
                    f"[online: {ONLINE_SOURCE_LABELS[source]} did not return "
                    "an answer; falling back to "
                    f"{ONLINE_SOURCE_LABELS[next_source]}]",
                )

        message = (
            errors[-1]
            if errors
            else "Google AI Mode, Exa, Parallel AI, and Keenable all "
            "failed to return an answer."
        )

        self._sse_text("output", f"\n{message}\n")
        state.latest_answer = message
        state.latest_sources = []
        state.latest_benchmark = None
        attempts.append(
            {"engine": "none", "outcome": "failed", "reason": message}
        )
        state.record_turn(
            question,
            resolved,
            message,
            engine="none",
            attempts=attempts,
        )

    def _try_parallel_ai_answer(
        self,
        question: str,
        resolved: str,
        envelope: dict,
        memory: str,
        attempts: list[dict],
    ) -> tuple[bool, str]:
        """Try Parallel AI; return (answered, error_message)."""
        state = self.state
        self._sse_text("log", "[online: trying Parallel AI]")
        try:
            cards = parallel_ai_web_search(
                resolved,
                num_results=PARALLEL_AI_SEARCH_RESULTS,
                on_progress=lambda text: self._sse_text("log", text),
            )
        except ParallelAIMCPError as exc:
            attempts.append(
                {
                    "engine": "parallel_ai",
                    "outcome": "search_failed",
                    "reason": str(exc),
                }
            )
            self._sse_text(
                "log",
                f"[online: Parallel AI failed: {exc}; trying the other "
                "online source]",
            )
            return False, f"Parallel AI search failed: {exc}"

        if not cards:
            attempts.append(
                {
                    "engine": "parallel_ai",
                    "outcome": "no_results",
                    "reason": "no web results",
                }
            )
            self._sse_text(
                "log",
                "[online: Parallel AI returned no web results; trying the "
                "other online source]",
            )
            return False, "Parallel AI returned no web results for this question."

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
            attempts.append(
                {
                    "engine": "parallel_ai",
                    "outcome": "answer_failed",
                    "reason": str(exc),
                }
            )
            self._sse_text(
                "log",
                f"[online: Parallel AI answer generation failed: {exc}; "
                "trying the other online source]",
            )
            return False, f"Parallel AI answer generation failed: {exc}"

        state.latest_answer = answer
        state.latest_sources = []
        metrics["context_tokens"] = chat.estimate_tokens(prompt)
        metrics["trunks"] = len(cards)
        metrics["candidates"] = len(cards)
        state.latest_benchmark = metrics
        attempts.append(
            {"engine": "parallel_ai", "outcome": "answered"}
        )
        state.record_turn(
            question,
            resolved,
            answer,
            engine="parallel_ai",
            attempts=attempts,
        )
        return True, ""

    def _try_keenable_answer(
        self,
        question: str,
        resolved: str,
        envelope: dict,
        memory: str,
        attempts: list[dict],
    ) -> tuple[bool, str]:
        """Try Keenable; return (answered, error_message)."""
        state = self.state
        self._sse_text("log", "[online: trying Keenable]")
        try:
            cards = keenable_web_search(
                resolved,
                num_results=KEENABLE_SEARCH_RESULTS,
                on_progress=lambda text: self._sse_text("log", text),
            )
        except KeenableMCPError as exc:
            attempts.append(
                {
                    "engine": "keenable",
                    "outcome": "search_failed",
                    "reason": str(exc),
                }
            )
            self._sse_text(
                "log",
                f"[online: Keenable failed: {exc}; trying the other "
                "online source]",
            )
            return False, f"Keenable search failed: {exc}"

        if not cards:
            attempts.append(
                {
                    "engine": "keenable",
                    "outcome": "no_results",
                    "reason": "no web results",
                }
            )
            self._sse_text(
                "log",
                "[online: Keenable returned no web results; trying the "
                "other online source]",
            )
            return False, "Keenable returned no web results for this question."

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
            attempts.append(
                {
                    "engine": "keenable",
                    "outcome": "answer_failed",
                    "reason": str(exc),
                }
            )
            self._sse_text(
                "log",
                f"[online: Keenable answer generation failed: {exc}; "
                "trying the other online source]",
            )
            return False, f"Keenable answer generation failed: {exc}"

        state.latest_answer = answer
        state.latest_sources = []
        metrics["context_tokens"] = chat.estimate_tokens(prompt)
        metrics["trunks"] = len(cards)
        metrics["candidates"] = len(cards)
        state.latest_benchmark = metrics
        attempts.append({"engine": "keenable", "outcome": "answered"})
        state.record_turn(
            question,
            resolved,
            answer,
            engine="keenable",
            attempts=attempts,
        )
        return True, ""

    def _try_exa_answer(
        self,
        question: str,
        resolved: str,
        envelope: dict,
        memory: str,
        attempts: list[dict],
    ) -> tuple[bool, str]:
        """Try Exa; return (answered, error_message)."""
        self._sse_text(
            "log",
            f"[exa: searching the web for {resolved!r} with the fast Exa path]",
        )
        objective = (
            "Find the most authoritative and current pages that "
            f"answer this question: {resolved}"
        )
        try:
            cards = exa_answer_search(
                resolved,
                num_results=EXA_SEARCH_RESULTS,
                objective=objective,
            )
        except ExaMCPError as exc:
            attempts.append(
                {
                    "engine": "exa",
                    "outcome": "search_failed",
                    "reason": str(exc),
                }
            )
            if is_exa_limit_error(exc):
                self._fallback_to_research_with_news(resolved)
                return True, ""
            return False, f"Exa search failed: {exc}"

        if not cards:
            attempts.append(
                {
                    "engine": "exa",
                    "outcome": "no_results",
                    "reason": "no web results",
                }
            )
            return False, "Exa returned no web results for this question."
        self._stream_exa_answer(
            question,
            resolved,
            cards,
            memory=memory,
            attempts=attempts,
        )
        return True, ""

    def _stream_exa_answer(
        self,
        question: str,
        resolved: str,
        cards: list[dict],
        log_sources: bool = True,
        memory: str = "",
        attempts: list[dict] | None = None,
    ) -> None:
        state = self.state
        if log_sources:
            for card in cards:
                self._sse_text(
                    "log",
                    f"[exa: {card.get('title', '')} — {card.get('link', '')}]",
                )
        prompt = exa_answer_prompt(resolved, cards, memory=memory)
        self._sse_answer_source(
            source="exa",
            label="Exa web search",
            model=EXA_ANSWER_MODEL,
            detail="Exa fallback answer from fresh web results",
        )
        metrics: dict = {}
        try:
            answer = chat.stream_answer(
                prompt,
                model=EXA_ANSWER_MODEL,
                metrics=metrics,
                emit=lambda text: self._sse_text("delta", text),
                think=False,
            )
        except Exception as exc:
            message = f"Exa answer generation failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            if attempts is not None:
                attempts.append(
                    {
                        "engine": "exa",
                        "outcome": "answer_failed",
                        "reason": str(exc),
                    }
                )
            state.record_turn(
                question,
                resolved,
                message,
                engine="exa",
                attempts=attempts,
            )
            return

        state.latest_answer = answer
        state.latest_sources = []
        metrics["context_tokens"] = chat.estimate_tokens(prompt)
        metrics["trunks"] = len(cards)
        metrics["candidates"] = len(cards)
        state.latest_benchmark = metrics
        # Product questions need clickable product pages, not only prose. The
        # links come from the verified search cards, so the model cannot
        # invent an Amazon URL. A plain Amazon search link is the fallback
        # when the search cards contain no product page.
        if is_amazon_product_question(question):
            links = [
                item
                for item in amazon_product_links(cards, resolved)
                if item.get("link") and item["link"] not in answer
            ]
            if links:
                lines = ["", "", "**Amazon product links**"]
                for item in links:
                    title = str(item.get("title") or "Amazon").replace(
                        "[", "("
                    ).replace("]", ")")
                    lines.append(f"- [{title}]({item['link']})")
                block = "\n".join(lines) + "\n"
                answer = answer.rstrip() + block
                self._sse_text("delta", block)
                state.latest_answer = answer
        if is_image_question(question):
            images = [
                item
                for item in exa_result_images(cards)
                if item.get("url") and item["url"] not in answer
            ]
            if images:
                lines = ["", "", "**Images**"]
                for item in images:
                    title = " ".join(str(item.get("title") or "").split())
                    alt = title.replace("[", "(").replace("]", ")")
                    image_url = (
                        str(item["url"])
                        .replace(" ", "%20")
                        .replace("(", "%28")
                        .replace(")", "%29")
                        .replace("[", "%5B")
                        .replace("]", "%5D")
                    )
                    lines.append(f"![{alt or 'Image'}]({image_url})")
                    source = str(item.get("source") or "").strip()
                    if source:
                        source_url = (
                            source.replace(" ", "%20")
                            .replace("(", "%28")
                            .replace(")", "%29")
                            .replace("[", "%5B")
                            .replace("]", "%5D")
                        )
                        lines.append(f"[Source: {alt or source}]({source_url})")
                block = "\n\n".join(lines) + "\n\n"
                answer = answer.rstrip() + block
                self._sse_text("delta", block)
                self._sse_text(
                    "log", f"[exa: extracted {len(images)} image(s)]"
                )
                state.latest_answer = answer
        if is_youtube_video_question(question):
            videos = exa_result_videos(cards)
            if videos:
                self._sse(
                    "videos",
                    {
                        "items": videos,
                        "keyword": resolved,
                        "heading": "YouTube videos",
                        "note": (
                            f"{len(videos)} result"
                            f"{'' if len(videos) == 1 else 's'}"
                        ),
                        "has_more": False,
                    },
                )
                self._sse_text(
                    "log",
                    f"[exa: extracted {len(videos)} YouTube video(s)]",
                )
        if attempts is not None:
            attempts.append({"engine": "exa", "outcome": "answered"})
        state.record_turn(
            question,
            resolved,
            answer,
            engine="exa",
            attempts=attempts,
        )

    def _run_exa_ask(self, question: str) -> None:
        state = self.state
        question = " ".join(str(question or "").split())
        if not question:
            self._sse_text(
                "output", "\nUsage: /exa ask <question>\n"
            )
            return

        resolved = question
        if state.conversation:
            resolution = state.resolve_question(question)
            if resolution.question != question:
                self._sse_text(
                    "log",
                    "[exa: interpreting the follow-up as: "
                    f"{resolution.question}]",
                )
                resolved = resolution.question

        envelope = self._context_envelope(question, resolved)
        memory = format_envelope_memory(envelope)
        attempts: list[dict] = []
        self._sse_text(
            "log",
            f"[exa: asking {resolved!r} with the fast Exa answer path]",
        )
        stop_progress = threading.Event()

        def report_progress() -> None:
            seconds = 0
            while not stop_progress.wait(3.0):
                seconds += 3
                self._sse_text(
                    "log",
                    f"[exa: still extracting sources… {seconds}s]",
                )

        progress_thread = threading.Thread(
            target=report_progress, daemon=True
        )
        progress_thread.start()
        limit_fallback = ""
        try:
            objective = (
                "Find the most authoritative and current pages that "
                f"answer this question: {resolved}"
            )
            cards = exa_answer_search(
                resolved,
                num_results=EXA_SEARCH_RESULTS,
                objective=objective,
                on_progress=lambda text: self._sse_text("log", text),
                on_source=lambda card: self._sse_text(
                    "log",
                    f"[exa: source: {card.get('title', '')} — "
                    f"{card.get('link', '')}]",
                ),
            )
        except ExaMCPError as exc:
            if is_exa_limit_error(exc):
                limit_fallback = resolved
            else:
                limit_fallback = ""
                message = f"Exa search failed: {exc}"
                self._sse_text("output", f"\n{message}\n")
                state.latest_answer = message
                state.latest_sources = []
                state.latest_benchmark = None
                attempts.append(
                    {
                        "engine": "exa",
                        "outcome": "search_failed",
                        "reason": str(exc),
                    }
                )
                state.record_turn(
                    question,
                    resolved,
                    message,
                    engine="exa",
                    attempts=attempts,
                )
                return
        finally:
            stop_progress.set()
            progress_thread.join(timeout=0.2)

        if limit_fallback:
            self._fallback_to_research_with_news(limit_fallback)
            return

        if not cards:
            message = (
                "Exa returned no web results for this question. Try "
                "rephrasing it or use /exa search <keyword>."
            )
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            attempts.append(
                {
                    "engine": "exa",
                    "outcome": "no_results",
                    "reason": "no web results",
                }
            )
            state.record_turn(
                question,
                resolved,
                message,
                engine="exa",
                attempts=attempts,
            )
            return

        self._stream_exa_answer(
            question,
            resolved,
            cards,
            log_sources=False,
            memory=memory,
            attempts=attempts,
        )
