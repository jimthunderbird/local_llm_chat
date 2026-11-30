"""Exa web-search mode for the /exa command."""

from __future__ import annotations

import random

from .core import *
from .google_ai_search import google_ai_search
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
    "google_ai_mode": "Google AI Mode",
    "exa": "Exa",
    "parallel_ai": "Parallel AI",
    "keenable": "Keenable",
}
# prompts/chatgpt_like_experience.prompt: ordinary Online questions are
# answered by Parallel AI 10% of the time, Exa 10%, Google AI Mode 60%, and
# Keenable 20%.
ONLINE_SOURCE_WEIGHTS = (
    ("parallel_ai", 0.10),
    ("exa", 0.10),
    ("google_ai_mode", 0.60),
    ("keenable", 0.20),
)
ONLINE_FALLBACK_ORDER = {
    "google_ai_mode": ("exa", "parallel_ai", "keenable"),
    "exa": ("google_ai_mode", "parallel_ai", "keenable"),
    "parallel_ai": ("google_ai_mode", "exa", "keenable"),
    "keenable": ("google_ai_mode", "parallel_ai", "exa"),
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
                "\nOnline mode is on. Each ordinary question uses "
                "Parallel AI 10% of the time, Exa 10%, Google AI Mode 60%, "
                "and Keenable 20%, with the other three as fallback. "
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
            "[online: Parallel AI 10% / Exa 10% / Google AI Mode 60% / "
            "Keenable 20%]",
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

    def _try_google_ai_mode_answer(
        self, question: str, resolved: str
    ) -> bool:
        """Answer from Google AI Mode first; return False to use Exa."""
        state = self.state
        self._sse_text(
            "log",
            "[online: trying Google AI Mode]",
        )
        try:
            result = google_ai_search(
                resolved,
                log=lambda text: self._sse_text("log", text),
            )
        except (ValueError, RuntimeError, OSError) as exc:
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
        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = None
        state.record_turn(question, resolved, answer)
        return True

    def _pick_online_source(self) -> str:
        """Pick the primary Online source using the 10/10/60/20 weights."""
        roll = random.random()
        cumulative = 0.0
        for source, weight in ONLINE_SOURCE_WEIGHTS:
            cumulative += weight
            if roll < cumulative:
                return source
        return ONLINE_SOURCE_WEIGHTS[-1][0]

    def _try_online_source(
        self, source: str, question: str, resolved: str
    ) -> tuple[bool, str]:
        """Try one Online source; return (answered, error_message)."""
        if source == "google_ai_mode":
            if self._try_google_ai_mode_answer(question, resolved):
                return True, ""
            return False, "Google AI Mode did not return a complete answer."
        if source == "exa":
            return self._try_exa_answer(question, resolved)
        if source == "keenable":
            return self._try_keenable_answer(question, resolved)
        return self._try_parallel_ai_answer(question, resolved)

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

        primary = self._pick_online_source()
        sources = (primary,) + ONLINE_FALLBACK_ORDER[primary]
        self._sse_text(
            "log",
            "[online: 10/10/60/20 weighting selected "
            f"{ONLINE_SOURCE_LABELS[primary]} first]",
        )
        errors: list[str] = []
        for index, source in enumerate(sources):
            ok, error = self._try_online_source(source, question, resolved)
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
        state.record_turn(question, resolved, message)

    def _try_parallel_ai_answer(
        self, question: str, resolved: str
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
            self._sse_text(
                "log",
                f"[online: Parallel AI failed: {exc}; trying the other "
                "online source]",
            )
            return False, f"Parallel AI search failed: {exc}"

        if not cards:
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

        prompt = parallel_ai_answer_prompt(resolved, cards)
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
        state.record_turn(question, resolved, answer)
        return True, ""

    def _try_keenable_answer(
        self, question: str, resolved: str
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
            self._sse_text(
                "log",
                f"[online: Keenable failed: {exc}; trying the other "
                "online source]",
            )
            return False, f"Keenable search failed: {exc}"

        if not cards:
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

        prompt = keenable_answer_prompt(resolved, cards)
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
        state.record_turn(question, resolved, answer)
        return True, ""

    def _try_exa_answer(
        self, question: str, resolved: str
    ) -> tuple[bool, str]:
        """Try Exa; return (answered, error_message)."""
        self._sse_text(
            "log",
            f"[exa: searching the web for {resolved!r} with the fast Exa path]",
        )
        try:
            cards = exa_answer_search(
                resolved,
                num_results=EXA_SEARCH_RESULTS,
                objective=(
                    "Find the most authoritative and current pages that "
                    f"answer this question: {resolved}"
                ),
            )
        except ExaMCPError as exc:
            if is_exa_limit_error(exc):
                self._fallback_to_research_with_news(resolved)
                return True, ""
            return False, f"Exa search failed: {exc}"

        if not cards:
            return False, "Exa returned no web results for this question."
        self._stream_exa_answer(question, resolved, cards)
        return True, ""

    def _stream_exa_answer(
        self,
        question: str,
        resolved: str,
        cards: list[dict],
        log_sources: bool = True,
    ) -> None:
        state = self.state
        if log_sources:
            for card in cards:
                self._sse_text(
                    "log",
                    f"[exa: {card.get('title', '')} — {card.get('link', '')}]",
                )
        prompt = exa_answer_prompt(resolved, cards)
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
            state.record_turn(question, resolved, message)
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
        state.record_turn(question, resolved, answer)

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
            cards = exa_answer_search(
                resolved,
                num_results=EXA_SEARCH_RESULTS,
                objective=(
                    "Find the most authoritative and current pages that "
                    f"answer this question: {resolved}"
                ),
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
                state.record_turn(question, resolved, message)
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
            state.record_turn(question, resolved, message)
            return

        self._stream_exa_answer(
            question, resolved, cards, log_sources=False
        )
