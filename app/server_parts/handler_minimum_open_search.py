"""The /minimum_open_search command.

The command reuses the /write_a_book research pipeline to gather sources, then
answers directly from all of the gathered source content with a simple
context-and-question prompt.
"""

from __future__ import annotations

from .core import *
from .books import (
    WRITE_A_BOOK_ARTICLE_TIMEOUT_SECONDS,
    WRITE_A_BOOK_KEYWORD_PROMPT,
    WRITE_A_BOOK_MODEL,
    WRITE_A_BOOK_RESEARCH_BUDGET_SECONDS,
    WRITE_A_BOOK_RESEARCH_WORKERS,
    WRITE_A_BOOK_SEARCH_TIMEOUT_SECONDS,
    _book_keyword_list,
    _book_load_source,
    _book_search_candidates,
)

MINIMUM_OPEN_SEARCH_SUB_QUESTIONS = 5
MINIMUM_OPEN_SEARCH_ARTICLES_PER_SUB_QUESTION = 2
# Keep the full source text where possible while staying inside the answer
# model's 32k-token context window.
MINIMUM_OPEN_SEARCH_CONTEXT_CHARS = 100_000

MINIMUM_OPEN_SEARCH_ANSWER_PROMPT = """<context>
{context}
</context>

Based on <context>, answer the following question:
{question}

Answer:"""


def _minimum_open_search_context(sources: list[dict]) -> str:
    """Join all gathered source content into one bounded context block."""
    blocks: list[str] = []
    used = 0
    for index, source in enumerate(sources, 1):
        title = " ".join(str(source.get("title") or "Untitled").split())
        link = str(source.get("link") or "").strip()
        paragraphs = [
            " ".join(str(paragraph).split())
            for paragraph in (source.get("paragraphs") or [])
            if str(paragraph).strip()
        ]
        text = "\n\n".join(paragraphs)
        if not text:
            text = " ".join(str(source.get("summary") or "").split())
        block = f"[{index}] {title}\nURL: {link}\n{text}".strip()
        if used + len(block) > MINIMUM_OPEN_SEARCH_CONTEXT_CHARS:
            remaining = max(0, MINIMUM_OPEN_SEARCH_CONTEXT_CHARS - used)
            if remaining:
                blocks.append(block[:remaining])
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


class HandlerMinimumOpenSearchMixin:
    def _command_minimum_open_search(self, argument: str) -> None:
        """Gather sources with the /write_a_book pipeline and answer."""
        question = " ".join(str(argument or "").split())
        if not question:
            self._sse_text(
                "output",
                "\nUsage: /minimum_open_search <question>\n"
                "Example: /minimum_open_search driving in japan as a US "
                "citizen\n"
                "Plans five research sub-questions, reads two recent articles "
                "for each, and answers from all gathered source content.\n",
            )
            return
        self._run_minimum_open_search(question)

    def _run_minimum_open_search(self, question: str) -> None:
        state = self.state
        subject = " ".join(str(question or "").split())
        if not subject:
            return

        started = time.monotonic()
        model = WRITE_A_BOOK_MODEL
        sub_question_count = MINIMUM_OPEN_SEARCH_SUB_QUESTIONS
        per_question_limit = MINIMUM_OPEN_SEARCH_ARTICLES_PER_SUB_QUESTION
        research_budget = sub_question_count * per_question_limit

        def log(text: str) -> None:
            # The shared book helpers emit [book: ...] progress lines. Keep the
            # command's own prefix so the chat log is consistent.
            value = str(text or "")
            if value.startswith("[book:"):
                value = "[minimum_open_search:" + value[len("[book:"):]
            self._sse_text("log", value)

        self._sse_text(
            "log",
            f"[minimum_open_search: gathering sources for {subject!r} "
            f"with {model} ({sub_question_count} sub-questions, "
            f"{per_question_limit} article(s) per sub-question)]",
        )

        try:
            keyword_reply = chat.generate_text(
                WRITE_A_BOOK_KEYWORD_PROMPT.format(
                    subject=subject,
                    limit=sub_question_count,
                ),
                model=model,
                temperature=0.4,
                num_predict=260,
            )
        except RuntimeError as exc:
            log(
                "[minimum_open_search: sub-question planning failed "
                f"({exc}); using the subject]"
            )
            keyword_reply = ""
        keywords = _book_keyword_list(
            keyword_reply, subject, sub_question_count
        )
        self._sse_text(
            "log",
            "[minimum_open_search: search questions: "
            + " | ".join(keywords)
            + "]",
        )

        deadline = time.monotonic() + WRITE_A_BOOK_RESEARCH_BUDGET_SECONDS
        self._sse_text(
            "log",
            "[minimum_open_search: research time budget: "
            f"{WRITE_A_BOOK_RESEARCH_BUDGET_SECONDS}s; "
            f"{WRITE_A_BOOK_RESEARCH_WORKERS} article fetch(es) at a time]",
        )

        candidates: list[dict] = []
        try:
            candidates = _book_search_candidates(
                keywords,
                research_budget,
                log,
                keyword_limit=sub_question_count,
                per_question_limit=per_question_limit,
                timeout=WRITE_A_BOOK_SEARCH_TIMEOUT_SECONDS,
                deadline=deadline,
            )
        except RuntimeError as exc:
            log(
                "[minimum_open_search: recent-news search failed "
                f"({exc}); answering from the model's general knowledge]"
            )
            candidates = []
        if not candidates and subject.casefold() not in {
            keyword.casefold() for keyword in keywords
        }:
            log(
                "[minimum_open_search: no usable keyword results; "
                "retrying with the subject]"
            )
            try:
                candidates = _book_search_candidates(
                    [subject],
                    research_budget,
                    log,
                    keyword_limit=1,
                    per_question_limit=per_question_limit,
                    timeout=WRITE_A_BOOK_SEARCH_TIMEOUT_SECONDS,
                    deadline=deadline,
                )
            except RuntimeError as exc:
                log(f"[minimum_open_search: subject search failed: {exc}]")

        if candidates:
            log(
                f"[minimum_open_search: found {len(candidates)} recent "
                "article(s); reading their full text]"
            )
        else:
            log(
                "[minimum_open_search: no articles from the last 2 years "
                "were found; answering from the model's general knowledge]"
            )

        sources: list[dict] = []
        if candidates:
            def load_source(index: int, item: dict) -> dict | None:
                title = str(item.get("title") or "Untitled")
                link = str(item.get("link") or "").strip()
                log(
                    f"[minimum_open_search: reading source "
                    f"{index}/{len(candidates)}: {title} "
                    f"({link or 'no URL'})]"
                )
                try:
                    return _book_load_source(
                        item,
                        log,
                        fetch_timeout=WRITE_A_BOOK_ARTICLE_TIMEOUT_SECONDS,
                        deadline=deadline,
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    log(
                        "[minimum_open_search: could not read source "
                        f"{index} ({title}): {exc}]"
                    )
                    return None

            workers = min(WRITE_A_BOOK_RESEARCH_WORKERS, len(candidates))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for source in executor.map(
                    load_source,
                    range(1, len(candidates) + 1),
                    candidates,
                ):
                    if source is not None:
                        sources.append(source)
        if sources:
            log(
                f"[minimum_open_search: learned {len(sources)} article(s) "
                f"and {sum(len(source['paragraphs']) for source in sources)} "
                "paragraph(s)]"
            )
        elif candidates:
            log(
                "[minimum_open_search: no article body could be read; "
                "answering from the model's general knowledge]"
            )

        if sources:
            context = _minimum_open_search_context(sources)
            if len(context) >= MINIMUM_OPEN_SEARCH_CONTEXT_CHARS:
                log(
                    "[minimum_open_search: source context truncated to fit "
                    "the model context]"
                )
        else:
            context = (
                "No recent source text was available. Answer from general "
                "knowledge and avoid specific claims that cannot be verified."
            )
        prompt = MINIMUM_OPEN_SEARCH_ANSWER_PROMPT.format(
            context=context,
            question=subject,
        )

        self._sse_answer_source(
            source="minimum_open_search",
            label="Minimum open search",
            model=model,
            detail=(
                "Answer produced from all sources gathered with the "
                "/write_a_book research pipeline"
            ),
        )

        def emit_answer(text: str) -> None:
            self._sse_text("delta", text)

        try:
            answer = chat.stream_answer(
                prompt,
                model=model,
                emit=emit_answer,
            )
        except RuntimeError as exc:
            log(
                "[minimum_open_search: answer generation failed "
                f"({exc}); retrying with a shorter context]"
            )
            self._sse("reset", {})
            short_prompt = MINIMUM_OPEN_SEARCH_ANSWER_PROMPT.format(
                context=context[: max(2_000, len(context) // 2)],
                question=subject,
            )
            try:
                answer = chat.stream_answer(
                    short_prompt,
                    model=model,
                    emit=emit_answer,
                )
                prompt = short_prompt
            except RuntimeError as retry_exc:
                self._sse_text(
                    "output",
                    "\n/minimum_open_search: could not answer: "
                    f"{retry_exc}\n",
                )
                return

        answer = str(answer or "").strip()
        if not answer:
            self._sse_text(
                "output",
                "\n/minimum_open_search: the answer was empty.\n",
            )
            return

        web_sources: list[dict] = []
        for index, source in enumerate(sources, 1):
            link = str(source.get("link") or "").strip()
            paragraphs = [
                " ".join(str(paragraph).split())
                for paragraph in (source.get("paragraphs") or [])
                if str(paragraph).strip()
            ]
            web_sources.append(
                {
                    "index": index,
                    "title": " ".join(
                        str(source.get("title") or "Untitled").split()
                    ),
                    "link": link,
                    "site": urlparse(link).netloc if link else "",
                    "summary": " ".join(
                        str(source.get("summary") or "").split()
                    ),
                    "paragraphs": paragraphs,
                }
            )
        if web_sources:
            self._sse("web_sources", {"items": web_sources})
        self._sse_text("delta", "\n")

        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = {
            "model": model,
            "trunks": len(sources),
            "context_tokens": chat.estimate_tokens(prompt),
            "total": time.monotonic() - started,
            "answer_words": len(answer.split()),
        }
        state.record_turn(
            subject,
            subject,
            answer,
            engine="minimum_open_search",
        )
        if state.benchmark_mode:
            self._sse_text(
                "log", chat.format_benchmark_line(state.latest_benchmark)
            )
