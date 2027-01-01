"""Book writing, book listing, and PDF request handling."""

from __future__ import annotations

from .core import *

class HandlerBooksMixin:
    def _command_write_a_book(self, subject: str) -> None:
        """Research a subject and write a chapter-by-chapter HTML book.

        The keyword, outline, and chapter prompts all run on the local
        book-writing model. Google News supplies only articles published in
        the last two years; their full bodies become the evidence for the
        chapters. The finished, self-contained HTML book is saved under
        ./.chat/books and emitted as a `written_book` event with a browser URL.
        """
        options = _parse_write_a_book_options(subject)
        subject = options.subject
        words_per_chapter = options.words_per_chapter
        chapter_count = options.chapter_count
        # Research breadth now comes solely from the planning settings: every
        # sub-question contributes up to its own article limit. There is no
        # separate articles-to-learn budget any more.
        research_budget = (
            options.sub_question_count
            * options.sub_question_article_limit
        )
        book_model = options.model
        book_directory = options.directory
        if not subject:
            self._sse_text(
                "output",
                "\nUsage: /write_a_book <subject> [--words N] [--chapters N] "
                "[--sub-questions N] "
                "[--sub-question-articles N] [--model MODEL] "
                "[--directory DIR]\n"
                "Defaults: 800 words per chapter, 60 chapters, 10 planning "
                "sub-questions, 10 articles per sub-question, the configured "
                "book model, and .chat/books.\n"
                "Every setting has no maximum.\n"
                "Example: /write_a_book the future of open source AI\n",
            )
            return

        started = time.monotonic()
        self._sse_text(
            "log",
            f"[book: planning {subject!r} with {book_model} "
            f"({chapter_count} chapter(s), about {words_per_chapter} words "
            f"each, learn up to {research_budget} article(s) across "
            f"{options.sub_question_count} sub-question(s), "
            f"exactly {options.sub_question_article_limit} article(s) per "
            f"sub-question; saving to {book_directory})]",
        )
        try:
            keyword_reply = chat.generate_text(
                WRITE_A_BOOK_KEYWORD_PROMPT.format(
                    subject=subject,
                    limit=options.sub_question_count,
                ),
                model=book_model,
                temperature=0.4,
                num_predict=260,
            )
        except RuntimeError as exc:
            self._sse_text(
                "log",
                "[book: keyword planning failed (" + str(exc)
                + "); using the subject as the only search keyword]",
            )
            keyword_reply = ""
        keywords = _book_keyword_list(
            keyword_reply, subject, options.sub_question_count
        )
        self._sse_text(
            "log", "[book: search keywords: " + " | ".join(keywords) + "]"
        )
        research_deadline = (
            time.monotonic() + WRITE_A_BOOK_RESEARCH_BUDGET_SECONDS
        )
        self._sse_text(
            "log",
            "[book: research time budget: "
            f"{WRITE_A_BOOK_RESEARCH_BUDGET_SECONDS}s; "
            f"{WRITE_A_BOOK_RESEARCH_WORKERS} article fetch(es) at a time]",
        )

        candidates: list[dict] = []
        try:
            candidates = _book_search_candidates(
                keywords,
                research_budget,
                lambda text: self._sse_text("log", text),
                keyword_limit=options.sub_question_count,
                per_question_limit=(
                    options.sub_question_article_limit
                ),
                timeout=WRITE_A_BOOK_SEARCH_TIMEOUT_SECONDS,
                deadline=research_deadline,
            )
        except RuntimeError as exc:
            self._sse_text(
                "log",
                f"[book: recent-news search failed ({exc}); writing from "
                "the model's general knowledge]",
            )
            candidates = []
        if not candidates and subject.casefold() not in {
            keyword.casefold() for keyword in keywords
        }:
            self._sse_text(
                "log",
                "[book: no usable keyword results; retrying with the "
                "subject]",
            )
            try:
                candidates = _book_search_candidates(
                    [subject],
                    research_budget,
                    lambda text: self._sse_text("log", text),
                    keyword_limit=1,
                    per_question_limit=(
                        options.sub_question_article_limit
                    ),
                    timeout=WRITE_A_BOOK_SEARCH_TIMEOUT_SECONDS,
                    deadline=research_deadline,
                )
            except RuntimeError as exc:
                self._sse_text(
                    "log", f"[book: subject search failed: {exc}]"
                )

        if candidates:
            self._sse_text(
                "log",
                f"[book: found {len(candidates)} recent article(s); reading "
                "their full text]",
            )
        else:
            self._sse_text(
                "log",
                "[book: no articles from the last 2 years were found; writing "
                "from the model's general knowledge]",
            )

        sources: list[dict] = []
        if candidates:
            def load_source(index: int, item: dict) -> dict | None:
                title = str(item.get("title") or "Untitled")
                link = str(item.get("link") or "").strip()
                self._sse_text(
                    "log",
                    f"[book: reading source {index}/{len(candidates)}: "
                    f"{title} ({link or 'no URL'})]",
                )
                try:
                    return _book_load_source(
                        item,
                        lambda text: self._sse_text("log", text),
                        fetch_timeout=WRITE_A_BOOK_ARTICLE_TIMEOUT_SECONDS,
                        deadline=research_deadline,
                    )
                except ClientDisconnected:
                    raise
                except (OSError, RuntimeError, ValueError) as exc:
                    self._sse_text(
                        "log",
                        f"[book: could not read source {index} "
                        f"({title}): {exc}]",
                    )
                    return None

            workers = min(
                WRITE_A_BOOK_RESEARCH_WORKERS, len(candidates)
            )
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for source in executor.map(
                    load_source,
                    range(1, len(candidates) + 1),
                    candidates,
                ):
                    if source is not None:
                        sources.append(source)
        if sources:
            self._sse_text(
                "log",
                f"[book: learned {len(sources)} article(s) and "
                f"{sum(len(source['paragraphs']) for source in sources)} "
                "paragraph(s)]",
            )
        elif candidates:
            self._sse_text(
                "log",
                "[book: no article body could be read; writing from the "
                "model's general knowledge]",
            )

        digest = _book_source_digest(sources, WRITE_A_BOOK_DIGEST_CHARS)
        if not digest:
            digest = (
                "No recent source text was available. Plan a useful general "
                f"book about {subject} without inventing specific facts."
            )
        self._sse_text("log", "[book: planning the chapter outline]")
        try:
            outline_reply = chat.generate_text(
                WRITE_A_BOOK_OUTLINE_PROMPT.format(
                    subject=subject,
                    digest=digest,
                    chapters=chapter_count,
                ),
                model=book_model,
                temperature=0.45,
                num_predict=360,
            )
        except RuntimeError as exc:
            self._sse_text(
                "log", f"[book: outline planning failed ({exc}); using a "
                "default outline]"
            )
            outline_reply = ""
        chapter_titles = _book_chapter_titles(
            outline_reply, subject, chapter_count
        )
        self._sse_text(
            "log",
            f"[book: outline has {len(chapter_titles)} chapter(s)]",
        )

        chapters: list[tuple[str, str]] = []
        reference_map = _book_reference_map(
            sources, WRITE_A_BOOK_REFERENCE_MAP_CHARS
        )
        for index, chapter_title in enumerate(chapter_titles, 1):
            self._sse_text(
                "delta", f"\n\n## Chapter {index}: {chapter_title}\n\n"
            )
            if sources:
                evidence = _book_chapter_evidence(
                    sources,
                    subject,
                    chapter_title,
                    WRITE_A_BOOK_EVIDENCE_CHARS,
                )
            else:
                evidence = (
                    "No recent source text was available. Use general "
                    "knowledge, and avoid specific claims that cannot be "
                    "verified."
                )
                reference_map = (
                    "No numbered research references were available."
                )
            prompt = WRITE_A_BOOK_CHAPTER_PROMPT.format(
                subject=subject,
                number=index,
                title=chapter_title,
                target_words=max(80, int(words_per_chapter * 0.95)),
                max_words=words_per_chapter,
                references=reference_map,
                evidence=evidence,
            )
            try:
                chapter_text = chat.stream_answer(
                    prompt,
                    model=book_model,
                    emit=lambda text: self._sse_text("delta", text),
                )
            except RuntimeError as exc:
                self._sse_text(
                    "log",
                    f"[book: chapter {index} failed with research "
                    f"excerpts: {exc}]",
                )
                if not sources:
                    if not chapters:
                        self._sse_text(
                            "output",
                            "\n/write_a_book: could not write the book: "
                            f"{exc}\n",
                        )
                    break
                self._sse_text(
                    "log",
                    f"[book: retrying chapter {index} from general "
                    "knowledge]",
                )
                fallback_prompt = WRITE_A_BOOK_CHAPTER_PROMPT.format(
                    subject=subject,
                    number=index,
                    title=chapter_title,
                    target_words=max(80, int(words_per_chapter * 0.95)),
                    max_words=words_per_chapter,
                    references=(
                        "No numbered research references were available."
                    ),
                    evidence=(
                        "No recent source text was available. Use general "
                        "knowledge, and avoid specific claims that cannot "
                        "be verified."
                    ),
                )
                try:
                    chapter_text = chat.stream_answer(
                        fallback_prompt,
                        model=book_model,
                        emit=lambda text: self._sse_text("delta", text),
                    )
                except RuntimeError as retry_exc:
                    self._sse_text(
                        "log",
                        f"[book: chapter {index} retry failed: "
                        f"{retry_exc}]",
                    )
                    if not chapters:
                        self._sse_text(
                            "output",
                            "\n/write_a_book: could not write the book: "
                            f"{retry_exc}\n",
                        )
                    break
            chapter_text = _book_strip_chapter_heading(
                chapter_text, chapter_title
            )
            chapter_text = _book_limit_words(
                chapter_text, words_per_chapter
            )
            if not chapter_text.strip():
                self._sse_text(
                    "log",
                    f"[book: chapter {index} was empty; skipping it]",
                )
                continue
            chapters.append((chapter_title, chapter_text))
            self._sse_text(
                "log",
                f"[book: chapter {index}/{len(chapter_titles)} written "
                f"({len(chapter_text.split()):,} words)]",
            )

        if not chapters:
            self._sse_text(
                "output", "\n/write_a_book: no chapter was produced.\n"
            )
            return

        created = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        book_html = _book_html_document(
            subject, chapters, sources, created
        )
        filename = _book_filename(subject)
        path = book_directory / filename
        try:
            book_directory.mkdir(parents=True, exist_ok=True)
            path.write_text(book_html, encoding="utf-8")
        except OSError as exc:
            self._sse_text(
                "output",
                f"\n/write_a_book: could not save the book: {exc}\n",
            )
            return

        total_words = sum(len(text.split()) for _title, text in chapters)
        url = f"/api/book_file?name={quote(filename)}"
        if book_directory != _resolve_book_directory():
            url += f"&dir={quote(str(book_directory))}"
        self._sse(
            "written_book",
            {
                "title": subject,
                "filename": filename,
                "url": url,
                "directory": str(book_directory),
                "model": book_model,
                "chapters": [
                    {
                        "title": title,
                        "words": len(text.split()),
                    }
                    for title, text in chapters
                ],
                "words": total_words,
                "sources": [
                    {
                        "title": source.get("title", ""),
                        "link": source.get("link", ""),
                    }
                    for source in sources
                ],
                "created": created,
            },
        )
        self._sse_text(
            "output",
            f"\nBook saved to {path}\n"
            f"{len(chapters)} chapter(s), {total_words:,} words.\n",
        )
        state = self.state
        state.latest_answer = (
            f"Wrote the book {subject!r}: {len(chapters)} chapters, "
            f"{total_words:,} words, saved to {path}."
        )
        state.latest_sources = []
        state.latest_benchmark = {
            "model": book_model,
            "trunks": len(sources),
            "context_tokens": 0,
            "total": time.monotonic() - started,
            "book_words": total_words,
        }
        if state.benchmark_mode:
            self._sse_text(
                "log", chat.format_benchmark_line(state.latest_benchmark)
            )

    def _command_books(self, argument: str) -> None:
        """List every book written by /write_a_book in ./.chat/books.

        An optional keyword filters the list by title or filename. Each item
        is linked to /api/book_file so the browser can open and read the book
        in a new tab.
        """
        keyword = " ".join(argument.split()).casefold()
        entries = list_written_books()
        if keyword:
            entries = [
                entry
                for entry in entries
                if keyword in entry["title"].casefold()
                or keyword in entry["name"].casefold()
            ]
        self._sse(
            "book_library",
            {
                "type": "start",
                "source": "Books",
                "directory": str(WRITE_A_BOOK_DIR),
            },
        )
        for index, entry in enumerate(entries, 1):
            self._sse(
                "book_library",
                {
                    "type": "item",
                    "index": index,
                    "name": entry["name"],
                    "title": entry["title"],
                    "url": entry["url"],
                    "size": entry["size"],
                    "modified": entry["modified"],
                },
            )
        self._sse(
            "book_library",
            {
                "type": "done",
                "count": len(entries),
                "keyword": keyword,
                "directory": str(WRITE_A_BOOK_DIR),
            },
        )
        if not entries:
            hint = (
                f"No books matched {keyword!r}.\n"
                if keyword
                else "No books have been written yet.\n"
            )
            self._sse_text(
                "output",
                "\n"
                + hint
                + "Use /write_a_book <subject> to write one.\n",
            )

    def _command_pdf_books(self, argument: str) -> None:
        """Show the downloaded PDF books from ./.chat/pdf_books.

        prompts/pdf_books.prompt task.remove_manning_books: the Manning free
        ebook catalogue is no longer listed; the section only lists every PDF
        in ./.chat/pdf_books. The optional argument filters by title or
        filename.
        """
        keyword = " ".join(argument.split()).casefold()
        downloaded = list_pdf_books()
        if keyword:
            downloaded = [
                entry
                for entry in downloaded
                if keyword in entry["title"].casefold()
                or keyword in entry["name"].casefold()
            ]

        self._sse(
            "book_library",
            {
                "type": "start",
                "source": "PDF books",
                "directory": str(PDF_BOOKS_DIR),
                "pdf": True,
                "groups": [
                    {
                        "id": "downloaded",
                        "title": "Downloaded PDF Books",
                        "empty": (
                            f"No downloaded PDF books matched {keyword!r}."
                            if keyword
                            else "No PDF books downloaded yet."
                        ),
                    },
                ],
            },
        )

        for index, entry in enumerate(downloaded, 1):
            self._sse(
                "book_library",
                {
                    "type": "item",
                    "section": "downloaded",
                    "index": index,
                    "name": entry["name"],
                    "title": entry["title"],
                    "author": entry.get("author", ""),
                    "pages": entry.get("pages", 0),
                    "thumbnail_url": entry.get("thumbnail_url", ""),
                    "url": entry["url"],
                    "size": entry["size"],
                    "modified": entry["modified"],
                    "last_open": entry.get("last_open", 0.0),
                    "last_opened": entry.get("last_opened", ""),
                    "pdf": True,
                },
            )
        self._sse(
            "book_library",
            {
                "type": "done",
                "count": len(downloaded),
                "downloaded_count": len(downloaded),
                "keyword": keyword,
                "directory": str(PDF_BOOKS_DIR),
                "pdf": True,
            },
        )
        if not downloaded:
            hint = (
                f"No PDF books matched {keyword!r}.\n"
                if keyword
                else "No PDF books found.\n"
            )
            self._sse_text(
                "output",
                "\n"
                + hint
                + f"Add PDFs to {PDF_BOOKS_DIR}.\n",
            )

    def _command_electrician_university(self, argument: str) -> None:
        """Open the NEETS/NEC electrician book library.

        prompts/electrician_university.prompt asks the twenty-four NEETS
        modules and the NEC quick reference to live in
        .chat/electrician_university/books and to be learned into
        .chat/electrician_university/knowlege. Missing PDFs are downloaded on
        first use; a background pass learns any book that has no trunks yet. Every card
        opens the existing PDF reader, which already supports page-by-page
        reading, follow-up questions, saved Q&A history, random questions,
        zoom, and dictionary lookups.
        """
        from .electrician_university import (
            ELECTRICIAN_BOOKS,
            ELECTRICIAN_BOOKS_DIR,
            electrician_book_entries,
            electrician_university_status,
            ensure_electrician_books,
            learn_electrician_books,
            start_electrician_learning,
        )

        action = " ".join(argument.split()).casefold()
        self._sse_text(
            "log",
            "[electrician_university: checking the NEETS electrician "
            "library]",
        )
        try:
            result = ensure_electrician_books(
                log=lambda text: self._sse_text("log", text)
            )
        except Exception as exc:
            self._sse_text(
                "error",
                f"\nCould not prepare the electrician book library: {exc}\n",
            )
            return

        # "learn" runs the learning pass in the foreground so its progress is
        # visible; a plain /electrician_university starts it in the background.
        learning_note = ""
        if action in {"learn", "relearn"}:
            self._sse_text(
                "log",
                "[electrician_university: learning all downloaded books]",
            )

            def progress(page: int, pages: int, paragraphs: int) -> None:
                if page == pages or page % 25 == 0:
                    self._sse_text(
                        "log",
                        "[electrician_university: learned "
                        f"{page}/{pages} page(s), {paragraphs} paragraph(s)]",
                    )

            learned = learn_electrician_books(progress=progress)
            learning_note = (
                f" Learned {learned['learned']} book(s); "
                f"{learned['skipped']} were already learned."
            )
            for failure in learned["errors"]:
                self._sse_text(
                    "log",
                    "[electrician_university: could not learn "
                    f"{failure['name']}: {failure['error']}]",
                )
        else:
            started = start_electrician_learning()
            learning_note = (
                " Learning the downloaded books in the background."
                if started
                else " A background learning pass is already running."
            )

        entries = electrician_book_entries()
        entries_by_name = {entry["name"]: entry for entry in entries}
        self._sse(
            "book_library",
            {
                "type": "start",
                "source": "Electrician University",
                "directory": str(ELECTRICIAN_BOOKS_DIR),
                "pdf": True,
                "groups": [
                    {
                        "id": "electrician",
                        "title": "Electrician University Books",
                        "empty": (
                            "No electrician books are available yet. Check "
                            "the download log above."
                        ),
                        # prompts/electrician_university.prompt asks for a
                        # Learn button under the book list. The button opens
                        # one Q&A modal that retrieves across every learned
                        # NEETS module and the NEC guide together.
                        "all_books": True,
                        "learn_label": "Learn",
                    },
                ],
            },
        )
        count = 0
        for index, book in enumerate(ELECTRICIAN_BOOKS, 1):
            entry = entries_by_name.get(book["name"])
            if entry is None:
                continue
            count += 1
            self._sse(
                "book_library",
                {
                    "type": "item",
                    "section": "electrician",
                    "index": index,
                    "name": entry["name"],
                    "title": book["title"],
                    "author": entry.get("author", ""),
                    "pages": entry.get("pages", 0),
                    "thumbnail_url": entry.get("thumbnail_url", ""),
                    "url": entry["url"],
                    "simplified_name": entry.get("simplified_name", ""),
                    "simplified_url": entry.get("simplified_url", ""),
                    "size": entry["size"],
                    "modified": entry["modified"],
                    "last_open": entry.get("last_open", 0.0),
                    "last_opened": entry.get("last_opened", ""),
                    "pdf": True,
                },
            )
        self._sse(
            "book_library",
            {
                "type": "done",
                "count": count,
                "downloaded_count": count,
                "directory": str(ELECTRICIAN_BOOKS_DIR),
                "pdf": True,
            },
        )

        status = electrician_university_status()
        message = (
            f"\nElectrician University: {count} of {len(ELECTRICIAN_BOOKS)} "
            f"book(s) available in {ELECTRICIAN_BOOKS_DIR}; "
            f"{status['learned']} learned."
            f"{learning_note}\n"
            "Click a book to read it page by page, or click the Learn button "
            "under the list to ask questions across every learned book."
        )
        if result["errors"]:
            message += (
                "\nSome downloads were unavailable: "
                + "; ".join(
                    f"{item['name']} ({item['error']})"
                    for item in result["errors"]
                )
            )
        self._sse_text("output", message + "\n")

    # ---- PDF Learn / Chat ---------------------------------------------
    def _send_pdf_chat_history(self, name: str) -> None:
        """Return one PDF book's saved question/answer history."""
        try:
            items = load_pdf_chat_history(name)
        except ValueError as exc:
            self._send_error_json(str(exc), 404)
            return
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not read the PDF chat history: {exc}", 502
            )
            return
        self._send_json({"items": items})

    def _handle_pdf_learn(self, name: str) -> None:
        """Split one PDF into trunks and stream learning progress."""
        self._begin_sse()
        try:
            info = pdf_book_page_info(name)
            total = int(info["pages"])
            self._sse(
                "start",
                {
                    "name": info["name"],
                    "title": info["title"],
                    "pages": total,
                },
            )

            def progress(page: int, pages: int, paragraphs: int) -> None:
                percent = round(100.0 * page / max(1, pages), 1)
                self._sse(
                    "progress",
                    {
                        "page": page,
                        "pages": pages,
                        "paragraphs": paragraphs,
                        "percent": percent,
                    },
                )

            meta = learn_pdf_book(name, progress=progress)
            self._sse(
                "done",
                {
                    "id": meta["id"],
                    "name": meta["name"],
                    "title": meta["title"],
                    "pages": meta["pages"],
                    "paragraphs": meta["paragraphs"],
                    "learned": True,
                },
            )
        except ClientDisconnected:
            pass
        except Exception as exc:
            try:
                self._sse("error", {"message": f"PDF learning failed: {exc}"})
                self._sse("done", {})
            except ClientDisconnected:
                pass

    def _handle_pdf_qa(self, name: str) -> None:
        """Generate one random question/answer pair for a PDF book.

        prompts/pdf_books.prompt task.q_and_for_book: the Q&A rail in the
        book modal asks a question about a random passage, then saves the
        question and its answer in the same history as the book chat.
        """
        try:
            result = random_pdf_book_qa(name)
        except ValueError as exc:
            self._send_error_json(str(exc), 404)
            return
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not create a random question: {exc}", 502
            )
            return
        self._send_json(result)

    def _handle_pdf_chat_history_delete(self, name: str, ids: list[str]) -> None:
        """Delete saved PDF question threads selected in the book modal."""
        try:
            removed = delete_pdf_chat_history(name, ids)
            items = load_pdf_chat_history(name)
        except ValueError as exc:
            self._send_error_json(str(exc), 404)
            return
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not delete the PDF chat history: {exc}", 502
            )
            return
        self._send_json({"removed": removed, "items": items})

    def _append_electrician_answer_images(self, finish_images, answer) -> str:
        """Append the background picture search to a streamed answer.

        prompts/electrician_university.prompt task.associated_image_showing_in_answer:
        questions such as "show me a diagram of SERIES CIRCUITS" should show
        the matching pictures right below the prose. The Markdown image block
        is streamed as one final delta, so the live message and the saved
        history entry both keep the pictures.
        """
        text = str(answer or "")
        if not callable(finish_images):
            return text
        markdown = str(finish_images() or "").strip()
        if not text or not markdown:
            return text
        self._sse_text("delta", "\n\n" + markdown)
        return text.rstrip() + "\n\n" + markdown

    def _handle_pdf_chat(
        self,
        name: str,
        question: str,
        reset: bool = False,
        history_entry_id: str = "",
    ) -> None:
        """Stream an answer from one learned PDF book inside its modal.

        A ``history_entry_id`` marks the turn as a follow-up in that saved
        thread. The thread's earlier question and answers seed the modal
        conversation so pronouns and elliptical follow-ups resolve even when
        the preview was opened in a fresh session.
        """
        try:
            session = get_pdf_chat_state(name)
        except (RuntimeError, ValueError) as exc:
            self._begin_sse()
            try:
                self._sse("error", {"message": str(exc)})
                self._sse("done", {})
            except ClientDisconnected:
                pass
            return

        previous_state = self.state
        self.state = session
        try:
            with session.lock:
                followup_entry = (
                    get_pdf_chat_history_entry(name, history_entry_id)
                    if history_entry_id
                    else None
                )
                anchor = str(history_entry_id or "").strip()
                if anchor and followup_entry is None:
                    # A stale id must not suppress saving the new turn.
                    anchor = ""
                anchor_changed = (
                    bool(anchor)
                    and getattr(session, "pdf_history_anchor", "") != anchor
                )
                if reset or anchor_changed:
                    session.reset_conversation()
                    session.cache.clear()
                    session.latest_answer = None
                    session.latest_sources = []
                    session.latest_benchmark = None
                    session.pdf_history_anchor = anchor
                if followup_entry is not None and (reset or anchor_changed):
                    # Rebuild the thread's turns in order so the follow-up
                    # question resolves against the saved discussion.
                    seeded = [
                        (
                            followup_entry.get("question") or "",
                            followup_entry.get("answer") or "",
                        )
                    ]
                    for item in followup_entry.get("follow_ups") or []:
                        if isinstance(item, dict):
                            seeded.append(
                                (
                                    item.get("question") or "",
                                    item.get("answer") or "",
                                )
                            )
                    for turn_id, (q, a) in enumerate(seeded, start=1):
                        if not str(q).strip():
                            continue
                        session.conversation.append(
                            {
                                "turn_id": turn_id,
                                "question": str(q).strip(),
                                "resolved_question": str(q).strip(),
                                "answer": str(a).strip(),
                                "engine": "pdf",
                                "topic_entity": "",
                                "attempts": [],
                                "rewrite": {},
                            }
                        )
                    session.turn_seq = len(session.conversation)
                    session.conversation_revision += 1
                self._begin_sse()
                try:
                    self._sse("meta", session.snapshot())
                    # prompts/electrician_university.prompt
                    # task.bug.pdf_book.chat.model.no_thinking: the PDF book
                    # Chat uses qwen4:35b-a3b with reasoning disabled.
                    from .electrician_university import (
                        start_electrician_image_lookup,
                    )
                    # task.associated_image_showing_in_answer: search for
                    # pictures while the prose answer streams.
                    finish_images = start_electrician_image_lookup(question)
                    self._run_question(
                        question, answer_model=PDF_BOOK_CHAT_MODEL
                    )
                    answer = self._append_electrician_answer_images(
                        finish_images, session.latest_answer
                    )
                    session.latest_answer = answer
                    new_entry_id = ""
                    if answer:
                        try:
                            if not anchor:
                                new_entry_id = (
                                    f"{int(time.time() * 1000)}-"
                                    f"{uuid.uuid4().hex[:10]}"
                                )
                            history = append_pdf_chat_history(
                                name,
                                question,
                                answer,
                                history_entry_id=anchor,
                                entry_id=new_entry_id,
                            )
                            self._sse("pdf_history", {"items": history})
                        except Exception:
                            pass
                    self._sse(
                        "done",
                        {
                            "history_entry_id": anchor or new_entry_id,
                            "state": session.snapshot(),
                            "benchmark": (
                                chat.format_benchmark_line(
                                    session.latest_benchmark
                                )
                                if session.latest_benchmark is not None
                                else ""
                            ),
                        },
                    )
                except ClientDisconnected:
                    pass
                except Exception as exc:
                    try:
                        self._sse("error", {"message": str(exc)})
                        self._sse("done", {"state": session.snapshot()})
                    except ClientDisconnected:
                        pass
        finally:
            self.state = previous_state

    def _handle_electrician_learn_all(self) -> None:
        """Start one background learning pass for the electrician library."""
        from .electrician_university import (
            electrician_university_status,
            start_electrician_learning,
        )

        started = start_electrician_learning()
        status = electrician_university_status()
        self._send_json({"started": started, **status})

    def _send_electrician_translation_status(self, name: str) -> None:
        """Return how much of one electrician book is translated."""
        from .electrician_university import electrician_translation_status

        if not name:
            self._send_error_json("Missing PDF book name", 400)
            return
        try:
            self._send_json(electrician_translation_status(name))
        except ValueError as exc:
            self._send_error_json(str(exc), 404)
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not read the translation status: {exc}", 502
            )

    def _send_electrician_translation_page(self, name: str, page: int) -> None:
        """Return one saved translated page for the simplified-Chinese modal."""
        from .electrician_university import (
            read_electrician_translation_page,
        )

        if not name:
            self._send_error_json("Missing PDF book name", 400)
            return
        try:
            self._send_json(
                read_electrician_translation_page(name, page)
            )
        except ValueError as exc:
            self._send_error_json(str(exc), 404)
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not read the translated page: {exc}", 502
            )

    def _send_electrician_translation_page_html(
        self, name: str, page: int
    ) -> None:
        """Serve page_N.html, which keeps the original page's figures."""
        from .electrician_university import read_electrician_page_html

        if not name:
            self._send_error_json("Missing PDF book name", 400)
            return
        try:
            document = read_electrician_page_html(
                name, page, browser=True
            )
        except ValueError as exc:
            self._send_error_json(str(exc), 404)
            return
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not build the translated page: {exc}", 502
            )
            return
        data = document.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_electrician_translation_page_image(
        self, name: str, page: int
    ) -> None:
        """Serve the original PDF page image used by page_N.html."""
        from .electrician_university import (
            electrician_page_image_path,
            ensure_electrician_page_html,
        )

        if not name:
            self._send_error_json("Missing PDF book name", 400)
            return
        try:
            ensure_electrician_page_html(name, page)
            path = electrician_page_image_path(name, page)
            data = path.read_bytes()
        except ValueError as exc:
            self._send_error_json(str(exc), 404)
            return
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not read the translated page image: {exc}", 502
            )
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle_electrician_translate_page(
        self, name: str, page: int
    ) -> None:
        """Translate one PDF page into Simplified Chinese and save it."""
        from .electrician_university import translate_electrician_book_page

        try:
            result = translate_electrician_book_page(name, page)
        except ValueError as exc:
            self._send_error_json(str(exc), 404)
            return
        except (OSError, RuntimeError, requests.RequestException) as exc:
            self._send_error_json(
                f"Could not translate the PDF page: {exc}", 502
            )
            return
        self._send_json(result)

    def _send_electrician_chat_history(self) -> None:
        """Return the aggregate electrician Q&A history."""
        from .electrician_university import load_electrician_chat_history

        try:
            items = load_electrician_chat_history()
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not read the electrician chat history: {exc}", 502
            )
            return
        self._send_json({"items": items})

    def _handle_electrician_chat_history_delete(self, ids: list[str]) -> None:
        """Delete saved aggregate electrician question threads."""
        from .electrician_university import (
            delete_electrician_chat_history,
            load_electrician_chat_history,
        )

        try:
            removed = delete_electrician_chat_history(ids)
            items = load_electrician_chat_history()
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not delete the electrician chat history: {exc}", 502
            )
            return
        self._send_json({"removed": removed, "items": items})

    def _send_electrician_case_study_history(self) -> None:
        """Return the saved case studies with their full conversations."""
        from .electrician_university import (
            load_electrician_case_study_history,
        )

        try:
            items = load_electrician_case_study_history()
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not read the case study history: {exc}", 502
            )
            return
        self._send_json({"items": items})

    def _handle_electrician_case_study_history_delete(
        self, ids: list[str]
    ) -> None:
        """Delete saved electrician case studies."""
        from .electrician_university import (
            delete_electrician_case_study_history,
            load_electrician_case_study_history,
        )

        try:
            removed = delete_electrician_case_study_history(ids)
            items = load_electrician_case_study_history()
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not delete the case study history: {exc}", 502
            )
            return
        self._send_json({"removed": removed, "items": items})

    def _send_electrician_radio_history(self) -> None:
        """Return the saved short Cantonese radio tutorials."""
        from .electrician_university import load_electrician_radio_history

        try:
            items = load_electrician_radio_history()
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not read the tutorial history: {exc}", 502
            )
            return
        self._send_json({"items": items})

    def _handle_electrician_radio_history_delete(
        self, ids: list[str]
    ) -> None:
        """Delete saved short Cantonese radio tutorials."""
        from .electrician_university import (
            delete_electrician_radio_history,
            load_electrician_radio_history,
        )

        try:
            removed = delete_electrician_radio_history(ids)
            items = load_electrician_radio_history()
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not delete the tutorial history: {exc}", 502
            )
            return
        self._send_json({"removed": removed, "items": items})

    def _handle_electrician_radio_definition(
        self, english: str, cantonese: str = ""
    ) -> None:
        """Return or generate one technical term's cached English definition.

        prompts/electrician_university.prompt task."天南地北话电工".improvement8:
        clicking a bold Cantonese term in the radio tutorial opens a small
        modal with the English term and its English definition.
        """
        from .electrician_university import (
            lookup_electrician_radio_definition,
        )

        english = str(english or "").strip()
        if not english:
            self._send_error_json("Missing technical term", 400)
            return
        try:
            result = lookup_electrician_radio_definition(
                english, cantonese=str(cantonese or "").strip()
            )
        except Exception as exc:
            self._send_error_json(
                f"Could not load the term definition: {exc}", 502
            )
            return
        self._send_json(result)

    def _handle_electrician_local_answer(
        self, question: str, context: str, paragraph: str = ""
    ) -> None:
        """Stream a qwen4:35b-a3b answer about the current paragraph.

        prompts/electrician_university.prompt task.better_local_answer (which
        builds on task.local_instant_answer): the "Local Answer" button next
        to each paragraph's YouTube icon answers the questions in that most
        current paragraph with only the ending 400 words as context, so the
        apprentice can compare the local model with the knowledge model.
        """
        from .electrician_university import answer_electrician_locally

        self._begin_sse()
        try:
            result = answer_electrician_locally(
                question,
                context,
                paragraph,
                emit=lambda text: self._sse("delta", {"text": text}),
            )
            self._sse(
                "done",
                {
                    "model": result.get("model"),
                    "context_words": result.get("context_words"),
                    "cached": bool(result.get("cached")),
                    "benchmark": result.get("benchmark"),
                },
            )
        except ClientDisconnected:
            pass
        except Exception as exc:
            try:
                self._sse("error", {"message": str(exc)})
                self._sse("done", {})
            except ClientDisconnected:
                pass

    def _handle_electrician_random_qa(self) -> None:
        """Generate one random question across all learned electrician books."""
        from .electrician_university import random_electrician_qa

        try:
            result = random_electrician_qa()
        except (OSError, RuntimeError) as exc:
            self._send_error_json(
                f"Could not create a random question: {exc}", 502
            )
            return
        self._send_json(result)

    def _handle_electrician_cantonese_tutorial(self, model: str = "") -> None:
        """Stream one Cantonese radio tutorial from NEETS Modules 01-05.

        prompts/electrician_university.prompt task."天南地北话电工": the button
        beside Case Study asks the local model for a 600-word tutorial on two
        or three concepts, translates it into colloquial Cantonese, and sends
        that translation token by token. The browser reads it aloud with the
        configured Cantonese TTS model.
        """
        from .electrician_university import (
            start_electrician_cantonese_tutorial,
        )

        self._begin_sse()
        try:
            result = start_electrician_cantonese_tutorial(
                emit=lambda text: self._sse("delta", {"text": text}),
                reset=lambda: self._sse("reset", {}),
                status=lambda message: self._sse(
                    "status", {"message": message}
                ),
                model=model,
            )
            self._sse(
                "done",
                {
                    "title": result.get("title"),
                    "cantonese": result.get("cantonese"),
                    "glossary": result.get("glossary"),
                    "english": result.get("english"),
                    "model": result.get("model"),
                    "tts_model": result.get("tts_model"),
                    "module_start": result.get("module_start"),
                    "module_end": result.get("module_end"),
                    "module_scope": result.get("module_scope"),
                    "benchmark": result.get("benchmark"),
                    "history_entry_id": result.get("history_entry_id"),
                },
            )
        except ClientDisconnected:
            pass
        except Exception as exc:
            try:
                self._sse("error", {"message": str(exc)})
                self._sse("done", {})
            except ClientDisconnected:
                pass

    def _handle_electrician_case_study_start(
        self,
        category: str = "",
        model: str = "",
        module_start=None,
        module_end=None,
    ) -> None:
        """Create one simulated electrician field case study, streamed.

        prompts/electrician_university.prompt
        task.streaming_case_study_and_answer: the scenario is sent to the
        browser token by token as the knowledge model writes it. A retry
        after a cut-off reply emits ``reset`` so the partial scenario is
        discarded before the replacement begins.
        """
        from .electrician_university import start_electrician_case_study

        self._begin_sse()
        try:
            result = start_electrician_case_study(
                category,
                model,
                emit=lambda text: self._sse("delta", {"text": text}),
                reset=lambda: self._sse("reset", {}),
                module_start=module_start,
                module_end=module_end,
            )
            self._sse(
                "done",
                {
                    "case_study": result.get("case_study"),
                    "category": result.get("category"),
                    "model": result.get("model"),
                    "module_start": result.get("module_start"),
                    "module_end": result.get("module_end"),
                    "module_scope": result.get("module_scope"),
                    "benchmark": result.get("benchmark"),
                },
            )
        except ClientDisconnected:
            pass
        except Exception as exc:
            try:
                self._sse("error", {"message": str(exc)})
                self._sse("done", {})
            except ClientDisconnected:
                pass

    def _handle_electrician_case_study_chat(
        self,
        case_study: str,
        question: str,
        reset: bool = False,
        history_entry_id: str = "",
        model: str = "",
        category: str = "",
        module_start=None,
        module_end=None,
    ) -> None:
        """Stream an in-character mentoring reply for a case study turn.

        prompts/electrician_university.prompt task.case_study: the local
        knowledge model talks with the user like a mentor, guiding them to
        apply the learned NEETS/NEC material to diagnose and solve a
        simulated real-life electrical problem. task.model_selection chooses
        which knowledge model mentors the session.
        """
        from .conversation import format_conversation
        from .electrician_university import (
            ELECTRICIAN_CASE_STUDY_TUTOR_PROMPT,
            append_electrician_case_study_history,
            electrician_case_study_context,
            electrician_module_scope_details,
            electrician_module_scope_label,
            get_electrician_case_study_history_entry,
            get_electrician_case_study_state,
            resolve_electrician_knowledge_model,
            resolve_electrician_module_range,
        )

        mentor_model = resolve_electrician_knowledge_model(model)
        first_module, last_module = resolve_electrician_module_range(
            module_start, module_end
        )

        try:
            session = get_electrician_case_study_state()
        except (RuntimeError, ValueError) as exc:
            self._begin_sse()
            try:
                self._sse("error", {"message": str(exc)})
                self._sse("done", {})
            except ClientDisconnected:
                pass
            return

        previous_state = self.state
        self.state = session
        try:
            with session.lock:
                scenario = str(case_study or "").strip()
                previous_scenario = getattr(
                    session, "case_study_text", ""
                )
                if not scenario:
                    self._begin_sse()
                    try:
                        self._sse(
                            "error",
                            {"message": "Missing case study text"},
                        )
                        self._sse("done", {})
                    except ClientDisconnected:
                        pass
                    return
                followup_entry = (
                    get_electrician_case_study_history_entry(history_entry_id)
                    if history_entry_id
                    else None
                )
                anchor = str(history_entry_id or "").strip()
                if anchor and followup_entry is None:
                    # A stale id must not suppress saving the new turn.
                    anchor = ""
                anchor_changed = (
                    bool(anchor)
                    and getattr(
                        session, "case_study_history_anchor", ""
                    ) != anchor
                )
                # prompts/electrician_university.prompt task: a follow-up
                # must stay grounded in the module range that generated its
                # case. Once a scenario exists, keep using the range stored
                # with it even if the toolbar now shows a different range; a
                # new or reopened scenario adopts the requested range.
                same_case = (
                    not reset
                    and not anchor_changed
                    and previous_scenario == scenario
                )
                if same_case:
                    first_module, last_module = (
                        resolve_electrician_module_range(
                            getattr(
                                session,
                                "case_study_module_start",
                                first_module,
                            ),
                            getattr(
                                session,
                                "case_study_module_end",
                                last_module,
                            ),
                        )
                    )
                else:
                    session.case_study_module_start = first_module
                    session.case_study_module_end = last_module
                if (
                    reset
                    or previous_scenario != scenario
                    or anchor_changed
                ):
                    session.reset_conversation()
                    session.cache.clear()
                    session.latest_answer = None
                    session.latest_sources = []
                    session.latest_benchmark = None
                    session.case_study_text = scenario
                    session.case_study_history_anchor = anchor
                if followup_entry is not None and (reset or anchor_changed):
                    # Reopening a saved case study must restore the whole
                    # mentor conversation so a follow-up question still has
                    # the earlier diagnosis in context.
                    seeded = [
                        (
                            turn.get("question") or "",
                            turn.get("answer") or "",
                        )
                        for turn in followup_entry.get("turns") or []
                        if isinstance(turn, dict)
                    ]
                    for turn_id, (q, a) in enumerate(seeded, start=1):
                        if not str(q).strip():
                            continue
                        session.conversation.append(
                            {
                                "turn_id": turn_id,
                                "question": str(q).strip(),
                                "resolved_question": str(q).strip(),
                                "answer": str(a).strip(),
                                "engine": "electrician_case_study",
                                "topic_entity": "",
                                "attempts": [],
                                "rewrite": {},
                            }
                        )
                    session.turn_seq = len(session.conversation)
                    session.conversation_revision += 1
                history = format_conversation(session.conversation)
                module_scope = electrician_module_scope_label(
                    first_module, last_module
                )
                module_details = electrician_module_scope_details(
                    first_module, last_module
                )
                self._begin_sse()
                try:
                    # prompts/electrician_university.prompt
                    # task.associated_image_showing_in_answer: when the
                    # question asks for a diagram or picture, search for one
                    # while the mentor answer streams, then append it below.
                    from .electrician_university import (
                        start_electrician_image_lookup,
                    )
                    finish_images = start_electrician_image_lookup(question)
                    context = electrician_case_study_context(
                        f"{scenario}\n{question}",
                        limit=8,
                        module_start=first_module,
                        module_end=last_module,
                    )
                    prompt = ELECTRICIAN_CASE_STUDY_TUTOR_PROMPT.format(
                        module_scope=module_scope,
                        module_details=module_details,
                        case_study=scenario,
                        history=history or "(The apprentice has not spoken yet.)",
                        context=(
                            context
                            or (
                                f"(No reference passage from {module_scope} "
                                "matched. Stay inside these modules, ask the "
                                "apprentice to reason from the material they "
                                "have studied, and do not introduce material "
                                "from other NEETS modules.)"
                            )
                        ),
                        question=question,
                    )
                    stats: dict = {}
                    response = chat.stream_answer(
                        prompt,
                        model=mentor_model,
                        metrics=stats,
                        emit=lambda text: self._sse(
                            "delta", {"text": text}
                        ),
                    )
                    response = chat.strip_supporting_evidence(
                        chat.strip_chunk_citations(response)
                    )
                    response = self._append_electrician_answer_images(
                        finish_images, response
                    )
                    session.latest_answer = response
                    session.latest_benchmark = stats
                    session.record_turn(
                        question,
                        question,
                        response,
                        engine="electrician_case_study",
                    )
                    new_entry_id = ""
                    if response:
                        try:
                            if not anchor:
                                new_entry_id = (
                                    f"{int(time.time() * 1000)}-"
                                    f"{uuid.uuid4().hex[:10]}"
                                )
                            history = append_electrician_case_study_history(
                                scenario,
                                question,
                                response,
                                history_entry_id=anchor,
                                entry_id=new_entry_id,
                                category=category,
                                model=mentor_model,
                                module_start=first_module,
                                module_end=last_module,
                            )
                            self._sse(
                                "electrician_case_study_history",
                                {
                                    "items": history,
                                    "thread_id": anchor or new_entry_id,
                                },
                            )
                        except Exception:
                            pass
                    self._sse(
                        "done",
                        {
                            "history_entry_id": anchor or new_entry_id,
                            "model": mentor_model,
                            "module_start": first_module,
                            "module_end": last_module,
                            "state": session.snapshot(),
                            "benchmark": chat.format_benchmark_line(stats),
                        },
                    )
                except ClientDisconnected:
                    pass
                except Exception as exc:
                    try:
                        self._sse("error", {"message": str(exc)})
                        self._sse("done", {"state": session.snapshot()})
                    except ClientDisconnected:
                        pass
        finally:
            self.state = previous_state

    def _handle_electrician_chat(
        self,
        question: str,
        reset: bool = False,
        history_entry_id: str = "",
    ) -> None:
        """Stream an answer from every learned electrician book together.

        prompts/electrician_university.prompt: the Learn button under the
        library opens a Q&A modal whose knowledge comes from all the learned
        NEETS modules and the NEC quick reference, not one selected book. The
        same modal keeps saved question threads, supports deletion, random
        questions, and follow-ups in a saved thread.
        """
        from .electrician_university import (
            append_electrician_chat_history,
            get_electrician_chat_history_entry,
            get_electrician_chat_state,
        )

        try:
            session = get_electrician_chat_state()
        except (RuntimeError, ValueError) as exc:
            self._begin_sse()
            try:
                self._sse("error", {"message": str(exc)})
                self._sse("done", {})
            except ClientDisconnected:
                pass
            return

        previous_state = self.state
        self.state = session
        try:
            with session.lock:
                followup_entry = (
                    get_electrician_chat_history_entry(history_entry_id)
                    if history_entry_id
                    else None
                )
                anchor = str(history_entry_id or "").strip()
                if anchor and followup_entry is None:
                    # A stale id must not suppress saving the new turn.
                    anchor = ""
                anchor_changed = (
                    bool(anchor)
                    and getattr(session, "electrician_history_anchor", "")
                    != anchor
                )
                if reset or anchor_changed:
                    session.reset_conversation()
                    session.cache.clear()
                    session.latest_answer = None
                    session.latest_sources = []
                    session.latest_benchmark = None
                    session.electrician_history_anchor = anchor
                if followup_entry is not None and (reset or anchor_changed):
                    # Rebuild the thread's turns so a follow-up question such
                    # as "why is that dangerous?" resolves against the saved
                    # discussion even after reopening the modal.
                    seeded = [
                        (
                            followup_entry.get("question") or "",
                            followup_entry.get("answer") or "",
                        )
                    ]
                    for item in followup_entry.get("follow_ups") or []:
                        if isinstance(item, dict):
                            seeded.append(
                                (
                                    item.get("question") or "",
                                    item.get("answer") or "",
                                )
                            )
                    for turn_id, (q, a) in enumerate(seeded, start=1):
                        if not str(q).strip():
                            continue
                        session.conversation.append(
                            {
                                "turn_id": turn_id,
                                "question": str(q).strip(),
                                "resolved_question": str(q).strip(),
                                "answer": str(a).strip(),
                                "engine": "electrician",
                                "topic_entity": "",
                                "attempts": [],
                                "rewrite": {},
                            }
                        )
                    session.turn_seq = len(session.conversation)
                    session.conversation_revision += 1
                self._begin_sse()
                try:
                    self._sse("meta", session.snapshot())
                    # prompts/electrician_university.prompt
                    # task.bug.pdf_book.chat.model.no_thinking: the PDF book
                    # Chat uses qwen4:35b-a3b with reasoning disabled.
                    from .electrician_university import (
                        start_electrician_image_lookup,
                    )
                    # task.associated_image_showing_in_answer: search for
                    # pictures while the prose answer streams.
                    finish_images = start_electrician_image_lookup(question)
                    self._run_question(
                        question, answer_model=PDF_BOOK_CHAT_MODEL
                    )
                    answer = self._append_electrician_answer_images(
                        finish_images, session.latest_answer
                    )
                    session.latest_answer = answer
                    new_entry_id = ""
                    if answer:
                        try:
                            if not anchor:
                                new_entry_id = (
                                    f"{int(time.time() * 1000)}-"
                                    f"{uuid.uuid4().hex[:10]}"
                                )
                            history = append_electrician_chat_history(
                                question,
                                answer,
                                history_entry_id=anchor,
                                entry_id=new_entry_id,
                            )
                            self._sse(
                                "electrician_history",
                                {
                                    "items": history,
                                    "thread_id": anchor or new_entry_id,
                                },
                            )
                        except Exception:
                            pass
                    self._sse(
                        "done",
                        {
                            "history_entry_id": anchor or new_entry_id,
                            "state": session.snapshot(),
                            "benchmark": (
                                chat.format_benchmark_line(
                                    session.latest_benchmark
                                )
                                if session.latest_benchmark is not None
                                else ""
                            ),
                        },
                    )
                except ClientDisconnected:
                    pass
                except Exception as exc:
                    try:
                        self._sse("error", {"message": str(exc)})
                        self._sse("done", {"state": session.snapshot()})
                    except ClientDisconnected:
                        pass
        finally:
            self.state = previous_state


# Cross-component imports are placed after the definitions so a
# feature module can depend on another feature module safely.
from .books import PDF_BOOKS_DIR, WRITE_A_BOOK_ARTICLE_TIMEOUT_SECONDS, WRITE_A_BOOK_CHAPTER_PROMPT, WRITE_A_BOOK_DIGEST_CHARS, WRITE_A_BOOK_DIR, WRITE_A_BOOK_EVIDENCE_CHARS, WRITE_A_BOOK_KEYWORD_PROMPT, WRITE_A_BOOK_OUTLINE_PROMPT, WRITE_A_BOOK_REFERENCE_MAP_CHARS, WRITE_A_BOOK_RESEARCH_BUDGET_SECONDS, WRITE_A_BOOK_RESEARCH_WORKERS, WRITE_A_BOOK_SEARCH_TIMEOUT_SECONDS, _book_chapter_evidence, _book_chapter_titles, _book_filename, _book_html_document, _book_keyword_list, _book_limit_words, _book_load_source, _book_reference_map, _book_search_candidates, _book_source_digest, _book_strip_chapter_heading, _parse_write_a_book_options, _resolve_book_directory, list_pdf_books, list_written_books
from .pdfbook import PDF_BOOK_CHAT_MODEL, append_pdf_chat_history, delete_pdf_chat_history, get_pdf_chat_history_entry, get_pdf_chat_state, learn_pdf_book, load_pdf_chat_history, pdf_book_page_info, random_pdf_book_qa
from .retrieval import ClientDisconnected
