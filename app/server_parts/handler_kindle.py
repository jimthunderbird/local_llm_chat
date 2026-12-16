"""HTTP handlers for the /kindle Kindle Cloud Reader modal."""

from __future__ import annotations

from .core import *
from .retrieval import ClientDisconnected
from .kindle import (
    close_kindle_reader,
    list_kindle_books,
    load_all_kindle_pages,
    normalize_kindle_asin,
    open_kindle_reader,
    read_kindle_page,
)
from .kindlebook import (
    append_kindle_chat_turn,
    delete_kindle_chat_threads,
    forget_kindle_chat_threads,
    get_kindle_chat_state,
    get_kindle_chat_thread,
    kindle_book_status,
    learn_kindle_book,
    load_kindle_chat_threads,
    seed_kindle_chat_thread,
)


class HandlerKindleMixin:
    def _handle_kindle_status(self, asin: str) -> None:
        try:
            self._send_json(kindle_book_status(asin))
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return

    def _handle_kindle_learn(self, asin: str) -> None:
        try:
            clean = normalize_kindle_asin(asin)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._begin_sse()
        try:
            status = kindle_book_status(clean)
            self._sse(
                "start",
                {
                    "asin": clean,
                    "title": status.get("title") or clean,
                    "pages": status.get("pages") or 0,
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

            meta = learn_kindle_book(clean, progress=progress)
            self._sse(
                "done",
                {
                    "asin": clean,
                    "id": meta["id"],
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
                self._sse(
                    "error", {"message": f"Kindle learning failed: {exc}"}
                )
                self._sse("done", {})
            except ClientDisconnected:
                pass

    def _handle_kindle_chat_history(self, asin: str) -> None:
        try:
            items = load_kindle_chat_threads(asin)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return
        self._send_json({"items": items})

    def _handle_kindle_chat_history_delete(
        self, asin: str, thread_ids: list[str]
    ) -> None:
        try:
            removed = delete_kindle_chat_threads(asin, thread_ids)
            forget_kindle_chat_threads(asin, thread_ids)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return
        self._send_json({"removed": removed})

    def _handle_kindle_chat(
        self,
        asin: str,
        question: str,
        reset: bool = False,
        thread_id: str = "",
    ) -> None:
        try:
            session = get_kindle_chat_state(asin)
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
                thread_id = str(thread_id or "").strip()
                thread = (
                    get_kindle_chat_thread(asin, thread_id)
                    if thread_id
                    else None
                )
                if thread_id and thread is None:
                    thread_id = ""
                if thread is not None:
                    if session.kindle_thread_id != thread_id:
                        seed_kindle_chat_thread(session, thread)
                elif reset:
                    session.reset_conversation()
                    session.cache.clear()
                    session.latest_answer = None
                    session.latest_sources = []
                    session.latest_benchmark = None
                    session.kindle_thread_id = ""
                self._begin_sse()
                try:
                    self._sse("meta", session.snapshot())
                    self._run_question(question)
                    answer = session.latest_answer
                    if answer:
                        try:
                            items, active_thread_id = append_kindle_chat_turn(
                                asin, question, answer, thread_id
                            )
                            session.kindle_thread_id = active_thread_id
                            self._sse(
                                "kindle_history",
                                {
                                    "items": items,
                                    "thread_id": active_thread_id,
                                },
                            )
                        except Exception:
                            pass
                    self._sse(
                        "done",
                        {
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

    def _handle_kindle_books(self) -> None:
        try:
            books = list_kindle_books()
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return
        self._send_json({"ok": True, "items": books})

    def _handle_kindle_open(self, asin: str) -> None:
        try:
            result = open_kindle_reader(asin)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return
        self._send_json(result)

    def _handle_kindle_page(
        self, asin: str, direction: str, cached_only: bool = False
    ) -> None:
        try:
            result = read_kindle_page(
                asin, direction, cached_only=cached_only
            )
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return
        self._send_json(result)

    def _handle_kindle_load_all(self, asin: str) -> None:
        try:
            clean = normalize_kindle_asin(asin)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._begin_sse()
        try:
            result = load_all_kindle_pages(
                clean,
                on_progress=lambda info: self._sse("progress", info),
            )
        except ClientDisconnected:
            return
        except Exception as exc:
            try:
                self._sse("error", {"message": str(exc)})
            except ClientDisconnected:
                pass
            return
        try:
            if result.get("status") == "login_required":
                self._sse(
                    "error",
                    {
                        "status": "login_required",
                        "message": (
                            "Amazon needs sign-in or verification. Finish it "
                            "in the Chrome window, then try Load all contents "
                            "again."
                        ),
                    },
                )
            else:
                self._sse("done", result)
        except ClientDisconnected:
            pass

    def _handle_kindle_close(self) -> None:
        try:
            close_kindle_reader()
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return
        self._send_json({"ok": True, "status": "closed"})
