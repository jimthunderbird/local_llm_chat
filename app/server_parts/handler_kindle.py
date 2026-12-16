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


class HandlerKindleMixin:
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
