"""HTTP handlers for the /kindle Kindle Cloud Reader modal."""

from __future__ import annotations

from .core import *
from .kindle import (
    close_kindle_reader,
    open_kindle_reader,
    read_kindle_page,
)


class HandlerKindleMixin:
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

    def _handle_kindle_page(self, asin: str, direction: str) -> None:
        try:
            result = read_kindle_page(asin, direction)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return
        self._send_json(result)

    def _handle_kindle_close(self) -> None:
        try:
            close_kindle_reader()
        except Exception as exc:
            self._send_error_json(str(exc), 500)
            return
        self._send_json({"ok": True, "status": "closed"})
