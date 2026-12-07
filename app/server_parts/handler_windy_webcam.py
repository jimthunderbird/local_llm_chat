"""HTTP and command handlers for /windy_web_cam."""

from __future__ import annotations

from .core import *
from .windy_webcam import windy_webcam_lookup


class HandlerWindyWebcamMixin:
    def _command_windy_web_cam(self, argument: str) -> None:
        """Open the nearby Windy webcam player in a popup modal."""
        query = " ".join(str(argument or "").split())
        if not query:
            self._sse_text(
                "output",
                "\nUsage: /windy_web_cam <latitude,longitude> | <address>\n"
                "Example: /windy_web_cam 35.0116,135.7681\n"
                "Example: /windy_web_cam Kyoto\n",
            )
            return
        self._sse_text(
            "log",
            f"[windy_web_cam: looking up webcams near {query!r}]",
        )
        try:
            data = windy_webcam_lookup(query)
        except ValueError as exc:
            self._sse_text("output", f"\n/windy_web_cam: {exc}\n")
            return
        except RuntimeError as exc:
            self._sse_text("error", f"\n/windy_web_cam: {exc}\n")
            return
        self._sse("windy_webcam", data)
        if not data.get("webcams"):
            self._sse_text(
                "output",
                "\n/windy_web_cam: no webcams were found near "
                f"{data.get('display_name') or query}.\n",
            )

    def _handle_windy_webcam_lookup(self, query: str) -> None:
        """Return refreshed webcam data for the open modal."""
        try:
            data = windy_webcam_lookup(query)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        except RuntimeError as exc:
            self._send_error_json(str(exc), 502)
            return
        self._send_json(data)
