"""SSE handler for /tutorial_finder_agent."""

from __future__ import annotations

from .core import *
from .retrieval import ClientDisconnected
from .tutorial_finder_agent import find_tutorial


class HandlerTutorialFinderAgentMixin:
    def _handle_tutorial_finder_agent(self, target: str) -> None:
        """Stream the tutorial search loop for one target description."""
        target = " ".join(str(target or "").split())
        if not target:
            self._send_error_json(
                "Tell me what tutorial you are looking for", 400
            )
            return
        self._begin_sse()
        try:
            find_tutorial(
                target,
                on_event=lambda event, payload: self._sse(event, payload),
            )
            self._sse("done", {"target": target})
        except ClientDisconnected:
            return
        except Exception as exc:
            try:
                self._sse("error", {"message": str(exc)})
                self._sse("done", {"target": target})
            except ClientDisconnected:
                pass
