"""Country markers for the /travel_on_the_globe game."""

from __future__ import annotations

from .core import *

WORLD_COUNTRIES_PATH = APP_DIR / "world_countries.json"

_WORLD_COUNTRIES_CACHE: list[dict] | None = None
_WORLD_COUNTRIES_LOCK = threading.Lock()


def world_countries() -> list[dict]:
    """Return the compact UN-member country list used by the globe modal."""
    global _WORLD_COUNTRIES_CACHE
    with _WORLD_COUNTRIES_LOCK:
        if _WORLD_COUNTRIES_CACHE is not None:
            return [dict(item) for item in _WORLD_COUNTRIES_CACHE]
        try:
            data = json.loads(
                WORLD_COUNTRIES_PATH.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Could not load {WORLD_COUNTRIES_PATH}: {exc}"
            ) from exc
        items: list[dict] = []
        for raw in data if isinstance(data, list) else []:
            if not isinstance(raw, dict):
                continue
            try:
                lat = float(raw.get("lat"))
                lng = float(raw.get("lng"))
            except (TypeError, ValueError):
                continue
            name = " ".join(str(raw.get("name") or "").split())
            if not name:
                continue
            items.append(
                {
                    "name": name,
                    "code": str(raw.get("code") or "").strip(),
                    "code3": str(raw.get("code3") or "").strip(),
                    "capital": " ".join(
                        str(raw.get("capital") or "").split()
                    ),
                    "region": str(raw.get("region") or "").strip(),
                    "subregion": str(raw.get("subregion") or "").strip(),
                    "lat": lat,
                    "lng": lng,
                    "flag": str(raw.get("flag") or "").strip(),
                    "area": int(raw.get("area") or 0),
                }
            )
        _WORLD_COUNTRIES_CACHE = items
        return [dict(item) for item in items]


__all__ = ["WORLD_COUNTRIES_PATH", "world_countries"]
