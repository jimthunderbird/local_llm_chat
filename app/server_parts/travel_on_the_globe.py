"""Country markers for the /travel_on_the_globe game."""

from __future__ import annotations

from .core import *

WORLD_COUNTRIES_PATH = APP_DIR / "world_countries.json"
WORLD_CITIES_PATH = APP_DIR / "world_cities.json"

_WORLD_COUNTRIES_CACHE: list[dict] | None = None
_WORLD_COUNTRIES_LOCK = threading.Lock()
_WORLD_CITIES_CACHE: list[dict] | None = None
_WORLD_CITIES_LOCK = threading.Lock()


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


def world_cities() -> list[dict]:
    """Return major world cities used by the globe's close-zoom label layer."""
    global _WORLD_CITIES_CACHE
    with _WORLD_CITIES_LOCK:
        if _WORLD_CITIES_CACHE is not None:
            return [dict(item) for item in _WORLD_CITIES_CACHE]
        try:
            data = json.loads(
                WORLD_CITIES_PATH.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Could not load {WORLD_CITIES_PATH}: {exc}"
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
            try:
                population = int(raw.get("population") or 0)
            except (TypeError, ValueError):
                population = 0
            items.append(
                {
                    "name": name,
                    "country": str(raw.get("country") or "").strip(),
                    "lat": lat,
                    "lng": lng,
                    "population": population,
                }
            )
        _WORLD_CITIES_CACHE = items
        return [dict(item) for item in items]


__all__ = [
    "WORLD_CITIES_PATH",
    "WORLD_COUNTRIES_PATH",
    "world_cities",
    "world_countries",
]
