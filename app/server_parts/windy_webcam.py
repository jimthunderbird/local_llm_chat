"""Windy Webcams API v3 lookup for the /windy_web_cam command.

The API key is read from ``.chat/windy_web_cam/api_key``. The command accepts
either ``latitude,longitude`` or a free-form address. Results include the
embeddable player and a preview image, so the browser can show the live webcam
in a popup modal without storing expiring image/player tokens.
"""

from __future__ import annotations

from .core import *
from .map import geocode_location

WINDY_WEBCAM_DIR = SCRIPT_DIR / ".chat" / "windy_web_cam"
WINDY_WEBCAM_API_KEY_FILE = WINDY_WEBCAM_DIR / "api_key"
WINDY_WEBCAM_API_URL = "https://api.windy.com/webcams/api/v3/webcams"
WINDY_WEBCAM_INCLUDE = "images,player,location,urls"
WINDY_WEBCAM_RADIUS_KM = 50
WINDY_WEBCAM_LIMIT = 12


def windy_webcam_api_key() -> str:
    """Return the Webcams API key or raise a setup error."""
    key = os.environ.get("WINDY_WEBCAM_API_KEY", "").strip()
    if not key:
        try:
            key = WINDY_WEBCAM_API_KEY_FILE.read_text(
                encoding="utf-8"
            ).strip()
        except OSError as exc:
            raise RuntimeError(
                "Windy Webcams API key is missing. Put the key in "
                f"{WINDY_WEBCAM_API_KEY_FILE}."
            ) from exc
    if not key:
        raise RuntimeError(
            "Windy Webcams API key is empty. Put the key in "
            f"{WINDY_WEBCAM_API_KEY_FILE}."
        )
    return key


def _parse_coordinates(value: str) -> tuple[float, float] | None:
    match = re.fullmatch(
        r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*", value
    )
    if not match:
        return None
    latitude = float(match.group(1))
    longitude = float(match.group(2))
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError(
            "Latitude must be -90..90 and longitude must be -180..180."
        )
    return latitude, longitude


def _distance_km(
    latitude: float,
    longitude: float,
    other_latitude: float,
    other_longitude: float,
) -> float:
    lat1 = math.radians(latitude)
    lat2 = math.radians(other_latitude)
    delta_lat = lat2 - lat1
    delta_lon = math.radians(other_longitude - longitude)
    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return 6371.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _webcam_player(player: object, status: str) -> str:
    if not isinstance(player, dict):
        return ""
    # Active cameras have a live day stream. For inactive cameras Windy may
    # still have a month/year archive player; show that rather than a blank
    # modal.
    for key in ("day", "month", "year", "lifetime"):
        value = str(player.get(key) or "").strip()
        if value:
            return value
    return ""


def _normalize_webcam(
    raw: object, latitude: float, longitude: float
) -> dict | None:
    if not isinstance(raw, dict):
        return None
    webcam_id = str(raw.get("webcamId") or "").strip()
    if not webcam_id:
        return None
    location = raw.get("location")
    location = location if isinstance(location, dict) else {}
    try:
        camera_latitude = float(location.get("latitude"))
        camera_longitude = float(location.get("longitude"))
    except (TypeError, ValueError):
        camera_latitude = latitude
        camera_longitude = longitude
    images = raw.get("images")
    current = images.get("current") if isinstance(images, dict) else {}
    current = current if isinstance(current, dict) else {}
    preview = str(
        current.get("preview")
        or current.get("thumbnail")
        or current.get("icon")
        or ""
    ).strip()
    urls = raw.get("urls")
    urls = urls if isinstance(urls, dict) else {}
    status = str(raw.get("status") or "").strip()
    return {
        "id": webcam_id,
        "title": str(raw.get("title") or f"Webcam {webcam_id}").strip(),
        "status": status,
        "last_updated": str(raw.get("lastUpdatedOn") or "").strip(),
        "preview": preview,
        "player": _webcam_player(raw.get("player"), status),
        "detail_url": str(urls.get("detail") or "").strip(),
        "city": str(location.get("city") or "").strip(),
        "region": str(location.get("region") or "").strip(),
        "country": str(location.get("country") or "").strip(),
        "latitude": camera_latitude,
        "longitude": camera_longitude,
        "distance_km": round(
            _distance_km(
                latitude, longitude, camera_latitude, camera_longitude
            ),
            1,
        ),
    }


def windy_webcam_lookup(argument: str) -> dict:
    """Resolve a place/coordinate and return nearby Windy webcams."""
    query = " ".join(str(argument or "").split())
    if not query:
        raise ValueError(
            "Usage: /windy_web_cam <latitude,longitude> | <address>"
        )
    coordinates = _parse_coordinates(query)
    if coordinates is None:
        geo = geocode_location(query)
        latitude = float(geo["latitude"])
        longitude = float(geo["longitude"])
        display_name = str(geo.get("display_name") or query)
    else:
        latitude, longitude = coordinates
        display_name = f"{latitude:.5f}, {longitude:.5f}"

    params = {
        "nearby": f"{latitude},{longitude},{WINDY_WEBCAM_RADIUS_KM}",
        "include": WINDY_WEBCAM_INCLUDE,
        "limit": WINDY_WEBCAM_LIMIT,
    }
    try:
        response = requests.get(
            WINDY_WEBCAM_API_URL,
            params=params,
            headers={
                "x-windy-api-key": windy_webcam_api_key(),
                "Accept": "application/json",
                "User-Agent": "personal-chatbot/1.0",
            },
            timeout=(10, 30),
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Windy Webcams request failed: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError(
            "Windy Webcams returned an invalid response"
        ) from exc

    raw_items = payload.get("webcams") if isinstance(payload, dict) else []
    webcams: list[dict] = []
    for raw in raw_items if isinstance(raw_items, list) else []:
        item = _normalize_webcam(raw, latitude, longitude)
        if item is not None:
            webcams.append(item)
    webcams.sort(
        key=lambda item: (
            0 if item["status"] == "active" else 1,
            item["distance_km"],
        )
    )
    return {
        "query": query,
        "display_name": display_name,
        "latitude": latitude,
        "longitude": longitude,
        "radius_km": WINDY_WEBCAM_RADIUS_KM,
        "total": int(payload.get("total") or len(webcams)),
        "webcams": webcams,
    }


__all__ = [
    "WINDY_WEBCAM_API_KEY_FILE",
    "WINDY_WEBCAM_RADIUS_KM",
    "windy_webcam_api_key",
    "windy_webcam_lookup",
]
