"""Map explorer games, place modals, and local news."""

from __future__ import annotations

import random
import sqlite3
from urllib.parse import urljoin

from .core import *
from .map import GAME_NEARBY_LIMIT, GAME_NEARBY_RADIUS_METERS, GAME_NEWS_LIMIT, MAP_GEOCODE_LIMIT

def _game_countrycodes(value: object) -> set[str]:
    """Normalize a prompt's country-code list into a set of ISO codes."""
    if isinstance(value, (list, tuple)):
        parts = [str(part) for part in value]
    else:
        parts = re.split(r"[,\s]+", str(value or ""))
    return {
        part.strip().lower()
        for part in parts
        if re.fullmatch(r"[A-Za-z]{2}", part.strip())
    }

def _game_place_display_name(properties: dict) -> str:
    """Build a readable suggestion label from Photon feature properties."""
    name = _map_plain_text(properties.get("name"))
    if not name:
        name = _map_plain_text(properties.get("street"))
    if not name:
        return ""
    parts = [name]
    seen = {name.casefold()}
    for key in ("street", "city", "state"):
        value = _map_plain_text(properties.get(key))
        if value and value.casefold() not in seen:
            parts.append(value)
            seen.add(value.casefold())
    return ", ".join(parts)

def search_game_place_suggestions(
    query: str,
    limit: int = MAP_GEOCODE_LIMIT,
    *,
    bbox: object = None,
    countrycodes: object = None,
) -> list[dict]:
    """Find named places for the /game current-location autocomplete.

    Photon resolves fuzzy place names (for example a misspelled trail name)
    and returns OSM nodes, ways, and relations with coordinates. The result
    shape matches ``geocode_locations`` so the browser can use one suggestion
    list and one selection handler for both places and addresses.
    """
    query = " ".join(str(query or "").split())
    if not query:
        return []
    limit = max(1, min(int(limit), 10))
    normalized_bbox = _geocode_viewbox(bbox)
    allowed_countries = _game_countrycodes(countrycodes)

    params: dict[str, object] = {
        "q": query,
        "limit": limit,
        "lang": "en",
    }
    if normalized_bbox:
        west, south, east, north = normalized_bbox
        params["bbox"] = f"{west},{south},{east},{north}"

    try:
        response = requests.get(
            PHOTON_SEARCH_URL,
            params=params,
            headers={
                **chat.HTTP_HEADERS,
                "User-Agent": MAP_USER_AGENT,
                "Accept-Language": "en",
            },
            timeout=(10, 30),
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(f"Place search failed: {exc}") from exc

    features = data.get("features") if isinstance(data, dict) else None
    results: list[dict] = []
    seen: set[tuple[str, int, int]] = set()
    for feature in features if isinstance(features, list) else []:
        if not isinstance(feature, dict):
            continue
        properties = feature.get("properties")
        geometry = feature.get("geometry")
        if not isinstance(properties, dict) or not isinstance(geometry, dict):
            continue
        display_name = _game_place_display_name(properties)
        coordinates = geometry.get("coordinates")
        if (
            not display_name
            or not isinstance(coordinates, list)
            or len(coordinates) < 2
        ):
            continue
        countrycode = _map_plain_text(
            properties.get("countrycode")
        ).casefold()
        if allowed_countries and countrycode not in allowed_countries:
            continue
        try:
            longitude = float(coordinates[0])
            latitude = float(coordinates[1])
        except (TypeError, ValueError):
            continue
        key = (display_name.casefold(), round(latitude, 6), round(longitude, 6))
        if key in seen:
            continue
        seen.add(key)

        raw_osm_type = str(properties.get("osm_type") or "").strip().upper()
        osm_type = {
            "N": "node",
            "W": "way",
            "R": "relation",
        }.get(raw_osm_type, raw_osm_type.lower())
        osm_id = properties.get("osm_id")
        if osm_type and osm_id is not None:
            link = f"https://www.openstreetmap.org/{osm_type}/{osm_id}"
        else:
            link = (
                f"https://www.openstreetmap.org/?mlat={latitude:.6f}"
                f"&mlon={longitude:.6f}#map=18/{latitude:.6f}/{longitude:.6f}"
            )
        osm_value = _map_plain_text(
            properties.get("osm_value")
            or properties.get("type")
            or properties.get("osm_key")
        )
        category = osm_value.replace("_", " ").strip().title() or "Place"
        results.append(
            {
                "query": query,
                "display_name": display_name,
                "latitude": latitude,
                "longitude": longitude,
                "category": category,
                "type": osm_value,
                "osm_type": osm_type,
                "osm_id": osm_id,
                "address": {
                    key: _map_plain_text(properties.get(key))
                    for key in (
                        "street", "district", "city", "state",
                        "postcode", "country",
                    )
                    if properties.get(key)
                },
                "suggestion_kind": "place",
            }
        )
    return results

def search_game_geocode_suggestions(
    game: dict,
    query: str,
    limit: int = MAP_GEOCODE_LIMIT,
) -> list[dict]:
    """Return place suggestions followed by address suggestions for /game."""
    bounds = game.get("bounds")
    countrycodes = game.get("search_countrycodes")
    viewbox = None
    if isinstance(bounds, dict):
        viewbox = (
            bounds.get("west"),
            bounds.get("south"),
            bounds.get("east"),
            bounds.get("north"),
        )

    places: list[dict] = []
    addresses: list[dict] = []
    place_error: Exception | None = None
    address_error: Exception | None = None
    with ThreadPoolExecutor(max_workers=2) as executor:
        places_future = executor.submit(
            search_game_place_suggestions,
            query,
            limit,
            bbox=viewbox,
            countrycodes=countrycodes,
        )
        addresses_future = executor.submit(
            geocode_locations,
            query,
            limit,
            viewbox=viewbox,
            bounded=viewbox is not None,
            countrycodes=countrycodes,
        )
        try:
            places = places_future.result()
        except Exception as exc:  # noqa: BLE001 - report one side's failure
            place_error = exc
        try:
            addresses = addresses_future.result()
        except Exception as exc:  # noqa: BLE001 - report one side's failure
            address_error = exc

    if place_error is not None and address_error is not None:
        raise RuntimeError(
            f"Place and address search failed: {place_error}; {address_error}"
        )
    for item in addresses:
        item["suggestion_kind"] = "address"

    # Places are the new layer and appear above the existing addresses. Drop
    # an address that is the same named feature at the same coordinate.
    seen: set[tuple[str, int, int]] = set()
    combined: list[dict] = []
    for item in [*places, *addresses]:
        try:
            key = (
                str(item.get("display_name") or "").casefold(),
                round(float(item.get("latitude")), 6),
                round(float(item.get("longitude")), 6),
            )
        except (TypeError, ValueError):
            continue
        if key in seen:
            continue
        seen.add(key)
        combined.append(item)
    return combined

# ---- /game -----------------------------------------------------------
def list_game_prompts() -> list[dict]:
    """List the playable prompts in ./prompts/games.

    A prompt file gives the game its name, while GAME_START_LOCATIONS holds
    the map data the browser needs. Entries in the catalogue are still shown
    if the prompt folder is unavailable, so /game remains discoverable.
    """
    games: dict[str, dict] = {}
    try:
        prompt_paths = sorted(GAMES_DIR.glob("*.prompt"))
    except OSError:
        prompt_paths = []
    for path in prompt_paths:
        name = path.stem
        meta = GAME_START_LOCATIONS.get(name, {})
        object_count, object_types = _game_prompt_object_spec(path)
        games[name] = {
            "name": name,
            "title": str(meta.get("title") or name.replace("_", " ").title()),
            "playable": (
                name in GAME_START_LOCATIONS
                or name in {"travel_on_the_globe", "periodic_table"}
            ),
            "youtube_video_search_prefix": _game_prompt_video_prefix(path),
            "bounds": _game_prompt_exploration_bounds(path),
            "search_countrycodes": _game_prompt_countrycodes(path),
            "object_count": object_count,
            "object_types": object_types,
            "arrow_key_navigation": _game_prompt_flag(
                path, "arrow_key_navigation"
            ),
            "hide_collectible_objects": _game_prompt_flag(
                path, "hide_collectible_objects"
            ),
            "hide_nearby_places": _game_prompt_flag(
                path, "hide_nearby_places"
            ),
        }
    for name, meta in GAME_START_LOCATIONS.items():
        games.setdefault(
            name,
            {
                "name": name,
                "title": str(
                    meta.get("title") or name.replace("_", " ").title()
                ),
                "playable": True,
                "youtube_video_search_prefix": "",
                "bounds": meta.get("bounds"),
                "search_countrycodes": "",
            },
        )
    return [games[name] for name in sorted(games)]

def _game_prompt_flag(path: Path, key: str) -> bool:
    """Read an optional boolean game option such as ``hide_nearby_places``."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    match = re.search(
        rf"^\s*{re.escape(key)}\s*:\s*(true|false|yes|no|1|0)\s*$",
        text,
        re.MULTILINE | re.IGNORECASE,
    )
    if not match:
        return False
    return match.group(1).strip().lower() in {"true", "yes", "1"}


def _game_prompt_object_spec(path: Path) -> tuple[int, list[str]]:
    """Read optional ``number_of_objects`` / ``object_types`` metadata."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, []
    count = 0
    count_match = re.search(
        r"^\s*number_of_objects\s*:\s*(\d+)\s*$", text, re.MULTILINE
    )
    if count_match:
        try:
            count = max(0, int(count_match.group(1)))
        except ValueError:
            count = 0
    types: list[str] = []
    types_match = re.search(
        r"^\s*object_types\s*:\s*(.+?)\s*$", text, re.MULTILINE
    )
    if types_match:
        seen: set[str] = set()
        for raw_type in types_match.group(1).split(","):
            value = " ".join(raw_type.strip().split())
            key = value.casefold()
            if not value or key in seen:
                continue
            seen.add(key)
            types.append(value)
    return count, types


def _game_prompt_countrycodes(path: Path) -> str:
    """Read optional ``search_countrycodes`` from a game prompt.

    prompts/games/san_francisco_explorer.prompt task.expand_support_to_canda:
    address and place suggestions cover the whole United States and Canada,
    while the search stays filtered to those two countries even though the
    map's rectangular exploration bounds include parts of Mexico.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    match = re.search(
        r"^\s*search_countrycodes\s*:\s*(.+?)\s*$",
        text,
        re.MULTILINE,
    )
    if not match:
        return ""
    return ",".join(sorted(_game_countrycodes(match.group(1))))


def _game_prompt_video_prefix(path: Path) -> str:
    """Read the optional youtube_video_search_prefix from a game prompt."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    match = re.search(
        r"^\s*youtube_video_search_prefix\s*:\s*(.+?)\s*$",
        text,
        re.MULTILINE,
    )
    return match.group(1).strip() if match else ""

def _game_prompt_exploration_bounds(path: Path) -> dict | None:
    """Read an optional geographic boundary from a game prompt.

    A line such as ``exploration_bounds: south=32.5, west=-124.4,
    north=42.0, east=-114.1`` lets one game cover a whole state while the
    explorer still refuses to save a current location outside that area. The
    parser is deliberately small so prompts stay readable and no map service
    is required just to start a game.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = re.search(
        r"^\s*exploration_bounds\s*:\s*(.+?)\s*$", text, re.MULTILINE
    )
    if not match:
        return None
    values: dict[str, float] = {}
    for part in match.group(1).split(","):
        key, separator, raw = part.partition("=")
        if not separator:
            return None
        key = key.strip().lower()
        if key not in {"south", "west", "north", "east"}:
            return None
        try:
            values[key] = float(raw.strip())
        except ValueError:
            return None
    if set(values) != {"south", "west", "north", "east"}:
        return None
    if not (
        -90 <= values["south"] < values["north"] <= 90
        and -180 <= values["west"] < values["east"] <= 180
    ):
        return None
    return values

def _game_prompt_data_file(path: Path) -> Path:
    """Resolve the optional game_data_file declared by one game prompt.

    The path may contain the same ``{diretory_of_this_prompt}`` placeholder
    (including its historical spelling) used by the prompt tasks. Declared
    paths are allowed only inside the repository so a prompt can never make
    the server write outside its own state directory.
    """
    fallback = GAME_DATA_DIR / f"{path.stem}.json"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return fallback
    match = re.search(
        r"^\s*game_data_file\s*:\s*(.+?)\s*$", text, re.MULTILINE
    )
    if not match:
        return fallback
    raw = match.group(1).strip().strip('"').strip("'")
    for placeholder in (
        "{diretory_of_this_prompt}",
        "{directory_of_this_prompt}",
    ):
        raw = raw.replace(placeholder, str(path.parent))
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = SCRIPT_DIR / candidate
    try:
        candidate = candidate.resolve()
        candidate.relative_to(SCRIPT_DIR.resolve())
    except (OSError, ValueError):
        return fallback
    if candidate.suffix.lower() != ".json":
        return fallback
    return candidate

def game_data_file(game_name: str) -> Path:
    """Return the JSON state file used by one explorer game."""
    name = str(game_name or "")
    prompt_path = GAMES_DIR / f"{name}.prompt"
    try:
        prompt_path.resolve().relative_to(GAMES_DIR.resolve())
    except (OSError, ValueError):
        prompt_path = GAMES_DIR / "__invalid__.prompt"
    if prompt_path.is_file():
        return _game_prompt_data_file(prompt_path)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._") or "game"
    return GAME_DATA_DIR / f"{safe}.json"

def load_game_data(game_name: str) -> dict:
    """Read one game's persisted state, tolerating a missing/corrupt file."""
    path = game_data_file(game_name)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}

def save_game_data(game_name: str, data: dict) -> None:
    """Atomically write one game's state file."""
    path = game_data_file(game_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with GAME_DATA_LOCK:
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(temporary, path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise


GAME_LOCATION_CACHE_LOCK = threading.Lock()


def _game_prompt_location_cache_db(path: Path) -> Path:
    """Resolve the optional location-answer SQLite cache file.

    The prompt declares it as ``game_location_cache_db: sqlite 3 db <path>``.
    Accepted paths must stay inside the repository so a prompt cannot make the
    server write outside its own state directory.
    """
    fallback = GAME_DATA_DIR / f"{path.stem}.location_cache.db"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return fallback
    match = re.search(
        r"^\s*game_location_cache_db\s*:\s*(.+?)\s*$",
        text,
        re.MULTILINE,
    )
    if not match:
        return fallback
    raw = match.group(1).strip().strip('"').strip("'")
    # The prompt spells the declaration as "sqlite 3 db <path>"; strip that
    # human-readable prefix before resolving the path.
    raw = re.sub(
        r"^sqlite\s*3?\s*db\s+", "", raw, flags=re.IGNORECASE
    ).strip()
    for placeholder in (
        "{diretory_of_this_prompt}",
        "{directory_of_this_prompt}",
    ):
        raw = raw.replace(placeholder, str(path.parent))
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = SCRIPT_DIR / candidate
    try:
        candidate = candidate.resolve()
        candidate.relative_to(SCRIPT_DIR.resolve())
    except (OSError, ValueError):
        return fallback
    if candidate.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
        return fallback
    return candidate


def game_location_cache_db(game_name: str) -> Path:
    """Return the SQLite answer-cache file used by one explorer game."""
    name = str(game_name or "")
    prompt_path = GAMES_DIR / f"{name}.prompt"
    try:
        prompt_path.resolve().relative_to(GAMES_DIR.resolve())
    except (OSError, ValueError):
        prompt_path = GAMES_DIR / "__invalid__.prompt"
    if prompt_path.is_file():
        return _game_prompt_location_cache_db(prompt_path)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._") or "game"
    return GAME_DATA_DIR / f"{safe}.location_cache.db"


def _game_location_cache_coordinates(
    latitude: object,
    longitude: object,
) -> tuple[float, float] | None:
    """Round and validate a coordinate pair used as a cache key."""
    try:
        lat = round(float(latitude), 6)
        lng = round(float(longitude), 6)
    except (TypeError, ValueError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return None
    return lat, lng


def _ensure_game_location_cache(conn: sqlite3.Connection) -> None:
    """Create the location answer table and index if they are missing."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS locations ("
        "id INTEGER PRIMARY KEY, "
        "name TEXT, "
        "lat REAL, "
        "lng REAL"
        ")"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_lat_lng ON locations(lat, lng)"
    )


def cached_game_location_answer(
    game_name: str,
    latitude: object,
    longitude: object,
) -> str | None:
    """Return the cached full answer for a clicked location, if present."""
    coordinates = _game_location_cache_coordinates(latitude, longitude)
    if coordinates is None:
        return None
    path = game_location_cache_db(game_name)
    if not path.is_file():
        return None
    lat, lng = coordinates
    try:
        with GAME_LOCATION_CACHE_LOCK:
            conn = sqlite3.connect(path, timeout=5)
            try:
                conn.execute("PRAGMA busy_timeout = 5000")
                _ensure_game_location_cache(conn)
                row = conn.execute(
                    "SELECT name FROM locations "
                    "WHERE lat = ? AND lng = ? ORDER BY id DESC LIMIT 1",
                    (lat, lng),
                ).fetchone()
            finally:
                conn.close()
    except sqlite3.Error:
        return None
    if not row:
        return None
    answer = str(row[0] or "").strip()
    return answer or None


def store_game_location_answer(
    game_name: str,
    answer: str,
    latitude: object,
    longitude: object,
) -> None:
    """Persist the full answer for one clicked location."""
    answer = str(answer or "").strip()
    coordinates = _game_location_cache_coordinates(latitude, longitude)
    if not answer or coordinates is None:
        return
    path = game_location_cache_db(game_name)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    lat, lng = coordinates
    try:
        with GAME_LOCATION_CACHE_LOCK:
            conn = sqlite3.connect(path, timeout=10)
            try:
                conn.execute("PRAGMA busy_timeout = 10000")
                _ensure_game_location_cache(conn)
                row = conn.execute(
                    "SELECT id FROM locations "
                    "WHERE lat = ? AND lng = ? LIMIT 1",
                    (lat, lng),
                ).fetchone()
                if row:
                    conn.execute(
                        "UPDATE locations SET name = ? WHERE id = ?",
                        (answer, row[0]),
                    )
                else:
                    conn.execute(
                        "INSERT INTO locations (name, lat, lng) "
                        "VALUES (?, ?, ?)",
                        (answer, lat, lng),
                    )
                conn.commit()
            finally:
                conn.close()
    except sqlite3.Error:
        return

def _game_valid_object(object_item: object, types: list[str]) -> bool:
    if not isinstance(object_item, dict):
        return False
    if not str(object_item.get("id") or "").strip():
        return False
    if str(object_item.get("type") or "").casefold() not in {
        value.casefold() for value in types
    }:
        return False
    return _valid_game_coordinates(
        object_item.get("latitude"), object_item.get("longitude")
    )


def game_objects(
    game_name: str,
    bounds: dict | None,
    count: int,
    types: list[str],
) -> list[dict]:
    """Return the persisted collectible objects for one game.

    Objects are generated once on a jittered grid inside the game's
    exploration bounds, then stored in the game's JSON file so positions and
    collected state survive restarts. Changing the prompt's object count or
    types regenerates the set.
    """
    count = max(0, int(count or 0))
    types = [value for value in types if value]
    if count <= 0 or not types:
        return []
    data = load_game_data(game_name)
    existing = data.get("objects")
    if (
        isinstance(existing, list)
        and len(existing) == count
        and all(_game_valid_object(item, types) for item in existing)
    ):
        return existing
    if not isinstance(bounds, dict):
        return []
    try:
        south = float(bounds["south"])
        west = float(bounds["west"])
        north = float(bounds["north"])
        east = float(bounds["east"])
    except (KeyError, TypeError, ValueError):
        return []
    seed = f"{game_name}:{count}:{','.join(types)}"
    rng = random.Random(seed)
    columns = max(1, int(math.ceil(math.sqrt(count))))
    rows = max(1, int(math.ceil(count / columns)))
    latitude_span = north - south
    longitude_span = east - west
    generated: list[dict] = []
    for index in range(count):
        row = index // columns
        column = index % columns
        latitude = south + latitude_span * (
            (row + 0.12 + rng.random() * 0.76) / rows
        )
        longitude = west + longitude_span * (
            (column + 0.12 + rng.random() * 0.76) / columns
        )
        generated.append(
            {
                "id": f"obj_{index + 1:03d}",
                "type": types[index % len(types)],
                "latitude": round(latitude, 6),
                "longitude": round(longitude, 6),
                "collected": False,
            }
        )
    data["objects"] = generated
    save_game_data(game_name, data)
    return generated


def collect_game_object(game_name: str, object_id: str) -> dict:
    """Mark one collectible object as collected and persist the change."""
    prompt_path = GAMES_DIR / f"{str(game_name or '').strip()}.prompt"
    try:
        prompt_path.resolve().relative_to(GAMES_DIR.resolve())
    except (OSError, ValueError):
        raise ValueError("Invalid game name") from None
    if not prompt_path.is_file():
        raise ValueError("Invalid game name")
    identifier = str(object_id or "").strip()
    if not identifier:
        raise ValueError("Missing object id")
    data = load_game_data(game_name)
    objects = data.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("This game has no collectible objects")
    target = next(
        (
            item
            for item in objects
            if isinstance(item, dict)
            and str(item.get("id") or "") == identifier
        ),
        None,
    )
    if target is None:
        raise ValueError("Object not found")
    target["collected"] = True
    save_game_data(game_name, data)
    collected = sum(
        1
        for item in objects
        if isinstance(item, dict) and item.get("collected")
    )
    return {
        "object": target,
        "collected_count": collected,
        "total": len(objects),
    }


def _game_bounds_contain(bounds: object, latitude: float, longitude: float) -> bool:
    """Return whether a coordinate is inside a prompt's exploration bounds."""
    if not isinstance(bounds, dict):
        return True
    try:
        south = float(bounds["south"])
        west = float(bounds["west"])
        north = float(bounds["north"])
        east = float(bounds["east"])
    except (KeyError, TypeError, ValueError):
        return True
    return south <= latitude <= north and west <= longitude <= east

def _valid_game_coordinates(latitude: object, longitude: object) -> bool:
    """Return whether two values are an in-range latitude/longitude pair."""
    return (
        isinstance(latitude, (int, float))
        and isinstance(longitude, (int, float))
        and math.isfinite(latitude)
        and math.isfinite(longitude)
        and -90 <= latitude <= 90
        and -180 <= longitude <= 180
    )

def _osm_point_link(latitude: float, longitude: float) -> str:
    """Build an OpenStreetMap link for a right-clicked map coordinate."""
    return (
        f"https://www.openstreetmap.org/?mlat={latitude:.6f}"
        f"&mlon={longitude:.6f}#map=18/{latitude:.6f}/{longitude:.6f}"
    )

def _game_nearby_cache_key(
    latitude: float,
    longitude: float,
    radius_meters: int,
    place_limit: int,
    restaurant_limit: int,
) -> tuple[float, float, int, int, int]:
    """Return a stable cache key for one explorer nearby lookup."""
    return (
        round(float(latitude), 5),
        round(float(longitude), 5),
        int(radius_meters),
        int(place_limit),
        int(restaurant_limit),
    )

def cached_game_nearby(
    key: tuple[float, float, int, int, int],
) -> dict | None:
    """Return the unexpired cached nearby payload for key, if any."""
    now = time.monotonic()
    with GAME_NEARBY_CACHE_LOCK:
        entry = GAME_NEARBY_CACHE.get(key)
        if entry is None:
            return None
        stored_at, payload = entry
        if now - stored_at > GAME_NEARBY_CACHE_TTL_SECONDS:
            GAME_NEARBY_CACHE.pop(key, None)
            return None
        return dict(payload)

def store_game_nearby(
    key: tuple[float, float, int, int, int], payload: dict
) -> None:
    """Remember a successful nearby payload until its TTL expires."""
    with GAME_NEARBY_CACHE_LOCK:
        if len(GAME_NEARBY_CACHE) >= GAME_NEARBY_CACHE_MAX_ITEMS:
            oldest = min(
                GAME_NEARBY_CACHE,
                key=lambda item: GAME_NEARBY_CACHE[item][0],
            )
            GAME_NEARBY_CACHE.pop(oldest, None)
        GAME_NEARBY_CACHE[key] = (time.monotonic(), dict(payload))

def saved_game_start(game_name: str) -> dict | None:
    """Return the saved current_location as a /game start payload."""
    saved = load_game_data(game_name).get("current_location")
    if not isinstance(saved, dict):
        return None
    try:
        latitude = float(saved.get("latitude"))
        longitude = float(saved.get("longitude"))
    except (TypeError, ValueError):
        return None
    if not _valid_game_coordinates(latitude, longitude):
        return None
    name = " ".join(
        str(saved.get("name") or saved.get("title") or "Saved location").split()
    )
    link = str(saved.get("link") or "").strip()
    category = " ".join(str(saved.get("category") or "").split())[:80]
    return {
        "name": name or "Saved location",
        "latitude": latitude,
        "longitude": longitude,
        "link": link or _osm_point_link(latitude, longitude),
        "category": category or "Custom location",
    }

def _game_place_category(tags: dict) -> str:
    """Return a short readable category for one OSM element."""
    # OSM calls a gas station ``amenity=fuel``; use the familiar label in the
    # marker tooltip and place modal instead of the raw tag value.
    if _map_plain_text(tags.get("amenity")) == "fuel":
        return "Gas Station"
    for key in ("tourism", "historic", "leisure", "amenity"):
        value = _map_plain_text(tags.get(key)).replace("_", " ").strip()
        if value:
            return value.title()
    return "Place"


def _fetch_overpass_json(
    query: str,
) -> tuple[dict | None, Exception | None]:
    """Fetch one Overpass query from the first mirror that answers."""
    last_error: Exception | None = None
    for endpoint in OVERPASS_API_URLS:
        try:
            response = requests.get(
                endpoint,
                params={"data": query},
                headers={**chat.HTTP_HEADERS, "User-Agent": MAP_USER_AGENT},
                timeout=(8, 35),
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Overpass returned a non-object payload")
            return payload, None
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
    return None, last_error


def _game_place_results_from_overpass(
    data: dict | None,
    latitude: float,
    longitude: float,
) -> list[dict]:
    """Turn an Overpass response into explorer place markers."""
    elements = data.get("elements") if isinstance(data, dict) else None
    results: list[dict] = []
    seen_links: set[str] = set()
    seen_names: set[str] = set()
    if not isinstance(elements, list):
        return results
    for element in elements:
        if not isinstance(element, dict):
            continue
        tags = element.get("tags")
        if not isinstance(tags, dict):
            continue
        name = _osm_tag_text(tags, "name:en", "name")
        if not name or name.lower() in seen_names:
            continue

        element_latitude = element.get("lat")
        element_longitude = element.get("lon")
        if not isinstance(element_latitude, (int, float)) or not isinstance(
            element_longitude, (int, float)
        ):
            center = element.get("center")
            if isinstance(center, dict):
                element_latitude = center.get("lat")
                element_longitude = center.get("lon")
        if not isinstance(element_latitude, (int, float)) or not isinstance(
            element_longitude, (int, float)
        ):
            continue

        osm_type = str(element.get("type") or "node")
        osm_id = element.get("id")
        if osm_id is None:
            continue
        link = f"https://www.openstreetmap.org/{osm_type}/{osm_id}"
        if link in seen_links:
            continue

        place_latitude = float(element_latitude)
        place_longitude = float(element_longitude)
        distance = _haversine_meters(
            latitude, longitude, place_latitude, place_longitude
        )
        category = _game_place_category(tags)
        # Fuel and pharmacy markers remain useful even when they sit right beside
        # the player, so keep them within a tighter 5 m overlap radius. Other
        # features within 15 m are the place the player is already standing on.
        skip_within = 5.0 if category in {"Gas Station", "Pharmacy"} else 15.0
        if distance is not None and distance < skip_within:
            continue

        seen_links.add(link)
        seen_names.add(name.lower())
        description = _map_plain_text(
            tags.get("description:en") or tags.get("description")
        )
        distance_text = _map_distance(distance)
        section = " · ".join(
            value for value in (distance_text, category) if value
        )
        results.append(
            {
                "title": name,
                "link": link,
                "category": category,
                "section": section,
                "summary": description or category,
                "latitude": place_latitude,
                "longitude": place_longitude,
                "distance_m": distance,
                "distance_text": distance_text,
                "source": "OpenStreetMap",
                "osm_type": osm_type,
                "osm_id": osm_id,
            }
        )
    return results


def _sort_game_place_results(results: list[dict]) -> list[dict]:
    """Sort explorer markers by distance, then name."""
    results.sort(
        key=lambda item: (
            item["distance_m"] is None,
            item["distance_m"] if item["distance_m"] is not None else 0.0,
            item["title"].lower(),
        )
    )
    return results


def _search_essential_game_amenities(
    latitude: float,
    longitude: float,
    radius: int,
) -> tuple[list[dict], dict | None]:
    """Fetch gas stations and pharmacies with a compact Overpass query.

    Public Overpass mirrors sometimes reject the larger explorer query while
    still serving this smaller one. Keeping this fallback separate means gas
    stations do not disappear from the nearby list during a partial outage.
    """
    query = (
        "[out:json][timeout:20];\n"
        "(\n"
        '  nwr["name"]["amenity"~"^(fuel|pharmacy)$"]'
        f"(around:{radius},{latitude:.6f},{longitude:.6f});\n"
        ");\n"
        "out center 50;"
    )
    data, _ = _fetch_overpass_json(query)
    return _game_place_results_from_overpass(data, latitude, longitude), data


_TRANSIT_STOP_PAGE_RE = re.compile(
    r"\b(?:station|stop|platform|bus|metro|tram|transit)\b",
    re.IGNORECASE,
)


def _is_transit_stop_page(page: dict) -> bool:
    """Return True for Wikipedia transit-stop pages.

    Muni and other rail/bus stops are often the closest Wikipedia articles to
    a coordinate, but they are not destinations the explorer should offer in
    place of gas stations and other nearby amenities.
    """
    title = _map_plain_text(page.get("title"))
    description = _map_plain_text(page.get("description"))
    if not title:
        return True
    if re.search(r"\b(?:station|stop|platform)\s*$", title, re.IGNORECASE):
        return True
    return bool(_TRANSIT_STOP_PAGE_RE.search(description))

def search_game_places(
    latitude: float,
    longitude: float,
    radius_meters: int = GAME_NEARBY_RADIUS_METERS,
    limit: int = GAME_NEARBY_LIMIT,
) -> list[dict]:
    """List named places near one coordinate for the /game explorer.

    Overpass supplies the landmarks, parks, museums, historic sites, markets,
    hospitals, libraries, schools, churches, pharmacies, gas stations, and
    other visitor-friendly places around the current location. Named elements
    only are kept because every result becomes a clickable marker in the
    explorer modal. If Overpass is unavailable, the Wikipedia GeoSearch
    fallback still gives the game useful places to walk between.
    """
    radius = max(100, min(int(radius_meters), 15_000))
    limit = max(1, min(int(limit), 30))
    query = (
        "[out:json][timeout:25];\n"
        "(\n"
        '  nwr["name"]["tourism"~"^(attraction|museum|viewpoint|'
        'gallery|zoo|theme_park|aquarium)$"]'
        f"(around:{radius},{latitude:.6f},{longitude:.6f});\n"
        '  nwr["name"]["historic"~"^(castle|fort|monument|archaeological_site|'
        'ruins|city_gate|battlefield|wayside_shrine|tower)$"]'
        f"(around:{radius},{latitude:.6f},{longitude:.6f});\n"
        '  nwr["name"]["leisure"~"^(park|garden|nature_reserve)$"]'
        f"(around:{radius},{latitude:.6f},{longitude:.6f});\n"
        '  nwr["name"]["amenity"~"^(theatre|arts_centre|marketplace|hospital|'
        'library|school|place_of_worship|pharmacy|fuel)$"]'
        f"(around:{radius},{latitude:.6f},{longitude:.6f});\n"
        '  nwr["name"]["building"="church"]'
        f"(around:{radius},{latitude:.6f},{longitude:.6f});\n"
        ");\n"
        "out center 100;"
    )
    data, last_error = _fetch_overpass_json(query)
    results = _game_place_results_from_overpass(data, latitude, longitude)
    _sort_game_place_results(results)
    if results:
        return results[:limit]

    # A full explorer query can fail on a rate-limited mirror while a compact
    # amenity query still succeeds. Try fuel/pharmacy separately so gas
    # stations stay visible instead of dropping through to Wikipedia stops.
    essential, essential_data = _search_essential_game_amenities(
        latitude, longitude, radius
    )
    _sort_game_place_results(essential)

    # Overpass returned nothing (or failed). Wikipedia's GeoSearch API uses a
    # different service, so it can keep the explorer playable during an
    # Overpass outage.
    try:
        pages = search_wikipedia_nearby(
            latitude, longitude, radius_meters=radius, limit=limit
        )
    except RuntimeError:
        if isinstance(data, dict) or isinstance(essential_data, dict):
            return essential[:limit]
        raise RuntimeError(f"OpenStreetMap place search failed: {last_error}")

    fallback: list[dict] = []
    for page in pages:
        title = _map_plain_text(page.get("title"))
        page_latitude = page.get("latitude")
        page_longitude = page.get("longitude")
        if (
            not title
            or _is_transit_stop_page(page)
            or not isinstance(page_latitude, (int, float))
            or not isinstance(page_longitude, (int, float))
        ):
            continue
        distance = page.get("distance_m")
        distance_text = _map_distance(distance)
        description = _map_plain_text(page.get("description"))
        fallback.append(
            {
                "title": title,
                "link": str(page.get("link") or ""),
                "category": "Wikipedia",
                "section": " · ".join(
                    value for value in (distance_text, "Wikipedia") if value
                ),
                "summary": description or "Wikipedia article",
                "latitude": float(page_latitude),
                "longitude": float(page_longitude),
                "distance_m": distance,
                "distance_text": distance_text,
                "source": "Wikipedia",
            }
        )
    combined = essential + fallback
    _sort_game_place_results(combined)
    return combined[:limit]

@lru_cache(maxsize=512)
def _game_wikipedia_page(language: str, page_title: str) -> dict:
    """Fetch a Wikipedia page's lead extract, image, and URL."""
    language = re.sub(r"[^a-z-]", "", str(language or "").lower()) or "en"
    page_title = str(page_title or "").strip()
    if not page_title:
        return {}
    params = {
        "action": "query",
        "titles": page_title,
        "prop": "extracts|pageimages|info|coordinates",
        "inprop": "url",
        "exintro": 1,
        "explaintext": 1,
        "exchars": 2_500,
        "piprop": "thumbnail",
        "pithumbsize": 640,
        "redirects": 1,
        "format": "json",
        "formatversion": 2,
    }
    try:
        response = requests.get(
            f"https://{language}.wikipedia.org/w/api.php",
            params=params,
            headers=chat.HTTP_HEADERS,
            timeout=(10, 30),
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return {}
    query = data.get("query") if isinstance(data, dict) else None
    pages = query.get("pages") if isinstance(query, dict) else None
    if isinstance(pages, dict):
        pages = list(pages.values())
    if not isinstance(pages, list) or not pages:
        return {}
    page = pages[0]
    if not isinstance(page, dict) or page.get("missing"):
        return {}
    thumbnail = page.get("thumbnail")
    image = ""
    if isinstance(thumbnail, dict):
        image = str(thumbnail.get("source") or "").strip()
        if image.startswith("//"):
            image = "https:" + image
    latitude = None
    longitude = None
    coordinates = page.get("coordinates")
    if isinstance(coordinates, list) and coordinates:
        first = coordinates[0]
        if isinstance(first, dict):
            try:
                latitude = float(first.get("lat"))
                longitude = float(first.get("lon"))
            except (TypeError, ValueError):
                latitude = None
                longitude = None
    return {
        "title": str(page.get("title") or ""),
        "extract": _map_plain_text(page.get("extract")),
        "description": _map_plain_text(page.get("description")),
        "image": image,
        "link": str(page.get("fullurl") or "").strip(),
        "latitude": latitude,
        "longitude": longitude,
    }

def _game_wikipedia_details(tags: dict) -> dict:
    """Return Wikipedia details from an OSM ``wikipedia`` tag, if present."""
    raw = _map_plain_text(tags.get("wikipedia:en") or tags.get("wikipedia"))
    if not raw:
        return {}
    if ":" in raw:
        language, page_title = raw.split(":", 1)
    else:
        language, page_title = "en", raw
    return _game_wikipedia_page(language, page_title)

GAME_WIKI_NAME_STOP_WORDS = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "at",
    "in",
    "on",
    "for",
    "to",
    "gallery",
    "museum",
    "park",
    "building",
    "center",
    "centre",
    "theater",
    "theatre",
    "plaza",
    "garden",
    "gardens",
}

def _game_wiki_normalize(value: object) -> str:
    """Normalize a place or article name for matching."""
    text = html.unescape(str(value or "")).lower().replace("&", " and ")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        char for char in text if not unicodedata.combining(char)
    )
    text = re.sub(r"[^a-z0-9\u3040-\u30ff\u4e00-\u9fff]+", " ", text)
    return " ".join(text.split())

def _game_wiki_tokens(value: object) -> set[str]:
    """Return distinctive tokens from a place or article name."""
    return {
        token
        for token in _game_wiki_normalize(value).split()
        if len(token) > 2 and token not in GAME_WIKI_NAME_STOP_WORDS
    }

def _game_wiki_matches_place(page_title: str, names: list[str]) -> bool:
    """Check whether a Wikipedia page title really describes the place.

    The GeoSearch fallback used by /map returns the closest articles around a
    coordinate, not necessarily the same landmark. For example, searching
    around Modern Eden Gallery can return the Hotel Carlton article. A nearby
    article is only used as the place introduction when its title matches the
    OSM name, the English name, or shares enough distinctive words.
    """
    title_normalized = _game_wiki_normalize(page_title)
    if not title_normalized:
        return False
    title_tokens = _game_wiki_tokens(page_title)
    for candidate in names:
        name_normalized = _game_wiki_normalize(candidate)
        if not name_normalized:
            continue
        if title_normalized == name_normalized:
            return True
        # A multi-word name contained in the title (or the reverse) is a
        # strong match. A single-word page such as "Sapporo" must not match
        # every place whose name starts with that city name.
        if (
            len(name_normalized) >= 8
            and len(name_normalized.split()) >= 2
            and name_normalized in title_normalized
        ):
            return True
        if (
            len(title_normalized) >= 8
            and len(title_normalized.split()) >= 2
            and title_normalized in name_normalized
        ):
            return True
        name_tokens = _game_wiki_tokens(candidate)
        if not name_tokens or not title_tokens:
            continue
        overlap = len(name_tokens & title_tokens)
        if (
            overlap >= 2
            and overlap / max(len(name_tokens), len(title_tokens)) >= 0.75
        ):
            return True
    return False

GAME_WIKI_MAX_PLACE_DISTANCE_METERS = 50_000
GAME_WIKI_NEIGHBOR_DISTANCE_METERS = 200


def _game_wiki_distance_from_place(
    wiki: dict, latitude: float | None, longitude: float | None
) -> float | None:
    """Return the distance from a place to a Wikipedia page's coordinates."""
    if not isinstance(latitude, (int, float)) or not isinstance(
        longitude, (int, float)
    ):
        return None
    wiki_latitude = wiki.get("latitude")
    wiki_longitude = wiki.get("longitude")
    if not isinstance(wiki_latitude, (int, float)) or not isinstance(
        wiki_longitude, (int, float)
    ):
        return None
    return _haversine_meters(
        float(latitude), float(longitude),
        float(wiki_latitude), float(wiki_longitude),
    )


def _game_wiki_page_is_plausible(
    wiki: dict,
    latitude: float | None,
    longitude: float | None,
    max_distance_m: float = GAME_WIKI_MAX_PLACE_DISTANCE_METERS,
) -> bool:
    """Reject an exact-title Wikipedia page that describes a distant place.

    A plain title lookup can follow a redirect to a same-named place in another
    state. If the page has coordinates, they must be near the OSM feature.
    Pages without coordinates are left to the title/nearby checks.
    """
    if not wiki:
        return False
    distance = _game_wiki_distance_from_place(wiki, latitude, longitude)
    return distance is None or distance <= max_distance_m


def _game_wiki_nearby_name_overlap(page_title: str, names: list[str]) -> int:
    """Return the strongest distinctive-token overlap for a nearby article."""
    page_tokens = _game_wiki_tokens(page_title)
    if not page_tokens:
        return 0
    best = 0
    for name in names:
        name_tokens = _game_wiki_tokens(name)
        if name_tokens:
            best = max(best, len(page_tokens & name_tokens))
    return best


def _game_wiki_is_close_neighbor(
    page_title: str,
    names: list[str],
    distance_m: float | None,
) -> bool:
    """Accept a very close article that shares part of the place name.

    ``Holy Name School`` and the neighboring ``Holy Name of Jesus Church``
    share two distinctive tokens and are metres apart. An unrelated nearby
    article such as ``Hotel Carlton`` shares none.
    """
    if distance_m is None or distance_m > GAME_WIKI_NEIGHBOR_DISTANCE_METERS:
        return False
    return _game_wiki_nearby_name_overlap(page_title, names) >= 2


@lru_cache(maxsize=512)
def _game_wikidata_sitelink(wikidata_id: str, language: str = "en") -> str:
    """Return the Wikipedia title linked from an OSM ``wikidata`` tag."""
    identifier = str(wikidata_id or "").strip().upper()
    if not re.fullmatch(r"Q\d+", identifier):
        return ""
    site = f"{language}wiki"
    try:
        response = requests.get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbgetentities",
                "ids": identifier,
                "props": "sitelinks",
                "sitefilter": site,
                "format": "json",
            },
            headers=chat.HTTP_HEADERS,
            timeout=(10, 30),
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return ""
    entities = data.get("entities") if isinstance(data, dict) else None
    entity = entities.get(identifier) if isinstance(entities, dict) else None
    sitelinks = entity.get("sitelinks") if isinstance(entity, dict) else None
    sitelink = sitelinks.get(site) if isinstance(sitelinks, dict) else None
    if not isinstance(sitelink, dict):
        return ""
    return str(sitelink.get("title") or "").strip()

def _game_wikipedia_from_url(url: str) -> dict:
    """Return Wikipedia details when the place link is already a wiki URL."""
    match = re.match(
        r"https?://([a-z-]+)\.wikipedia\.org/wiki/([^?#]+)",
        str(url or ""),
        re.IGNORECASE,
    )
    if not match:
        return {}
    return _game_wikipedia_page(
        match.group(1), unquote(match.group(2).replace("_", " "))
    )

def _game_image_url(tags: dict) -> str:
    """Turn an OSM image or Wikimedia Commons tag into an image URL."""
    value = _osm_tag_text(tags, "image", "wikimedia_commons")
    if not value:
        return ""
    if value.startswith("http://") or value.startswith("https://"):
        return value
    if value.lower().startswith("file:"):
        return (
            "https://commons.wikimedia.org/wiki/Special:FilePath/"
            + quote(value[5:], safe="()_,.- ")
        )
    return ""

GAME_WEBSITE_BOILERPLATE_RE = re.compile(
    r"^(?:your cart|sign up|subscribe|newsletter|loading\b|cookies?\b|"
    r"accept (?:all|cookies)|all rights reserved|taxes and shipping|"
    r"browse our (?:entire|full) inventory|all available works|"
    r"available works|privacy policy|terms of service)\b",
    re.IGNORECASE,
)

def _game_text_paragraphs(text: str) -> list[str]:
    """Split Wikipedia/trafilatura plain text into clean paragraphs."""
    paragraphs: list[str] = []
    seen: set[str] = set()
    for chunk in re.split(r"\n\s*\n|\n", str(text or "")):
        paragraph = " ".join(html.unescape(chunk).split())
        if len(paragraph) < 12:
            continue
        if GAME_WEBSITE_BOILERPLATE_RE.match(paragraph):
            continue
        folded = paragraph.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        paragraphs.append(paragraph)
    return paragraphs

def fetch_game_place_website(url: str) -> dict:
    """Extract readable information from a place's linked website.

    The OSM ``website``/``contact:website`` tag is often the most useful
    description of a small gallery, shop, or venue that has no Wikipedia
    article. trafilatura removes navigation and boilerplate and returns the
    main article text plus its metadata. The result is cached by URL for an
    hour so reopening the same place modal does not re-download the site.
    """
    url = str(url or "").strip()
    result = {
        "url": url,
        "link": url,
        "title": "",
        "site": "",
        "paragraphs": [],
        "image": "",
        "error": "",
    }
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        result["error"] = "The place's website address is not a valid HTTP URL."
        return result

    now = time.monotonic()
    with GAME_WEBSITE_CACHE_LOCK:
        cached = GAME_WEBSITE_CACHE.get(url)
        if cached and now - cached[0] <= GAME_WEBSITE_CACHE_TTL_SECONDS:
            return cached[1]

    if trafilatura is None:
        result["error"] = (
            "The Python trafilatura package is not installed, so the "
            "place's website could not be read."
        )
        return result

    try:
        with requests.get(
            url,
            headers={
                **chat.HTTP_HEADERS,
                "User-Agent": MAP_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml",
            },
            timeout=(8, 20),
            stream=True,
            allow_redirects=True,
        ) as response:
            response.raise_for_status()
            content_type = str(
                response.headers.get("Content-Type") or ""
            ).split(";", 1)[0].strip().lower()
            if content_type and not (
                content_type.startswith("text/")
                or content_type in {"application/xhtml+xml", "application/xml"}
            ):
                result["error"] = (
                    "The place's website did not return an HTML page."
                )
                return result
            final_url = str(response.url or url).strip()
            chunks: list[bytes] = []
            remaining = GAME_WEBSITE_MAX_BYTES
            for chunk in response.iter_content(chunk_size=65_536):
                if not chunk or remaining <= 0:
                    continue
                piece = chunk[:remaining]
                chunks.append(piece)
                remaining -= len(piece)
            raw = b"".join(chunks)
            encoding = response.encoding or "utf-8"
    except requests.RequestException as exc:
        result["error"] = f"Could not load the place's website: {exc}"
        return result

    try:
        html_text = raw.decode(encoding, errors="replace")
    except LookupError:
        html_text = raw.decode("utf-8", errors="replace")

    metadata: dict = {}
    last_extraction_error: Exception | None = None
    for extraction_options in (
        {"favor_precision": True},
        {},
        {"favor_recall": True},
    ):
        try:
            extracted = trafilatura.extract(
                html_text,
                url=final_url,
                output_format="json",
                with_metadata=True,
                include_comments=False,
                include_tables=False,
                **extraction_options,
            )
        except Exception as exc:  # trafilatura can raise parser-specific errors
            last_extraction_error = exc
            continue
        if not extracted:
            continue
        try:
            decoded = json.loads(extracted)
        except (TypeError, ValueError):
            continue
        if not isinstance(decoded, dict):
            continue
        if not metadata:
            metadata = decoded
        if str(decoded.get("text") or "").strip():
            metadata = decoded
            break
    if not metadata and last_extraction_error is not None:
        result["error"] = (
            "Could not extract readable text from the place's website: "
            f"{last_extraction_error}"
        )
        return result

    text = str(metadata.get("text") or "")
    excerpt = _map_plain_text(
        metadata.get("excerpt") or metadata.get("description") or ""
    )
    paragraphs = _game_text_paragraphs(text)
    if excerpt and not any(
        excerpt.casefold() in paragraph.casefold()
        or paragraph.casefold() in excerpt.casefold()
        for paragraph in paragraphs
    ):
        paragraphs.insert(0, excerpt)

    limited: list[str] = []
    budget = GAME_WEBSITE_MAX_CHARS
    for paragraph in paragraphs:
        if budget <= 0 or len(limited) >= GAME_WEBSITE_MAX_PARAGRAPHS:
            break
        if len(paragraph) > budget:
            paragraph = paragraph[:budget].rsplit(" ", 1)[0].rstrip() + "…"
        limited.append(paragraph)
        budget -= len(paragraph)

    link = str(metadata.get("source") or final_url).strip()
    if not re.match(r"^https?://", link, re.IGNORECASE):
        link = final_url
    result.update(
        {
            "link": link,
            "title": _map_plain_text(metadata.get("title") or ""),
            "site": _map_plain_text(
                metadata.get("sitename")
                or metadata.get("source-hostname")
                or ""
            ),
            "paragraphs": limited,
            "image": str(metadata.get("image") or "").strip(),
            "error": "" if limited else (
                "No readable text could be extracted from the place's website."
            ),
        }
    )
    if limited:
        with GAME_WEBSITE_CACHE_LOCK:
            if len(GAME_WEBSITE_CACHE) >= GAME_WEBSITE_CACHE_MAX_ITEMS:
                GAME_WEBSITE_CACHE.pop(next(iter(GAME_WEBSITE_CACHE)), None)
            GAME_WEBSITE_CACHE[url] = (now, result)
    return result

def _game_wiki_max_distance_for_tags(tags: dict) -> float:
    """Choose a coordinate sanity radius based on the OSM feature type.

    A school, church, shop, or restaurant article should sit on the feature;
    a city or neighbourhood article may be centered farther away.
    """
    amenity = _osm_tag_text(tags, "amenity", "shop", "tourism", "leisure")
    place = _osm_tag_text(tags, "place")
    if amenity in {
        "school", "university", "college", "kindergarten",
        "place_of_worship", "church", "hospital", "clinic", "library",
        "museum", "theatre", "cinema", "restaurant", "cafe", "bar",
        "bank", "pharmacy", "marketplace",
    }:
        return 2_000.0
    if place in {"city", "town", "village", "suburb", "neighbourhood", "quarter"}:
        return 50_000.0
    return 10_000.0


def fetch_game_place_details(
    osm_type: str = "",
    osm_id: str | int = "",
    name: str = "",
    latitude: float | None = None,
    longitude: float | None = None,
    link: str = "",
) -> dict:
    """Fetch one explorer marker's details for the /map-style place modal.

    The right-click handler already knows the marker's OSM identity and link,
    so the exact OSM object is queried for its tags. When the object carries a
    ``wikipedia`` tag (or its link is a Wikipedia URL), that page's lead
    extract and image are added too. The same tags supply a ``website`` URL,
    whose readable text is extracted with trafilatura for the modal's "From
    Website" section. The result deliberately reuses the /map card shape: a
    summary, paragraphs, images, coordinates, and ``map: true`` so the shared
    modal draws the OpenStreetMap embed and related content.
    """
    osm_type = str(osm_type or "").strip().lower()
    identifier = str(osm_id or "").strip()
    if link:
        match = re.search(
            r"openstreetmap\.org/(node|way|relation)/(\d+)",
            str(link),
            re.IGNORECASE,
        )
        if match:
            osm_type = match.group(1).lower()
            identifier = match.group(2)

    valid_identity = (
        osm_type in OSM_RESTAURANT_TYPES
        and identifier.isdigit()
        and int(identifier) > 0
    )
    cache_key = (osm_type, identifier) if valid_identity else None
    now = time.monotonic()
    if cache_key is not None:
        with GAME_PLACE_CACHE_LOCK:
            cached = GAME_PLACE_CACHE.get(cache_key)
            if cached and now - cached[0] <= GAME_PLACE_CACHE_TTL_SECONDS:
                return cached[1]

    tags: dict = {}
    found = False
    if valid_identity:
        query = (
            "[out:json][timeout:20];\n"
            f"{osm_type}({identifier});\n"
            "out center;"
        )
        data = None
        for endpoint in OVERPASS_API_URLS:
            try:
                response = requests.get(
                    endpoint,
                    params={"data": query},
                    headers={**chat.HTTP_HEADERS, "User-Agent": MAP_USER_AGENT},
                    timeout=(8, 30),
                )
                response.raise_for_status()
                data = response.json()
                break
            except (requests.RequestException, ValueError):
                continue
        elements = data.get("elements") if isinstance(data, dict) else None
        element = next(
            (
                item
                for item in elements or []
                if isinstance(item, dict) and isinstance(item.get("tags"), dict)
            ),
            None,
        )
        if element is not None:
            tags = element["tags"]
            found = True
            if latitude is None or longitude is None:
                latitude, longitude = _osm_coordinates(element)

    osm_name = _osm_tag_text(tags, "name")
    title = _osm_tag_text(tags, "name:en", "name") or _map_plain_text(name) or "Place"
    category = _game_place_category(tags) if tags else "Place"
    description = _osm_tag_text(tags, "description", "note")
    address = " ".join(
        value
        for value in (
            _osm_tag_text(tags, "addr:housenumber"),
            _osm_tag_text(tags, "addr:street", "addr:place"),
            _osm_tag_text(tags, "addr:city", "addr:town", "addr:village"),
            _osm_tag_text(tags, "addr:postcode"),
        )
        if value
    ).strip()
    opening_hours = _osm_hours_summary(
        tags.get("opening_hours"), latitude, longitude
    ).get("raw", "")
    website = _osm_tag_text(tags, "website", "contact:website", "url")
    phone = _osm_tag_text(tags, "phone", "contact:phone")

    wiki_max_distance = _game_wiki_max_distance_for_tags(tags)
    wiki = _game_wikipedia_details(tags)
    if wiki and not _game_wiki_page_is_plausible(
        wiki, latitude, longitude, wiki_max_distance
    ):
        wiki = {}
    # /map cards use English Wikipedia, so prefer the English page from the
    # Wikidata sitelink when the OSM object has one.
    wikidata_title = _game_wikidata_sitelink(tags.get("wikidata", ""))
    if wikidata_title:
        english_wiki = _game_wikipedia_page("en", wikidata_title)
        if english_wiki.get("extract") and _game_wiki_page_is_plausible(
            english_wiki, latitude, longitude, wiki_max_distance
        ):
            wiki = english_wiki
    if not wiki and link:
        linked_wiki = _game_wikipedia_from_url(link)
        if _game_wiki_page_is_plausible(
            linked_wiki, latitude, longitude, wiki_max_distance
        ):
            wiki = linked_wiki
    if not wiki and title and re.search(r"[A-Za-z]", title):
        # Exact-title lookup only; a missing page simply returns no extract.
        # Some titles redirect to a same-named place elsewhere (Holy Name
        # School -> Birmingham, Michigan), so reject a distant page.
        exact_wiki = _game_wikipedia_page("en", title)
        if _game_wiki_page_is_plausible(
            exact_wiki, latitude, longitude, wiki_max_distance
        ):
            wiki = exact_wiki
    if not wiki and osm_name and re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", osm_name):
        # Many Japanese landmarks have a Japanese Wikipedia page even when
        # their OSM element has no wikipedia tag.
        japanese_wiki = _game_wikipedia_page("ja", osm_name)
        if _game_wiki_page_is_plausible(
            japanese_wiki, latitude, longitude, wiki_max_distance
        ):
            wiki = japanese_wiki
    if not wiki and isinstance(latitude, (int, float)) and isinstance(
        longitude, (int, float)
    ):
        # Last resort mirrors /map, but only a title-matching page is used.
        # GeoSearch returns the nearest articles, not necessarily this place;
        # accepting the first result blindly produced unrelated introductions
        # such as Hotel Carlton for Modern Eden Gallery.
        try:
            wiki_pages = search_wikipedia_nearby(
                float(latitude), float(longitude), radius_meters=500, limit=5
            )
        except RuntimeError:
            wiki_pages = []
        place_names = list(
            dict.fromkeys(
                value
                for value in (title, osm_name, _map_plain_text(name))
                if value
            )
        )
        for page in wiki_pages:
            page_title = str(page.get("title") or "")
            page_distance = page.get("distance_m")
            if not _game_wiki_matches_place(page_title, place_names):
                if not _game_wiki_is_close_neighbor(
                    page_title, place_names, page_distance
                ):
                    continue
            wiki = {
                "title": page_title,
                "extract": _map_plain_text(page.get("extract")),
                "description": _map_plain_text(page.get("description")),
                "image": str(page.get("image") or "").strip(),
                "link": str(page.get("link") or "").strip(),
                "latitude": page.get("latitude"),
                "longitude": page.get("longitude"),
            }
            break
    extract = str(wiki.get("extract") or "").strip()
    wiki_paragraphs = _game_text_paragraphs(extract)
    wiki_description = str(wiki.get("description") or "").strip()
    wiki_title = str(wiki.get("title") or "").strip()
    wiki_link = str(wiki.get("link") or "").strip()
    summary_description = wiki_description or description or category
    wikipedia = {}
    if extract or wiki_description or wiki_link:
        wikipedia = {
            "title": wiki_title or title,
            "description": wiki_description,
            "link": wiki_link,
            "paragraphs": wiki_paragraphs,
            "image": str(wiki.get("image") or "").strip(),
        }
    # The explorer prompt requires showing only the place's website address;
    # do not download or extract text from the website itself.
    website_info = (
        {
            "url": website,
            "link": website,
            "title": "",
            "site": "",
            "paragraphs": [],
            "image": "",
            "error": "",
        }
        if website
        else {}
    )

    # Wikipedia and website text are rendered as their own labelled sections,
    # so the generic paragraph list only carries the OSM facts. This avoids
    # showing the same extract twice in the place modal.
    paragraphs: list[str] = []
    detail_parts: list[str] = []
    if category and category != "Place":
        detail_parts.append(f"Type: {category}")
    if description and description not in (extract, wiki_description):
        detail_parts.append(f"About: {description}")
    if address:
        detail_parts.append(f"Address: {address}")
    if opening_hours:
        detail_parts.append(f"Opening hours: {opening_hours}")
    if phone:
        detail_parts.append(f"Phone: {phone}")
    if isinstance(latitude, (int, float)) and isinstance(longitude, (int, float)):
        detail_parts.append(
            f"Coordinates: {float(latitude):.6g}, {float(longitude):.6g}"
        )
    if detail_parts:
        paragraphs.append(" · ".join(detail_parts))
    if not paragraphs:
        paragraphs.append(
            "No detailed description is available for this place yet."
        )

    images: list[str] = []
    for image in (_game_image_url(tags), str(wiki.get("image") or "")):
        image = str(image or "").strip()
        if image and image not in images:
            images.append(image)

    if valid_identity:
        detail_link = f"https://www.openstreetmap.org/{osm_type}/{identifier}"
    else:
        detail_link = str(wiki.get("link") or link or "").strip()
    result = {
        "title": title,
        "link": detail_link,
        "source": "OpenStreetMap" if found else "Wikipedia",
        "section": category if category != "Place" else "Place",
        "summary": summary_description,
        "paragraphs": paragraphs,
        "wikipedia": wikipedia,
        "website": website_info,
        "images": images,
        "latitude": (
            float(latitude) if isinstance(latitude, (int, float)) else None
        ),
        "longitude": (
            float(longitude) if isinstance(longitude, (int, float)) else None
        ),
        "coordinates": (
            f"{float(latitude):.6g}, {float(longitude):.6g}"
            if isinstance(latitude, (int, float))
            and isinstance(longitude, (int, float))
            else ""
        ),
        "docs": True,
        "docs_label": "OpenStreetMap" if found else "Wikipedia",
        "learnable": False,
        "map": True,
        "complete": True,
        "osm_type": osm_type if found else "",
        "osm_id": int(identifier) if found else None,
        "found": found or bool(extract),
    }
    # A website failure is not cached with the place, so reopening the modal
    # can retry the site even while the Overpass/Wikipedia details stay valid.
    if cache_key is not None and not website_info.get("error"):
        with GAME_PLACE_CACHE_LOCK:
            if len(GAME_PLACE_CACHE) >= GAME_PLACE_CACHE_MAX_ITEMS:
                GAME_PLACE_CACHE.pop(next(iter(GAME_PLACE_CACHE)), None)
            GAME_PLACE_CACHE[cache_key] = (now, result)
    return result

def _game_reverse_place_name(data: dict) -> str:
    """Build a concise search phrase from a Nominatim reverse response."""
    address = data.get("address")
    address = address if isinstance(address, dict) else {}

    primary = str(data.get("name") or "").strip()
    if not primary:
        for key in (
            "amenity",
            "tourism",
            "shop",
            "leisure",
            "building",
            "road",
            "neighbourhood",
            "suburb",
            "city",
            "town",
            "village",
        ):
            primary = str(address.get(key) or "").strip()
            if primary:
                break
    if not primary:
        display_name = str(data.get("display_name") or "").strip()
        primary = display_name.split(",", 1)[0].strip()
    if not primary:
        return ""

    locality = ""
    for key in (
        "city",
        "town",
        "village",
        "municipality",
        "suburb",
        "neighbourhood",
        "county",
    ):
        locality = str(address.get(key) or "").strip()
        if locality:
            break

    if locality:
        primary_key = primary.casefold()
        locality_key = locality.casefold()
        if locality_key not in primary_key and primary_key not in locality_key:
            return f"{primary}, {locality}"
    return primary

def _game_place_location_name(
    latitude: float | None, longitude: float | None
) -> str:
    """Return the locality Nominatim assigns to a place coordinate."""
    if not isinstance(latitude, (int, float)) or not isinstance(
        longitude, (int, float)
    ):
        return ""
    try:
        resolved = reverse_game_place_name(float(latitude), float(longitude))
    except RuntimeError:
        return ""
    if ", " in resolved:
        return resolved.rsplit(", ", 1)[-1].strip()
    return ""


_GAME_PLACE_DISTANCE_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*"
    r"(?:m|km|mi|ft|yd|meters?|metres?|kilometers?|kilometres?|"
    r"miles?|feet|yards?)\b",
    re.IGNORECASE,
)


def _game_place_query_part(value: str) -> str:
    """Remove distance labels and list separators from a search phrase.

    Explorer search results use ``<distance> · <category>`` for display, so a
    place type can arrive as ``918 m · Place Of Worship``. The web-search query needs
    only ``Place Of Worship``; strip the distance token and separator
    generically for every query part.
    """
    text = _map_plain_text(value)
    text = _GAME_PLACE_DISTANCE_RE.sub(" ", text)
    parts = [
        part.strip(" \t-–—,;")
        for part in re.split(r"[·•|]+", text)
        if part.strip(" \t-–—,;")
    ]
    return " ".join(parts).strip()


_GAME_WEB_IMAGE_CACHE: dict[str, tuple[float, list[str]]] = {}
_GAME_WEB_IMAGE_CACHE_LOCK = threading.Lock()
_GAME_WEB_IMAGE_CACHE_TTL_SECONDS = 3600
_GAME_IMAGE_BAD_TOKENS = (
    "logo",
    "favicon",
    "sprite",
    "avatar",
    "tracking",
    "analytics",
    "doubleclick",
    "facebook.com/tr",
    "google-analytics",
    "spacer",
    "pixel",
    "wp-content/themes",
    "dist/images",
    "images/site/",
    "placeholder",
)


def _game_image_key(url: str) -> str:
    """Return one key for the same image at different generated sizes."""
    parsed = urlparse(str(url or ""))
    name = parsed.path.rsplit("/", 1)[-1]
    name = re.sub(
        r"-\d+x\d+(?=\.[A-Za-z0-9]+$)",
        "",
        name,
        flags=re.IGNORECASE,
    )
    host = parsed.netloc.casefold()
    if host.startswith("www."):
        host = host[4:]
    return f"{host}/{name.casefold()}"


class _GameImageParser(HTMLParser):
    """Collect likely place photos from a result page."""

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.images: dict[str, tuple[float, str]] = {}

    def _add(
        self,
        value: object,
        score: float,
        width: int | None = None,
        height: int | None = None,
        label: str = "",
        alt: str = "",
    ) -> None:
        value = str(value or "").strip()
        if not value or value.startswith(("data:", "blob:")):
            return
        url = urljoin(self.base_url, value).strip()
        if not url.startswith(("http://", "https://")):
            return
        lowered = url.casefold()
        label_key = label.casefold()
        if re.search(r"\.gif(?:[?#]|$)", lowered):
            return
        if any(token in lowered or token in label_key for token in _GAME_IMAGE_BAD_TOKENS):
            return
        host = urlparse(url).netloc.casefold()
        if host.startswith("www."):
            host = host[4:]
        host_key = re.sub(r"[^a-z0-9]", "", host.split(".", 1)[0])
        alt_key = re.sub(r"[^a-z0-9]", "", str(alt or "").casefold())
        if host_key and len(host_key) >= 4 and alt_key == host_key:
            # Site-name banners often use the domain as their alt text.
            return
        if width is None or height is None:
            size_match = re.search(
                r"-(\d+)x(\d+)(?=\.[A-Za-z0-9]+$)",
                urlparse(url).path,
            )
            if size_match:
                width = int(size_match.group(1))
                height = int(size_match.group(2))
        if width is not None and height is not None:
            if width < 240 or height < 160:
                return
        elif not re.search(r"\.(?:jpe?g|png|webp|avif)(?:[?#]|$)", lowered):
            return
        if width is not None and height is not None:
            score += min(width * height, 12_000_000) / 1_000_000
        current = self.images.get(url)
        if current is None or score > current[0]:
            self.images[url] = (score, url)

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attributes = {
            name.lower(): (value or "").strip() for name, value in attrs
        }
        if tag == "meta":
            key = (
                attributes.get("property")
                or attributes.get("name")
                or ""
            ).casefold()
            if key in {"og:image", "og:image:url", "twitter:image"}:
                self._add(attributes.get("content"), 120.0)
            return
        if tag == "link":
            rel = attributes.get("rel", "").casefold()
            if "image_src" in rel:
                self._add(attributes.get("href"), 100.0)
            return
        if tag not in {"img", "source"}:
            return

        width = None
        height = None
        dimensions = attributes.get("data-image-dimensions", "")
        match = re.match(r"(\d+)x(\d+)$", dimensions)
        if match:
            width, height = int(match.group(1)), int(match.group(2))
        else:
            try:
                width = int(attributes.get("width", ""))
                height = int(attributes.get("height", ""))
            except (TypeError, ValueError):
                width = height = None
        label = " ".join(
            value
            for value in (
                attributes.get("alt", ""),
                attributes.get("class", ""),
                attributes.get("elementtiming", ""),
                attributes.get("id", ""),
            )
            if value
        )
        score = 60.0
        alt = attributes.get("alt", "")
        for attr in ("src", "data-src", "data-image"):
            self._add(attributes.get(attr), score, width, height, label, alt)
        srcset = attributes.get("srcset", "")
        if srcset:
            first = srcset.split(",", 1)[0].strip().split(" ", 1)[0]
            self._add(first, score - 10.0, width, height, label, alt)

    def results(self, limit: int) -> tuple[str, ...]:
        ordered = sorted(
            self.images.values(), key=lambda item: item[0], reverse=True
        )
        selected: list[str] = []
        seen: set[str] = set()
        for _score, url in ordered:
            key = _game_image_key(url)
            if key in seen:
                continue
            seen.add(key)
            selected.append(url)
            if len(selected) >= limit:
                break
        return tuple(selected)


@lru_cache(maxsize=256)
def _game_page_image_urls(url: str, limit: int = 4) -> tuple[str, ...]:
    """Return likely content images from one result page."""
    url = str(url or "").strip()
    if not url.startswith(("http://", "https://")):
        return ()
    try:
        with requests.get(
            url,
            headers={
                **chat.HTTP_HEADERS,
                "User-Agent": MAP_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml",
            },
            timeout=(6, 15),
            stream=True,
            allow_redirects=True,
        ) as response:
            response.raise_for_status()
            content_type = str(
                response.headers.get("Content-Type") or ""
            ).split(";", 1)[0].strip().lower()
            if content_type and not (
                content_type.startswith("text/")
                or content_type in {
                    "application/xhtml+xml",
                    "application/xml",
                }
            ):
                return ()
            chunks: list[bytes] = []
            remaining = 5 * 1024 * 1024
            for chunk in response.iter_content(chunk_size=65_536):
                if not chunk or remaining <= 0:
                    break
                piece = chunk[:remaining]
                chunks.append(piece)
                remaining -= len(piece)
            raw = b"".join(chunks)
            encoding = response.encoding or "utf-8"
    except requests.RequestException:
        return ()
    try:
        page = raw.decode(encoding, errors="replace")
    except LookupError:
        page = raw.decode("utf-8", errors="replace")
    parser = _GameImageParser(str(response.url or url))
    try:
        parser.feed(page)
    except Exception:
        return ()
    return parser.results(max(1, int(limit)))


def _game_web_place_images(
    query: str,
    primary_url: str = "",
    limit: int = 4,
    pages: list[str] | None = None,
) -> list[str]:
    """Return up to four place photos found through Keenable result pages."""
    query = " ".join(str(query or "").split())
    if not query:
        return []
    cache_key = query.casefold()
    now = time.monotonic()
    with _GAME_WEB_IMAGE_CACHE_LOCK:
        cached = _GAME_WEB_IMAGE_CACHE.get(cache_key)
        if cached and now - cached[0] <= _GAME_WEB_IMAGE_CACHE_TTL_SECONDS:
            return list(cached[1])

    def unique(urls: list[str], seen: set[str]) -> list[str]:
        selected: list[str] = []
        for url in urls:
            key = _game_image_key(url)
            if not url or key in seen:
                continue
            seen.add(key)
            selected.append(url)
        return selected

    seen: set[str] = set()
    primary_images = unique(
        list(_game_page_image_urls(primary_url, limit)) if primary_url else [],
        seen,
    )
    result: list[str] = []
    if len(primary_images) >= limit:
        result = primary_images[:limit]
    else:
        accumulated = list(primary_images)
        if pages is None:
            try:
                cards = _game_place_keenable_search(
                    f"tell me about {query}",
                )
                pages = [
                    str(card.get("link") or "").strip() for card in cards
                ]
            except Exception:
                pages = []
        for link in pages:
            link = str(link or "").strip()
            if not link or link == primary_url:
                continue
            page_images = unique(
                list(_game_page_image_urls(link, limit)), seen
            )
            if len(page_images) >= limit:
                # Prefer one photo gallery/page over mixing site banners from
                # several unrelated pages.
                result = page_images[:limit]
                break
            accumulated.extend(page_images)
            if len(accumulated) >= limit:
                result = accumulated[:limit]
                break
        if not result:
            result = accumulated[:limit]

    with _GAME_WEB_IMAGE_CACHE_LOCK:
        if len(_GAME_WEB_IMAGE_CACHE) >= 128:
            _GAME_WEB_IMAGE_CACHE.pop(next(iter(_GAME_WEB_IMAGE_CACHE)), None)
        _GAME_WEB_IMAGE_CACHE[cache_key] = (now, result)
    return list(result)


_GAME_VIDEO_LOCATION_CACHE: dict[tuple[float, float], tuple[float, tuple[str, str]]] = {}
_GAME_VIDEO_LOCATION_CACHE_LOCK = threading.Lock()
_GAME_VIDEO_LOCATION_CACHE_TTL_SECONDS = 3600.0
_GAME_VIDEO_LOCATION_CACHE_MAX_ITEMS = 256


def _game_video_location(
    latitude: float, longitude: float
) -> tuple[str, str]:
    """Return the city and state/region Nominatim assigns to a coordinate."""
    key = (round(float(latitude), 5), round(float(longitude), 5))
    now = time.monotonic()
    with _GAME_VIDEO_LOCATION_CACHE_LOCK:
        cached = _GAME_VIDEO_LOCATION_CACHE.get(key)
        if cached and now - cached[0] <= _GAME_VIDEO_LOCATION_CACHE_TTL_SECONDS:
            return cached[1]
    try:
        response = requests.get(
            NOMINATIM_REVERSE_URL,
            params={
                "lat": f"{latitude:.6f}",
                "lon": f"{longitude:.6f}",
                "format": "jsonv2",
                "zoom": 10,
                "addressdetails": 1,
            },
            headers={
                **chat.HTTP_HEADERS,
                "User-Agent": MAP_USER_AGENT,
                "Accept-Language": "en",
            },
            timeout=(10, 30),
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return "", ""
    address = data.get("address") if isinstance(data, dict) else None
    address = address if isinstance(address, dict) else {}
    city = _map_plain_text(
        address.get("city")
        or address.get("town")
        or address.get("village")
        or address.get("municipality")
        or address.get("hamlet")
    )
    state = _map_plain_text(
        address.get("state")
        or address.get("province")
        or address.get("region")
    )
    value = (city, state)
    with _GAME_VIDEO_LOCATION_CACHE_LOCK:
        if len(_GAME_VIDEO_LOCATION_CACHE) >= _GAME_VIDEO_LOCATION_CACHE_MAX_ITEMS:
            _GAME_VIDEO_LOCATION_CACHE.pop(
                next(iter(_GAME_VIDEO_LOCATION_CACHE)), None
            )
        _GAME_VIDEO_LOCATION_CACHE[key] = (now, value)
    return value


def game_place_video_keyword(
    name: str,
    latitude: float | None = None,
    longitude: float | None = None,
) -> str:
    """Build the place-modal YouTube query as ``<name>, <city>, <state>``.

    prompts/games/san_francisco_explorer.prompt
    task.youtube_video_list_refactor: a place modal should search for the
    location name plus its city and state, for example ``The Truhlsen-Marmor
    Museum of the Eye, San Francisco, California``.
    """
    place_name = _game_place_query_part(name)
    if not place_name:
        return ""
    if latitude is None or longitude is None:
        return place_name
    city, state = _game_video_location(float(latitude), float(longitude))
    parts = [place_name]
    seen = {place_name.casefold()}
    for value in (city, state):
        key = value.casefold()
        if value and key not in seen:
            parts.append(value)
            seen.add(key)
    return ", ".join(parts)


def _game_place_question(
    name: str,
    latitude: float | None = None,
    longitude: float | None = None,
) -> str:
    """Build the canonical Keenable question for a place modal.

    prompts/games/san_francisco_explorer.prompt task.location_question_refactor:
    Keenable should receive the place name, coordinates, and the overview /
    address / contact / website / nearby-place request, for example
    ``Bubble Queen, Coordinates: 37.7774, -122.392, show me brief overview,
    address, contact, website, nearby
    business,organization,park,playground, show me yelp reviews``.
    """
    place_name = _game_place_query_part(name)
    if not place_name:
        raise ValueError("Missing place name")
    suffix = (
        ", show me brief overview, address, contact, website, "
        "nearby business,organization,park,playground, show me yelp reviews"
    )
    if latitude is None or longitude is None:
        return f"{place_name}{suffix}"
    return (
        f"{place_name}, Coordinates: "
        f"{float(latitude):g}, {float(longitude):g}{suffix}"
    )


def _game_place_web_query(
    name: str,
    place_type: str = "",
    location: str = "",
    latitude: float | None = None,
    longitude: float | None = None,
) -> tuple[str, str, str, str]:
    name = _game_place_query_part(name)
    place_type = _game_place_query_part(place_type)
    location = _game_place_query_part(location)
    if not name:
        raise ValueError("Missing place name")
    if not location:
        location = _game_place_location_name(latitude, longitude)
    parts = [name]
    if (
        place_type
        and place_type.casefold() not in {"place", "point", "yes"}
        and place_type.casefold() not in name.casefold()
    ):
        parts.append(place_type)
    if location and location.casefold() not in name.casefold():
        parts.append(location)
    return ", ".join(parts), name, place_type, location


GAME_PLACE_KEENABLE_CACHE_TTL_SECONDS = 300.0
GAME_PLACE_KEENABLE_CACHE_MAX_ITEMS = 128
_GAME_PLACE_KEENABLE_CACHE: dict[tuple[str, int], tuple[float, list[dict]]] = {}
_GAME_PLACE_KEENABLE_CACHE_LOCK = threading.Lock()


def _game_place_keenable_search(
    query: str,
    *,
    limit: int | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Return Keenable cards, reusing one search per place-modal load.

    The explorer modal streams a Keenable answer for the place, so a
    short-lived cache keeps repeated modal loads to a single MCP search.
    """
    value = " ".join(str(query or "").split())
    if not value:
        return []
    # prompts/games/san_francisco_explorer.prompt task.sources_from_keenable:
    # let Keenable decide how many sources to return instead of imposing a
    # fixed five-source cap. A caller may still request a specific limit.
    result_limit = None if limit is None else max(1, min(int(limit), 50))
    cache_key = (value.casefold(), result_limit or 0)
    with _GAME_PLACE_KEENABLE_CACHE_LOCK:
        now = time.monotonic()
        cached = _GAME_PLACE_KEENABLE_CACHE.get(cache_key)
        if cached and now - cached[0] <= GAME_PLACE_KEENABLE_CACHE_TTL_SECONDS:
            if on_progress is not None:
                on_progress(
                    f"[keenable: reusing {len(cached[1])} cached source(s)]"
                )
            return [dict(card) for card in cached[1]]
        cards = keenable_web_search(
            value,
            num_results=result_limit,
            on_progress=on_progress,
        )
        if len(_GAME_PLACE_KEENABLE_CACHE) >= GAME_PLACE_KEENABLE_CACHE_MAX_ITEMS:
            _GAME_PLACE_KEENABLE_CACHE.pop(
                next(iter(_GAME_PLACE_KEENABLE_CACHE)), None
            )
        _GAME_PLACE_KEENABLE_CACHE[cache_key] = (
            now,
            [dict(card) for card in cards],
        )
        return cards


def search_game_place_summary(
    name: str,
    place_type: str = "",
    location: str = "",
    latitude: float | None = None,
    longitude: float | None = None,
    on_delta: Callable[[str], None] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Stream a Keenable answer for a place-modal query.

    prompts/games/san_francisco_explorer.prompt: the answer is the same as
    running ``/keenable <place name>`` -- search Keenable for the place name,
    use the shared Keenable answer prompt, and stream the uncapped answer.
    """
    place_name = " ".join(str(name or "").split())
    if not place_name:
        raise ValueError("Missing place name")
    question = _game_place_question(place_name, latitude, longitude)
    try:
        cards = _game_place_keenable_search(
            question,
            limit=KEENABLE_SEARCH_RESULTS,
            on_progress=on_progress,
        )
    except Exception as exc:
        raise RuntimeError(f"Keenable search failed: {exc}") from exc
    if not cards:
        raise RuntimeError("Keenable found no results for this place.")
    prompt = keenable_answer_prompt(question, cards)
    metrics: dict = {}
    try:
        answer = chat.stream_answer(
            prompt,
            model=KEENABLE_ANSWER_MODEL,
            metrics=metrics,
            emit=on_delta,
            think=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Keenable summary generation failed: {exc}"
        ) from exc
    # prompts/games/san_francisco_explorer.prompt task.do_not_list_sources:
    # the "From Keenable" section shows only the answer, not a source list.
    return {
        "query": question,
        "place_name": place_name,
        "place_type": place_type,
        "location": location,
        "answer": answer,
        "results": cards,
    }


def search_game_place_web_search(
    name: str,
    place_type: str = "",
    location: str = "",
    latitude: float | None = None,
    longitude: float | None = None,
) -> dict:
    """Search Keenable for a place-modal query.

    Location is taken from the caller when it already has one, otherwise it
    is reverse-geocoded from the marker coordinate. Images are not extracted:
    the place modal only needs the streamed answer.
    """
    query, name, place_type, location = _game_place_web_query(
        name, place_type, location, latitude, longitude
    )
    if latitude is not None and longitude is not None:
        query = _game_place_question(name, latitude, longitude)
    try:
        cards = _game_place_keenable_search(
            f"tell me about {query}"
            if latitude is None or longitude is None
            else query,
        )
    except Exception as exc:
        raise RuntimeError(f"Keenable search failed: {exc}") from exc
    results: list[dict] = []
    for card in cards:
        link = str(card.get("link") or "").strip()
        content = " ".join(
            str(card.get("details") or card.get("summary") or "").split()
        )
        title = str(card.get("title") or link or "Result").strip()
        if not link and not content:
            continue
        results.append(
            {
                "title": title,
                "link": link,
                "site": str(card.get("site") or "").strip()
                or (urlparse(link).netloc if link else ""),
                "summary": content[:400].rstrip(),
                "details": content,
                "published": str(card.get("published") or "").strip(),
            }
        )
    return {
        "query": query,
        "place_name": name,
        "place_type": place_type,
        "location": location,
        "results": results,
    }


def reverse_game_place_name(latitude: float, longitude: float) -> str:
    """Return the place name Nominatim assigns to a coordinate."""
    try:
        response = requests.get(
            NOMINATIM_REVERSE_URL,
            params={
                "lat": f"{float(latitude):.6f}",
                "lon": f"{float(longitude):.6f}",
                "format": "jsonv2",
                "zoom": 18,
                "addressdetails": 1,
            },
            headers={
                **chat.HTTP_HEADERS,
                "User-Agent": MAP_USER_AGENT,
                "Accept-Language": "en",
            },
            timeout=(10, 30),
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(
            f"OpenStreetMap reverse geocoding failed: {exc}"
        ) from exc
    if not isinstance(data, dict) or data.get("error"):
        raise RuntimeError(
            "OpenStreetMap could not name the place at these coordinates."
        )
    place_name = _game_reverse_place_name(data)
    if not place_name:
        raise RuntimeError(
            "OpenStreetMap could not name the place at these coordinates."
        )
    return place_name


_GAME_OSM_GENERIC_NAMES = {
    "saved location",
    "current location",
    "location",
    "place",
    "nearby place",
}


def _game_osm_summary_address(address: object) -> str:
    """Compose one readable address line from Nominatim address details."""
    if not isinstance(address, dict):
        return ""
    house_number = _map_plain_text(address.get("house_number"))
    road = _map_plain_text(address.get("road", address.get("pedestrian")))
    street = " ".join(value for value in (house_number, road) if value)
    parts: list[str] = []
    seen: set[str] = set()
    for value in (
        street,
        _map_plain_text(address.get("neighbourhood")),
        _map_plain_text(address.get("suburb")),
        _map_plain_text(
            address.get("city")
            or address.get("town")
            or address.get("village")
            or address.get("municipality")
        ),
        _map_plain_text(address.get("county")),
        _map_plain_text(address.get("state")),
        _map_plain_text(address.get("postcode")),
        _map_plain_text(address.get("country")),
    ):
        key = value.casefold()
        if value and key not in seen:
            parts.append(value)
            seen.add(key)
    return ", ".join(parts)


def _game_osm_object_tags(osm_type: str, osm_id: str) -> dict:
    """Fetch the full OSM tags for one element, including contact fields.

    Nominatim's ``extratags`` is a curated subset. Querying the matched OSM
    element through Overpass returns the complete tag set (``phone``,
    ``email``, ``contact:*``, ``opening_hours``, and so on), which is what the
    travel-globe Quick Fact needs for business contact information.
    """
    osm_type = str(osm_type or "").strip().lower()
    identifier = str(osm_id or "").strip()
    if osm_type not in {"node", "way", "relation"} or not identifier.isdigit():
        return {}
    query = (
        "[out:json][timeout:15];\n"
        f"{osm_type}({identifier});\n"
        "out tags center;"
    )
    for endpoint in OVERPASS_API_URLS:
        try:
            response = requests.get(
                endpoint,
                params={"data": query},
                headers={**chat.HTTP_HEADERS, "User-Agent": MAP_USER_AGENT},
                timeout=(8, 25),
            )
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError):
            continue
        elements = data.get("elements") if isinstance(data, dict) else None
        element = next(
            (
                item
                for item in elements or []
                if isinstance(item, dict) and isinstance(item.get("tags"), dict)
            ),
            None,
        )
        if element is not None:
            return dict(element["tags"])
    return {}


def _game_osm_tag_address(tags: dict) -> str:
    """Build an address from one OSM element's ``addr:*`` tags."""
    if not isinstance(tags, dict):
        return ""
    house_number = _map_plain_text(tags.get("addr:housenumber"))
    street = _map_plain_text(tags.get("addr:street", tags.get("addr:place")))
    street_line = " ".join(value for value in (house_number, street) if value)
    parts: list[str] = []
    seen: set[str] = set()
    for value in (
        street_line,
        _map_plain_text(tags.get("addr:suburb")),
        _map_plain_text(
            tags.get("addr:city")
            or tags.get("addr:town")
            or tags.get("addr:village")
        ),
        _map_plain_text(tags.get("addr:state")),
        _map_plain_text(tags.get("addr:postcode")),
        _map_plain_text(tags.get("addr:country")),
    ):
        key = value.casefold()
        if value and key not in seen:
            parts.append(value)
            seen.add(key)
    return ", ".join(parts)


def search_game_place_osm_summary(
    name: str = "",
    place_type: str = "",
    latitude: float | None = None,
    longitude: float | None = None,
    osm_type: str = "",
    osm_id: str | int = "",
    on_delta: Callable[[str], None] | None = None,
) -> dict:
    """Return location details from OpenStreetMap's reverse geocoding API.

    The Travel on the Globe Quick Fact uses this instead of Keenable. Given a
    coordinate, Nominatim returns the matched OSM object, its full display
    address, structured address fields, and optional extra tags. The result
    is formatted as the same plain-text answer the Quick Fact modal streams.
    """
    if latitude is None or longitude is None:
        raise ValueError("Missing place coordinates")
    latitude = float(latitude)
    longitude = float(longitude)
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Missing or invalid place coordinates")

    # Country and city markers use centroid coordinates, so a building-level
    # reverse lookup would return an arbitrary road or address. Match the
    # reverse zoom to the marker type instead.
    place_type_key = _map_plain_text(place_type).casefold()
    if "country" in place_type_key:
        reverse_zoom = 3
    elif "city" in place_type_key:
        reverse_zoom = 10
    else:
        reverse_zoom = 18

    try:
        response = requests.get(
            NOMINATIM_REVERSE_URL,
            params={
                "lat": f"{latitude:.6f}",
                "lon": f"{longitude:.6f}",
                "format": "jsonv2",
                "zoom": reverse_zoom,
                "addressdetails": 1,
                "extratags": 1,
            },
            headers={
                **chat.HTTP_HEADERS,
                "User-Agent": MAP_USER_AGENT,
                "Accept-Language": "en",
            },
            timeout=(10, 30),
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(
            f"OpenStreetMap reverse geocoding failed: {exc}"
        ) from exc
    if not isinstance(data, dict) or data.get("error"):
        raise RuntimeError(
            "OpenStreetMap could not find details for these coordinates."
        )

    address = data.get("address")
    address = address if isinstance(address, dict) else {}
    extratags = data.get("extratags")
    extratags = extratags if isinstance(extratags, dict) else {}
    resolved_osm_type = _map_plain_text(data.get("osm_type")).lower()
    resolved_osm_id = str(data.get("osm_id") or "").strip()
    provided_osm_type = str(osm_type or "").strip().lower()
    provided_osm_id = str(osm_id or "").strip()
    provided_identity = (
        provided_osm_type in {"node", "way", "relation"}
        and provided_osm_id.isdigit()
    )
    # A nearby business marker already carries its exact OSM identity. Prefer
    # that object over the reverse lookup's nearest match so its complete
    # contact tags are fetched even when the marker sits close to a road.
    element_type = provided_osm_type if provided_identity else resolved_osm_type
    element_id = provided_osm_id if provided_identity else resolved_osm_id
    tags = {**extratags, **_game_osm_object_tags(element_type, element_id)}

    provided_name = _map_plain_text(name)
    if provided_name.casefold() in _GAME_OSM_GENERIC_NAMES:
        provided_name = ""
    display_name = _map_plain_text(data.get("display_name"))
    osm_name = _map_plain_text(data.get("name"))
    title = (
        provided_name
        or osm_name
        or next(
            (
                _map_plain_text(address.get(key))
                for key in (
                    "amenity",
                    "tourism",
                    "shop",
                    "leisure",
                    "building",
                    "road",
                )
                if _map_plain_text(address.get(key))
            ),
            "",
        )
        or display_name.split(",", 1)[0].strip()
        or "Location"
    )

    lines = [title]
    if (
        display_name
        and display_name.casefold() != title.casefold()
        and (
            not provided_name
            or provided_name.casefold() in display_name.casefold()
        )
    ):
        lines.append(display_name)

    facts: list[str] = []
    tag_kind = _osm_tag_text(
        tags, "amenity", "shop", "tourism", "leisure", "office", "craft", "historic"
    )
    osm_class = _map_plain_text(data.get("class"))
    osm_type = _map_plain_text(data.get("category") or data.get("type"))
    if tag_kind:
        facts.append("Type: " + tag_kind.replace("_", " "))
    elif osm_class or osm_type:
        facts.append(
            "Type: " + " / ".join(value for value in (osm_class, osm_type) if value)
        )
    address_line = _game_osm_summary_address(address)
    if provided_identity:
        tagged_address = _game_osm_tag_address(tags)
        if tagged_address:
            address_line = tagged_address
    if address_line:
        facts.append(f"Address: {address_line}")
    facts.append(f"Coordinates: {latitude:.6f}, {longitude:.6f}")

    osm_kind = element_type
    osm_id = element_id
    if osm_kind and osm_id:
        facts.append(
            f"OpenStreetMap: https://www.openstreetmap.org/{osm_kind}/{osm_id}"
        )
    website = _osm_tag_text(tags, "website", "contact:website", "url", "contact:url")
    if website:
        facts.append(f"Website: {website}")
    phone = _osm_tag_text(tags, "phone", "contact:phone")
    if phone:
        facts.append(f"Phone: {phone}")
    mobile = _osm_tag_text(tags, "mobile", "contact:mobile")
    if mobile:
        facts.append(f"Mobile: {mobile}")
    email = _osm_tag_text(tags, "email", "contact:email")
    if email:
        facts.append(f"Email: {email}")
    fax = _osm_tag_text(tags, "fax", "contact:fax")
    if fax:
        facts.append(f"Fax: {fax}")
    opening_hours = _osm_tag_text(tags, "opening_hours")
    if opening_hours:
        facts.append(f"Opening hours: {opening_hours}")
    social = [
        f"{label} {value}"
        for label, value in (
            (
                "Facebook:",
                _osm_tag_text(tags, "contact:facebook", "facebook"),
            ),
            (
                "Instagram:",
                _osm_tag_text(tags, "contact:instagram", "instagram"),
            ),
            (
                "X:",
                _osm_tag_text(tags, "contact:x", "contact:twitter", "twitter"),
            ),
        )
        if value
    ]
    if social:
        facts.append("Social: " + " · ".join(social))
    wikipedia = _osm_tag_text(tags, "wikipedia")
    if wikipedia:
        facts.append(f"Wikipedia: {wikipedia}")

    if facts:
        lines.append("")
        lines.extend(facts)
    answer = "\n".join(lines).strip()
    if on_delta is not None:
        on_delta(answer)
    return {
        "query": title,
        "place_name": title,
        "answer": answer,
        "source": "OpenStreetMap",
        "latitude": latitude,
        "longitude": longitude,
        "osm_type": osm_kind,
        "osm_id": int(osm_id) if osm_id.isdigit() else None,
        "display_name": display_name,
        "zoom": reverse_zoom,
    }

def search_game_place_news(
    latitude: float, longitude: float, limit: int = GAME_NEWS_LIMIT
) -> dict:
    """List recent Google News stories for the place at one coordinate.

    The explorer prompt asks for a Local News section: the place name is
    resolved from OpenStreetMap's Nominatim reverse endpoint, then Google News
    is searched through news_fetch.php's dynamic googlenews source. The list is
    lazy, so each story's full body still loads only when its card is opened.
    """
    latitude = float(latitude)
    longitude = float(longitude)
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Missing or invalid place coordinates")
    limit = max(1, min(int(limit), 10))

    cache_key = (round(latitude, 5), round(longitude, 5), limit)
    now = time.monotonic()
    with GAME_NEWS_CACHE_LOCK:
        cached = GAME_NEWS_CACHE.get(cache_key)
        if cached and now - cached[0] <= GAME_NEWS_CACHE_TTL_SECONDS:
            return {
                **cached[1],
                "items": [dict(item) for item in cached[1].get("items", [])],
            }

    script = SCRIPT_DIR / "news_fetch.php"
    if not script.is_file():
        raise RuntimeError(f"missing {script.name}")

    place_name = reverse_game_place_name(latitude, longitude)
    argv = [
        "php",
        str(script),
        "--json",
        "--lazy",
        "--source",
        "googlenews",
        "--search",
        place_name,
        "--limit",
        str(max(limit * 2, 10)),
    ]
    try:
        completed = subprocess.run(
            argv,
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"could not run {script.name}: {exc}") from exc

    items: list[dict] = []
    seen_links: set[str] = set()
    for payload in _read_news_ndjson(completed.stdout):
        title = str(payload.get("title") or "").strip()
        link = str(payload.get("link") or "").strip()
        if not title or not link or link in seen_links:
            continue
        seen_links.add(link)
        items.append(
            {
                "title": title,
                "link": link,
                "published": str(payload.get("published") or "").strip(),
                "source": str(payload.get("source") or "Google News").strip(),
                "section": str(payload.get("section") or "").strip(),
                "summary": str(payload.get("summary") or "").strip()[:400],
            }
        )
        if len(items) >= limit:
            break

    if completed.returncode != 0 and not items:
        detail = (completed.stderr or completed.stdout or "").strip()
        detail = detail.splitlines()[-1] if detail else "no news data"
        raise RuntimeError(f"Google News search failed: {detail}")

    result = {
        "place_name": place_name,
        "query": place_name,
        "items": items,
    }
    with GAME_NEWS_CACHE_LOCK:
        if len(GAME_NEWS_CACHE) >= GAME_NEWS_CACHE_MAX_ITEMS:
            GAME_NEWS_CACHE.pop(next(iter(GAME_NEWS_CACHE)), None)
        GAME_NEWS_CACHE[cache_key] = (
            now,
            {**result, "items": [dict(item) for item in items]},
        )
    return result


# Cross-component imports are placed after the definitions so a
# feature module can depend on another feature module safely.
from .books import _read_news_ndjson
from .keenable import (
    KEENABLE_ANSWER_MODEL,
    KEENABLE_SEARCH_RESULTS,
    keenable_answer_prompt,
    keenable_web_search,
)
from .core import SCRIPT_DIR
from .map import GAMES_DIR, GAME_DATA_DIR, GAME_DATA_LOCK, GAME_NEARBY_CACHE, GAME_NEARBY_CACHE_LOCK, GAME_NEARBY_CACHE_MAX_ITEMS, GAME_NEARBY_CACHE_TTL_SECONDS, GAME_NEWS_CACHE, GAME_NEWS_CACHE_LOCK, GAME_NEWS_CACHE_MAX_ITEMS, GAME_NEWS_CACHE_TTL_SECONDS, GAME_PLACE_CACHE, GAME_PLACE_CACHE_LOCK, GAME_PLACE_CACHE_MAX_ITEMS, GAME_PLACE_CACHE_TTL_SECONDS, GAME_START_LOCATIONS, GAME_WEBSITE_CACHE, GAME_WEBSITE_CACHE_LOCK, GAME_WEBSITE_CACHE_MAX_ITEMS, GAME_WEBSITE_CACHE_TTL_SECONDS, GAME_WEBSITE_MAX_BYTES, GAME_WEBSITE_MAX_CHARS, GAME_WEBSITE_MAX_PARAGRAPHS, MAP_USER_AGENT, NOMINATIM_REVERSE_URL, OSM_RESTAURANT_TYPES, OVERPASS_API_URLS, PHOTON_SEARCH_URL, _geocode_viewbox, _haversine_meters, _map_distance, _map_plain_text, _osm_coordinates, _osm_hours_summary, _osm_tag_text, geocode_locations, search_wikipedia_nearby
