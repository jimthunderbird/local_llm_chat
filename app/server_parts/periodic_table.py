"""Periodic table element descriptions for the /game periodic_table modal."""

from __future__ import annotations

from .core import *

PERIODIC_MODEL = os.environ.get("OLLAMA_PERIODIC_MODEL", "qwen4:35b-a3b")
PERIODIC_ELEMENT_SYMBOLS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
}
PERIODIC_ELEMENT_NAMES = {
    "H": "Hydrogen", "He": "Helium", "Li": "Lithium",
    "Be": "Beryllium", "B": "Boron", "C": "Carbon", "N": "Nitrogen",
    "O": "Oxygen", "F": "Fluorine", "Ne": "Neon", "Na": "Sodium",
    "Mg": "Magnesium", "Al": "Aluminum", "Si": "Silicon",
    "P": "Phosphorus", "S": "Sulfur", "Cl": "Chlorine",
    "Ar": "Argon", "K": "Potassium", "Ca": "Calcium",
    "Sc": "Scandium", "Ti": "Titanium", "V": "Vanadium",
    "Cr": "Chromium", "Mn": "Manganese", "Fe": "Iron",
    "Co": "Cobalt", "Ni": "Nickel", "Cu": "Copper", "Zn": "Zinc",
    "Ga": "Gallium", "Ge": "Germanium", "As": "Arsenic",
    "Se": "Selenium", "Br": "Bromine", "Kr": "Krypton",
    "Rb": "Rubidium", "Sr": "Strontium", "Y": "Yttrium",
    "Zr": "Zirconium", "Nb": "Niobium", "Mo": "Molybdenum",
    "Tc": "Technetium", "Ru": "Ruthenium", "Rh": "Rhodium",
    "Pd": "Palladium", "Ag": "Silver", "Cd": "Cadmium",
    "In": "Indium", "Sn": "Tin", "Sb": "Antimony",
    "Te": "Tellurium", "I": "Iodine", "Xe": "Xenon",
    "Cs": "Cesium", "Ba": "Barium", "La": "Lanthanum",
    "Ce": "Cerium", "Pr": "Praseodymium", "Nd": "Neodymium",
    "Pm": "Promethium", "Sm": "Samarium", "Eu": "Europium",
    "Gd": "Gadolinium", "Tb": "Terbium", "Dy": "Dysprosium",
    "Ho": "Holmium", "Er": "Erbium", "Tm": "Thulium",
    "Yb": "Ytterbium", "Lu": "Lutetium", "Hf": "Hafnium",
    "Ta": "Tantalum", "W": "Tungsten", "Re": "Rhenium",
    "Os": "Osmium", "Ir": "Iridium", "Pt": "Platinum",
    "Au": "Gold", "Hg": "Mercury", "Tl": "Thallium",
    "Pb": "Lead", "Bi": "Bismuth", "Po": "Polonium",
    "At": "Astatine", "Rn": "Radon", "Fr": "Francium",
    "Ra": "Radium", "Ac": "Actinium", "Th": "Thorium",
    "Pa": "Protactinium", "U": "Uranium", "Np": "Neptunium",
    "Pu": "Plutonium", "Am": "Americium", "Cm": "Curium",
    "Bk": "Berkelium", "Cf": "Californium",
    "Es": "Einsteinium", "Fm": "Fermium", "Md": "Mendelevium",
    "No": "Nobelium", "Lr": "Lawrencium", "Rf": "Rutherfordium",
    "Db": "Dubnium", "Sg": "Seaborgium", "Bh": "Bohrium",
    "Hs": "Hassium", "Mt": "Meitnerium",
    "Ds": "Darmstadtium", "Rg": "Roentgenium",
    "Cn": "Copernicium", "Nh": "Nihonium", "Fl": "Flerovium",
    "Mc": "Moscovium", "Lv": "Livermorium", "Ts": "Tennessine",
    "Og": "Oganesson",
}
PERIODIC_DISK_DIR = SCRIPT_DIR / ".chat" / "periodic_table"

_PERIODIC_CACHE: dict[str, str] = {}
_PERIODIC_CACHE_LOCK = threading.Lock()


def _periodic_cache_path(symbol: str) -> Path:
    return PERIODIC_DISK_DIR / f"{symbol.lower()}.md"


def _normalized_element(symbol: str) -> tuple[str, str, int]:
    clean = str(symbol or "").strip()
    if clean not in PERIODIC_ELEMENT_SYMBOLS:
        raise ValueError("Unknown chemical element")
    name = PERIODIC_ELEMENT_NAMES[clean]
    return clean, name, list(PERIODIC_ELEMENT_NAMES).index(clean) + 1


def periodic_element_info(symbol: str) -> dict:
    """Return a cached, locally generated description of one element."""
    clean, name, number = _normalized_element(symbol)
    with _PERIODIC_CACHE_LOCK:
        cached = _PERIODIC_CACHE.get(clean)
    if cached:
        return {"symbol": clean, "name": name, "number": number, "text": cached}
    try:
        text = _periodic_cache_path(clean).read_text(encoding="utf-8").strip()
    except OSError:
        text = ""
    if text:
        with _PERIODIC_CACHE_LOCK:
            _PERIODIC_CACHE[clean] = text
        return {"symbol": clean, "name": name, "number": number, "text": text}

    prompt = (
        "You are a concise chemistry reference for a general reader.\n"
        f"Explain the chemical element {name} ({clean}), atomic number "
        f"{number}.\n"
        "Write 3 short paragraphs covering: (1) what it is and where it "
        "fits in the periodic table, (2) notable properties and everyday or "
        "industrial uses, and (3) one interesting historical or scientific "
        "fact. Use plain language, no tables, and no more than 230 words."
    )
    payload = {
        "model": PERIODIC_MODEL,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "keep_alive": chat.OLLAMA_KEEP_ALIVE,
        "options": {"temperature": 0.3, "num_ctx": 4096},
    }
    try:
        response = requests.post(
            f"{chat.OLLAMA_HOST}/api/generate",
            json=payload,
            timeout=(10, 300),
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {chat.OLLAMA_HOST}: {exc}"
        ) from exc
    text = str(data.get("response") or "").strip()
    if not text:
        raise RuntimeError("The element description came back empty")
    with _PERIODIC_CACHE_LOCK:
        _PERIODIC_CACHE[clean] = text
    try:
        PERIODIC_DISK_DIR.mkdir(parents=True, exist_ok=True)
        _periodic_cache_path(clean).write_text(text + "\n", encoding="utf-8")
    except OSError:
        pass
    return {"symbol": clean, "name": name, "number": number, "text": text}

def _periodic_element_prompt(clean: str, name: str, number: int) -> str:
    return (
        "You are a concise chemistry reference for a general reader.\n"
        f"Explain the chemical element {name} ({clean}), atomic number "
        f"{number}.\n"
        "Write 3 short paragraphs covering: (1) what it is and where it "
        "fits in the periodic table, (2) notable properties and everyday or "
        "industrial uses, and (3) one interesting historical or scientific "
        "fact. Use plain language, no tables, and no more than 230 words."
    )


def _periodic_cached_text(clean: str) -> str:
    with _PERIODIC_CACHE_LOCK:
        cached = _PERIODIC_CACHE.get(clean)
    if cached:
        return cached
    try:
        text = _periodic_cache_path(clean).read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if text:
        with _PERIODIC_CACHE_LOCK:
            _PERIODIC_CACHE[clean] = text
    return text


def _store_periodic_text(clean: str, text: str) -> None:
    text = str(text or "").strip()
    if not text:
        return
    with _PERIODIC_CACHE_LOCK:
        _PERIODIC_CACHE[clean] = text
    try:
        PERIODIC_DISK_DIR.mkdir(parents=True, exist_ok=True)
        _periodic_cache_path(clean).write_text(text + "\n", encoding="utf-8")
    except OSError:
        pass


def stream_periodic_element_info(symbol: str, on_delta=None) -> dict:
    """Stream one element description from the local model, caching the result."""
    clean, name, number = _normalized_element(symbol)
    cached = _periodic_cached_text(clean)
    if cached:
        if on_delta is not None:
            on_delta(cached)
        return {"symbol": clean, "name": name, "number": number, "text": cached}

    prompt = _periodic_element_prompt(clean, name, number)
    payload = {
        "model": PERIODIC_MODEL,
        "prompt": prompt,
        "stream": True,
        "think": False,
        "keep_alive": chat.OLLAMA_KEEP_ALIVE,
        "options": {"temperature": 0.3, "num_ctx": 4096},
    }
    parts: list[str] = []
    try:
        with requests.post(
            f"{chat.OLLAMA_HOST}/api/generate",
            json=payload,
            stream=True,
            timeout=(10, 300),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("error"):
                    raise RuntimeError(f"Ollama error: {event['error']}")
                token = event.get("response", "")
                if token:
                    parts.append(token)
                    if on_delta is not None:
                        on_delta(token)
                if event.get("done"):
                    break
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {chat.OLLAMA_HOST}: {exc}"
        ) from exc
    text = "".join(parts).strip()
    if not text:
        raise RuntimeError("The element description came back empty")
    _store_periodic_text(clean, text)
    return {"symbol": clean, "name": name, "number": number, "text": text}
