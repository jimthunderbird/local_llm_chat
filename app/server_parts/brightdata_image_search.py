"""Bright Data reverse-image search for /brightdata_image_search.

The command copies a local image into ``app/public/images/search``, serves that
directory on a private local HTTP port, exposes it through a temporary
Cloudflare quick tunnel, wraps the public image URL in Google Lens'
``uploadbyurl`` endpoint, and fetches the Lens page through the Bright Data MCP
``web_fetch`` tool.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler

from .core import *

BRIGHTDATA_API_KEY_FILE = SCRIPT_DIR / ".chat" / "brightdata" / "api_key"
BRIGHTDATA_CONFIG_FILE = SCRIPT_DIR / ".chat" / "brightdata_mcp.json"
BRIGHTDATA_IMAGE_DIR = APP_DIR / "public" / "images" / "search"
BRIGHTDATA_MCP_DEFAULT_URL = "https://mcp.brightdata.com/mcp"
BRIGHTDATA_TUNNEL_TIMEOUT = 45.0
BRIGHTDATA_LENS_URL_MAX = 80_000
BRIGHTDATA_CONTEXT_CHARS = 18_000
BRIGHTDATA_ANSWER_MODEL = chat.ANSWER_MODEL

_IMAGE_SEARCH_LOCK = threading.Lock()

_IMAGE_PUBLIC_URL_RE = re.compile(
    r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE
)
_UNTRUSTED_BLOCK_RE = re.compile(
    r"=====UNTRUSTED_[0-9a-fA-F]+_BEGIN=====\s*(.*?)\s*"
    r"=====UNTRUSTED_[0-9a-fA-F]+_END=====",
    re.DOTALL,
)
_DATA_IMAGE_RE = re.compile(
    r"data:image/[A-Za-z0-9.+-]+;base64,[^\s\]\)]+", re.IGNORECASE
)
_MARKDOWN_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_LENS_NAV_LINES = frozenset(
    {
        "skip to main contentaccessibility help",
        "press / to jump to the search box",
        "translate",
        "delete",
        "---",
        "see more",
        "report inappropriate predictions",
        "sign in",
        "ai mode",
        "all",
        "exact matches",
        "visual matches",
        "visually searched image",
    }
)

BRIGHTDATA_IMAGE_ANSWER_PROMPT = """You are a research assistant summarizing Google Lens reverse-image-search results fetched through Bright Data.

Use only the Lens result text below as evidence. Explain what the image appears
to be, then list the most relevant visual matches with their source names,
domains, descriptions, and any useful facts they provide. Mention products,
places, people, logos, or text only when they appear in the results. If the
results are ambiguous or sparse, say so plainly. Never invent URLs, products,
or facts.

Be concise and practical: aim for 120-250 words using short paragraphs or
bullets. Do not repeat base64 image data, tracking parameters, or the raw page
markup.

<lens_results>
{context}
</lens_results>

Task: {question}

Answer:"""


class BrightDataImageSearchError(RuntimeError):
    """A configuration, tunnel, or Bright Data MCP error."""


def _read_api_key() -> str:
    value = os.environ.get("BRIGHTDATA_API_KEY", "").strip()
    if value:
        return value
    try:
        return BRIGHTDATA_API_KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def brightdata_mcp_config() -> dict:
    """Resolve the Bright Data MCP URL with the token query parameter."""
    path = Path(
        os.environ.get("BRIGHTDATA_MCP_CONFIG") or BRIGHTDATA_CONFIG_FILE
    ).expanduser()
    data: dict = {}
    try:
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
    except (OSError, ValueError):
        data = {}

    token = (
        _read_api_key()
        or str(data.get("token") or "").strip()
    )
    url = (
        os.environ.get("BRIGHTDATA_MCP_URL")
        or str(data.get("url") or "").strip()
        or BRIGHTDATA_MCP_DEFAULT_URL
    )
    if token and "token=" not in url:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}token={quote(token, safe='')}"
    return {
        "url": url,
        "token": "",
        "headers": {
            str(key): str(value)
            for key, value in dict(data.get("headers") or {}).items()
            if str(key).strip() and value is not None
        },
        "command": [],
        "env": dict(data.get("env") or os.environ),
        "config_path": str(path),
        "credentials_missing": [],
        "has_token": bool(token),
    }


def _redact_secret(text: str) -> str:
    """Keep the Bright Data token out of chat errors and server logs."""
    value = str(text or "")
    value = re.sub(
        r"((?:token|api_key)=)[^&\s'\"]+",
        r"\1[redacted]",
        value,
        flags=re.IGNORECASE,
    )
    token = _read_api_key()
    if token:
        value = value.replace(token, "[redacted]")
    return value


def _brightdata_call_tool(name: str, arguments: dict) -> dict:
    from .robinhood import _RobinhoodMCPClient

    config = brightdata_mcp_config()
    if not config.get("has_token"):
        raise BrightDataImageSearchError(
            "Bright Data API key is missing. Add it to "
            f"{BRIGHTDATA_API_KEY_FILE} or set BRIGHTDATA_API_KEY."
        )
    client = _RobinhoodMCPClient(
        config,
        timeout=120.0,
        label="Bright Data",
        error_type=BrightDataImageSearchError,
        allow_no_token=True,
        list_tools=False,
        notify_initialized=False,
    )
    try:
        client.connect()
        return client.call_tool(name, arguments)
    except BrightDataImageSearchError as exc:
        raise BrightDataImageSearchError(
            _redact_secret(str(exc))
        ) from exc
    except Exception as exc:
        raise BrightDataImageSearchError(
            _redact_secret(f"Bright Data MCP {name} failed: {exc}")
        ) from exc
    finally:
        client.close()


def _tool_text(result: dict) -> str:
    content = result.get("content") if isinstance(result, dict) else None
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if str(block.get("type") or "") != "text":
            continue
        text = str(block.get("text") or "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


def _tool_payload(result: dict) -> tuple[dict, str]:
    """Unwrap Bright Data's JSON and untrusted-source security envelope."""
    text = _tool_text(result)
    if result.get("isError"):
        raise BrightDataImageSearchError(
            text or "Bright Data MCP returned an error."
        )
    match = _UNTRUSTED_BLOCK_RE.search(text)
    candidate = match.group(1) if match else text
    payload = None
    if candidate.startswith(("{", "[")):
        try:
            payload = json.loads(candidate)
        except ValueError:
            payload = None
    if not isinstance(payload, dict):
        payload = {"content": candidate, "title": "", "url": ""}
    return payload, text


def _fetch_with_brightdata(url: str) -> dict:
    result = _brightdata_call_tool(
        "web_fetch", {"url": url, "format": "markdown"}
    )
    payload, raw = _tool_payload(result)
    content = str(payload.get("content") or "").strip()
    if not content:
        raise BrightDataImageSearchError(
            f"Bright Data returned no page content for {url}."
        )
    lowered = content.lower()
    if "could not be fetched" in lowered or "crawler error" in lowered:
        raise BrightDataImageSearchError(content[:800])
    payload["content"] = content
    payload["raw"] = raw
    return payload


def _clean_lens_content(content: str) -> str:
    """Remove data URIs and tracking noise while keeping match text."""
    text = _DATA_IMAGE_RE.sub(" ", str(content or ""))
    # Lens wraps every result and navigation item in a Google redirect URL.
    # Keep the visible label and discard the long tracking URL.
    text = _MARKDOWN_LINK_RE.sub(lambda match: match.group(1), text)
    lines: list[str] = []
    seen: set[str] = set()
    for raw in text.splitlines():
        line = " ".join(raw.split()).strip()
        if not line:
            continue
        if line.casefold() in _LENS_NAV_LINES:
            continue
        if line.startswith(("/goto?", "data:image/")):
            continue
        if "gsessionid=" in line or "ved=2ahU" in line:
            continue
        if len(line) > 1_000:
            line = line[:1_000].rstrip() + " ..."
        key = line.casefold()
        if key in seen:
            continue
        seen.add(key)
        lines.append(line)
    cleaned = "\n".join(lines)
    if len(cleaned) > BRIGHTDATA_LENS_URL_MAX:
        cleaned = cleaned[:BRIGHTDATA_LENS_URL_MAX]
    return cleaned.strip()


class _QuietStaticHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def _start_image_server(directory: Path):
    handler = partial(_QuietStaticHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, int(server.server_address[1])


def _terminate_process(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _start_cloudflared_tunnel(local_url: str):
    executable = shutil.which("cloudflared")
    if not executable:
        raise BrightDataImageSearchError(
            "cloudflared is not installed. Install it with "
            "`brew install cloudflared` (macOS) or see "
            "https://developers.cloudflare.com/cloudflare-one/connections/"
            "connect-networks/downloads/ and retry."
        )
    log_handle = tempfile.NamedTemporaryFile(
        prefix="brightdata-cloudflared-",
        suffix=".log",
        delete=False,
    )
    log_path = Path(log_handle.name)
    log_handle.close()
    stream = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [executable, "tunnel", "--url", local_url, "--no-autoupdate"],
        stdout=stream,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    deadline = time.monotonic() + BRIGHTDATA_TUNNEL_TIMEOUT
    public_base = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        try:
            log_text = log_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            log_text = ""
        match = _IMAGE_PUBLIC_URL_RE.search(log_text)
        if match:
            public_base = match.group(0).rstrip("/")
            break
        time.sleep(0.2)

    if not public_base:
        tail = ""
        try:
            tail = log_path.read_text(
                encoding="utf-8", errors="ignore"
            )[-1_500:]
        except OSError:
            pass
        _terminate_process(proc)
        stream.close()
        try:
            log_path.unlink()
        except OSError:
            pass
        raise BrightDataImageSearchError(
            "Cloudflare quick tunnel did not provide a public URL. "
            + (f"cloudflared output: {tail}" if tail else "")
        )
    return proc, stream, log_path, public_base


def _copy_image(path: str) -> Path:
    source = Path(str(path or "")).expanduser()
    if not source.is_file():
        raise BrightDataImageSearchError(
            f"Image file not found: {source}"
        )
    suffix = source.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        raise BrightDataImageSearchError(
            "Supported image formats are PNG, JPEG, WebP, and GIF."
        )
    BRIGHTDATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", source.name)
    destination = BRIGHTDATA_IMAGE_DIR / safe_name
    shutil.copyfile(source, destination)
    return destination


def _lens_url(image_public_url: str) -> str:
    return (
        "https://lens.google.com/uploadbyurl?url="
        + quote(image_public_url, safe="")
    )


def brightdata_image_search(
    image_path: str,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Run the local-image -> tunnel -> Google Lens -> Bright Data flow."""
    if on_progress is None:
        on_progress = lambda _text: None

    with _IMAGE_SEARCH_LOCK:
        saved = _copy_image(image_path)
        on_progress(
            f"[brightdata_image_search: copied image to {saved}]"
        )
        server = None
        proc = None
        stream = None
        log_path = None
        try:
            server, port = _start_image_server(BRIGHTDATA_IMAGE_DIR)
            local_url = (
                f"http://127.0.0.1:{port}/{quote(saved.name, safe='')}"
            )
            on_progress(
                "[brightdata_image_search: exposing the image through a "
                "temporary Cloudflare tunnel]"
            )
            proc, stream, log_path, public_base = (
                _start_cloudflared_tunnel(local_url)
            )
            image_public_url = (
                f"{public_base}/{quote(saved.name, safe='')}"
            )
            on_progress(
                f"[brightdata_image_search: public image URL: "
                f"{image_public_url}]"
            )
            lens_url = _lens_url(image_public_url)
            on_progress(
                "[brightdata_image_search: fetching Google Lens results "
                "through Bright Data MCP]"
            )
            payload = _fetch_with_brightdata(lens_url)
            cleaned = _clean_lens_content(payload.get("content", ""))
            if not cleaned:
                raise BrightDataImageSearchError(
                    "Bright Data returned a Lens page with no readable "
                    "match text."
                )
            on_progress(
                f"[brightdata_image_search: received {len(cleaned):,} "
                "characters of Lens result text]"
            )
            return {
                "image_path": str(saved),
                "image_public_url": image_public_url,
                "lens_url": lens_url,
                "lens_title": str(payload.get("title") or "").strip(),
                "lens_content": cleaned,
            }
        finally:
            _terminate_process(proc)
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            if log_path is not None:
                try:
                    log_path.unlink()
                except OSError:
                    pass
            if server is not None:
                server.shutdown()
                server.server_close()


def brightdata_image_answer_prompt(
    lens_content: str, question: str
) -> str:
    context = str(lens_content or "").strip()
    if len(context) > BRIGHTDATA_CONTEXT_CHARS:
        context = context[:BRIGHTDATA_CONTEXT_CHARS]
    return BRIGHTDATA_IMAGE_ANSWER_PROMPT.format(
        context=context or "(no readable Lens results)",
        question=question,
    )
