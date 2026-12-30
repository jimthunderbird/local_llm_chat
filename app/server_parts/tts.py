"""Local text-to-speech cache and synthesis engines."""

from __future__ import annotations

from .core import *
from .core import SCRIPT_DIR

# The news modal's read-aloud button sends one article paragraph at a time to
# /api/tts. The local engine returns a small WAV so playback starts as soon as
# the first paragraph is ready while the browser prefetches the next one.
# research/text_to_speech.txt uses Kokoro; it is used when installed, with the
# operating system's voice as a fast fallback (macOS `say`, Linux espeak).
TTS_CACHE_DIR = SCRIPT_DIR / ".chat" / "tts_cache"

# prompts/electrician_university.prompt task."天南地北话电工".improvement14:
# each Cantonese tutorial records its audio in the prompt's
# tts_voice_recording_cache. The complete recording is stored under the MD5
# of the tutorial text (<md5>.wav), so loading the same tutorial again replays
# that recording without calling the TTS API. Sentence-sized clips in the same
# directory provide the first, streaming playback and the sentence
# highlighting; a finished recording is assembled from them.
TUTORIAL_TTS_CACHE_DIR = Path(
    os.environ.get(
        "TTS_TUTORIAL_CACHE_DIR",
        str(SCRIPT_DIR / ".chat" / "electrician_university" / "tts" / "cache"),
    )
)

TTS_ENGINE = os.environ.get("TTS_ENGINE", "auto").strip().lower()

TTS_PHONON_MODEL = os.environ.get(
    "TTS_PHONON_MODEL", "phonon:latest"
).strip() or "phonon:latest"

TTS_PHONON_VOICE = os.environ.get("TTS_PHONON_VOICE", "Miles").strip() or "Miles"

# prompts/electrician_university.prompt task."天南地北话电工".improvement11:
# legacy local Cantonese speech model. Since improvement12 the Cantonese
# engine uses ElevenLabs exclusively; this value is kept only for older
# tutorial history entries that recorded it as their TTS label.
TTS_CANTONESE_MODEL = os.environ.get(
    "TTS_CANTONESE_MODEL",
    "hf.co/koelony/Qwen3-ASR-1.7B-Cantonese-HK-GGUF:Q6_K_H",
).strip() or "hf.co/koelony/Qwen3-ASR-1.7B-Cantonese-HK-GGUF:Q6_K_H"
# prompts/electrician_university.prompt task."天南地北话电工".improvement12:
# the Cantonese host uses only the ElevenLabs library voice named in the
# prompt. The API key, voice and model live in this JSON config instead of the
# source code; the config is intentionally git-ignored because it holds a key.
TTS_ELEVENLAB_CONFIG = Path(
    os.environ.get(
        "TTS_ELEVENLAB_CONFIG",
        str(
            SCRIPT_DIR
            / ".chat"
            / "electrician_university"
            / "tts"
            / "config.elevenlab.json"
        ),
    )
)
TTS_ELEVENLAB_KEY_NAME = "tts_cantonese"
TTS_ELEVENLAB_API_BASE = (
    os.environ.get("TTS_ELEVENLAB_API_BASE", "https://api.elevenlabs.io").strip()
    or "https://api.elevenlabs.io"
).rstrip("/")
TTS_ELEVENLAB_VOICE = "pyCpQJNpFBywhVAwOzn6"
TTS_ELEVENLAB_MODEL = "eleven_v4"
TTS_CANTONESE_VOICE = (
    os.environ.get("TTS_CANTONESE_VOICE", "Sinji").strip() or "Sinji"
)
# The radio broadcast should sound like a male host. macOS ships only Sinji
# (zh_HK), a female Cantonese voice, so Cantonese spans are pitch-shifted down
# into a male register. English technical terms are read by a male English
# voice so they stay clear instead of being pronounced with Cantonese phonemes.
_CANTONESE_PITCH_ENV = os.environ.get("TTS_CANTONESE_PITCH", "-7").strip()
TTS_CANTONESE_PITCH = (
    _CANTONESE_PITCH_ENV
    if re.fullmatch(r"-?\d{1,2}", _CANTONESE_PITCH_ENV or "")
    else "-7"
)
TTS_CANTONESE_ENGLISH_VOICE = (
    os.environ.get("TTS_CANTONESE_ENGLISH_VOICE", "Daniel").strip()
    or "Daniel"
)
TTS_CANTONESE_JOIN_SILENCE_MS = 70
# prompts/electrician_university.prompt task."天南地北话电工".improvement7:
# the host should be a male broadcaster with a lively, rising-and-falling
# rhythm. Each Cantonese clause gets a small pitch/rate variation and a pause
# proportional to its punctuation, so the delivery sounds like speech rather
# than a flat read-out.
_CANTONESE_PITCH_STEPS = (-1, 1, -2, 0)
_CANTONESE_RATE_STEPS = (0.97, 1.0, 1.04, 0.99)
_CANTONESE_PAUSE_MS = {
    "，": 110,
    ",": 110,
    "、": 90,
    "；": 170,
    ";": 170,
    "：": 140,
    ":": 140,
    "。": 230,
    ".": 230,
    "！": 250,
    "!": 250,
    "？": 240,
    "?": 240,
}
_CANTONESE_PARAGRAPH_PAUSE_MS = 320
# A different voice treatment produces different audio for the same text;
# version the cache so old Sinji recordings or old speech models are not
# replayed after the ElevenLabs switch.
TTS_CANTONESE_CACHE_VERSION = "male-broadcast-v4-elevenlabs-only"

TTS_MAX_CHARS = 12_000

TTS_CACHE_LOCK = threading.Lock()

TTS_KEY_LOCKS: dict[str, threading.Lock] = {}

KOKORO_PIPELINE = None

KOKORO_PIPELINE_LOCK = threading.Lock()

KOKORO_SYNTH_LOCK = threading.Lock()

def _tts_voice(override: str = "") -> str:
    return _clean_voice_name(override) or os.environ.get("TTS_VOICE", "").strip()


def _tts_speed(value=None) -> float:
    """Normalize a playback-speed multiplier for every local TTS engine."""
    try:
        speed = float(value) if value not in (None, "") else 1.0
    except (TypeError, ValueError):
        speed = 1.0
    return min(2.0, max(0.5, speed))


def _tts_gain(value=None) -> float:
    """Normalize a volume multiplier applied after synthesis."""
    try:
        gain = float(value) if value not in (None, "") else 1.0
    except (TypeError, ValueError):
        gain = 1.0
    return min(4.0, max(0.25, gain))


def _tts_engine(override: str = "") -> str:
    """Return the requested TTS engine, with phonon as an opt-in engine."""
    value = str(override or TTS_ENGINE).strip().lower()
    return value or "auto"


def _tts_model(override: str = "") -> str:
    """Return a validated Ollama speech model name."""
    value = str(override or "").strip()
    if value and not re.fullmatch(r"[A-Za-z0-9._:/-]{1,120}", value):
        raise ValueError("Invalid text-to-speech model")
    return value


def _engine_voice(engine: str, voice: str = "") -> str:
    """Resolve a voice name with an engine-appropriate default."""
    value = _tts_voice(voice)
    if value:
        return value
    if engine == "phonon":
        return TTS_PHONON_VOICE
    return os.environ.get("KOKORO_VOICE", "").strip()


def _tts_cache_path(
    text: str,
    voice: str = "",
    speed: float = 1.0,
    gain: float = 1.0,
    engine: str = "",
    model: str = "",
) -> Path:
    engine = _tts_engine(engine)
    voice = _engine_voice(engine, voice)
    model = _tts_model(model)
    version = (
        f"{TTS_CANTONESE_CACHE_VERSION}\0{TTS_CANTONESE_VOICE}\0"
        f"{TTS_CANTONESE_ENGLISH_VOICE}\0{TTS_CANTONESE_PITCH}\0"
        f"{_elevenlabs_config_signature()}\0"
        if engine == "cantonese"
        else ""
    )
    digest = hashlib.sha256(
        f"{version}{engine}\0{model}\0{voice}\0{_tts_speed(speed):.3f}"
        f"\0{_tts_gain(gain):.3f}\0{text}".encode("utf-8")
    ).hexdigest()
    return TTS_CACHE_DIR / f"{digest}.wav"

def _tutorial_tts_cache_path(
    cache_key: str, cache_index: int, engine: str = ""
) -> Path | None:
    """Return the tutorial audio cache path for one sentence clip.

    ``cache_key`` is the MD5 hex digest of the full tutorial text and
    ``cache_index`` is the sentence position. Only the Cantonese tutorial
    uses this cache; every other caller keeps the generic TTS cache.
    """
    if _tts_engine(engine) != "cantonese":
        return None
    key = str(cache_key or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{32}", key):
        return None
    try:
        index = int(cache_index)
    except (TypeError, ValueError):
        return None
    if index < 0:
        return None
    return TUTORIAL_TTS_CACHE_DIR / f"{key}.{index}.wav"


def _tutorial_cache_signature(
    voice: str = "",
    speed: float = 1.0,
    gain: float = 1.0,
    engine: str = "",
    model: str = "",
) -> str:
    """Describe the synthesis settings that produced a cached clip."""
    engine = _tts_engine(engine)
    voice_signature = (
        "\0".join(
            [
                TTS_CANTONESE_VOICE,
                TTS_CANTONESE_ENGLISH_VOICE,
                TTS_CANTONESE_PITCH,
                _elevenlabs_config_signature(),
            ]
        )
        if engine == "cantonese"
        else ""
    )
    return "\0".join(
        [
            TTS_CANTONESE_CACHE_VERSION,
            engine,
            _tts_model(model),
            _engine_voice(engine, voice),
            f"{_tts_speed(speed):.3f}",
            f"{_tts_gain(gain):.3f}",
            voice_signature,
        ]
    )


def _tutorial_cache_matches(cache_path: Path, signature: str) -> bool:
    """Return True when the clip and its settings sidecar still match."""
    meta_path = cache_path.with_suffix(".json")
    try:
        if cache_path.stat().st_size <= 44:
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return str(meta.get("signature") or "") == signature


def _write_tutorial_cache_meta(cache_path: Path, signature: str) -> None:
    """Record the synthesis settings next to a tutorial clip."""
    meta_path = cache_path.with_suffix(".json")
    try:
        meta_path.write_text(
            json.dumps({"signature": signature}) + "\n", encoding="utf-8"
        )
    except OSError:
        pass


def _tutorial_recording_paths(cache_key: str) -> tuple[Path, Path] | None:
    """Return the complete tutorial recording and its metadata paths."""
    key = str(cache_key or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{32}", key):
        return None
    return (
        TUTORIAL_TTS_CACHE_DIR / f"{key}.wav",
        TUTORIAL_TTS_CACHE_DIR / f"{key}.json",
    )


def _tutorial_parts_manifest_path(cache_key: str) -> Path | None:
    """Return the manifest that records how many sentence clips exist."""
    paths = _tutorial_recording_paths(cache_key)
    if paths is None:
        return None
    return paths[1].with_name(paths[1].stem + ".parts.json")


def _read_tutorial_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_tutorial_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    except OSError:
        pass
    finally:
        try:
            temporary.unlink()
        except OSError:
            pass


def _write_tutorial_parts_manifest(
    cache_key: str, total: int, signature: str
) -> None:
    path = _tutorial_parts_manifest_path(cache_key)
    if path is None:
        return
    _write_tutorial_json(path, {"signature": signature, "total": total})


def _assemble_tutorial_recording(
    cache_key: str, total: int, signature: str
) -> bool:
    """Join every sentence clip into <md5>.wav and record its offsets."""
    cache_key = str(cache_key or "").strip().lower()
    paths = _tutorial_recording_paths(cache_key)
    if paths is None or total <= 0:
        return False
    recording_path, meta_path = paths
    parts = [
        TUTORIAL_TTS_CACHE_DIR / f"{cache_key}.{index}.wav"
        for index in range(total)
    ]
    if not all(path.exists() and path.stat().st_size > 44 for path in parts):
        return False
    temporary = recording_path.with_name(
        f".{recording_path.name}.{os.getpid()}.{threading.get_ident()}.tmp.wav"
    )
    try:
        offsets: list[int] = []
        elapsed_ms = 0
        frames: list[bytes] = []
        params = None
        for part in parts:
            with wave.open(str(part), "rb") as wav:
                current = (
                    wav.getnchannels(),
                    wav.getsampwidth(),
                    wav.getframerate(),
                    wav.getcomptype(),
                )
                if params is None:
                    params = current
                elif current != params:
                    return False
                elapsed_ms += int(
                    round(
                        wav.getnframes() * 1000 / (wav.getframerate() or 1)
                    )
                )
                offsets.append(elapsed_ms)
                frames.append(wav.readframes(wav.getnframes()))
        if params is None:
            return False
        with wave.open(str(temporary), "wb") as out:
            out.setnchannels(params[0])
            out.setsampwidth(params[1])
            out.setframerate(params[2])
            for data in frames:
                out.writeframes(data)
        os.replace(temporary, recording_path)
        _write_tutorial_json(
            meta_path,
            {
                "signature": signature,
                "segments": total,
                "offsets": offsets,
            },
        )
        return True
    except (OSError, wave.Error):
        return False
    finally:
        try:
            temporary.unlink()
        except OSError:
            pass


def load_tutorial_recording(
    cache_key: str,
    voice: str = "",
    speed: float = 1.0,
    gain: float = 1.0,
    engine: str = "",
    model: str = "",
) -> tuple[bytes, list[int]] | None:
    """Return the complete cached tutorial WAV and its sentence offsets.

    The recording is named after the MD5 of the tutorial content. Sentence
    clips are joined on demand when a first playback has just finished, so a
    tutorial loaded again plays the single cached recording with zero TTS
    requests. A settings change invalidates the recording through its
    signature instead of replaying stale audio.
    """
    paths = _tutorial_recording_paths(cache_key)
    if paths is None or _tts_engine(engine) != "cantonese":
        return None
    recording_path, meta_path = paths
    signature = _tutorial_cache_signature(voice, speed, gain, engine, model)
    meta = _read_tutorial_json(meta_path)
    if str(meta.get("signature") or "") != signature:
        manifest = _read_tutorial_json(
            _tutorial_parts_manifest_path(cache_key) or meta_path
        )
        try:
            total = int(manifest.get("total") or 0)
        except (TypeError, ValueError):
            total = 0
        if (
            str(manifest.get("signature") or "") != signature
            or not _assemble_tutorial_recording(cache_key, total, signature)
        ):
            return None
        meta = _read_tutorial_json(meta_path)
    if str(meta.get("signature") or "") != signature:
        return None
    try:
        data = recording_path.read_bytes()
    except OSError:
        return None
    if len(data) <= 44:
        return None
    offsets = [
        int(value)
        for value in (meta.get("offsets") or [])
        if isinstance(value, (int, float))
    ]
    return data, offsets


def _tts_key_lock(key: str) -> threading.Lock:
    with TTS_CACHE_LOCK:
        return TTS_KEY_LOCKS.setdefault(key, threading.Lock())

def _synthesize_kokoro(
    text: str, out_path: Path, voice: str = "", speed: float = 1.0
) -> None:
    """Render one paragraph with the local Kokoro pipeline from the research."""
    global KOKORO_PIPELINE
    try:
        import numpy as np  # type: ignore
        from kokoro import KPipeline  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("kokoro is not installed") from exc

    with KOKORO_PIPELINE_LOCK:
        if KOKORO_PIPELINE is None:
            lang_code = os.environ.get("KOKORO_LANG_CODE", "a")
            KOKORO_PIPELINE = KPipeline(lang_code=lang_code)
        pipeline = KOKORO_PIPELINE

    voice = _tts_voice(voice) or os.environ.get("KOKORO_VOICE", "af_heart")
    parts = []
    # The pipeline owns a single model instance; serialize inference when the
    # browser prefetches the next paragraph concurrently.
    with KOKORO_SYNTH_LOCK:
        for _graphemes, _phonemes, audio in pipeline(
            text, voice=voice, speed=_tts_speed(speed)
        ):
            samples = np.asarray(audio, dtype=np.float32).reshape(-1)
            if samples.size:
                parts.append(samples)
    if not parts:
        raise RuntimeError("Kokoro produced no audio")
    samples = np.concatenate(parts) if len(parts) > 1 else parts[0]
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24_000)
        wav.writeframes(pcm.tobytes())

def _repair_wav_sizes(path: Path) -> None:
    """Fix streaming WAV headers whose RIFF/data sizes are all ones.

    Ollama's speech endpoint streams a valid PCM WAV but writes
    ``0xFFFFFFFF`` as the RIFF and data sizes. Browsers and Python's
    ``wave`` module need the real lengths.
    """
    try:
        data = bytearray(path.read_bytes())
    except OSError:
        return
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return
    data[4:8] = (len(data) - 8).to_bytes(4, "little")
    position = 12
    while position + 8 <= len(data):
        chunk_id = bytes(data[position : position + 4])
        size = int.from_bytes(data[position + 4 : position + 8], "little")
        if chunk_id == b"data":
            data[position + 4 : position + 8] = (
                len(data) - (position + 8)
            ).to_bytes(4, "little")
            break
        if size in (0, 0xFFFFFFFF):
            break
        position += 8 + size + (size & 1)
    try:
        path.write_bytes(data)
    except OSError:
        pass


def _apply_wav_speed(path: Path, speed: float = 1.0) -> None:
    """Speed up or slow down a 16-bit PCM WAV in place.

    Ollama's OpenAI-compatible speech endpoint does not accept a ``speed``
    field, so the radio's brisk pace is applied by resampling the returned
    WAV. The pitch follows the speed, which suits the fast news-host voice.
    """
    speed = _tts_speed(speed)
    if abs(speed - 1.0) < 0.01:
        return
    try:
        import numpy as np  # type: ignore
    except Exception:
        return
    try:
        with wave.open(str(path), "rb") as reader:
            params = reader.getparams()
            frames = reader.readframes(reader.getnframes())
    except (OSError, wave.Error):
        return
    if params.sampwidth != 2 or not frames:
        return
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    channels = max(1, int(params.nchannels))
    samples = samples.reshape(-1, channels)
    if len(samples) < 2:
        return
    target_length = max(1, int(round(len(samples) / speed)))
    positions = np.linspace(0, len(samples) - 1, target_length)
    lower = np.floor(positions).astype(np.int64)
    upper = np.minimum(lower + 1, len(samples) - 1)
    fraction = (positions - lower).astype(np.float32).reshape(-1, 1)
    resampled = samples[lower] * (1.0 - fraction) + samples[upper] * fraction
    pcm = np.clip(np.round(resampled), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(pcm.tobytes())


def _synthesize_ollama_speech(
    text: str,
    out_path: Path,
    voice: str = "",
    speed: float = 1.0,
    model: str = "",
) -> None:
    """Render speech through Ollama's OpenAI-compatible speech endpoint."""
    model = _tts_model(model)
    if not model:
        raise RuntimeError("no speech model was configured")
    payload = {
        "model": model,
        "input": text,
        "voice": _tts_voice(voice),
        "response_format": "wav",
    }
    try:
        response = requests.post(
            f"{chat.OLLAMA_HOST}/v1/audio/speech",
            json=payload,
            timeout=(5, 180),
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"could not reach Ollama speech model {model} at "
            f"{chat.OLLAMA_HOST}: {exc}"
        ) from exc
    if response.status_code >= 400:
        detail = " ".join(response.text.split())[:300]
        response.close()
        raise RuntimeError(
            f"{model} returned HTTP {response.status_code}"
            + (f": {detail}" if detail else "")
        )
    content = response.content
    response.close()
    if not content:
        raise RuntimeError(f"{model} produced no audio")
    out_path.write_bytes(content)
    _repair_wav_sizes(out_path)
    _apply_wav_speed(out_path, speed)


# prompts/electrician_university.prompt task."天南地北话电工".improvement12:
# the Cantonese config is re-read when its mtime changes, so the voice can be
# switched without restarting the server.
_ELEVENLAB_CONFIG_LOCK = threading.Lock()
_ELEVENLAB_CONFIG_CACHE: dict = {}


def _elevenlabs_config() -> dict:
    """Load and cache the ElevenLabs config JSON named by the prompt."""
    path = TTS_ELEVENLAB_CONFIG
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return {}
    with _ELEVENLAB_CONFIG_LOCK:
        cached = _ELEVENLAB_CONFIG_CACHE.get("value")
        if (
            isinstance(cached, dict)
            and _ELEVENLAB_CONFIG_CACHE.get("mtime") == mtime
        ):
            return cached
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        _ELEVENLAB_CONFIG_CACHE["mtime"] = mtime
        _ELEVENLAB_CONFIG_CACHE["value"] = data
        return data


def _elevenlabs_config_signature() -> str:
    """Part of the Cantonese cache key; changes when the config changes."""
    try:
        return f"elevenlabs:{TTS_ELEVENLAB_CONFIG.stat().st_mtime_ns}"
    except OSError:
        return "elevenlabs:none"


def _elevenlabs_credentials() -> tuple[str, str, str]:
    """Return the ElevenLabs (api_key, voice_id, model_id) for Cantonese.

    Only the prompt's config file is consulted. Environment variables are not
    used as credential fallbacks, so a stale or wrong ``ELEVENLABS_API_KEY``
    cannot silently replace the configured key.
    """
    config = _elevenlabs_config()
    api_key = str(config.get(TTS_ELEVENLAB_KEY_NAME) or "").strip()
    voice = str(config.get("voice_id") or TTS_ELEVENLAB_VOICE).strip()
    model = str(config.get("model_id") or TTS_ELEVENLAB_MODEL).strip()
    return api_key, voice or TTS_ELEVENLAB_VOICE, model or TTS_ELEVENLAB_MODEL


def _apply_wav_speed_preserving_pitch(
    path: Path, speed: float = 1.0
) -> None:
    """Time-stretch a WAV with ffmpeg's atempo, keeping the voice pitch."""
    speed = _tts_speed(speed)
    if abs(speed - 1.0) < 0.01:
        return
    executable = shutil.which("ffmpeg")
    if not executable:
        _apply_wav_speed(path, speed)
        return
    temp_path = path.with_name(
        f".{path.stem}.{os.getpid()}.{threading.get_ident()}.speed.wav"
    )
    try:
        subprocess.run(
            [
                executable,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-filter:a",
                f"atempo={speed:.4f}",
                str(temp_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        os.replace(temp_path, path)
    except (OSError, subprocess.SubprocessError):
        _apply_wav_speed(path, speed)
    finally:
        try:
            temp_path.unlink()
        except OSError:
            pass


def _synthesize_elevenlabs(
    text: str, out_path: Path, voice: str = "", speed: float = 1.0
) -> None:
    """Render Cantonese speech with the ElevenLabs voice from the config.

    Eleven v4 has no speed setting, so the API returns 24 kHz mono PCM which
    is wrapped in a WAV and time-stretched locally. This is the only Cantonese
    engine: HTTP/API errors are raised to the caller instead of switching to a
    local voice.
    """
    api_key, config_voice, model_id = _elevenlabs_credentials()
    if not api_key:
        raise RuntimeError(f"no ElevenLabs API key in {TTS_ELEVENLAB_CONFIG}")
    voice_id = _tts_voice(voice) or config_voice
    try:
        response = requests.post(
            f"{TTS_ELEVENLAB_API_BASE}/v1/text-to-speech/{voice_id}",
            params={"output_format": "pcm_24000"},
            json={"text": text, "model_id": model_id},
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            },
            timeout=(5, 120),
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"could not reach ElevenLabs: {exc}") from exc
    if response.status_code >= 400:
        detail = " ".join(response.text.split())[:300]
        response.close()
        raise RuntimeError(
            f"ElevenLabs {model_id} returned HTTP {response.status_code}"
            + (f": {detail}" if detail else "")
        )
    pcm = response.content
    response.close()
    if len(pcm) < 2:
        raise RuntimeError("ElevenLabs produced no audio")
    if len(pcm) % 2:
        pcm = pcm[:-1]
    with wave.open(str(out_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24_000)
        wav.writeframes(pcm)
    _apply_wav_speed_preserving_pitch(out_path, speed)


def cantonese_tts_label() -> str:
    """Name the Cantonese engine for the chat status line."""
    _api_key, _voice, model_id = _elevenlabs_credentials()
    return f"ElevenLabs {model_id}"


def _synthesize_phonon(
    text: str, out_path: Path, voice: str = "", speed: float = 1.0
) -> None:
    """Render speech with Ollama's local phonon TTS model."""
    _synthesize_ollama_speech(
        text,
        out_path,
        _engine_voice("phonon", voice),
        speed,
        TTS_PHONON_MODEL,
    )


def _synthesize_macos(
    text: str, out_path: Path, voice: str = "", speed: float = 1.0
) -> None:
    executable = shutil.which("say")
    if not executable:
        raise RuntimeError("macOS 'say' is not available")
    command = [
        executable,
        "-o",
        str(out_path),
        "--file-format=WAVE",
        "--data-format=LEI16@22050",
        "-r",
        str(max(80, round(175 * _tts_speed(speed)))),
    ]
    voice = _tts_voice(voice)
    if voice:
        command.extend(["-v", voice])
    command.append(text)
    subprocess.run(
        command,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=120,
    )

_CANTONESE_LATIN_SPAN = re.compile(
    r"[A-Za-z][A-Za-z0-9'\u2019._-]*(?:[ \t]+[A-Za-z][A-Za-z0-9'\u2019._-]*)*"
)


def _cantonese_voice_runs(text: str) -> list[tuple[str, str]]:
    """Split Cantonese text into Cantonese and embedded English spans."""
    runs: list[tuple[str, str]] = []
    position = 0
    for match in _CANTONESE_LATIN_SPAN.finditer(text):
        if match.start() > position:
            runs.append(("cantonese", text[position : match.start()]))
        runs.append(("english", match.group(0)))
        position = match.end()
    if position < len(text):
        runs.append(("cantonese", text[position:]))
    return [(kind, part) for kind, part in runs if part.strip()]


_CANTONESE_CLAUSE_RE = re.compile(
    r"[^，。！？；：、,.;:!?\n]+[，。！？；：、,.;:!?]*|\n+"
)


def _cantonese_cadence_text(text: str, speed: float = 1.0) -> str:
    """Insert clause-level pitch and rate changes for broadcast rhythm.

    prompts/electrician_university.prompt task."天南地北话电工".improvement7:
    a native male Cantonese voice is not installed, so the host is built from
    the zh_HK voice by lowering its pitch. To keep the delivery from sounding
    flat, consecutive clauses alternate between a few nearby pitches and
    rates, and punctuation produces short silences. macOS ``say`` applies the
    embedded speech commands inline, so this costs only one synthesis call.
    """
    speed = _tts_speed(speed)
    base_pitch = int(TTS_CANTONESE_PITCH)
    pieces: list[str] = []
    clause_index = 0
    for match in _CANTONESE_CLAUSE_RE.finditer(text):
        raw = match.group(0)
        if not raw.strip():
            if "\n" in raw:
                pieces.append(f"[[slnc {_CANTONESE_PARAGRAPH_PAUSE_MS}]]")
            continue
        clause = raw.strip()
        pitch = base_pitch + _CANTONESE_PITCH_STEPS[
            clause_index % len(_CANTONESE_PITCH_STEPS)
        ]
        rate = max(
            80,
            round(
                175
                * speed
                * _CANTONESE_RATE_STEPS[
                    clause_index % len(_CANTONESE_RATE_STEPS)
                ]
            ),
        )
        pieces.append(f"[[pbas {pitch}]][[rate {rate}]]{clause}")
        clause_index += 1
        pause = _CANTONESE_PAUSE_MS.get(clause[-1], 0)
        if pause:
            pieces.append(f"[[slnc {pause}]]")
    return "".join(pieces) or text


def _synthesize_cantonese_macos(
    text: str, out_path: Path, voice: str = "", speed: float = 1.0
) -> None:
    """Read Cantonese in a male register with clear English terms.

    prompts/electrician_university.prompt task."天南地北话电工".improvement:
    macOS ships only Sinji (zh_HK) for Cantonese, so the Cantonese spans are
    pitch-shifted down to a male broadcast register. Embedded English words
    are synthesized separately with a male English voice and spliced back in
    so technical terms are pronounced clearly.
    """
    if not shutil.which("say"):
        raise RuntimeError("macOS 'say' is not available")
    base_voice = _tts_voice(voice) or TTS_CANTONESE_VOICE
    english_voice = TTS_CANTONESE_ENGLISH_VOICE
    cantonese_prefix = f"[[pbas {TTS_CANTONESE_PITCH}]]"
    runs = _cantonese_voice_runs(text) or [("cantonese", text)]
    parts: list[Path] = []
    try:
        for index, (kind, part) in enumerate(runs):
            part_path = out_path.with_name(
                f".{out_path.stem}.{os.getpid()}."
                f"{threading.get_ident()}.{index}.wav"
            )
            if kind == "english":
                try:
                    _synthesize_macos(
                        part, part_path, english_voice, speed
                    )
                except (OSError, subprocess.SubprocessError):
                    _synthesize_macos(
                        cantonese_prefix + part,
                        part_path,
                        base_voice,
                        speed,
                    )
            else:
                cadence_text = _cantonese_cadence_text(part, speed)
                _synthesize_macos(
                    cadence_text, part_path, base_voice, speed
                )
            parts.append(part_path)
        _concat_wavs(parts, out_path, TTS_CANTONESE_JOIN_SILENCE_MS)
    finally:
        for part_path in parts:
            try:
                part_path.unlink()
            except OSError:
                pass


def _concat_wavs(
    paths: list[Path], out_path: Path, gap_ms: int = 0
) -> None:
    """Join WAV files recorded in the same format, with optional silence."""
    if not paths:
        raise RuntimeError("no speech segments were produced")
    with wave.open(str(paths[0]), "rb") as first:
        params = first.getparams()
    gap = b"\x00" * (
        int(params.framerate * max(0, gap_ms) / 1000)
        * max(1, params.nchannels)
        * params.sampwidth
    )
    with wave.open(str(out_path), "wb") as writer:
        writer.setparams(params)
        for index, path in enumerate(paths):
            with wave.open(str(path), "rb") as reader:
                writer.writeframes(
                    reader.readframes(reader.getnframes())
                )
            if gap and index + 1 < len(paths):
                writer.writeframes(gap)


def _synthesize_espeak(
    text: str, out_path: Path, voice: str = "", speed: float = 1.0
) -> None:
    executable = shutil.which("espeak-ng") or shutil.which("espeak")
    if not executable:
        raise RuntimeError("espeak-ng/espeak is not available")
    command = [
        executable,
        "-w",
        str(out_path),
        "-s",
        str(max(80, round(175 * _tts_speed(speed)))),
    ]
    voice = _tts_voice(voice)
    if voice:
        command.extend(["-v", voice])
    command.append(text)
    subprocess.run(
        command,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=120,
    )

def _apply_wav_gain(path: Path, gain: float = 1.0) -> None:
    """Scale a mono/stereo 16-bit WAV in place for a louder voice."""
    gain = _tts_gain(gain)
    if abs(gain - 1.0) < 0.01:
        return
    try:
        import numpy as np  # type: ignore
    except Exception:
        return
    try:
        with wave.open(str(path), "rb") as reader:
            params = reader.getparams()
            frames = reader.readframes(reader.getnframes())
    except (OSError, wave.Error):
        return
    if params.sampwidth != 2 or not frames:
        return
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) * gain
    samples = np.clip(samples, -32768, 32767)
    with wave.open(str(path), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(samples.astype("<i2").tobytes())


def _synthesize_to_file(
    text: str,
    out_path: Path,
    voice: str = "",
    speed: float = 1.0,
    gain: float = 1.0,
    engine: str = "",
    model: str = "",
) -> None:
    engine = _tts_engine(engine)
    errors: list[str] = []

    if engine == "cantonese":
        # prompts/electrician_university.prompt task."天南地北话电工".improvement12:
        # ElevenLabs from the prompt's config is the *only* Cantonese engine.
        # Do not fall back to the local speech model, macOS Sinji or phonon:
        # a missing key or API failure must surface as an error rather than
        # play audio with a different voice.
        try:
            _synthesize_elevenlabs(text, out_path, voice, speed)
            _apply_wav_gain(out_path, gain)
            return
        except Exception as exc:
            errors.append(f"elevenlabs: {exc}")
        raise RuntimeError(
            "Cantonese text-to-speech requires ElevenLabs ("
            + "; ".join(errors)
            + ")"
        )

    if engine in {"auto", "ollama"}:
        if model:
            try:
                _synthesize_ollama_speech(
                    text, out_path, voice, speed, model
                )
                _apply_wav_gain(out_path, gain)
                return
            except Exception as exc:
                errors.append(f"ollama:{model}: {exc}")
                if engine == "ollama":
                    raise RuntimeError("; ".join(errors)) from exc

    if engine == "phonon":
        try:
            _synthesize_phonon(text, out_path, voice, speed)
            _apply_wav_gain(out_path, gain)
            return
        except Exception as exc:
            errors.append(f"phonon: {exc}")
            raise RuntimeError("; ".join(errors)) from exc

    if engine in {"auto", "kokoro"}:
        try:
            _synthesize_kokoro(text, out_path, voice, speed)
            _apply_wav_gain(out_path, gain)
            return
        except Exception as exc:
            errors.append(f"kokoro: {exc}")
            if engine == "kokoro":
                raise RuntimeError("; ".join(errors)) from exc

    if engine in {"auto", "say"}:
        if sys.platform == "darwin" or engine == "say":
            try:
                _synthesize_macos(text, out_path, voice, speed)
                _apply_wav_gain(out_path, gain)
                return
            except Exception as exc:
                errors.append(f"say: {exc}")

    if engine in {"auto", "espeak"}:
        try:
            _synthesize_espeak(text, out_path, voice, speed)
            _apply_wav_gain(out_path, gain)
            return
        except Exception as exc:
            errors.append(f"espeak: {exc}")

    detail = "; ".join(errors) or f"unknown TTS_ENGINE {engine!r}"
    raise RuntimeError(f"No local text-to-speech engine is available ({detail})")

def _prewarm_tts() -> None:
    """Load the local TTS model in the background so the first click is fast."""
    if os.environ.get("TTS_PREWARM", "1").strip() == "0":
        return
    try:
        synthesize_speech("Text to speech is ready.")
    except Exception:
        # TTS is optional; a missing engine must not affect chat startup.
        pass

def _keepalive_watchdog() -> None:
    """Refresh Ollama's keep-alive timer without generating a real answer.

    Ollama evicts a model after ``OLLAMA_KEEP_ALIVE`` without traffic. Any
    request refreshes that timer, so a one-token generation every few minutes
    keeps the resident models warm. Each request uses the same ``num_ctx`` as
    the real calls, so it never triggers a context-size reload.
    """
    while True:
        time.sleep(KEEPALIVE_WATCHDOG_INTERVAL_SECONDS)
        for model_name in chat.RESIDENT_MODELS:
            try:
                response = requests.post(
                    f"{chat.OLLAMA_HOST}/api/generate",
                    json={
                        "model": model_name,
                        "prompt": "",
                        "stream": False,
                        "think": False,
                        "keep_alive": chat.OLLAMA_KEEP_ALIVE,
                        "options": {
                            "num_predict": 1,
                            "num_ctx": chat.ANSWER_NUM_CTX,
                        },
                    },
                    timeout=(2, 60),
                )
                response.close()
            except requests.RequestException:
                # The watchdog is best-effort; a stopped Ollama simply retries.
                pass

def synthesize_speech(
    text: str,
    voice: str = "",
    speed: float = 1.0,
    gain: float = 1.0,
    engine: str = "",
    model: str = "",
    cache_key: str = "",
    cache_index: int = -1,
    cache_total: int = 0,
) -> bytes:
    """Return a cached WAV for one article paragraph, synthesizing if needed."""
    text = " ".join(str(text or "").split())
    if not text:
        raise ValueError("Missing text to read aloud")
    if len(text) > TTS_MAX_CHARS:
        raise ValueError(
            f"That paragraph is too long to read aloud (limit "
            f"{TTS_MAX_CHARS:,} characters)."
        )
    speed = _tts_speed(speed)
    gain = _tts_gain(gain)
    engine = _tts_engine(engine)
    model = _tts_model(model)

    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _tts_cache_path(text, voice, speed, gain, engine, model)
    tutorial_path = _tutorial_tts_cache_path(cache_key, cache_index, engine)
    signature = _tutorial_cache_signature(voice, speed, gain, engine, model)
    if tutorial_path is not None:
        # improvement14: the tutorial audio is keyed by the MD5 of the whole
        # tutorial text. A settings sidecar invalidates it after a voice or
        # speed change instead of replaying stale audio.
        TUTORIAL_TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if _tutorial_cache_matches(tutorial_path, signature):
            try:
                cached = tutorial_path.read_bytes()
                if len(cached) > 44:
                    return cached
            except OSError:
                pass
    with _tts_key_lock(str(tutorial_path or cache_path)):
        if tutorial_path is not None and _tutorial_cache_matches(
            tutorial_path, signature
        ):
            try:
                return tutorial_path.read_bytes()
            except OSError:
                pass
        try:
            cached = cache_path.read_bytes()
            if len(cached) > 44:
                if tutorial_path is not None:
                    try:
                        tutorial_path.write_bytes(cached)
                        _write_tutorial_cache_meta(tutorial_path, signature)
                        if cache_total > 0:
                            _write_tutorial_parts_manifest(
                                cache_key, cache_total, signature
                            )
                            if cache_index == cache_total - 1:
                                _assemble_tutorial_recording(
                                    cache_key, cache_total, signature
                                )
                    except OSError:
                        pass
                return cached
        except OSError:
            pass

        temp_path = cache_path.with_name(
            f".{cache_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.wav"
        )
        try:
            _synthesize_to_file(
                text, temp_path, voice, speed, gain, engine, model
            )
            if not temp_path.exists() or temp_path.stat().st_size <= 44:
                raise RuntimeError("The text-to-speech engine produced no audio")
            os.replace(temp_path, cache_path)
            if tutorial_path is not None:
                try:
                    tutorial_path.write_bytes(cache_path.read_bytes())
                    _write_tutorial_cache_meta(tutorial_path, signature)
                    if cache_total > 0:
                        _write_tutorial_parts_manifest(
                            cache_key, cache_total, signature
                        )
                        if cache_index == cache_total - 1:
                            _assemble_tutorial_recording(
                                cache_key, cache_total, signature
                            )
                except OSError:
                    pass
            return cache_path.read_bytes()
        finally:
            try:
                temp_path.unlink()
            except OSError:
                pass


# Cross-component imports are placed after the definitions so a
# feature module can depend on another feature module safely.
from .config import KEEPALIVE_WATCHDOG_INTERVAL_SECONDS
from .core import _clean_voice_name
