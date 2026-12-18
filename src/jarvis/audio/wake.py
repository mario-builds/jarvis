"""Hands-free wake-word detection for Jarvis ("Hey Jarvis").

Provides two complementary wake engines:
- ``OpenWakeWordDetector``: always-on local ONNX wake-word detector (~$0 cloud
  cost while in standby) wrapping optional ``openwakeword`` + ``onnxruntime``.
  Buffers arbitrary 16 kHz mono s16le PCM chunks into 80 ms (1280-sample)
  frames, runs inference off the asyncio loop via ``asyncio.to_thread``, applies
  cooldown debouncing, and maintains a bounded circular preroll ring buffer.
- ``TranscriptWakeMatcher``: zero-dependency regex/text wake-phrase & sleep-phrase
  matcher working with any wake phrase on top of ``StreamingSTT`` transcripts.
"""

from __future__ import annotations

import asyncio
import ctypes
import gc
import importlib
import importlib.util
import inspect
import logging
import os
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from jarvis.audio.capture import BYTES_PER_SAMPLE, DEFAULT_SAMPLE_RATE
from jarvis.config import JarvisConfig
from jarvis.protocol import ProtocolModel

logger = logging.getLogger(__name__)

DEFAULT_WAKE_PHRASE: str = "hey jarvis"
DEFAULT_WAKE_SENSITIVITY: float = 0.5
DEFAULT_WAKE_COOLDOWN_S: float = 1.5
DEFAULT_PREROLL_SECONDS: float = 1.5
DEFAULT_RESET_INTERVAL_S: float = 300.0  # 5 min quiet-standby buffer hygiene
DEFAULT_QUIET_RESET_THRESHOLD: float = 0.1
DEFAULT_RAW_BUFFER_MAXLEN: int = 4096  # >2.3x the 1760-sample 80ms melspec window

OPENWAKEWORD_FRAME_SAMPLES: int = 1280  # 80 ms @ 16 kHz
OPENWAKEWORD_FRAME_BYTES: int = OPENWAKEWORD_FRAME_SAMPLES * BYTES_PER_SAMPLE  # 2560 bytes

DEFAULT_OPENWAKEWORD_MODELS_DIR: Path = (
    Path.home() / ".local" / "share" / "jarvis" / "models" / "openwakeword"
)

# Normalized wake phrase -> built-in openWakeWord model key
BUILTIN_WAKE_MODELS: dict[str, str] = {
    "hey jarvis": "hey_jarvis",
    "alexa": "alexa",
    "hey mycroft": "hey_mycroft",
    "hey rhasspy": "hey_rhasspy",
    "timer": "timer",
    "weather": "weather",
}

# Common STT phonetic / spelling variants for the default "Jarvis" name
_JARVIS_NAME_VARIANTS: tuple[str, ...] = (
    "jarvis",
    "jarvus",
    "jarves",
    "jarvas",
    "jervis",
)

_WAKE_PREFIXES: tuple[str, ...] = (
    "hey",
    "ok",
    "okay",
    "hi",
    "hello",
    "yo",
)


class WakeWordEvent(ProtocolModel):
    """Emitted when a local wake-word model or transcript matcher detects activation."""

    keyword: str
    score: float = Field(default=1.0, ge=0.0)
    engine: Literal["openwakeword", "transcript"] = "openwakeword"
    timestamp: float = Field(default_factory=time.time)
    trailing_text: str = ""


class OpenWakeWordSetupError(RuntimeError):
    """Raised when ``openwakeword`` or its ONNX runtime/models are unavailable."""


def normalize_wake_phrase(phrase: str) -> str:
    """Normalize a wake phrase for matching and model-name lookup."""
    cleaned = phrase.strip().lower().replace("_", " ").replace("-", " ")
    cleaned = re.sub(r"[^\w\s]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def resolve_openwakeword_models_dir(model_dir: str | Path | None = None) -> Path:
    """Resolve the local openWakeWord custom/cached models directory."""
    if model_dir is not None:
        return Path(model_dir).expanduser()
    env_dir = os.environ.get("JARVIS_OPENWAKEWORD_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return DEFAULT_OPENWAKEWORD_MODELS_DIR


def _has_module(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    return importlib.util.find_spec(name) is not None


def is_openwakeword_available() -> bool:
    """Return True if ``openwakeword`` (and an inference runtime) can be loaded."""
    if not _has_module("openwakeword"):
        return False
    # If openwakeword is stubbed directly in sys.modules (e.g. unit tests), accept it.
    if "openwakeword" in sys.modules and getattr(sys.modules["openwakeword"], "__file__", None) is None:
        return True
    return (
        _has_module("onnxruntime")
        or _has_module("tflite_runtime")
        or _has_module("ai_edge_litert")
    )


def find_openwakeword_model(
    phrase: str,
    *,
    model_dir: str | Path | None = None,
) -> Path | str | None:
    """Resolve a wake phrase to a custom ``.onnx`` path or built-in model name.

    Precedence:
    1. Direct existing ``.onnx`` file path passed as ``phrase``.
    2. Custom ``.onnx`` file in ``model_dir`` matching ``<slug>*.onnx``.
    3. Built-in openWakeWord model key (e.g. ``"hey jarvis" -> "hey_jarvis"``).
    """
    raw = phrase.strip()
    if raw.lower().endswith(".onnx"):
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate
        return None

    normalized = normalize_wake_phrase(raw)
    if not normalized:
        return None

    slug = BUILTIN_WAKE_MODELS.get(normalized, normalized.replace(" ", "_"))
    models_root = resolve_openwakeword_models_dir(model_dir)
    if models_root.is_dir():
        exact = models_root / f"{slug}.onnx"
        if exact.is_file():
            return exact
        matches = sorted(models_root.glob(f"{slug}*.onnx"))
        if matches:
            return matches[0]

    if normalized in BUILTIN_WAKE_MODELS:
        return BUILTIN_WAKE_MODELS[normalized]
    return None


def supports_phrase(
    phrase: str,
    *,
    model_dir: str | Path | None = None,
) -> bool:
    """Return True if ``OpenWakeWordDetector`` supports ``phrase``."""
    return find_openwakeword_model(phrase, model_dir=model_dir) is not None


def is_openwakeword_model_downloaded(
    phrase: str = DEFAULT_WAKE_PHRASE,
    *,
    model_dir: str | Path | None = None,
    inference_framework: str = "onnx",
) -> bool:
    """Return True if the ONNX/TFLite model file for ``phrase`` is present on disk."""
    resolved = find_openwakeword_model(phrase, model_dir=model_dir)
    if resolved is None:
        return False
    if isinstance(resolved, Path):
        return resolved.is_file()

    # Check openwakeword package's built-in pretrained model directory
    try:
        oww_mod = importlib.import_module("openwakeword")
        get_paths = getattr(oww_mod, "get_pretrained_model_paths", None)
        if callable(get_paths):
            for candidate in get_paths(inference_framework):
                if resolved in Path(str(candidate)).name and Path(str(candidate)).is_file():
                    return True
    except Exception:
        pass
    return False


def _openwakeword_install_hint(model_dir: Path) -> str:
    return (
        "Local zero-cost wake-word detection requires 'openwakeword' + 'onnxruntime'.\n"
        "Install with:\n"
        "  uv sync --extra wake   (or: uv pip install openwakeword onnxruntime)\n"
        "Then download the lightweight 'hey_jarvis' ONNX model:\n"
        "  uv run jarvis wake-setup\n"
        f"(Custom .onnx models are also discovered in {model_dir})"
    )


def ensure_openwakeword_models(
    model_names: Sequence[str] = ("hey_jarvis",),
    *,
    model_dir: str | Path | None = None,
) -> list[Path]:
    """Download lightweight openWakeWord ONNX models on demand and return their paths."""
    target_dir = resolve_openwakeword_models_dir(model_dir)
    try:
        oww_utils = importlib.import_module("openwakeword.utils")
    except ImportError as exc:
        raise OpenWakeWordSetupError(_openwakeword_install_hint(target_dir)) from exc

    download_fn = getattr(oww_utils, "download_models", None)
    if download_fn is None:
        raise OpenWakeWordSetupError(
            "Installed 'openwakeword.utils' does not expose 'download_models'."
        )

    normalized_names: list[str] = []
    for name in model_names:
        norm = normalize_wake_phrase(name)
        normalized_names.append(BUILTIN_WAKE_MODELS.get(norm, norm.replace(" ", "_")))

    target_dir.mkdir(parents=True, exist_ok=True)
    sig = inspect.signature(download_fn)
    kwargs: dict[str, Any] = {}
    if "model_names" in sig.parameters:
        kwargs["model_names"] = normalized_names
    if "target_directory" in sig.parameters:
        kwargs["target_directory"] = str(target_dir)

    if kwargs:
        download_fn(**kwargs)
    else:
        download_fn(normalized_names)

    found: list[Path] = []
    for key in normalized_names:
        matches = sorted(target_dir.glob(f"{key}*.onnx"))
        if matches:
            found.append(matches[0])
            continue
        # Fallback: check openwakeword package built-in model registry
        try:
            oww_mod = importlib.import_module("openwakeword")
            registry = getattr(oww_mod, "MODELS", None) or {}
            entry = registry.get(key)
            if isinstance(entry, dict) and entry.get("model_path"):
                pkg_path = Path(str(entry["model_path"]))
                if pkg_path.is_file():
                    found.append(pkg_path)
        except Exception:
            pass
    return found


def _try_malloc_trim() -> None:
    """Best-effort return freed glibc heap arenas to the OS on Linux."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


class OpenWakeWordDetector:
    """Always-on local wake-word detector backed by ``openwakeword`` (ONNX).

    Accepts arbitrary 16 kHz mono s16le PCM chunks (e.g. 20 ms = 640 bytes from
    ``MicStream``), accumulates 80 ms (1280-sample = 2560-byte) frames, executes
    all ``openwakeword`` ``predict()`` and ``reset()`` calls strictly serialized
    on a dedicated single-worker ``ThreadPoolExecutor(max_workers=1)`` (avoiding
    multi-thread ``list_dealloc`` / OpenBLAS / glibc arena bloat), performs
    periodic quiet-standby buffer hygiene, enforces cooldown debouncing, and
    maintains a bounded circular preroll PCM buffer.
    """

    def __init__(
        self,
        phrase: str = DEFAULT_WAKE_PHRASE,
        *,
        sensitivity: float = DEFAULT_WAKE_SENSITIVITY,
        cooldown_s: float = DEFAULT_WAKE_COOLDOWN_S,
        preroll_seconds: float = DEFAULT_PREROLL_SECONDS,
        reset_interval_s: float = DEFAULT_RESET_INTERVAL_S,
        quiet_reset_threshold: float = DEFAULT_QUIET_RESET_THRESHOLD,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        model_dir: str | Path | None = None,
        inference_framework: str = "onnx",
        auto_download: bool = False,
        model: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0.0 <= sensitivity <= 1.0:
            raise ValueError("sensitivity must be in [0.0, 1.0]")
        if cooldown_s < 0.0:
            raise ValueError("cooldown_s must be >= 0")
        if preroll_seconds < 0.0:
            raise ValueError("preroll_seconds must be >= 0")
        if reset_interval_s < 0.0:
            raise ValueError("reset_interval_s must be >= 0")
        if not 0.0 <= quiet_reset_threshold <= 1.0:
            raise ValueError("quiet_reset_threshold must be in [0.0, 1.0]")
        if sample_rate != DEFAULT_SAMPLE_RATE:
            raise ValueError(
                f"OpenWakeWordDetector requires 16000 Hz PCM, got {sample_rate} Hz"
            )

        self.phrase: str = phrase
        self.normalized_phrase: str = normalize_wake_phrase(phrase)
        self.sensitivity: float = sensitivity
        self.cooldown_s: float = cooldown_s
        self.preroll_seconds: float = preroll_seconds
        self.reset_interval_s: float = reset_interval_s
        self.quiet_reset_threshold: float = quiet_reset_threshold
        self.sample_rate: int = sample_rate
        self.model_dir: Path = resolve_openwakeword_models_dir(model_dir)
        self.inference_framework: str = inference_framework
        self.auto_download: bool = auto_download

        self._clock = clock
        self._injected_model = model
        self._model: Any | None = model
        self._model_lock: threading.Lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None

        self._frame_buf: bytearray = bytearray()
        self._max_preroll_bytes: int = int(
            sample_rate * BYTES_PER_SAMPLE * preroll_seconds
        )
        # Align preroll capacity to sample width
        self._max_preroll_bytes -= self._max_preroll_bytes % BYTES_PER_SAMPLE
        self._max_frame_buf_bytes: int = max(
            OPENWAKEWORD_FRAME_BYTES * 8,
            self._max_preroll_bytes,
        )
        self._preroll_chunks: deque[bytes] = deque()
        self._preroll_len: int = 0

        self._last_trigger_at: float | None = None
        self._last_score: float = 0.0
        self._last_reset_at: float = self._clock()
        self._reset_count: int = 0
        self._load_lock: asyncio.Lock = asyncio.Lock()

        if self._model is not None:
            self._bound_model_buffers(self._model)

    @staticmethod
    def is_openwakeword_available() -> bool:
        return is_openwakeword_available()

    @staticmethod
    def supports_phrase(
        phrase: str,
        *,
        model_dir: str | Path | None = None,
    ) -> bool:
        return supports_phrase(phrase, model_dir=model_dir)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def last_score(self) -> float:
        return self._last_score

    @property
    def preroll_bytes(self) -> int:
        return self._preroll_len

    @property
    def reset_count(self) -> int:
        """Number of quiet-standby periodic resets performed."""
        return self._reset_count

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="oww",
            )
        return self._executor

    @staticmethod
    def _bound_model_buffers(model: Any) -> None:
        """Shrink openWakeWord's 160,000-int ``raw_data_buffer`` to 4,096 ints.

        ``AudioFeatures._streaming_melspectrogram`` allocates ``list(raw_data_buffer)``
        every 80 ms (~12.5 Hz) only to read the last ``1280 + 480 = 1760`` samples.
        Capping ``raw_data_buffer`` at 4,096 samples eliminates ~40x per-frame
        Python list allocation/deallocation churn (~57 GB/hr) with zero effect on
        80 ms wake-word feature extraction.
        """
        preprocessor = getattr(model, "preprocessor", None)
        if preprocessor is None:
            return
        raw_buf = getattr(preprocessor, "raw_data_buffer", None)
        if isinstance(raw_buf, deque) and (
            raw_buf.maxlen is None or raw_buf.maxlen > DEFAULT_RAW_BUFFER_MAXLEN
        ):
            tail = list(raw_buf)[-DEFAULT_RAW_BUFFER_MAXLEN:]
            preprocessor.raw_data_buffer = deque(tail, maxlen=DEFAULT_RAW_BUFFER_MAXLEN)

    def _reset_model_sync(self) -> None:
        with self._model_lock:
            if self._model is None:
                return
            reset_fn = getattr(self._model, "reset", None)
            if callable(reset_fn):
                reset_fn()
            self._bound_model_buffers(self._model)
            # Verify prediction_buffer entries stay cleanly bounded/empty
            pred_buf = getattr(self._model, "prediction_buffer", None)
            if isinstance(pred_buf, dict):
                for buf in pred_buf.values():
                    if isinstance(buf, deque):
                        buf.clear()
                    elif isinstance(buf, list):
                        buf.clear()

    def _load_model_sync(self) -> Any:
        if self._injected_model is not None:
            self._bound_model_buffers(self._injected_model)
            return self._injected_model

        try:
            oww_model_mod = importlib.import_module("openwakeword.model")
        except ImportError as exc:
            raise OpenWakeWordSetupError(
                _openwakeword_install_hint(self.model_dir)
            ) from exc

        resolved = find_openwakeword_model(self.phrase, model_dir=self.model_dir)
        if resolved is None:
            raise OpenWakeWordSetupError(
                f"Wake phrase {self.phrase!r} has no built-in openWakeWord model and "
                f"no matching .onnx file in {self.model_dir}."
            )

        if isinstance(resolved, str):
            if not is_openwakeword_model_downloaded(
                self.phrase,
                model_dir=self.model_dir,
                inference_framework=self.inference_framework,
            ):
                if self.auto_download:
                    downloaded = ensure_openwakeword_models((resolved,), model_dir=self.model_dir)
                    if downloaded:
                        resolved = downloaded[0]
                else:
                    raise OpenWakeWordSetupError(
                        f"openWakeWord model {resolved!r} is not downloaded yet.\n"
                        f"{_openwakeword_install_hint(self.model_dir)}"
                    )

        model_cls = getattr(oww_model_mod, "Model")
        sig = inspect.signature(model_cls)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        init_kwargs: dict[str, Any] = {}
        if "wakeword_models" in sig.parameters or has_var_kw:
            init_kwargs["wakeword_models"] = [str(resolved)]
        elif "wakeword_model_paths" in sig.parameters:
            init_kwargs["wakeword_model_paths"] = [str(resolved)]

        if "inference_framework" in sig.parameters or has_var_kw:
            init_kwargs["inference_framework"] = self.inference_framework

        # Pass feature-extraction ONNX models from model_dir when present so
        # AudioFeatures does not look in site-packages resources/models/.
        melspec = self.model_dir / "melspectrogram.onnx"
        embedding = self.model_dir / "embedding_model.onnx"
        if melspec.is_file() and ("melspec_model_path" in sig.parameters or has_var_kw):
            init_kwargs["melspec_model_path"] = str(melspec)
        if embedding.is_file() and ("embedding_model_path" in sig.parameters or has_var_kw):
            init_kwargs["embedding_model_path"] = str(embedding)

        model = model_cls(**init_kwargs)
        self._bound_model_buffers(model)
        return model

    async def start(self) -> None:
        """Load the openWakeWord model on the dedicated single worker thread."""
        executor = self._ensure_executor()
        if self._model is not None:
            return
        async with self._load_lock:
            if self._model is None:
                loop = asyncio.get_running_loop()
                self._model = await loop.run_in_executor(executor, self._load_model_sync)
                self._last_reset_at = self._clock()

    async def stop(self) -> None:
        """Reset buffers/model cleanly and shut down the dedicated worker thread."""
        self._frame_buf = bytearray()
        self._preroll_chunks.clear()
        self._preroll_len = 0
        self._last_trigger_at = None
        self._last_score = 0.0

        executor = self._executor
        self._executor = None
        if executor is not None:
            try:
                if self._model is not None:
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(executor, self._reset_model_sync)
            finally:
                executor.shutdown(wait=True, cancel_futures=False)
        else:
            self._reset_model_sync()

    def _append_preroll(self, pcm: bytes) -> None:
        if self._max_preroll_bytes <= 0 or not pcm:
            return
        if len(pcm) >= self._max_preroll_bytes:
            self._preroll_chunks.clear()
            tail = pcm[-self._max_preroll_bytes :]
            self._preroll_chunks.append(tail)
            self._preroll_len = len(tail)
            return

        self._preroll_chunks.append(pcm)
        self._preroll_len += len(pcm)
        while self._preroll_len > self._max_preroll_bytes and self._preroll_chunks:
            excess = self._preroll_len - self._max_preroll_bytes
            oldest = self._preroll_chunks[0]
            if len(oldest) <= excess:
                self._preroll_chunks.popleft()
                self._preroll_len -= len(oldest)
            else:
                self._preroll_chunks[0] = oldest[excess:]
                self._preroll_len -= excess

    def drain_preroll(self) -> bytes:
        """Return buffered preroll PCM in chronological order and clear the ring."""
        if not self._preroll_chunks:
            return b""
        data = b"".join(self._preroll_chunks)
        self._preroll_chunks.clear()
        self._preroll_len = 0
        return data

    def reset(self) -> None:
        """Clear frame accumulator, preroll ring buffer, cooldown, and model state."""
        self._frame_buf = bytearray()
        self._preroll_chunks.clear()
        self._preroll_len = 0
        self._last_trigger_at = None
        self._last_score = 0.0
        self._last_reset_at = self._clock()
        self._reset_model_sync()

    async def reset_async(self) -> None:
        """Reset buffers and run ``model.reset()`` on the dedicated worker thread."""
        self._frame_buf = bytearray()
        self._preroll_chunks.clear()
        self._preroll_len = 0
        self._last_trigger_at = None
        self._last_score = 0.0
        self._last_reset_at = self._clock()
        if self._executor is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._executor, self._reset_model_sync)
        else:
            self._reset_model_sync()

    def _predict_sync(self, samples: np.ndarray) -> float:
        with self._model_lock:
            assert self._model is not None
            prediction = self._model.predict(samples)
            if isinstance(prediction, dict):
                score = max((float(v) for v in prediction.values()), default=0.0)
            else:
                score = float(prediction)

        # Periodic quiet-standby buffer hygiene (never resets mid-speech / wake)
        if self.reset_interval_s > 0.0 and score < self.quiet_reset_threshold:
            now = self._clock()
            if (now - self._last_reset_at) >= self.reset_interval_s:
                self._reset_model_sync()
                gc.collect()
                _try_malloc_trim()
                self._last_reset_at = now
                self._reset_count += 1
                logger.debug(
                    "OpenWakeWordDetector quiet-standby buffer hygiene reset #%d",
                    self._reset_count,
                )
        return score

    async def process_pcm(
        self,
        pcm: bytes,
        *,
        timestamp: float | None = None,
    ) -> WakeWordEvent | None:
        """Feed raw 16 kHz mono s16le PCM and return a ``WakeWordEvent`` on trigger."""
        if not pcm:
            return None
        if self._model is None:
            await self.start()
        executor = self._ensure_executor()
        loop = asyncio.get_running_loop()

        self._append_preroll(pcm)
        self._frame_buf.extend(pcm)
        if len(self._frame_buf) > self._max_frame_buf_bytes:
            # Keep sample-aligned tail if an unexpectedly huge chunk arrives
            keep = self._max_frame_buf_bytes - (self._max_frame_buf_bytes % BYTES_PER_SAMPLE)
            self._frame_buf = bytearray(self._frame_buf[-keep:])

        triggered: WakeWordEvent | None = None
        while len(self._frame_buf) >= OPENWAKEWORD_FRAME_BYTES:
            frame = bytes(self._frame_buf[:OPENWAKEWORD_FRAME_BYTES])
            del self._frame_buf[:OPENWAKEWORD_FRAME_BYTES]

            samples = np.frombuffer(frame, dtype="<i2").copy()
            score = await loop.run_in_executor(executor, self._predict_sync, samples)
            self._last_score = score

            if score >= self.sensitivity:
                now = self._clock()
                if (
                    self._last_trigger_at is None
                    or (now - self._last_trigger_at) >= self.cooldown_s
                ):
                    self._last_trigger_at = now
                    triggered = WakeWordEvent(
                        keyword=self.phrase,
                        score=min(max(score, 0.0), 1.0),
                        engine="openwakeword",
                        timestamp=time.time() if timestamp is None else timestamp,
                    )

        if not self._frame_buf:
            self._frame_buf = bytearray()

        return triggered

    async def __aenter__(self) -> OpenWakeWordDetector:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()


class TranscriptWakeMatcher:
    """Zero-dependency wake-phrase and sleep-phrase matcher for STT transcripts.

    Matches normalized wake phrases (default ``"hey jarvis"`` plus common STT
    variants such as ``"hey, jarvis"``, ``"hey jarvus"``, ``"hey jarves"``,
    ``"ok jarvis"``, and leading ``"jarvis,"``) at the start of an utterance,
    stripping the wake phrase and returning any trailing command verbatim.
    """

    def __init__(
        self,
        wake_phrase: str = DEFAULT_WAKE_PHRASE,
        *,
        extra_aliases: Sequence[str] = (),
        extra_sleep_phrases: Sequence[str] = (),
    ) -> None:
        self.wake_phrase: str = wake_phrase
        self.normalized_phrase: str = normalize_wake_phrase(wake_phrase) or DEFAULT_WAKE_PHRASE
        self._name_tokens = self._extract_assistant_names(self.normalized_phrase)
        self._wake_patterns: list[re.Pattern[str]] = self._compile_wake_patterns(
            self.normalized_phrase,
            extra_aliases=extra_aliases,
        )
        self._sleep_phrases: frozenset[str] = self._build_sleep_phrases(
            self._name_tokens,
            extra_sleep_phrases=extra_sleep_phrases,
        )

    @staticmethod
    def _extract_assistant_names(normalized_phrase: str) -> tuple[str, ...]:
        words = normalized_phrase.split()
        if len(words) >= 2 and words[0] in _WAKE_PREFIXES:
            core = " ".join(words[1:])
        else:
            core = normalized_phrase

        if core == "jarvis":
            return _JARVIS_NAME_VARIANTS
        return (core,) if core else ("jarvis",)

    @classmethod
    def _compile_wake_patterns(
        cls,
        normalized_phrase: str,
        *,
        extra_aliases: Sequence[str] = (),
    ) -> list[re.Pattern[str]]:
        variants: set[str] = {normalized_phrase}
        words = normalized_phrase.split()
        has_prefix = len(words) >= 2 and words[0] in _WAKE_PREFIXES
        names = cls._extract_assistant_names(normalized_phrase)

        if has_prefix:
            for name in names:
                for prefix in _WAKE_PREFIXES:
                    variants.add(f"{prefix} {name}")
                # Allow direct leading address ("Jarvis, open YouTube")
                variants.add(name)
        else:
            for name in names:
                variants.add(name)
                for prefix in _WAKE_PREFIXES:
                    variants.add(f"{prefix} {name}")

        for alias in extra_aliases:
            norm = normalize_wake_phrase(alias)
            if norm:
                variants.add(norm)

        # Match longest variants first so "hey jarvis" consumes the prefix before "jarvis"
        ordered = sorted(variants, key=lambda v: (-len(v.split()), -len(v), v))
        sep = r"[\s,;:\-—–.!?]+"
        patterns: list[re.Pattern[str]] = []
        for variant in ordered:
            tokens = variant.split()
            body = sep.join(re.escape(tok) for tok in tokens)
            regex = rf"^\s*[\s,;:\-—–.!?]*{body}(?=$|[\s,;:\-—–.!?])[\s,;:\-—–.!?]*"
            patterns.append(re.compile(regex, flags=re.IGNORECASE))
        return patterns

    @staticmethod
    def _build_sleep_phrases(
        name_tokens: tuple[str, ...],
        *,
        extra_sleep_phrases: Sequence[str] = (),
    ) -> frozenset[str]:
        phrases: set[str] = {
            "go to sleep",
            "standby",
            "stand by",
            "go to standby",
            "enter standby",
            "thats all",
            "that is all",
        }
        for name in name_tokens:
            phrases.update(
                {
                    f"go to sleep {name}",
                    f"{name} go to sleep",
                    f"sleep {name}",
                    f"{name} sleep",
                    f"goodbye {name}",
                    f"good bye {name}",
                    f"bye {name}",
                    f"bye bye {name}",
                    f"standby {name}",
                    f"{name} standby",
                    f"thats all {name}",
                    f"that is all {name}",
                }
            )
        for extra in extra_sleep_phrases:
            norm = normalize_wake_phrase(extra)
            if norm:
                phrases.add(norm)
        return frozenset(phrases)

    def match(self, text: str) -> tuple[bool, str]:
        """Check if ``text`` starts with the wake phrase.

        Returns ``(matched, trailing_command)`` with the wake phrase stripped and
        leading punctuation/whitespace trimmed from ``trailing_command``.
        """
        if not text or not text.strip():
            return False, ""
        for pattern in self._wake_patterns:
            m = pattern.match(text)
            if m is not None:
                trailing = text[m.end() :].strip()
                return True, trailing
        return False, ""

    def match_event(
        self,
        text: str,
        *,
        timestamp: float | None = None,
    ) -> WakeWordEvent | None:
        """Return a ``WakeWordEvent`` if ``text`` matches the wake phrase."""
        matched, trailing = self.match(text)
        if not matched:
            return None
        return WakeWordEvent(
            keyword=self.wake_phrase,
            score=1.0,
            engine="transcript",
            timestamp=time.time() if timestamp is None else timestamp,
            trailing_text=trailing,
        )

    def is_sleep_phrase(self, text: str) -> bool:
        """Return True if ``text`` is a sleep / standby command."""
        if not text or not text.strip():
            return False
        normalized = normalize_wake_phrase(text)
        if normalized in self._sleep_phrases:
            return True
        # Also allow wake-prefixed sleep commands like "Hey Jarvis, go to sleep"
        matched, trailing = self.match(text)
        if matched and trailing:
            return normalize_wake_phrase(trailing) in self._sleep_phrases
        return False


def create_wake_detector(
    config: JarvisConfig,
    **kwargs: Any,
) -> OpenWakeWordDetector | None:
    """Create a local ``OpenWakeWordDetector`` when configured & available, else ``None``.

    When this factory returns ``None``, the orchestrator uses
    ``TranscriptWakeMatcher`` on the streaming STT transcript instead.
    """
    wake_enabled = bool(getattr(config, "wake_word_enabled", True))
    if not wake_enabled:
        return None

    wake_engine = str(getattr(config, "wake_engine", "auto")).strip().lower()
    wake_word = str(getattr(config, "wake_word", DEFAULT_WAKE_PHRASE))
    sensitivity = float(getattr(config, "wake_sensitivity", DEFAULT_WAKE_SENSITIVITY))
    model_dir = kwargs.get("model_dir")

    if wake_engine == "transcript":
        return None

    if wake_engine not in ("auto", "openwakeword"):
        raise ValueError(f"Unsupported wake_engine: {wake_engine!r}")

    has_injected_model = kwargs.get("model") is not None
    available = has_injected_model or (
        is_openwakeword_available()
        and supports_phrase(wake_word, model_dir=model_dir)
    )
    if available:
        kwargs.setdefault("sensitivity", sensitivity)
        return OpenWakeWordDetector(phrase=wake_word, **kwargs)

    if wake_engine == "openwakeword":
        logger.warning(
            "wake_engine='openwakeword' requested for %r, but openwakeword/model is "
            "unavailable; falling back to transcript wake matching. %s",
            wake_word,
            _openwakeword_install_hint(resolve_openwakeword_models_dir(model_dir)),
        )
    return None
