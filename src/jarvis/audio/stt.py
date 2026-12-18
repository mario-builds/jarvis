"""Streaming speech-to-text backends for Jarvis.

Provides:
- ``StreamingSTT``: abstract async streaming STT interface
- ``GeminiLiveSTT``: real-time WebSocket streaming STT via ``google-genai`` Live API
  (``v1beta``, ``gemini-transcribe-live-1``) with proactive pre-10-min rollover
  on silence boundaries and exponential backoff on transient disconnects
- ``SherpaOnnxSTT``: optional local zero-cloud-cost streaming STT wrapping
  ``sherpa_onnx`` (Moonshine / Zipformer) executed on a dedicated worker thread
- ``MockSTT``: programmatic text-injection backend for silent/demo mode and tests
- ``create_stt_backend``: config-driven backend selector
"""

from __future__ import annotations

import abc
import asyncio
import importlib
import importlib.util
import inspect
import logging
import os
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from jarvis.audio.capture import (
    BYTES_PER_SAMPLE,
    DEFAULT_SAMPLE_RATE,
    AdaptiveVAD,
    pcm_rms,
)
from jarvis.config import JarvisConfig
from jarvis.protocol import TranscriptChunk

logger = logging.getLogger(__name__)

DEFAULT_SHERPA_MODELS_DIR: Path = (
    Path.home() / ".local" / "share" / "jarvis" / "models"
)
DEFAULT_MAX_SESSION_SECONDS: float = 540.0  # 9 min proactive rollover (<10 min cap)
DEFAULT_HARD_SESSION_SECONDS: float = 585.0  # 9m45s forced rollover safety net
DEFAULT_SILENCE_RMS_THRESHOLD: float = 0.015
DEFAULT_LIVE_SILENCE_DURATION_MS: int = 350
DEFAULT_LIVE_PREFIX_PADDING_MS: int = 100
DEFAULT_FATAL_INITIAL_BACKOFF_S: float = 15.0
DEFAULT_FATAL_MAX_BACKOFF_S: float = 60.0

_AUTH_STATUS_RE = re.compile(r"\b(?:401|403)\b")
_QUOTA_STATUS_RE = re.compile(r"\b429\b")


def classify_gemini_api_error(exc: BaseException | str) -> tuple[bool, str]:
    """Classify a Gemini API / Live error into ``(is_billing_or_auth, friendly_msg)``.

    Detects:
    - Monthly spending cap / billing exhaustion (``"spending cap"``,
      ``"aistudio.google.com/spend"``, ``"billing"``)
    - Authentication / API key / permission errors (``"api key"``,
      ``"permission_denied"``, HTTP ``401``/``403``)
    - Quota / rate-limit errors (``"quota"``, ``"resource_exhausted"``, HTTP ``429``)

    Returns ``(True, user_friendly_message)`` for billing/quota/auth failures
    that should be surfaced prominently to the user, or ``(False, summary)`` for
    generic transient/network failures.
    """
    raw = str(exc).strip() if exc is not None else ""
    low = raw.lower()
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)

    if (
        "spending cap" in low
        or "aistudio.google.com/spend" in low
        or "monthly spending" in low
        or "budget exceeded" in low
        or "billing" in low
    ):
        return (
            True,
            "Gemini spending cap reached — check aistudio.google.com/spend",
        )

    if (
        code in (401, 403)
        or status_code in (401, 403)
        or "api key" in low
        or "api_key" in low
        or "permission_denied" in low
        or "permission denied" in low
        or "unauthenticated" in low
        or "invalid_api_key" in low
        or _AUTH_STATUS_RE.search(low) is not None
    ):
        return (
            True,
            "Gemini API key or permission error — check GEMINI_API_KEY",
        )

    if (
        code == 429
        or status_code == 429
        or "quota" in low
        or "resource_exhausted" in low
        or "resource exhausted" in low
        or "rate limit" in low
        or "rate_limit" in low
        or "too many requests" in low
        or _QUOTA_STATUS_RE.search(low) is not None
    ):
        return (
            True,
            "Gemini API quota or rate limit reached — check aistudio.google.com",
        )

    compact = " ".join(raw.split())
    if len(compact) > 160:
        compact = compact[:157] + "..."
    return (False, f"Gemini API error: {compact}" if compact else "Gemini API error")


class SherpaSetupError(RuntimeError):
    """Raised when ``sherpa`` STT is selected without ``sherpa-onnx`` or models."""


@dataclass(frozen=True)
class SherpaModelSpec:
    """Resolved local ``sherpa-onnx`` model files."""

    kind: Literal["moonshine", "zipformer"]
    model_dir: Path
    files: dict[str, Path]


def resolve_sherpa_models_dir(model_dir: str | Path | None = None) -> Path:
    """Resolve the local Sherpa model root directory from arg or env vars."""
    if model_dir is not None:
        return Path(model_dir).expanduser()
    env_dir = os.environ.get("JARVIS_SHERPA_MODEL_DIR") or os.environ.get(
        "JARVIS_MODELS_DIR"
    )
    if env_dir:
        return Path(env_dir).expanduser()
    return DEFAULT_SHERPA_MODELS_DIR


def _pick_onnx(directory: Path, prefix: str) -> Path | None:
    """Pick a matching ONNX file, preferring int8 quantized models if present."""
    matches = sorted(directory.glob(f"{prefix}*.onnx"))
    if not matches:
        return None
    for candidate in matches:
        if "int8" in candidate.name:
            return candidate
    return matches[0]


def _inspect_model_dir(directory: Path) -> SherpaModelSpec | None:
    tokens = directory / "tokens.txt"
    if not tokens.is_file():
        return None

    # 1. Check Moonshine layout
    moonshine_names = (
        "preprocess.onnx",
        "encode.onnx",
        "uncached_decode.onnx",
        "cached_decode.onnx",
    )
    if all((directory / name).is_file() for name in moonshine_names):
        return SherpaModelSpec(
            kind="moonshine",
            model_dir=directory,
            files={
                "tokens": tokens,
                "preprocessor": directory / "preprocess.onnx",
                "encoder": directory / "encode.onnx",
                "uncached_decoder": directory / "uncached_decode.onnx",
                "cached_decoder": directory / "cached_decode.onnx",
            },
        )

    # 2. Check streaming Zipformer / Transducer layout
    encoder = _pick_onnx(directory, "encoder")
    decoder = _pick_onnx(directory, "decoder")
    joiner = _pick_onnx(directory, "joiner")
    if encoder and decoder and joiner:
        return SherpaModelSpec(
            kind="zipformer",
            model_dir=directory,
            files={
                "tokens": tokens,
                "encoder": encoder,
                "decoder": decoder,
                "joiner": joiner,
            },
        )

    return None


def find_sherpa_model(model_dir: str | Path | None = None) -> SherpaModelSpec | None:
    """Locate a Moonshine or streaming Zipformer model under ``model_dir``."""
    root = resolve_sherpa_models_dir(model_dir)
    if not root.is_dir():
        return None

    direct = _inspect_model_dir(root)
    if direct is not None:
        return direct

    for child in sorted(root.iterdir()):
        if child.is_dir():
            spec = _inspect_model_dir(child)
            if spec is not None:
                return spec

    return None


def is_sherpa_available(model_dir: str | Path | None = None) -> bool:
    """Return True if ``sherpa_onnx`` is importable and a local model exists."""
    if importlib.util.find_spec("sherpa_onnx") is None:
        return False
    return find_sherpa_model(model_dir) is not None


def _sherpa_setup_instructions(model_dir: Path, *, missing_package: bool) -> str:
    header = (
        "Local Sherpa-ONNX STT requires the optional 'sherpa-onnx' Python package."
        if missing_package
        else f"No Moonshine or Zipformer model found under: {model_dir}"
    )
    return (
        f"{header}\n\n"
        "To enable local zero-cloud-cost streaming STT:\n"
        "  1. Install sherpa-onnx:\n"
        "       uv sync --extra local-stt\n"
        "  2. Download a Moonshine (fast CPU) or streaming Zipformer model into:\n"
        f"       mkdir -p {model_dir}\n"
        "     Moonshine tiny English (int8, recommended):\n"
        "       curl -SL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
        "sherpa-onnx-moonshine-tiny-en-int8.tar.bz2 | tar xj -C "
        f"{model_dir}\n"
        "     Or streaming Zipformer English:\n"
        "       curl -SL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
        "sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2 | tar xj -C "
        f"{model_dir}\n"
        "  (Or point JARVIS_SHERPA_MODEL_DIR to an existing model folder.)"
    )


class StreamingSTT(abc.ABC):
    """Abstract async interface for real-time streaming speech-to-text."""

    backend_name: str = "unknown"

    @abc.abstractmethod
    async def start(self) -> None:
        """Initialize resources / open streaming connection."""

    @abc.abstractmethod
    async def feed_pcm(self, pcm: bytes) -> None:
        """Feed raw 16 kHz mono s16le PCM bytes into the recognizer."""

    @abc.abstractmethod
    async def flush(self) -> None:
        """Flush buffered audio / signal utterance boundary."""

    @abc.abstractmethod
    async def stop(self) -> None:
        """Close the recognizer and terminate ``chunks()`` iteration."""

    @abc.abstractmethod
    def chunks(self) -> AsyncIterator[TranscriptChunk]:
        """Yield interim and final ``TranscriptChunk`` objects in real time."""

    async def __aenter__(self) -> StreamingSTT:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()


class GeminiLiveSTT(StreamingSTT):
    """Real-time streaming STT backed by the Gemini Live API (``v1beta``).

    Connects using ``genai.Client(api_key=..., http_options={"api_version": "v1beta"})``
    and ``client.aio.live.connect(model=..., config=types.LiveConnectConfig(response_modalities=["TEXT"]))``,
    streams 16 kHz s16le PCM audio, yields interim and final ``TranscriptChunk``s,
    proactively rolls over sessions before the 10-minute Live API cap on a silence
    boundary, and retries transient disconnects with exponential backoff.
    """

    backend_name: str = "gemini_live"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-transcribe-live-1",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        system_instruction: str | None = None,
        max_session_seconds: float = DEFAULT_MAX_SESSION_SECONDS,
        hard_session_seconds: float = DEFAULT_HARD_SESSION_SECONDS,
        silence_rms_threshold: float = DEFAULT_SILENCE_RMS_THRESHOLD,
        silence_duration_ms: int = DEFAULT_LIVE_SILENCE_DURATION_MS,
        prefix_padding_ms: int = DEFAULT_LIVE_PREFIX_PADDING_MS,
        use_realtime_input_config: bool = True,
        initial_backoff_s: float = 0.5,
        max_backoff_s: float = 30.0,
        fatal_initial_backoff_s: float = DEFAULT_FATAL_INITIAL_BACKOFF_S,
        fatal_max_backoff_s: float = DEFAULT_FATAL_MAX_BACKOFF_S,
        backoff_multiplier: float = 2.0,
        max_reconnect_attempts: int | None = None,
        outbound_queue_maxsize: int = 64,
        rollover_check_interval_s: float = 0.5,
        rollover_drain_timeout_s: float = 0.25,
        on_error: Callable[[str, bool], Any] | None = None,
        client: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_session_seconds <= 0.0:
            raise ValueError("max_session_seconds must be > 0")
        if hard_session_seconds < max_session_seconds:
            raise ValueError("hard_session_seconds must be >= max_session_seconds")
        if silence_duration_ms <= 0:
            raise ValueError("silence_duration_ms must be > 0")
        if prefix_padding_ms < 0:
            raise ValueError("prefix_padding_ms must be >= 0")

        self.api_key = api_key
        self.model = model
        self.sample_rate = sample_rate
        self.system_instruction = system_instruction
        self.max_session_seconds = max_session_seconds
        self.hard_session_seconds = hard_session_seconds
        self.silence_rms_threshold = silence_rms_threshold
        self.silence_duration_ms = silence_duration_ms
        self.prefix_padding_ms = prefix_padding_ms
        self._use_realtime_input_config = use_realtime_input_config
        self.initial_backoff_s = initial_backoff_s
        self.max_backoff_s = max_backoff_s
        self.fatal_initial_backoff_s = fatal_initial_backoff_s
        self.fatal_max_backoff_s = fatal_max_backoff_s
        self.backoff_multiplier = backoff_multiplier
        self.max_reconnect_attempts = max_reconnect_attempts
        self._rollover_check_interval_s = rollover_check_interval_s
        self._rollover_drain_timeout_s = rollover_drain_timeout_s
        self.on_error: Callable[[str, bool], Any] | None = on_error

        self._injected_client = client
        self._client: Any | None = client
        self._clock = clock
        self._sleep = sleep_fn

        self._outbound_queue: asyncio.Queue[tuple[str, bytes | None]] = asyncio.Queue(
            maxsize=outbound_queue_maxsize
        )
        self._transcript_queue: asyncio.Queue[TranscriptChunk | None] = asyncio.Queue()
        self._pending_item: tuple[str, bytes | None] | None = None

        self._running: bool = False
        self._stop_event: asyncio.Event = asyncio.Event()
        self._supervisor_task: asyncio.Task[None] | None = None
        self._connected_event: asyncio.Event = asyncio.Event()
        self._vad_speaking: bool | None = None
        self._session_count: int = 0
        self._reconnect_attempts: int = 0
        self._last_error: str | None = None
        self._last_exception: Exception | None = None
        self._turn_buffer: list[str] = []
        self._audio_sent_since_flush: bool = False

    @classmethod
    def from_config(cls, config: JarvisConfig, **kwargs: Any) -> GeminiLiveSTT:
        """Construct ``GeminiLiveSTT`` from a ``JarvisConfig`` instance."""
        kwargs.setdefault("api_key", config.gemini_api_key)
        kwargs.setdefault("model", config.transcribe_model)
        return cls(**kwargs)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def session_count(self) -> int:
        """Total number of Live API sessions opened (increments on each rollover)."""
        return self._session_count

    @property
    def reconnect_attempts(self) -> int:
        """Number of transient disconnect retries performed."""
        return self._reconnect_attempts

    @property
    def last_error(self) -> str | None:
        """Most recent user-facing error message (cleared on ``start()``)."""
        return self._last_error

    @property
    def last_exception(self) -> Exception | None:
        """Most recent raw exception encountered by the supervisor."""
        return self._last_exception

    async def _notify_error(self, message: str, is_billing_or_auth: bool) -> None:
        cb = self.on_error
        if cb is None:
            return
        try:
            result = cb(message, is_billing_or_auth)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.debug("GeminiLiveSTT on_error callback raised", exc_info=True)

    def notify_vad(self, speaking: bool) -> None:
        """Optional hook for external ``AdaptiveVAD`` to guide silence rollover."""
        self._vad_speaking = speaking

    async def wait_connected(self, timeout: float | None = None) -> bool:
        """Wait until at least one Live session is active."""
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=timeout)
            return True
        except TimeoutError:
            return False

    def _build_client(self) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        if not self.api_key or not self.api_key.strip():
            raise ValueError(
                "GEMINI_API_KEY is required for GeminiLiveSTT. "
                "Set GEMINI_API_KEY or switch stt_backend to 'sherpa' or 'mock'."
            )
        from google import genai

        return genai.Client(
            api_key=self.api_key,
            http_options={"api_version": "v1beta"},
        )

    def _build_live_config(self) -> Any:
        from google.genai import types

        cfg_kwargs: dict[str, Any] = {"response_modalities": ["TEXT"]}
        if self.system_instruction:
            cfg_kwargs["system_instruction"] = self.system_instruction
        if self._use_realtime_input_config:
            cfg_kwargs["realtime_input_config"] = types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
                    end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                    prefix_padding_ms=self.prefix_padding_ms,
                    silence_duration_ms=self.silence_duration_ms,
                )
            )
        return types.LiveConnectConfig(**cfg_kwargs)

    @staticmethod
    def _is_invalid_setup_error(exc: Exception) -> bool:
        """Return True if the server rejected Live setup (e.g. WebSocket 1007)."""
        code = getattr(exc, "code", None)
        if code == 1007:
            return True
        text = str(exc).lower()
        return (
            "1007" in text
            or "invalid argument" in text
            or "realtime_input_config" in text
            or "realtimeinputconfig" in text
            or "automatic_activity_detection" in text
        )

    @staticmethod
    def _is_expected_shutdown_error(exc: BaseException) -> bool:
        """Return True for expected WebSocket/Live close errors during shutdown."""
        if isinstance(exc, (ConnectionError, EOFError, OSError)):
            return True
        code = getattr(exc, "code", None)
        if code in (1000, 1001, 1005, 1006, 1011):
            return True
        cls_name = type(exc).__name__
        if "ConnectionClosed" in cls_name:
            return True
        return False

    async def start(self) -> None:
        if self._running:
            return
        self._client = self._build_client()
        self._transcript_queue = asyncio.Queue()
        self._outbound_queue = asyncio.Queue(maxsize=self._outbound_queue.maxsize)
        self._pending_item = None
        self._turn_buffer.clear()
        self._audio_sent_since_flush = False
        self._last_error = None
        self._last_exception = None
        self._stop_event.clear()
        self._running = True
        self._connected_event.clear()
        self._supervisor_task = asyncio.create_task(
            self._session_supervisor(), name="gemini-live-stt-supervisor"
        )

    async def feed_pcm(self, pcm: bytes) -> None:
        if not self._running or not pcm:
            return
        item = ("pcm", pcm)
        if self._outbound_queue.full():
            try:
                self._outbound_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        await self._outbound_queue.put(item)

    async def flush(self) -> None:
        if not self._running:
            return
        if self._outbound_queue.full():
            try:
                self._outbound_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        await self._outbound_queue.put(("flush", None))

    async def stop(self) -> None:
        if not self._running and self._supervisor_task is None:
            return
        self._running = False
        self._stop_event.set()
        task = self._supervisor_task
        self._supervisor_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                if not self._is_expected_shutdown_error(exc):
                    logger.debug(
                        "Ignoring error while stopping GeminiLiveSTT supervisor: %s",
                        exc,
                    )
        self._connected_event.clear()
        await self._transcript_queue.put(None)

    async def chunks(self) -> AsyncIterator[TranscriptChunk]:
        while True:
            chunk = await self._transcript_queue.get()
            if chunk is None:
                break
            yield chunk

    def _is_silent_for_rollover(self, pcm: bytes | None) -> bool:
        if self._vad_speaking is not None:
            return not self._vad_speaking
        if pcm is None:
            return True
        return pcm_rms(pcm) < self.silence_rms_threshold

    def _should_rollover(self, session_started_at: float, pcm: bytes | None) -> bool:
        elapsed = self._clock() - session_started_at
        if elapsed >= self.hard_session_seconds:
            return True
        if elapsed >= self.max_session_seconds and self._is_silent_for_rollover(pcm):
            return True
        return False

    async def _session_supervisor(self) -> None:
        backoff_attempt = 0

        while self._running:
            assert self._client is not None
            live_config = self._build_live_config()
            rollover_event = asyncio.Event()
            received_any_message = False
            try:
                async with self._client.aio.live.connect(
                    model=self.model,
                    config=live_config,
                ) as session:
                    self._session_count += 1
                    session_started_at = self._clock()
                    self._turn_buffer.clear()
                    self._audio_sent_since_flush = False
                    self._connected_event.set()
                    backoff_attempt = 0

                    logger.debug(
                        "GeminiLiveSTT session #%d connected (model=%s, vad_silence_ms=%s)",
                        self._session_count,
                        self.model,
                        self.silence_duration_ms if self._use_realtime_input_config else "default",
                    )

                    sender_task = asyncio.create_task(
                        self._sender_loop(session, session_started_at, rollover_event),
                        name=f"gemini-live-sender-{self._session_count}",
                    )
                    receiver_task = asyncio.create_task(
                        self._receiver_loop(session, rollover_event),
                        name=f"gemini-live-receiver-{self._session_count}",
                    )

                    try:
                        done, pending = await asyncio.wait(
                            {sender_task, receiver_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )

                        # If sender initiated a clean rollover, briefly let receiver
                        # drain any final transcript before closing the session.
                        if (
                            sender_task in done
                            and receiver_task in pending
                            and rollover_event.is_set()
                            and not sender_task.cancelled()
                            and sender_task.exception() is None
                        ):
                            try:
                                await asyncio.wait_for(
                                    asyncio.shield(receiver_task),
                                    timeout=self._rollover_drain_timeout_s,
                                )
                                pending.discard(receiver_task)
                                done.add(receiver_task)
                            except TimeoutError:
                                pass

                        for task in pending:
                            task.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)

                        # Collect exceptions from all completed tasks first so no
                        # sibling task exception is ever left unretrieved.
                        first_error: BaseException | None = None
                        for task in done:
                            if not task.cancelled():
                                exc = task.exception()
                                if exc is not None:
                                    if first_error is None:
                                        first_error = exc
                                elif task is receiver_task:
                                    received_any_message = bool(task.result())
                        if first_error is not None:
                            raise first_error
                    finally:
                        for task in (sender_task, receiver_task):
                            if not task.done():
                                task.cancel()
                        await asyncio.gather(
                            sender_task,
                            receiver_task,
                            return_exceptions=True,
                        )
                        self._connected_event.clear()

                    if not self._running:
                        break
                    if rollover_event.is_set():
                        logger.info(
                            "GeminiLiveSTT performing clean session rollover after session #%d",
                            self._session_count,
                        )
                        continue

                    # Receiver exited cleanly without explicit rollover while still running.
                    raise ConnectionError("Gemini Live receive stream closed unexpectedly")

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                is_fatal, friendly_msg = classify_gemini_api_error(exc)
                self._last_exception = exc
                self._last_error = friendly_msg
                self._connected_event.clear()
                if not self._running:
                    break
                # If the Live endpoint rejected RealtimeInputConfig (e.g. WS 1007)
                # on initial setup, retry immediately with minimal TEXT config.
                if (
                    not is_fatal
                    and self._use_realtime_input_config
                    and not received_any_message
                    and self._is_invalid_setup_error(exc)
                ):
                    logger.warning(
                        "GeminiLiveSTT server rejected realtime_input_config (%s); "
                        "retrying immediately with default server VAD",
                        exc,
                    )
                    self._use_realtime_input_config = False
                    continue

                await self._notify_error(friendly_msg, is_fatal)

                backoff_attempt += 1
                self._reconnect_attempts += 1
                if (
                    self.max_reconnect_attempts is not None
                    and backoff_attempt > self.max_reconnect_attempts
                ):
                    logger.error(
                        "GeminiLiveSTT exceeded max_reconnect_attempts (%d): %s",
                        self.max_reconnect_attempts,
                        exc,
                    )
                    self._running = False
                    await self._transcript_queue.put(None)
                    return

                if is_fatal:
                    delay = min(
                        self.fatal_max_backoff_s,
                        self.fatal_initial_backoff_s
                        * (self.backoff_multiplier ** (backoff_attempt - 1)),
                    )
                    logger.error(
                        "GeminiLiveSTT billing/quota/auth error (attempt %d, retrying in %.1fs): %s",
                        backoff_attempt,
                        delay,
                        friendly_msg,
                    )
                else:
                    delay = min(
                        self.max_backoff_s,
                        self.initial_backoff_s * (self.backoff_multiplier ** (backoff_attempt - 1)),
                    )
                    logger.warning(
                        "GeminiLiveSTT transient error (attempt %d, retrying in %.2fs): %s",
                        backoff_attempt,
                        delay,
                        exc,
                    )
                await self._sleep(delay)

    async def _sender_loop(
        self,
        session: Any,
        session_started_at: float,
        rollover_event: asyncio.Event,
    ) -> None:
        from google.genai import types

        mime_type = f"audio/pcm;rate={self.sample_rate}"

        try:
            while self._running and not self._stop_event.is_set() and not rollover_event.is_set():
                if self._pending_item is not None:
                    kind, payload = self._pending_item
                    self._pending_item = None
                else:
                    try:
                        kind, payload = await asyncio.wait_for(
                            self._outbound_queue.get(),
                            timeout=self._rollover_check_interval_s,
                        )
                    except TimeoutError:
                        if self._should_rollover(session_started_at, None):
                            rollover_event.set()
                            await self._safe_send_stream_end(session)
                            return
                        continue

                if kind == "pcm" and payload is not None:
                    if self._should_rollover(session_started_at, payload):
                        # Preserve this PCM chunk so the fresh session receives it with zero drop.
                        self._pending_item = (kind, payload)
                        rollover_event.set()
                        await self._safe_send_stream_end(session)
                        return

                    await session.send_realtime_input(
                        audio=types.Blob(data=payload, mime_type=mime_type)
                    )
                    self._audio_sent_since_flush = True
                elif kind == "flush":
                    if self._audio_sent_since_flush:
                        await session.send_realtime_input(audio_stream_end=True)
                        self._audio_sent_since_flush = False
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if (self._stop_event.is_set() or not self._running) and self._is_expected_shutdown_error(exc):
                logger.debug("GeminiLiveSTT sender closed cleanly during shutdown: %s", exc)
                return
            raise

    async def _safe_send_stream_end(self, session: Any) -> None:
        try:
            await session.send_realtime_input(audio_stream_end=True)
            self._audio_sent_since_flush = False
        except Exception:
            logger.debug("Ignoring error sending audio_stream_end during rollover", exc_info=True)

    async def _receiver_loop(
        self,
        session: Any,
        rollover_event: asyncio.Event,
    ) -> bool:
        """Continuously receive across multiple Live turns on one WebSocket.

        ``google-genai``'s ``AsyncSession.receive()`` breaks out of its async
        generator on every ``turn_complete`` so callers can handle one turn at a
        time. Re-entering ``session.receive()`` immediately keeps the same live
        WebSocket open across utterances with zero reconnect delay.
        """
        received_any = False
        try:
            while self._running and not self._stop_event.is_set() and not rollover_event.is_set():
                turn_saw_msg = False
                async for msg in session.receive():
                    turn_saw_msg = True
                    received_any = True
                    if not self._running or self._stop_event.is_set():
                        return received_any
                    if getattr(msg, "go_away", None) is not None:
                        rollover_event.set()
                    for chunk in self._parse_server_message(msg):
                        await self._transcript_queue.put(chunk)
                    if rollover_event.is_set():
                        return received_any
                if not turn_saw_msg:
                    return received_any
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if (self._stop_event.is_set() or not self._running) and self._is_expected_shutdown_error(exc):
                logger.debug("GeminiLiveSTT receiver closed cleanly during shutdown: %s", exc)
                return received_any
            raise
        return received_any

    def _parse_server_message(self, msg: Any) -> list[TranscriptChunk]:
        """Convert a ``LiveServerMessage`` into zero or more ``TranscriptChunk``s."""
        chunks: list[TranscriptChunk] = []
        server_content = getattr(msg, "server_content", None)
        if server_content is None:
            return chunks

        if getattr(server_content, "interrupted", False):
            self._turn_buffer.clear()

        now = time.time()

        # 1. Explicit interim input transcription (google-genai 3.10+)
        interim = getattr(server_content, "interim_input_transcription", None)
        if interim is not None:
            text = (getattr(interim, "text", None) or "").strip()
            if text:
                chunks.append(
                    TranscriptChunk(
                        text=text,
                        is_final=bool(getattr(interim, "finished", False)),
                        timestamp=now,
                        backend=self.backend_name,
                    )
                )

        # 2. Input transcription
        inp = getattr(server_content, "input_transcription", None)
        if inp is not None:
            text = (getattr(inp, "text", None) or "").strip()
            if text:
                finished = getattr(inp, "finished", None)
                chunks.append(
                    TranscriptChunk(
                        text=text,
                        is_final=True if finished is None else bool(finished),
                        timestamp=now,
                        backend=self.backend_name,
                    )
                )

        # 3. Output transcription
        out = getattr(server_content, "output_transcription", None)
        if out is not None:
            text = (getattr(out, "text", None) or "").strip()
            if text:
                finished = getattr(out, "finished", None)
                turn_done = bool(
                    getattr(server_content, "turn_complete", False)
                    or getattr(server_content, "generation_complete", False)
                )
                chunks.append(
                    TranscriptChunk(
                        text=text,
                        is_final=bool(finished) if finished is not None else turn_done,
                        timestamp=now,
                        backend=self.backend_name,
                    )
                )

        # 4. Model turn text parts (primary path for response_modalities=["TEXT"])
        model_turn = getattr(server_content, "model_turn", None)
        new_parts: list[str] = []
        if model_turn is not None:
            for part in getattr(model_turn, "parts", None) or []:
                part_text = getattr(part, "text", None)
                if part_text:
                    new_parts.append(part_text)
        if new_parts:
            self._turn_buffer.extend(new_parts)

        turn_done = bool(
            getattr(server_content, "turn_complete", False)
            or getattr(server_content, "generation_complete", False)
        )
        if turn_done:
            combined = "".join(self._turn_buffer).strip()
            self._turn_buffer.clear()
            if combined:
                chunks.append(
                    TranscriptChunk(
                        text=combined,
                        is_final=True,
                        timestamp=now,
                        backend=self.backend_name,
                    )
                )
        elif new_parts:
            combined = "".join(self._turn_buffer).strip()
            if combined:
                chunks.append(
                    TranscriptChunk(
                        text=combined,
                        is_final=False,
                        timestamp=now,
                        backend=self.backend_name,
                    )
                )

        return chunks


class SherpaOnnxSTT(StreamingSTT):
    """Local zero-cloud-cost streaming STT powered by ``sherpa-onnx``.

    Dynamically imports ``sherpa_onnx`` at start time and loads either a Moonshine
    model or a streaming Zipformer transducer from ``~/.local/share/jarvis/models/``
    (or ``JARVIS_SHERPA_MODEL_DIR``). Runs recognizer initialization and inference
    on a dedicated single-worker thread so the asyncio event loop never blocks.
    """

    backend_name: str = "sherpa"

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        num_threads: int = 2,
        provider: str = "cpu",
        partial_decode_interval_ms: int = 200,
        vad: AdaptiveVAD | None = None,
    ) -> None:
        self.model_dir = resolve_sherpa_models_dir(model_dir)
        self.sample_rate = sample_rate
        self.num_threads = num_threads
        self.provider = provider
        self.partial_decode_interval_ms = partial_decode_interval_ms
        self._vad = vad or AdaptiveVAD()

        self._executor: ThreadPoolExecutor | None = None
        self._queue: asyncio.Queue[TranscriptChunk | None] = asyncio.Queue()
        self._running: bool = False

        # Owned exclusively by the single worker thread once started:
        self._spec: SherpaModelSpec | None = None
        self._recognizer: Any | None = None
        self._stream: Any | None = None
        self._last_partial: str = ""
        self._moonshine_pcm: bytearray = bytearray()
        self._moonshine_bytes_since_decode: int = 0
        self._partial_byte_interval: int = max(
            BYTES_PER_SAMPLE,
            sample_rate * BYTES_PER_SAMPLE * partial_decode_interval_ms // 1000,
        )

    async def start(self) -> None:
        if self._running:
            return
        try:
            sherpa_onnx = importlib.import_module("sherpa_onnx")
        except ImportError as exc:
            raise SherpaSetupError(
                _sherpa_setup_instructions(self.model_dir, missing_package=True)
            ) from exc

        spec = find_sherpa_model(self.model_dir)
        if spec is None:
            raise SherpaSetupError(
                _sherpa_setup_instructions(self.model_dir, missing_package=False)
            )

        self._spec = spec
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sherpa-stt")
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._executor, self._init_recognizer_sync, sherpa_onnx, spec)
        except Exception:
            self._executor.shutdown(wait=False)
            self._executor = None
            raise

        self._queue = asyncio.Queue()
        self._vad.reset()
        self._running = True

    def _init_recognizer_sync(self, sherpa_onnx: Any, spec: SherpaModelSpec) -> None:
        if spec.kind == "zipformer":
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(spec.files["tokens"]),
                encoder=str(spec.files["encoder"]),
                decoder=str(spec.files["decoder"]),
                joiner=str(spec.files["joiner"]),
                num_threads=self.num_threads,
                sample_rate=self.sample_rate,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=1.2,
                rule2_min_trailing_silence=0.5,
                provider=self.provider,
            )
            self._stream = self._recognizer.create_stream()
        else:
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine(
                preprocessor=str(spec.files["preprocessor"]),
                encoder=str(spec.files["encoder"]),
                uncached_decoder=str(spec.files["uncached_decoder"]),
                cached_decoder=str(spec.files["cached_decoder"]),
                tokens=str(spec.files["tokens"]),
                num_threads=self.num_threads,
                provider=self.provider,
            )
            self._stream = None
        self._last_partial = ""
        self._moonshine_pcm.clear()
        self._moonshine_bytes_since_decode = 0

    @staticmethod
    def _pcm_to_float32(pcm: bytes) -> np.ndarray:
        usable = len(pcm) - (len(pcm) % BYTES_PER_SAMPLE)
        if usable <= 0:
            return np.empty(0, dtype=np.float32)
        return np.frombuffer(memoryview(pcm)[:usable], dtype="<i2").astype(np.float32) / 32768.0

    def _feed_sync(self, pcm: bytes) -> list[TranscriptChunk]:
        assert self._spec is not None and self._recognizer is not None
        out: list[TranscriptChunk] = []

        if self._spec.kind == "zipformer":
            samples = self._pcm_to_float32(pcm)
            if samples.size == 0:
                return out
            self._stream.accept_waveform(self.sample_rate, samples)
            while self._recognizer.is_ready(self._stream):
                self._recognizer.decode_stream(self._stream)
            text = str(self._recognizer.get_result(self._stream)).strip()
            if self._recognizer.is_endpoint(self._stream):
                if text:
                    out.append(
                        TranscriptChunk(text=text, is_final=True, backend=self.backend_name)
                    )
                self._recognizer.reset(self._stream)
                self._last_partial = ""
            elif text and text != self._last_partial:
                self._last_partial = text
                out.append(
                    TranscriptChunk(text=text, is_final=False, backend=self.backend_name)
                )
            return out

        # Moonshine sliding-window VAD-segmented streaming path
        ev = self._vad.process(pcm)
        if ev.speaking:
            self._moonshine_pcm.extend(pcm)
            self._moonshine_bytes_since_decode += len(pcm)
            if self._moonshine_bytes_since_decode >= self._partial_byte_interval:
                self._moonshine_bytes_since_decode = 0
                text = self._decode_moonshine_sync(bytes(self._moonshine_pcm))
                if text and text != self._last_partial:
                    self._last_partial = text
                    out.append(
                        TranscriptChunk(text=text, is_final=False, backend=self.backend_name)
                    )
        elif self._vad.speech_ended and self._moonshine_pcm:
            text = self._decode_moonshine_sync(bytes(self._moonshine_pcm))
            self._moonshine_pcm.clear()
            self._moonshine_bytes_since_decode = 0
            self._last_partial = ""
            if text:
                out.append(
                    TranscriptChunk(text=text, is_final=True, backend=self.backend_name)
                )
        return out

    def _flush_sync(self) -> list[TranscriptChunk]:
        assert self._spec is not None and self._recognizer is not None
        out: list[TranscriptChunk] = []

        if self._spec.kind == "zipformer":
            if self._stream is not None:
                self._stream.input_finished()
                while self._recognizer.is_ready(self._stream):
                    self._recognizer.decode_stream(self._stream)
                text = str(self._recognizer.get_result(self._stream)).strip()
                if text:
                    out.append(
                        TranscriptChunk(text=text, is_final=True, backend=self.backend_name)
                    )
                self._stream = self._recognizer.create_stream()
                self._last_partial = ""
            return out

        if self._moonshine_pcm:
            text = self._decode_moonshine_sync(bytes(self._moonshine_pcm))
            self._moonshine_pcm.clear()
            self._moonshine_bytes_since_decode = 0
            self._last_partial = ""
            if text:
                out.append(
                    TranscriptChunk(text=text, is_final=True, backend=self.backend_name)
                )
        return out

    def _decode_moonshine_sync(self, pcm: bytes) -> str:
        samples = self._pcm_to_float32(pcm)
        if samples.size == 0:
            return ""
        stream = self._recognizer.create_stream()
        stream.accept_waveform(self.sample_rate, samples)
        self._recognizer.decode_stream(stream)
        return str(stream.result.text).strip()

    async def feed_pcm(self, pcm: bytes) -> None:
        if not self._running or not pcm or self._executor is None:
            return
        loop = asyncio.get_running_loop()
        emitted = await loop.run_in_executor(self._executor, self._feed_sync, pcm)
        for chunk in emitted:
            await self._queue.put(chunk)

    async def flush(self) -> None:
        if not self._running or self._executor is None:
            return
        loop = asyncio.get_running_loop()
        emitted = await loop.run_in_executor(self._executor, self._flush_sync)
        for chunk in emitted:
            await self._queue.put(chunk)

    async def stop(self) -> None:
        if not self._running and self._executor is None:
            return
        self._running = False
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        self._recognizer = None
        self._stream = None
        await self._queue.put(None)

    async def chunks(self) -> AsyncIterator[TranscriptChunk]:
        while True:
            chunk = await self._queue.get()
            if chunk is None:
                break
            yield chunk


class MockSTT(StreamingSTT):
    """Programmatic text-injection STT backend for silent/demo mode and tests."""

    backend_name: str = "mock"

    def __init__(self) -> None:
        self._queue: asyncio.Queue[TranscriptChunk | None] = asyncio.Queue()
        self._running: bool = False
        self.received_pcm: list[bytes] = []
        self.flush_count: int = 0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def total_pcm_bytes(self) -> int:
        return sum(len(b) for b in self.received_pcm)

    def inject_text(
        self,
        text: str,
        is_final: bool = True,
        *,
        confidence: float | None = 1.0,
        timestamp: float | None = None,
    ) -> TranscriptChunk:
        """Enqueue a synthetic ``TranscriptChunk`` for immediate consumption."""
        chunk = TranscriptChunk(
            text=text,
            is_final=is_final,
            timestamp=time.time() if timestamp is None else timestamp,
            backend=self.backend_name,
            confidence=confidence,
        )
        self._queue.put_nowait(chunk)
        return chunk

    async def start(self) -> None:
        if self._running:
            return
        preserved: list[TranscriptChunk] = []
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is not None:
                preserved.append(item)
        self._queue = asyncio.Queue()
        for chunk in preserved:
            self._queue.put_nowait(chunk)
        self._running = True

    async def feed_pcm(self, pcm: bytes) -> None:
        if self._running and pcm:
            self.received_pcm.append(pcm)

    async def flush(self) -> None:
        if self._running:
            self.flush_count += 1

    async def stop(self) -> None:
        if not self._running:
            await self._queue.put(None)
            return
        self._running = False
        await self._queue.put(None)

    async def chunks(self) -> AsyncIterator[TranscriptChunk]:
        while True:
            chunk = await self._queue.get()
            if chunk is None:
                break
            yield chunk


def create_stt_backend(config: JarvisConfig, **kwargs: Any) -> StreamingSTT:
    """Resolve and instantiate the configured ``StreamingSTT`` backend.

    When ``config.stt_backend == "auto"``:
    1. Prefer ``GeminiLiveSTT`` if ``config.has_gemini_key`` is True.
    2. Else prefer ``SherpaOnnxSTT`` if ``sherpa_onnx`` + a local model exist.
    3. Else fall back to ``MockSTT``.

    Explicit overrides (``"gemini_live"``, ``"sherpa"``, ``"mock"``) are always
    respected.
    """
    backend = config.stt_backend
    on_error = kwargs.pop("on_error", None)

    if backend == "auto":
        if config.has_gemini_key:
            return GeminiLiveSTT.from_config(config, on_error=on_error, **kwargs)
        if is_sherpa_available(kwargs.get("model_dir")):
            return SherpaOnnxSTT(**kwargs)
        return MockSTT()

    if backend == "gemini_live":
        return GeminiLiveSTT.from_config(config, on_error=on_error, **kwargs)

    if backend == "sherpa":
        return SherpaOnnxSTT(**kwargs)

    if backend == "mock":
        return MockSTT()

    if backend == "voxtype":
        raise NotImplementedError(
            "stt_backend='voxtype' is not implemented for real-time streaming; "
            "use 'auto', 'gemini_live', 'sherpa', or 'mock'."
        )

    raise ValueError(f"Unsupported stt_backend: {backend!r}")
