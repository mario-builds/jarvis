"""Real-time PipeWire microphone capture, adaptive VAD, and mock PCM stream.

Captures continuous 16 kHz, 1-channel, signed 16-bit little-endian (s16le) PCM
chunks suitable for low-latency streaming STT and speech-onset barge-in.
"""

from __future__ import annotations

import asyncio
import logging
import math
import shutil
import time
from collections.abc import AsyncIterator, Iterable
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from jarvis.protocol import VoiceActivityEvent

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE: int = 16_000
DEFAULT_CHANNELS: int = 1
BYTES_PER_SAMPLE: int = 2  # signed 16-bit PCM (s16le)
DEFAULT_CHUNK_MS: int = 20
DEFAULT_CHUNK_BYTES: int = (
    DEFAULT_SAMPLE_RATE * DEFAULT_CHANNELS * BYTES_PER_SAMPLE * DEFAULT_CHUNK_MS // 1000
)  # 640 bytes (20ms @ 16kHz mono s16le)
DEFAULT_LATENCY_MS: int = 20
DEFAULT_VAD_HANGOVER_FRAMES: int = 8  # 8 * 20ms = 160ms trailing silence before speech_end

CaptureBackend = Literal["auto", "pw-record", "parec"]
VADTransition = Literal["speech_start", "speech_end"] | None


def pcm_rms(pcm: bytes) -> float:
    """Return normalized RMS energy in ``[0.0, 1.0]`` for s16le PCM bytes."""
    usable_len = len(pcm) - (len(pcm) % BYTES_PER_SAMPLE)
    if usable_len <= 0:
        return 0.0
    samples = np.frombuffer(memoryview(pcm)[:usable_len], dtype="<i2")
    if samples.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)) / 32768.0)
    return min(max(rms, 0.0), 1.0)


def generate_silence(
    duration_ms: int,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> bytes:
    """Generate silent s16le PCM bytes for ``duration_ms`` milliseconds."""
    if duration_ms <= 0:
        return b""
    num_samples = int(sample_rate * duration_ms / 1000) * channels
    return bytes(num_samples * BYTES_PER_SAMPLE)


def generate_tone(
    freq_hz: float = 440.0,
    duration_ms: int = DEFAULT_CHUNK_MS,
    *,
    amplitude: float = 0.5,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> bytes:
    """Generate a sine-wave s16le PCM buffer for deterministic tests & dry-runs."""
    if duration_ms <= 0:
        return b""
    clamped_amp = min(max(amplitude, 0.0), 1.0)
    num_frames = int(sample_rate * duration_ms / 1000)
    t = np.arange(num_frames, dtype=np.float64) / float(sample_rate)
    wave = np.sin(2.0 * math.pi * freq_hz * t) * (clamped_amp * 32767.0)
    mono = np.clip(np.round(wave), -32768, 32767).astype("<i2")
    if channels > 1:
        interleaved = np.repeat(mono, channels)
        return interleaved.tobytes()
    return mono.tobytes()


@runtime_checkable
class PCMStream(Protocol):
    """Common async interface implemented by ``MicStream`` and ``MockMicStream``."""

    sample_rate: int
    channels: int
    chunk_bytes: int

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def read_chunk(self) -> bytes | None: ...

    def chunks(self) -> AsyncIterator[bytes]: ...


class AdaptiveVAD:
    """Lightweight numpy RMS + adaptive ambient noise-floor voice activity detector.

    Tracks ambient room noise via an exponential moving average during silence,
    triggers speech onset immediately (configurable ``onset_frames``) for fast
    barge-in, and holds speech active through ``hangover_frames`` silent frames
    before signalling utterance end.
    """

    def __init__(
        self,
        *,
        initial_noise_floor: float = 0.005,
        min_threshold: float = 0.015,
        threshold_multiplier: float = 3.0,
        release_multiplier: float = 1.8,
        adaptation_rate: float = 0.05,
        onset_frames: int = 1,
        hangover_frames: int = DEFAULT_VAD_HANGOVER_FRAMES,
        max_noise_floor: float = 0.15,
    ) -> None:
        if initial_noise_floor < 0.0:
            raise ValueError("initial_noise_floor must be >= 0")
        if min_threshold < 0.0:
            raise ValueError("min_threshold must be >= 0")
        if threshold_multiplier <= 0.0:
            raise ValueError("threshold_multiplier must be > 0")
        if release_multiplier <= 0.0:
            raise ValueError("release_multiplier must be > 0")
        if not 0.0 <= adaptation_rate <= 1.0:
            raise ValueError("adaptation_rate must be in [0.0, 1.0]")
        if onset_frames < 1:
            raise ValueError("onset_frames must be >= 1")
        if hangover_frames < 0:
            raise ValueError("hangover_frames must be >= 0")

        self._initial_noise_floor = initial_noise_floor
        self.min_threshold = min_threshold
        self.threshold_multiplier = threshold_multiplier
        self.release_multiplier = release_multiplier
        self.adaptation_rate = adaptation_rate
        self.onset_frames = onset_frames
        self.hangover_frames = hangover_frames
        self.max_noise_floor = max_noise_floor

        self._noise_floor: float = min(initial_noise_floor, max_noise_floor)
        self._speaking: bool = False
        self._onset_count: int = 0
        self._hangover_remaining: int = 0
        self._speech_started: bool = False
        self._speech_ended: bool = False
        self._last_transition: VADTransition = None

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    @property
    def threshold(self) -> float:
        """Current dynamic speech-onset RMS threshold."""
        return max(self.min_threshold, self._noise_floor * self.threshold_multiplier)

    @property
    def release_threshold(self) -> float:
        """Current dynamic speech-continuation RMS threshold (hysteresis)."""
        return max(
            self.min_threshold * 0.75,
            self._noise_floor * self.release_multiplier,
        )

    @property
    def speech_started(self) -> bool:
        """True if the most recent ``process`` call triggered speech onset (barge-in)."""
        return self._speech_started

    @property
    def speech_ended(self) -> bool:
        """True if the most recent ``process`` call triggered utterance end."""
        return self._speech_ended

    @property
    def last_transition(self) -> VADTransition:
        """Transition emitted on the most recent ``process`` call, if any."""
        return self._last_transition

    def reset(self) -> None:
        """Reset speaking state and restore the initial noise floor."""
        self._noise_floor = min(self._initial_noise_floor, self.max_noise_floor)
        self._speaking = False
        self._onset_count = 0
        self._hangover_remaining = 0
        self._speech_started = False
        self._speech_ended = False
        self._last_transition = None

    def process(
        self,
        pcm: bytes,
        *,
        timestamp: float | None = None,
    ) -> VoiceActivityEvent:
        """Evaluate one PCM chunk and emit a ``VoiceActivityEvent``."""
        rms = pcm_rms(pcm)
        ts = time.time() if timestamp is None else timestamp

        self._speech_started = False
        self._speech_ended = False
        self._last_transition = None

        if not self._speaking:
            if rms >= self.threshold:
                self._onset_count += 1
                if self._onset_count >= self.onset_frames:
                    self._speaking = True
                    self._onset_count = 0
                    self._hangover_remaining = self.hangover_frames
                    self._speech_started = True
                    self._last_transition = "speech_start"
            else:
                self._onset_count = 0
                self._adapt_noise_floor(rms)
        else:
            if rms >= self.release_threshold:
                self._hangover_remaining = self.hangover_frames
            elif self._hangover_remaining > 0:
                self._hangover_remaining -= 1
            else:
                self._speaking = False
                self._speech_ended = True
                self._last_transition = "speech_end"
                self._adapt_noise_floor(rms)

        return VoiceActivityEvent(speaking=self._speaking, rms=rms, timestamp=ts)

    def _adapt_noise_floor(self, rms: float) -> None:
        updated = (1.0 - self.adaptation_rate) * self._noise_floor + (
            self.adaptation_rate * rms
        )
        self._noise_floor = min(max(updated, 0.0), self.max_noise_floor)


class MicStream:
    """Async continuous PipeWire/PulseAudio microphone PCM capture stream.

    Uses ``pw-record --rate 16000 --channels 1 --format s16 --raw --latency 20ms -``
    by default (avoiding PipeWire's 100ms default node buffer), automatically
    falling back to ``parec --rate=16000 --channels=1 --format=s16le --raw --latency-msec=20``
    if ``pw-record`` is unavailable.
    """

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        chunk_ms: int = DEFAULT_CHUNK_MS,
        chunk_bytes: int | None = None,
        device: str | None = None,
        backend: CaptureBackend = "auto",
        latency_ms: int | None = DEFAULT_LATENCY_MS,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if channels <= 0:
            raise ValueError("channels must be > 0")
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be > 0")
        if latency_ms is not None and latency_ms <= 0:
            raise ValueError("latency_ms must be > 0 when set")

        computed_bytes = (
            sample_rate * channels * BYTES_PER_SAMPLE * chunk_ms // 1000
            if chunk_bytes is None
            else chunk_bytes
        )
        frame_bytes = channels * BYTES_PER_SAMPLE
        if computed_bytes <= 0 or computed_bytes % frame_bytes != 0:
            raise ValueError(
                f"chunk_bytes ({computed_bytes}) must be a positive multiple of {frame_bytes}"
            )

        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_ms = chunk_ms
        self.chunk_bytes = computed_bytes
        self.device = device
        self.backend: CaptureBackend = backend
        self.latency_ms = latency_ms

        self._proc: asyncio.subprocess.Process | None = None
        self._running: bool = False
        self._resolved_command: list[str] | None = None

    @property
    def is_running(self) -> bool:
        return self._running and self._proc is not None and self._proc.returncode is None

    @property
    def command(self) -> list[str] | None:
        """The resolved subprocess command once started (or built)."""
        return list(self._resolved_command) if self._resolved_command is not None else None

    def build_command(self) -> list[str]:
        """Build the PipeWire ``pw-record`` or fallback ``parec`` CLI command."""
        chosen = self.backend
        if chosen == "auto":
            if shutil.which("pw-record") is not None:
                chosen = "pw-record"
            elif shutil.which("parec") is not None:
                chosen = "parec"
            else:
                raise FileNotFoundError(
                    "Neither 'pw-record' nor 'parec' was found in PATH. "
                    "Install PipeWire (pipewire-audio) or PulseAudio utilities."
                )

        if chosen == "pw-record":
            cmd = [
                "pw-record",
                "--rate",
                str(self.sample_rate),
                "--channels",
                str(self.channels),
                "--format",
                "s16",
                "--raw",
            ]
            if self.device:
                cmd.extend(["--target", self.device])
            if self.latency_ms is not None:
                cmd.extend(["--latency", f"{self.latency_ms}ms"])
            cmd.append("-")
            self._resolved_command = cmd
            return list(cmd)

        if chosen == "parec":
            cmd = [
                "parec",
                f"--rate={self.sample_rate}",
                f"--channels={self.channels}",
                "--format=s16le",
                "--raw",
            ]
            if self.device:
                cmd.append(f"--device={self.device}")
            if self.latency_ms is not None:
                cmd.append(f"--latency-msec={self.latency_ms}")
            self._resolved_command = cmd
            return list(cmd)

        raise ValueError(f"Unsupported capture backend: {chosen!r}")

    async def start(self) -> None:
        """Spawn the audio capture subprocess."""
        if self.is_running:
            return
        cmd = self.build_command()
        logger.debug("Starting microphone capture: %s", cmd)
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._running = True

    async def read_chunk(self) -> bytes | None:
        """Read one fixed-size PCM chunk, or ``None`` on EOF / stop."""
        if not self._running or self._proc is None or self._proc.stdout is None:
            return None
        try:
            data = await self._proc.stdout.readexactly(self.chunk_bytes)
            return data
        except asyncio.IncompleteReadError as exc:
            self._running = False
            partial = exc.partial
            if partial:
                # Keep sample-aligned bytes only.
                aligned = len(partial) - (len(partial) % (self.channels * BYTES_PER_SAMPLE))
                if aligned > 0:
                    return partial[:aligned]
            return None
        except asyncio.CancelledError:
            raise

    async def chunks(self) -> AsyncIterator[bytes]:
        """Yield continuous PCM chunks until stopped or EOF."""
        if not self.is_running:
            await self.start()
        try:
            while self._running:
                chunk = await self.read_chunk()
                if chunk is None:
                    break
                yield chunk
        finally:
            await self.stop()

    async def stop(self) -> None:
        """Stop the capture subprocess cleanly."""
        self._running = False
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()

    async def __aenter__(self) -> MicStream:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.chunks()


class MockMicStream:
    """Injectable async PCM stream for deterministic tests and offline dry-runs."""

    def __init__(
        self,
        initial_chunks: Iterable[bytes] | None = None,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        chunk_ms: int = DEFAULT_CHUNK_MS,
        chunk_bytes: int | None = None,
        pace_realtime: bool = False,
        close_after_initial: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_ms = chunk_ms
        self.chunk_bytes = (
            sample_rate * channels * BYTES_PER_SAMPLE * chunk_ms // 1000
            if chunk_bytes is None
            else chunk_bytes
        )
        self.pace_realtime = pace_realtime

        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._running: bool = False
        self._eof_pushed: bool = False

        if initial_chunks is not None:
            for item in initial_chunks:
                self.push_pcm(item)
            if close_after_initial:
                self.push_eof()

    @property
    def is_running(self) -> bool:
        return self._running

    def push_pcm(self, pcm: bytes) -> None:
        """Slice raw PCM bytes into ``chunk_bytes`` frames and enqueue them."""
        if not pcm:
            return
        for offset in range(0, len(pcm), self.chunk_bytes):
            self._queue.put_nowait(pcm[offset : offset + self.chunk_bytes])

    def push_silence(self, duration_ms: int) -> None:
        """Enqueue silent PCM of ``duration_ms`` milliseconds."""
        self.push_pcm(
            generate_silence(
                duration_ms,
                sample_rate=self.sample_rate,
                channels=self.channels,
            )
        )

    def push_tone(
        self,
        freq_hz: float = 440.0,
        duration_ms: int = DEFAULT_CHUNK_MS,
        *,
        amplitude: float = 0.5,
    ) -> None:
        """Enqueue a sine-wave tone of ``duration_ms`` milliseconds."""
        self.push_pcm(
            generate_tone(
                freq_hz=freq_hz,
                duration_ms=duration_ms,
                amplitude=amplitude,
                sample_rate=self.sample_rate,
                channels=self.channels,
            )
        )

    def push_eof(self) -> None:
        """Signal end-of-stream so ``chunks()`` finishes cleanly."""
        if not self._eof_pushed:
            self._eof_pushed = True
            self._queue.put_nowait(None)

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False
        self.push_eof()

    async def read_chunk(self) -> bytes | None:
        if not self._running:
            return None
        chunk = await self._queue.get()
        if chunk is None:
            self._running = False
            return None
        if self.pace_realtime:
            await asyncio.sleep(self.chunk_ms / 1000.0)
        return chunk

    async def chunks(self) -> AsyncIterator[bytes]:
        if not self._running:
            await self.start()
        while self._running:
            chunk = await self.read_chunk()
            if chunk is None:
                break
            yield chunk

    async def __aenter__(self) -> MockMicStream:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.chunks()
