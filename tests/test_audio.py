"""Unit tests for PipeWire audio capture, adaptive VAD, and streaming STT."""

from __future__ import annotations

import asyncio
import sys
import threading
import types as pytypes
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from google.genai import types as genai_types

from jarvis.audio import (
    DEFAULT_CHUNK_BYTES,
    DEFAULT_CHUNK_MS,
    DEFAULT_LATENCY_MS,
    DEFAULT_VAD_HANGOVER_FRAMES,
    OPENWAKEWORD_FRAME_BYTES,
    OPENWAKEWORD_FRAME_SAMPLES,
    AdaptiveVAD,
    GeminiLiveSTT,
    MicStream,
    MockMicStream,
    MockSTT,
    OpenWakeWordDetector,
    OpenWakeWordSetupError,
    SherpaOnnxSTT,
    SherpaSetupError,
    TranscriptWakeMatcher,
    WakeWordEvent,
    classify_gemini_api_error,
    create_stt_backend,
    create_wake_detector,
    ensure_openwakeword_models,
    find_openwakeword_model,
    generate_silence,
    generate_tone,
    is_openwakeword_available,
    pcm_rms,
    supports_phrase,
)
from jarvis.config import JarvisConfig
from jarvis.protocol import TranscriptChunk, VoiceActivityEvent

# ---------------------------------------------------------------------------
# Helpers & fakes
# ---------------------------------------------------------------------------


class _FakeStdout:
    """Minimal asyncio.StreamReader-compatible fake backed by a byte buffer."""

    def __init__(self, data: bytes) -> None:
        self._buf = bytearray(data)

    async def readexactly(self, n: int) -> bytes:
        await asyncio.sleep(0)
        if len(self._buf) < n:
            partial = bytes(self._buf)
            self._buf.clear()
            raise asyncio.IncompleteReadError(partial=partial, expected=n)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out


class _FakeSubprocess:
    def __init__(self, stdout_data: bytes) -> None:
        self.stdout = _FakeStdout(stdout_data)
        self.stderr = _FakeStdout(b"")
        self.returncode: int | None = None
        self.terminated: bool = False
        self.killed: bool = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class _FakeLiveSession:
    """Scriptable fake for ``google.genai`` Live ``AsyncSession``."""

    def __init__(
        self,
        messages: list[Any] | None = None,
        *,
        hold_open: bool = True,
        fail_on_receive: Exception | None = None,
    ) -> None:
        self._incoming: asyncio.Queue[Any] = asyncio.Queue()
        for m in messages or []:
            self._incoming.put_nowait(m)
        self._hold_open = hold_open
        self._fail_on_receive = fail_on_receive
        self.sent_audio: list[genai_types.Blob] = []
        self.stream_ends: int = 0
        self.closed: bool = False

    def push_message(self, msg: Any) -> None:
        self._incoming.put_nowait(msg)

    def close_receive(self) -> None:
        self._incoming.put_nowait(None)

    async def send_realtime_input(
        self,
        *,
        audio: genai_types.Blob | None = None,
        audio_stream_end: bool | None = None,
        **_: Any,
    ) -> None:
        if audio is not None:
            self.sent_audio.append(audio)
        if audio_stream_end:
            self.stream_ends += 1

    async def receive(self) -> AsyncIterator[Any]:
        if self._fail_on_receive is not None:
            raise self._fail_on_receive
        while True:
            if not self._hold_open and self._incoming.empty():
                return
            item = await self._incoming.get()
            if item is None:
                return
            yield item


class _FakeLiveContext:
    def __init__(self, session: _FakeLiveSession | None, connect_error: Exception | None = None) -> None:
        self._session = session
        self._connect_error = connect_error

    async def __aenter__(self) -> _FakeLiveSession:
        if self._connect_error is not None:
            raise self._connect_error
        assert self._session is not None
        return self._session

    async def __aexit__(self, *_: object) -> None:
        if self._session is not None:
            self._session.closed = True


class _FakeGenAIClient:
    """Fake ``google.genai.Client`` recording ``aio.live.connect`` calls."""

    def __init__(self, contexts: list[_FakeLiveContext]) -> None:
        self._contexts = list(contexts)
        self.connect_calls: list[tuple[str, Any]] = []

        outer = self

        class _Live:
            def connect(self, *, model: str, config: Any) -> _FakeLiveContext:
                outer.connect_calls.append((model, config))
                if not outer._contexts:
                    return _FakeLiveContext(_FakeLiveSession(hold_open=True))
                return outer._contexts.pop(0)

        class _Aio:
            live = _Live()

        self.aio = _Aio()


# ---------------------------------------------------------------------------
# 1. AdaptiveVAD & PCM helpers
# ---------------------------------------------------------------------------


def test_pcm_rms_and_generators() -> None:
    assert DEFAULT_CHUNK_MS == 20
    assert DEFAULT_CHUNK_BYTES == 640
    assert DEFAULT_LATENCY_MS == 20
    assert DEFAULT_VAD_HANGOVER_FRAMES == 8

    silence = generate_silence(DEFAULT_CHUNK_MS)
    assert len(silence) == DEFAULT_CHUNK_BYTES
    assert pcm_rms(silence) == 0.0
    assert pcm_rms(b"") == 0.0
    assert pcm_rms(b"\x01") == 0.0

    tone = generate_tone(freq_hz=440.0, duration_ms=DEFAULT_CHUNK_MS, amplitude=0.5)
    assert len(tone) == DEFAULT_CHUNK_BYTES
    # RMS of 0.5-amplitude sine wave is ~0.5 / sqrt(2) ~= 0.3535
    assert 0.30 < pcm_rms(tone) < 0.40


def test_adaptive_vad_silence_onset_hangover_end() -> None:
    vad = AdaptiveVAD(
        initial_noise_floor=0.004,
        min_threshold=0.015,
        threshold_multiplier=3.0,
        release_multiplier=2.0,
        onset_frames=1,
        hangover_frames=3,
    )
    silence = generate_silence(32)
    speech = generate_tone(freq_hz=300.0, duration_ms=32, amplitude=0.25)

    # Initial silence frames stay non-speaking
    for i in range(3):
        ev = vad.process(silence, timestamp=100.0 + i * 0.032)
        assert isinstance(ev, VoiceActivityEvent)
        assert ev.speaking is False
        assert ev.rms == 0.0
        assert not vad.speech_started
        assert not vad.speech_ended
        assert vad.last_transition is None

    # Speech onset (barge-in trigger)
    onset = vad.process(speech, timestamp=101.0)
    assert onset.speaking is True
    assert onset.rms > 0.1
    assert vad.speech_started is True
    assert vad.speech_ended is False
    assert vad.last_transition == "speech_start"

    # Continued speech stays speaking without re-triggering speech_started
    cont = vad.process(speech, timestamp=101.032)
    assert cont.speaking is True
    assert vad.speech_started is False
    assert vad.last_transition is None

    # Hangover: exactly 3 silent frames stay speaking=True
    for i in range(3):
        ev = vad.process(silence, timestamp=102.0 + i * 0.032)
        assert ev.speaking is True, f"Expected hangover frame {i + 1} to stay speaking"
        assert vad.speech_ended is False

    # 4th silent frame transitions to speech end
    end_ev = vad.process(silence, timestamp=102.5)
    assert end_ev.speaking is False
    assert vad.speech_ended is True
    assert vad.last_transition == "speech_end"

    # Subsequent silence does not re-fire speech_ended
    after = vad.process(silence, timestamp=102.6)
    assert after.speaking is False
    assert vad.speech_ended is False
    assert vad.last_transition is None


def test_adaptive_vad_noise_floor_adaptation_and_onset_debounce() -> None:
    vad = AdaptiveVAD(
        initial_noise_floor=0.005,
        min_threshold=0.01,
        threshold_multiplier=2.5,
        adaptation_rate=0.2,
        onset_frames=2,
        hangover_frames=1,
    )
    # Raise noise floor gradually via steady low-level ambient hum
    hum = generate_tone(freq_hz=120.0, duration_ms=32, amplitude=0.015)  # rms ~0.0106
    start_floor = vad.noise_floor
    for _ in range(25):
        ev = vad.process(hum)
        assert ev.speaking is False
    assert vad.noise_floor > start_floor
    assert vad.threshold >= vad.noise_floor * 2.5

    # Single-frame click does not trigger when onset_frames=2
    loud = generate_tone(freq_hz=500.0, duration_ms=32, amplitude=0.4)
    ev1 = vad.process(loud)
    assert ev1.speaking is False
    ev2 = vad.process(hum)  # quiet frame resets onset counter
    assert ev2.speaking is False

    # Two consecutive loud frames trigger onset
    assert vad.process(loud).speaking is False
    ev_start = vad.process(loud)
    assert ev_start.speaking is True
    assert vad.speech_started is True


# ---------------------------------------------------------------------------
# 2. MicStream & MockMicStream
# ---------------------------------------------------------------------------


def test_mic_stream_command_construction_pw_record_and_parec_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Prefer pw-record when available (default 20ms PipeWire latency)
    monkeypatch.setattr(
        "jarvis.audio.capture.shutil.which",
        lambda name: f"/usr/bin/{name}" if name == "pw-record" else None,
    )
    mic_default = MicStream()
    assert mic_default.chunk_ms == 20
    assert mic_default.chunk_bytes == 640
    assert mic_default.build_command() == [
        "pw-record",
        "--rate",
        "16000",
        "--channels",
        "1",
        "--format",
        "s16",
        "--raw",
        "--latency",
        "20ms",
        "-",
    ]

    mic = MicStream(device="alsa_input.usb-mic", latency_ms=16)
    cmd = mic.build_command()
    assert cmd == [
        "pw-record",
        "--rate",
        "16000",
        "--channels",
        "1",
        "--format",
        "s16",
        "--raw",
        "--target",
        "alsa_input.usb-mic",
        "--latency",
        "16ms",
        "-",
    ]

    # Fall back to parec if pw-record is missing
    monkeypatch.setattr(
        "jarvis.audio.capture.shutil.which",
        lambda name: "/usr/bin/parec" if name == "parec" else None,
    )
    mic_fallback = MicStream(device="@DEFAULT_SOURCE@")
    cmd_fallback = mic_fallback.build_command()
    assert cmd_fallback == [
        "parec",
        "--rate=16000",
        "--channels=1",
        "--format=s16le",
        "--raw",
        "--device=@DEFAULT_SOURCE@",
        "--latency-msec=20",
    ]

    mic_no_latency = MicStream(device="@DEFAULT_SOURCE@", latency_ms=None)
    assert mic_no_latency.build_command() == [
        "parec",
        "--rate=16000",
        "--channels=1",
        "--format=s16le",
        "--raw",
        "--device=@DEFAULT_SOURCE@",
    ]

    # Raise FileNotFoundError when neither exists
    monkeypatch.setattr("jarvis.audio.capture.shutil.which", lambda _: None)
    with pytest.raises(FileNotFoundError, match="pw-record"):
        MicStream().build_command()


async def test_mic_stream_chunk_reading_with_mocked_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "jarvis.audio.capture.shutil.which",
        lambda name: "/usr/bin/pw-record" if name == "pw-record" else None,
    )
    payload = b"\x11\x22" * (DEFAULT_CHUNK_BYTES // 2) + b"\x33\x44" * (DEFAULT_CHUNK_BYTES // 2) + b"\x55\x66\x77\x88"
    fake_proc = _FakeSubprocess(payload)
    captured_args: list[tuple[Any, ...]] = []

    async def _fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeSubprocess:
        captured_args.append(args)
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_create_subprocess_exec)

    mic = MicStream()
    received: list[bytes] = []
    async for chunk in mic.chunks():
        received.append(chunk)

    assert len(captured_args) == 1
    assert captured_args[0][:7] == (
        "pw-record",
        "--rate",
        "16000",
        "--channels",
        "1",
        "--format",
        "s16",
    )
    assert len(received) == 3
    assert len(received[0]) == DEFAULT_CHUNK_BYTES
    assert len(received[1]) == DEFAULT_CHUNK_BYTES
    assert received[2] == b"\x55\x66\x77\x88"
    assert fake_proc.terminated is True


async def test_mock_mic_stream_deterministic_chunks() -> None:
    mock_mic = MockMicStream()
    mock_mic.push_silence(DEFAULT_CHUNK_MS * 2)  # 2 x 20ms chunks
    mock_mic.push_tone(440.0, DEFAULT_CHUNK_MS, amplitude=0.5)  # 1 x 20ms chunk
    mock_mic.push_eof()

    chunks = [c async for c in mock_mic.chunks()]
    assert len(chunks) == 3
    assert all(len(c) == DEFAULT_CHUNK_BYTES for c in chunks)
    assert pcm_rms(chunks[0]) == 0.0
    assert pcm_rms(chunks[1]) == 0.0
    assert pcm_rms(chunks[2]) > 0.3


# ---------------------------------------------------------------------------
# 3. GeminiLiveSTT streaming, parsing, rollover & backoff
# ---------------------------------------------------------------------------


async def test_gemini_live_stt_v1beta_client_and_interim_final_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msg_interim_input = genai_types.LiveServerMessage(
        server_content=genai_types.LiveServerContent(
            interim_input_transcription=genai_types.Transcription(
                text="open the",
                finished=False,
            )
        )
    )
    msg_final_input = genai_types.LiveServerMessage(
        server_content=genai_types.LiveServerContent(
            input_transcription=genai_types.Transcription(
                text="open the terminal",
                finished=True,
            )
        )
    )
    msg_model_partial = genai_types.LiveServerMessage(
        server_content=genai_types.LiveServerContent(
            model_turn=genai_types.Content(
                parts=[genai_types.Part(text="click ")]
            ),
            turn_complete=False,
        )
    )
    msg_model_done = genai_types.LiveServerMessage(
        server_content=genai_types.LiveServerContent(
            model_turn=genai_types.Content(
                parts=[genai_types.Part(text="submit")]
            ),
            turn_complete=True,
        )
    )

    session = _FakeLiveSession(
        [msg_interim_input, msg_final_input, msg_model_partial, msg_model_done],
        hold_open=True,
    )
    fake_client = _FakeGenAIClient([_FakeLiveContext(session)])

    client_init_calls: list[dict[str, Any]] = []

    def _fake_client_ctor(**kwargs: Any) -> _FakeGenAIClient:
        client_init_calls.append(kwargs)
        return fake_client

    import google.genai as genai_mod

    monkeypatch.setattr(genai_mod, "Client", _fake_client_ctor)

    stt = GeminiLiveSTT(api_key="test-key-live", model="gemini-transcribe-live-1")
    await stt.start()
    assert await stt.wait_connected(timeout=2.0)

    # Verify v1beta client construction and LiveConnectConfig
    assert client_init_calls == [
        {"api_key": "test-key-live", "http_options": {"api_version": "v1beta"}}
    ]
    assert len(fake_client.connect_calls) == 1
    model_used, live_cfg = fake_client.connect_calls[0]
    assert model_used == "gemini-transcribe-live-1"
    assert isinstance(live_cfg, genai_types.LiveConnectConfig)
    assert [str(m.value if hasattr(m, "value") else m) for m in (live_cfg.response_modalities or [])] == [
        "TEXT"
    ]
    assert live_cfg.realtime_input_config is not None
    aad = live_cfg.realtime_input_config.automatic_activity_detection
    assert aad is not None
    assert aad.start_of_speech_sensitivity == genai_types.StartSensitivity.START_SENSITIVITY_HIGH
    assert aad.end_of_speech_sensitivity == genai_types.EndSensitivity.END_SENSITIVITY_HIGH
    assert aad.prefix_padding_ms == 100
    assert aad.silence_duration_ms == 350

    # Stream PCM and flush (duplicate flush without new audio is coalesced)
    pcm = generate_tone(440.0, DEFAULT_CHUNK_MS, amplitude=0.3)
    await stt.feed_pcm(pcm)
    await stt.flush()
    await stt.flush()
    for _ in range(20):
        if session.sent_audio and session.stream_ends >= 1:
            break
        await asyncio.sleep(0.01)

    received: list[TranscriptChunk] = []
    async for chunk in stt.chunks():
        received.append(chunk)
        if len(received) == 4:
            await stt.stop()

    assert [(c.text, c.is_final, c.backend) for c in received] == [
        ("open the", False, "gemini_live"),
        ("open the terminal", True, "gemini_live"),
        ("click", False, "gemini_live"),
        ("click submit", True, "gemini_live"),
    ]
    assert len(session.sent_audio) == 1
    assert session.sent_audio[0].data == pcm
    assert session.sent_audio[0].mime_type == "audio/pcm;rate=16000"
    assert session.stream_ends == 1


async def test_gemini_live_stt_clean_rollover_on_silence_boundary() -> None:
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    session1 = _FakeLiveSession(hold_open=True)
    session2 = _FakeLiveSession(
        [
            genai_types.LiveServerMessage(
                server_content=genai_types.LiveServerContent(
                    input_transcription=genai_types.Transcription(
                        text="after rollover",
                        finished=True,
                    )
                )
            )
        ],
        hold_open=True,
    )
    fake_client = _FakeGenAIClient([_FakeLiveContext(session1), _FakeLiveContext(session2)])

    stt = GeminiLiveSTT(
        client=fake_client,
        model="gemini-transcribe-live-1",
        max_session_seconds=540.0,
        hard_session_seconds=585.0,
        rollover_check_interval_s=0.05,
        rollover_drain_timeout_s=0.02,
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )
    await stt.start()
    assert await stt.wait_connected(timeout=2.0)
    assert stt.session_count == 1

    # Advance past 9 minutes (545s) while user is actively speaking (loud PCM):
    # rollover should wait for silence boundary!
    now[0] = 545.0
    speech_pcm = generate_tone(350.0, 32, amplitude=0.35)
    await stt.feed_pcm(speech_pcm)
    await asyncio.sleep(0.05)
    assert stt.session_count == 1
    assert len(session1.sent_audio) == 1

    # Now feed silence -> triggers clean rollover with zero backoff and preserves PCM for session 2!
    silence_pcm = generate_silence(32)
    await stt.feed_pcm(silence_pcm)

    received: list[TranscriptChunk] = []
    async for chunk in stt.chunks():
        received.append(chunk)
        await stt.stop()

    assert stt.session_count == 2
    assert session1.stream_ends >= 1
    assert session1.closed is True
    assert len(session2.sent_audio) == 1
    assert session2.sent_audio[0].data == silence_pcm
    assert sleep_delays == []  # clean rollover uses zero backoff
    assert [(c.text, c.is_final) for c in received] == [("after rollover", True)]


async def test_gemini_live_stt_exponential_backoff_on_transient_disconnect() -> None:
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    recovered_session = _FakeLiveSession(
        [
            genai_types.LiveServerMessage(
                server_content=genai_types.LiveServerContent(
                    input_transcription=genai_types.Transcription(
                        text="recovered",
                        finished=True,
                    )
                )
            )
        ],
        hold_open=True,
    )
    fake_client = _FakeGenAIClient(
        [
            _FakeLiveContext(None, connect_error=ConnectionError("ws reset 1")),
            _FakeLiveContext(None, connect_error=ConnectionError("ws reset 2")),
            _FakeLiveContext(recovered_session),
        ]
    )

    stt = GeminiLiveSTT(
        client=fake_client,
        initial_backoff_s=0.5,
        backoff_multiplier=2.0,
        max_backoff_s=10.0,
        sleep_fn=fake_sleep,
    )
    await stt.start()

    chunks: list[TranscriptChunk] = []
    async for chunk in stt.chunks():
        chunks.append(chunk)
        await stt.stop()

    assert sleep_delays == [0.5, 1.0]
    assert stt.reconnect_attempts == 2
    assert stt.session_count == 1
    assert [c.text for c in chunks] == ["recovered"]


async def test_gemini_live_stt_go_away_triggers_clean_rollover() -> None:
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    session1 = _FakeLiveSession(
        [genai_types.LiveServerMessage(go_away=genai_types.LiveServerGoAway())],
        hold_open=True,
    )
    session2 = _FakeLiveSession(
        [
            genai_types.LiveServerMessage(
                server_content=genai_types.LiveServerContent(
                    input_transcription=genai_types.Transcription(
                        text="seamless after go away",
                        finished=True,
                    )
                )
            )
        ],
        hold_open=True,
    )
    fake_client = _FakeGenAIClient([_FakeLiveContext(session1), _FakeLiveContext(session2)])

    stt = GeminiLiveSTT(client=fake_client, sleep_fn=fake_sleep)
    await stt.start()

    out: list[TranscriptChunk] = []
    async for chunk in stt.chunks():
        out.append(chunk)
        await stt.stop()

    assert stt.session_count == 2
    assert sleep_delays == []
    assert [c.text for c in out] == ["seamless after go away"]


async def test_gemini_live_stt_multi_turn_stays_on_single_session() -> None:
    """Verify google-genai's per-turn receive() break does not trigger reconnect."""

    class _PerTurnFakeSession(_FakeLiveSession):
        """Mimics real google-genai AsyncSession.receive(): breaks on turn_complete."""

        def __init__(self, turns: list[list[Any]]) -> None:
            super().__init__(hold_open=True)
            self._turns = list(turns)
            self.receive_calls = 0

        async def receive(self) -> AsyncIterator[Any]:
            self.receive_calls += 1
            if self._turns:
                for msg in self._turns.pop(0):
                    yield msg
                return
            # Block until cancelled/closed after scripted turns finish
            await asyncio.Event().wait()

    turn1 = [
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(parts=[genai_types.Part(text="open ")]),
                turn_complete=False,
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(parts=[genai_types.Part(text="youtube")]),
                turn_complete=True,
            )
        ),
    ]
    turn2 = [
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(parts=[genai_types.Part(text="scroll down")]),
                turn_complete=True,
            )
        ),
    ]
    session = _PerTurnFakeSession([turn1, turn2])
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    fake_client = _FakeGenAIClient([_FakeLiveContext(session)])
    stt = GeminiLiveSTT(client=fake_client, sleep_fn=fake_sleep)
    await stt.start()

    received: list[TranscriptChunk] = []
    async for chunk in stt.chunks():
        received.append(chunk)
        if len(received) == 3:
            await stt.stop()

    assert [(c.text, c.is_final) for c in received] == [
        ("open", False),
        ("open youtube", True),
        ("scroll down", True),
    ]
    assert stt.session_count == 1
    assert stt.reconnect_attempts == 0
    assert sleep_delays == []
    assert session.receive_calls >= 2


async def test_gemini_live_stt_falls_back_immediately_on_1007_setup_error() -> None:
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    fallback_session = _FakeLiveSession(
        [
            genai_types.LiveServerMessage(
                server_content=genai_types.LiveServerContent(
                    input_transcription=genai_types.Transcription(
                        text="fallback works",
                        finished=True,
                    )
                )
            )
        ],
        hold_open=True,
    )
    fake_client = _FakeGenAIClient(
        [
            _FakeLiveContext(
                None,
                connect_error=RuntimeError("WebSocket closed 1007: Invalid argument realtime_input_config"),
            ),
            _FakeLiveContext(fallback_session),
        ]
    )

    stt = GeminiLiveSTT(client=fake_client, sleep_fn=fake_sleep)
    await stt.start()

    out: list[TranscriptChunk] = []
    async for chunk in stt.chunks():
        out.append(chunk)
        await stt.stop()

    assert sleep_delays == []  # immediate zero-backoff fallback
    assert stt.reconnect_attempts == 0
    assert len(fake_client.connect_calls) == 2
    assert fake_client.connect_calls[0][1].realtime_input_config is not None
    assert fake_client.connect_calls[1][1].realtime_input_config is None
    assert [c.text for c in out] == ["fallback works"]


# ---------------------------------------------------------------------------
# 4. SherpaOnnxSTT & MockSTT
# ---------------------------------------------------------------------------


async def test_sherpa_missing_package_and_missing_model_instructions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib as real_importlib

    orig_import_module = real_importlib.import_module

    # Case 1: sherpa_onnx not installed
    def _missing_sherpa(name: str, package: str | None = None) -> Any:
        if name == "sherpa_onnx":
            raise ImportError("No module named 'sherpa_onnx'")
        return orig_import_module(name, package)

    monkeypatch.setattr(real_importlib, "import_module", _missing_sherpa)
    stt = SherpaOnnxSTT(model_dir=tmp_path)
    with pytest.raises(SherpaSetupError) as exc_info:
        await stt.start()
    msg = str(exc_info.value)
    assert "uv sync --extra local-stt" in msg
    assert "moonshine" in msg.lower()

    # Case 2: sherpa_onnx installed, but model directory empty
    fake_mod = pytypes.SimpleNamespace()

    def _present_sherpa(name: str, package: str | None = None) -> Any:
        if name == "sherpa_onnx":
            return fake_mod
        return orig_import_module(name, package)

    monkeypatch.setattr(real_importlib, "import_module", _present_sherpa)
    stt2 = SherpaOnnxSTT(model_dir=tmp_path)
    with pytest.raises(SherpaSetupError) as exc_info2:
        await stt2.start()
    assert str(tmp_path) in str(exc_info2.value)
    assert "JARVIS_SHERPA_MODEL_DIR" in str(exc_info2.value)


async def test_sherpa_zipformer_runs_in_worker_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_subdir = tmp_path / "zipformer-en"
    model_subdir.mkdir()
    for fname in ("tokens.txt", "encoder-int8.onnx", "decoder-int8.onnx", "joiner-int8.onnx"):
        (model_subdir / fname).write_bytes(b"fake")

    decode_threads: list[int] = []

    class _FakeStream:
        def __init__(self) -> None:
            self.frames = 0
            self.finished = False

        def accept_waveform(self, sample_rate: int, samples: Any) -> None:
            self.frames += 1

        def input_finished(self) -> None:
            self.finished = True

    class _FakeOnlineRecognizer:
        @classmethod
        def from_transducer(cls, **kwargs: Any) -> _FakeOnlineRecognizer:
            return cls()

        def create_stream(self) -> _FakeStream:
            return _FakeStream()

        def is_ready(self, stream: _FakeStream) -> bool:
            return False

        def decode_stream(self, stream: _FakeStream) -> None:
            pass

        def get_result(self, stream: _FakeStream) -> str:
            decode_threads.append(threading.get_ident())
            if stream.frames == 1:
                return "open"
            return "open firefox"

        def is_endpoint(self, stream: _FakeStream) -> bool:
            return stream.frames >= 2

        def reset(self, stream: _FakeStream) -> None:
            stream.frames = 0

    fake_sherpa = pytypes.SimpleNamespace(OnlineRecognizer=_FakeOnlineRecognizer)
    monkeypatch.setattr(
        "jarvis.audio.stt.importlib.import_module",
        lambda name: fake_sherpa if name == "sherpa_onnx" else sys.modules[name],
    )

    main_tid = threading.get_ident()
    stt = SherpaOnnxSTT(model_dir=tmp_path)
    await stt.start()
    await stt.feed_pcm(generate_tone(440.0, 32, amplitude=0.2))
    await stt.feed_pcm(generate_tone(440.0, 32, amplitude=0.2))
    await stt.stop()

    emitted = [c async for c in stt.chunks()]
    assert [(c.text, c.is_final, c.backend) for c in emitted] == [
        ("open", False, "sherpa"),
        ("open firefox", True, "sherpa"),
    ]
    assert decode_threads and all(tid != main_tid for tid in decode_threads)


async def test_sherpa_moonshine_vad_streaming_in_worker_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_subdir = tmp_path / "moonshine-tiny-en-int8"
    model_subdir.mkdir()
    for fname in (
        "tokens.txt",
        "preprocess.onnx",
        "encode.onnx",
        "uncached_decode.onnx",
        "cached_decode.onnx",
    ):
        (model_subdir / fname).write_bytes(b"fake")

    decode_threads: list[int] = []

    class _FakeOfflineStream:
        def __init__(self) -> None:
            self.num_samples = 0
            self.result = pytypes.SimpleNamespace(text="")

        def accept_waveform(self, sample_rate: int, samples: Any) -> None:
            self.num_samples = len(samples)

    class _FakeOfflineRecognizer:
        @classmethod
        def from_moonshine(cls, **kwargs: Any) -> _FakeOfflineRecognizer:
            return cls()

        def create_stream(self) -> _FakeOfflineStream:
            return _FakeOfflineStream()

        def decode_stream(self, stream: _FakeOfflineStream) -> None:
            decode_threads.append(threading.get_ident())
            stream.result.text = "highlight search" if stream.num_samples <= 1024 else "highlight search bar"

    fake_sherpa = pytypes.SimpleNamespace(OfflineRecognizer=_FakeOfflineRecognizer)
    import importlib as real_importlib

    orig_import_module = real_importlib.import_module
    monkeypatch.setattr(
        real_importlib,
        "import_module",
        lambda name, package=None: fake_sherpa
        if name == "sherpa_onnx"
        else orig_import_module(name, package),
    )

    main_tid = threading.get_ident()
    vad = AdaptiveVAD(onset_frames=1, hangover_frames=1)
    stt = SherpaOnnxSTT(model_dir=tmp_path, partial_decode_interval_ms=64, vad=vad)
    await stt.start()
    speech = generate_tone(350.0, 32, amplitude=0.35)
    silence = generate_silence(32)
    await stt.feed_pcm(speech)
    await stt.feed_pcm(speech)  # triggers 64ms interim decode
    await stt.feed_pcm(speech)
    await stt.feed_pcm(silence)  # hangover
    await stt.feed_pcm(silence)  # speech end -> final decode
    await stt.stop()

    emitted = [c async for c in stt.chunks()]
    assert [(c.text, c.is_final, c.backend) for c in emitted] == [
        ("highlight search", False, "sherpa"),
        ("highlight search bar", False, "sherpa"),
        ("highlight search bar", True, "sherpa"),
    ]
    assert decode_threads and all(tid != main_tid for tid in decode_threads)


async def test_mock_stt_inject_text_and_pcm_tracking() -> None:
    stt = MockSTT()
    await stt.start()
    await stt.feed_pcm(b"\x00\x01" * 16)
    await stt.flush()
    stt.inject_text("scroll", is_final=False)
    stt.inject_text("scroll down", is_final=True)
    await stt.stop()

    out = [c async for c in stt.chunks()]
    assert [(c.text, c.is_final, c.backend) for c in out] == [
        ("scroll", False, "mock"),
        ("scroll down", True, "mock"),
    ]
    assert stt.total_pcm_bytes == 32
    assert stt.flush_count == 1


# ---------------------------------------------------------------------------
# 5. create_stt_backend auto-selection & explicit overrides
# ---------------------------------------------------------------------------


def test_create_stt_backend_auto_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    # Auto prefers gemini_live when gemini_api_key is configured
    monkeypatch.setattr("jarvis.audio.stt.is_sherpa_available", lambda _=None: True)
    cfg_gemini = JarvisConfig(
        gemini_api_key="ai-studio-key",
        stt_backend="auto",
        transcribe_model="gemini-transcribe-live-1",
    )
    backend = create_stt_backend(cfg_gemini)
    assert isinstance(backend, GeminiLiveSTT)
    assert backend.model == "gemini-transcribe-live-1"
    assert backend.api_key == "ai-studio-key"

    # Auto falls back to sherpa when no Gemini key and sherpa + model exist
    cfg_no_key = JarvisConfig(gemini_api_key=None, stt_backend="auto")
    backend_sherpa = create_stt_backend(cfg_no_key)
    assert isinstance(backend_sherpa, SherpaOnnxSTT)

    # Auto falls back to mock when neither Gemini key nor sherpa exists
    monkeypatch.setattr("jarvis.audio.stt.is_sherpa_available", lambda _=None: False)
    backend_mock = create_stt_backend(cfg_no_key)
    assert isinstance(backend_mock, MockSTT)

    # Explicit overrides are always respected
    assert isinstance(
        create_stt_backend(JarvisConfig(gemini_api_key="k", stt_backend="mock")),
        MockSTT,
    )
    assert isinstance(
        create_stt_backend(JarvisConfig(gemini_api_key="k", stt_backend="sherpa")),
        SherpaOnnxSTT,
    )
    assert isinstance(
        create_stt_backend(JarvisConfig(gemini_api_key=None, stt_backend="gemini_live")),
        GeminiLiveSTT,
    )


# ---------------------------------------------------------------------------
# 6. Wake-word subsystem (OpenWakeWordDetector, TranscriptWakeMatcher, factory)
# ---------------------------------------------------------------------------


def test_wake_word_event_and_phrase_resolution(tmp_path: Path) -> None:
    ev = WakeWordEvent(
        keyword="hey jarvis",
        score=0.92,
        engine="openwakeword",
        timestamp=1700000100.5,
        trailing_text="open youtube",
    )
    assert WakeWordEvent.model_validate_json(ev.model_dump_json()) == ev

    # Built-in model mapping
    assert supports_phrase("Hey, Jarvis!", model_dir=tmp_path) is True
    assert find_openwakeword_model("Hey, Jarvis!", model_dir=tmp_path) == "hey_jarvis"
    assert supports_phrase("hey custom unknown phrase", model_dir=tmp_path) is False

    # Custom .onnx in model_dir takes precedence & enables custom phrases
    custom_onnx = tmp_path / "hey_nova_v1.onnx"
    custom_onnx.write_bytes(b"fake-onnx")
    assert supports_phrase("Hey Nova", model_dir=tmp_path) is True
    assert find_openwakeword_model("Hey Nova", model_dir=tmp_path) == custom_onnx

    # Direct .onnx path also supported
    assert supports_phrase(str(custom_onnx), model_dir=tmp_path) is True
    assert find_openwakeword_model(str(custom_onnx), model_dir=tmp_path) == custom_onnx


async def test_openwakeword_detector_buffering_thread_cooldown_and_preroll() -> None:
    now = [10.0]

    def fake_clock() -> float:
        return now[0]

    predict_threads: list[int] = []
    predict_shapes: list[tuple[tuple[int, ...], str]] = []
    scripted_scores = [0.1, 0.85, 0.92, 0.88]

    class _FakeOWWModel:
        def __init__(self) -> None:
            self.reset_calls = 0

        def predict(self, audio: Any) -> dict[str, float]:
            predict_threads.append(threading.get_ident())
            predict_shapes.append((tuple(audio.shape), str(audio.dtype)))
            score = scripted_scores.pop(0) if scripted_scores else 0.0
            return {"hey_jarvis": score}

        def reset(self) -> None:
            self.reset_calls += 1

    fake_model = _FakeOWWModel()
    # 0.20s preroll = 16000 * 2 * 0.20 = 6400 bytes (10 x 20ms chunks)
    detector = OpenWakeWordDetector(
        phrase="hey jarvis",
        sensitivity=0.5,
        cooldown_s=1.5,
        preroll_seconds=0.20,
        model=fake_model,
        clock=fake_clock,
    )
    main_tid = threading.get_ident()

    # Feed 3 x 20ms (1920 bytes < 2560 bytes) -> no predict yet
    chunk_20ms = generate_tone(300.0, 20, amplitude=0.2)
    assert len(chunk_20ms) == 640
    for _ in range(3):
        assert await detector.process_pcm(chunk_20ms) is None
    assert len(predict_shapes) == 0

    # 4th 20ms chunk completes 80ms frame (2560 bytes = 1280 int16 samples) -> score 0.1 (below 0.5)
    assert await detector.process_pcm(chunk_20ms) is None
    assert predict_shapes == [((OPENWAKEWORD_FRAME_SAMPLES,), "int16")]
    assert predict_threads[0] != main_tid

    # Next 80ms frame triggers (score 0.85 >= 0.5)
    frame_80ms = generate_tone(440.0, 80, amplitude=0.3)
    assert len(frame_80ms) == OPENWAKEWORD_FRAME_BYTES
    ev1 = await detector.process_pcm(frame_80ms, timestamp=100.5)
    assert ev1 is not None
    assert ev1.keyword == "hey jarvis"
    assert ev1.engine == "openwakeword"
    assert ev1.score == pytest.approx(0.85)
    assert ev1.timestamp == 100.5

    # Another high score within cooldown (0.5s < 1.5s) is debounced
    now[0] = 10.5
    assert await detector.process_pcm(frame_80ms) is None

    # After cooldown expires (2.0s >= 1.5s), triggers again
    now[0] = 12.0
    ev2 = await detector.process_pcm(frame_80ms)
    assert ev2 is not None
    assert ev2.score == pytest.approx(0.88)

    # Preroll ring buffer is capped at 0.20s (6400 bytes) and drains cleanly
    assert detector.preroll_bytes == 6400
    drained = detector.drain_preroll()
    assert len(drained) == 6400
    assert detector.preroll_bytes == 0
    assert detector.drain_preroll() == b""

    # reset() clears cooldown and invokes underlying model.reset()
    detector.reset()
    assert fake_model.reset_calls == 1
    await detector.stop()


async def test_openwakeword_dynamic_model_load_and_ensure_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib as real_importlib

    orig_import_module = real_importlib.import_module

    # Missing package raises actionable OpenWakeWordSetupError
    def _missing_oww(name: str, package: str | None = None) -> Any:
        if name.startswith("openwakeword"):
            raise ImportError(f"No module named {name!r}")
        return orig_import_module(name, package)

    monkeypatch.setattr(real_importlib, "import_module", _missing_oww)
    with pytest.raises(OpenWakeWordSetupError, match="openwakeword"):
        ensure_openwakeword_models(("hey_jarvis",), model_dir=tmp_path)

    # Mock openwakeword.utils.download_models + openwakeword.model.Model
    download_calls: list[tuple[list[str], str]] = []
    model_init_kwargs: list[dict[str, Any]] = []

    def _fake_download_models(
        model_names: list[str],
        target_directory: str,
    ) -> None:
        download_calls.append((list(model_names), target_directory))
        (Path(target_directory) / "melspectrogram.onnx").write_bytes(b"mel")
        (Path(target_directory) / "embedding_model.onnx").write_bytes(b"emb")
        for name in model_names:
            (Path(target_directory) / f"{name}_v0.1.onnx").write_bytes(b"onnx-data")

    class _FakeModelCls:
        # Mirror real openwakeword.model.Model @re_arg(*args, **kwargs) signature
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            model_init_kwargs.append(dict(kwargs))

        def predict(self, audio: Any) -> dict[str, float]:
            return {"hey_jarvis": 0.91}

    fake_utils = pytypes.SimpleNamespace(download_models=_fake_download_models)
    fake_model_mod = pytypes.SimpleNamespace(Model=_FakeModelCls)

    def _present_oww(name: str, package: str | None = None) -> Any:
        if name == "openwakeword.utils":
            return fake_utils
        if name == "openwakeword.model":
            return fake_model_mod
        return orig_import_module(name, package)

    monkeypatch.setattr(real_importlib, "import_module", _present_oww)

    paths = ensure_openwakeword_models(("hey jarvis",), model_dir=tmp_path)
    assert download_calls == [(["hey_jarvis"], str(tmp_path))]
    assert paths == [tmp_path / "hey_jarvis_v0.1.onnx"]

    detector = OpenWakeWordDetector(phrase="hey jarvis", model_dir=tmp_path)
    await detector.start()
    assert detector.is_loaded is True
    assert model_init_kwargs == [
        {
            "wakeword_models": [str(tmp_path / "hey_jarvis_v0.1.onnx")],
            "inference_framework": "onnx",
            "melspec_model_path": str(tmp_path / "melspectrogram.onnx"),
            "embedding_model_path": str(tmp_path / "embedding_model.onnx"),
        }
    ]
    ev = await detector.process_pcm(generate_tone(440.0, 80, amplitude=0.3))
    assert ev is not None
    assert ev.score == pytest.approx(0.91)
    await detector.stop()


def test_transcript_wake_matcher_variants_and_sleep_phrases() -> None:
    matcher = TranscriptWakeMatcher("hey jarvis")

    cases = [
        ("Hey Jarvis", (True, "")),
        ("Hey, Jarvis!", (True, "")),
        ("Hey Jarvis. open YouTube", (True, "open YouTube")),
        ("hey, jarvus, scroll down please", (True, "scroll down please")),
        ("hey jarves highlight the search bar", (True, "highlight the search bar")),
        ("OK Jarvis: what is this error?", (True, "what is this error?")),
        ("Jarvis, click Submit", (True, "click Submit")),
        ("Jarvis open Firefox", (True, "open Firefox")),
        ("I told Jarvis earlier", (False, "")),
        ("open YouTube", (False, "")),
        ("Hey Jarvisville", (False, "")),
        ("", (False, "")),
    ]
    for utterance, expected in cases:
        assert matcher.match(utterance) == expected, f"Failed for {utterance!r}"

    ev = matcher.match_event("Hey, Jarvis! open youtube", timestamp=200.0)
    assert ev == WakeWordEvent(
        keyword="hey jarvis",
        score=1.0,
        engine="transcript",
        timestamp=200.0,
        trailing_text="open youtube",
    )
    assert matcher.match_event("just talking") is None

    # Sleep / standby phrases
    for sleep_text in (
        "go to sleep",
        "Go to sleep.",
        "sleep jarvis",
        "goodbye jarvis",
        "bye jarvis!",
        "standby",
        "That's all, Jarvis.",
        "Hey Jarvis, go to sleep",
    ):
        assert matcher.is_sleep_phrase(sleep_text) is True, f"Expected sleep for {sleep_text!r}"

    for non_sleep in (
        "open sleep tracker",
        "sleep for 5 seconds",
        "scroll down",
        "hey jarvis open youtube",
    ):
        assert matcher.is_sleep_phrase(non_sleep) is False, f"Unexpected sleep for {non_sleep!r}"

    # Custom wake phrase support
    custom = TranscriptWakeMatcher("hey nova")
    assert custom.match("Hey, Nova! open terminal") == (True, "open terminal")
    assert custom.match("Nova, explain this") == (True, "explain this")
    assert custom.match("Hey Jarvis") == (False, "")
    assert custom.is_sleep_phrase("goodbye nova") is True


def test_create_wake_detector_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = JarvisConfig()

    # Auto + available + supported -> OpenWakeWordDetector
    monkeypatch.setattr("jarvis.audio.wake.is_openwakeword_available", lambda: True)
    det = create_wake_detector(cfg, model_dir=tmp_path)
    assert isinstance(det, OpenWakeWordDetector)
    assert det.normalized_phrase == "hey jarvis"

    # Auto + unavailable -> None (transcript fallback)
    monkeypatch.setattr("jarvis.audio.wake.is_openwakeword_available", lambda: False)
    assert create_wake_detector(cfg, model_dir=tmp_path) is None

    # Auto + available + unsupported custom phrase -> None
    monkeypatch.setattr("jarvis.audio.wake.is_openwakeword_available", lambda: True)
    cfg_custom = pytypes.SimpleNamespace(
        wake_word_enabled=True,
        wake_word="hey custom assistant",
        wake_engine="auto",
        wake_sensitivity=0.6,
    )
    assert create_wake_detector(cfg_custom, model_dir=tmp_path) is None  # type: ignore[arg-type]

    # Explicit transcript engine -> always None
    cfg_transcript = pytypes.SimpleNamespace(
        wake_word_enabled=True,
        wake_word="hey jarvis",
        wake_engine="transcript",
        wake_sensitivity=0.5,
    )
    assert create_wake_detector(cfg_transcript, model_dir=tmp_path) is None  # type: ignore[arg-type]

    # Explicit openwakeword engine when available -> OpenWakeWordDetector with configured sensitivity
    cfg_oww = pytypes.SimpleNamespace(
        wake_word_enabled=True,
        wake_word="hey jarvis",
        wake_engine="openwakeword",
        wake_sensitivity=0.65,
    )
    det_oww = create_wake_detector(cfg_oww, model_dir=tmp_path)  # type: ignore[arg-type]
    assert isinstance(det_oww, OpenWakeWordDetector)
    assert det_oww.sensitivity == 0.65

    # Disabled wake word -> None
    cfg_disabled = pytypes.SimpleNamespace(
        wake_word_enabled=False,
        wake_word="hey jarvis",
        wake_engine="openwakeword",
        wake_sensitivity=0.5,
    )
    assert create_wake_detector(cfg_disabled, model_dir=tmp_path) is None  # type: ignore[arg-type]

    # Sanity check helper export
    assert isinstance(is_openwakeword_available(), bool)


async def test_stt_backends_restart_cleanly_after_stop_with_cancelled_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wake #2+ works cleanly when Wake #1 cancelled the reader before draining None."""
    # 1. MockSTT: preserves pre-injected text on start(), clears stale None sentinels after stop()
    mock_stt = MockSTT()
    mock_stt.inject_text("pre-injected", is_final=True)
    await mock_stt.start()
    reader1 = asyncio.create_task(anext(mock_stt.chunks()))
    assert (await reader1).text == "pre-injected"

    # Simulate standby stop where reader task is cancelled before consuming None sentinel
    pending_reader = asyncio.create_task(anext(mock_stt.chunks()))
    await asyncio.sleep(0)
    pending_reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending_reader
    await mock_stt.stop()  # leaves unconsumed None sentinel in _queue

    # Wake #2: start() must strip stale None sentinel so new reader stays alive
    await mock_stt.start()
    wake2_chunks: list[TranscriptChunk] = []

    async def _collect_mock() -> None:
        async for chunk in mock_stt.chunks():
            wake2_chunks.append(chunk)

    reader2 = asyncio.create_task(_collect_mock())
    await asyncio.sleep(0.02)
    assert not reader2.done(), "MockSTT reader exited prematurely on stale None sentinel"
    mock_stt.inject_text("wake two command", is_final=True)
    await asyncio.sleep(0.02)
    await mock_stt.stop()
    await reader2
    assert [c.text for c in wake2_chunks] == ["wake two command"]

    # 2. GeminiLiveSTT: clears stale None sentinel and stale outbound PCM on restart
    session1 = _FakeLiveSession(hold_open=True)
    session2 = _FakeLiveSession(hold_open=True)
    fake_client = _FakeGenAIClient([_FakeLiveContext(session1), _FakeLiveContext(session2)])
    gemini_stt = GeminiLiveSTT(client=fake_client)

    await gemini_stt.start()
    assert await gemini_stt.wait_connected(timeout=2.0)
    await gemini_stt.feed_pcm(generate_tone(440.0, 20, amplitude=0.3))
    # Stop without consuming _transcript_queue sentinel
    await gemini_stt.stop()

    # Wake #2
    await gemini_stt.start()
    assert await gemini_stt.wait_connected(timeout=2.0)
    gemini_out: list[TranscriptChunk] = []

    async def _collect_gemini() -> None:
        async for chunk in gemini_stt.chunks():
            gemini_out.append(chunk)

    g_reader = asyncio.create_task(_collect_gemini())
    await asyncio.sleep(0.02)
    assert not g_reader.done(), "GeminiLiveSTT reader exited prematurely on stale None sentinel"

    session2.push_message(
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                input_transcription=genai_types.Transcription(
                    text="second wake worked",
                    finished=True,
                )
            )
        )
    )
    await asyncio.sleep(0.02)
    await gemini_stt.stop()
    await g_reader
    assert [c.text for c in gemini_out] == ["second wake worked"]
    assert session2.sent_audio == []  # no stale PCM leaked from Wake #1

    # 3. SherpaOnnxSTT: clears stale None sentinel on restart
    model_subdir = tmp_path / "zipformer-restart"
    model_subdir.mkdir()
    for fname in ("tokens.txt", "encoder-int8.onnx", "decoder-int8.onnx", "joiner-int8.onnx"):
        (model_subdir / fname).write_bytes(b"fake")

    class _FakeStream:
        def __init__(self) -> None:
            self.frames = 0

        def accept_waveform(self, sample_rate: int, samples: Any) -> None:
            self.frames += 1

        def input_finished(self) -> None:
            pass

    class _FakeOnlineRecognizer:
        @classmethod
        def from_transducer(cls, **kwargs: Any) -> _FakeOnlineRecognizer:
            return cls()

        def create_stream(self) -> _FakeStream:
            return _FakeStream()

        def is_ready(self, stream: _FakeStream) -> bool:
            return False

        def decode_stream(self, stream: _FakeStream) -> None:
            pass

        def get_result(self, stream: _FakeStream) -> str:
            return "sherpa wake two"

        def is_endpoint(self, stream: _FakeStream) -> bool:
            return stream.frames >= 1

        def reset(self, stream: _FakeStream) -> None:
            stream.frames = 0

    fake_sherpa = pytypes.SimpleNamespace(OnlineRecognizer=_FakeOnlineRecognizer)
    import importlib as real_importlib

    orig_import_module = real_importlib.import_module
    monkeypatch.setattr(
        real_importlib,
        "import_module",
        lambda name, package=None: fake_sherpa
        if name == "sherpa_onnx"
        else orig_import_module(name, package),
    )

    sherpa_stt = SherpaOnnxSTT(model_dir=tmp_path)
    await sherpa_stt.start()
    await sherpa_stt.stop()  # leaves unconsumed None sentinel

    await sherpa_stt.start()
    sherpa_out: list[TranscriptChunk] = []

    async def _collect_sherpa() -> None:
        async for chunk in sherpa_stt.chunks():
            sherpa_out.append(chunk)

    s_reader = asyncio.create_task(_collect_sherpa())
    await asyncio.sleep(0.02)
    assert not s_reader.done(), "SherpaOnnxSTT reader exited prematurely on stale None sentinel"
    await sherpa_stt.feed_pcm(generate_tone(440.0, 20, amplitude=0.3))
    await asyncio.sleep(0.02)
    await sherpa_stt.stop()
    await s_reader
    assert [c.text for c in sherpa_out] == ["sherpa wake two"]


async def test_gemini_live_stt_stop_has_zero_unretrieved_task_exceptions() -> None:
    """Reproduce WebSocket closing with APIError(1000) during stop() / standby."""
    import gc

    from google.genai import errors as genai_errors

    loop = asyncio.get_running_loop()
    loop_exceptions: list[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_exceptions.append(ctx))

    class _CloseErrorLiveSession(_FakeLiveSession):
        """Mimics websockets/google-genai raising APIError(1000) when session closes."""

        def __init__(self) -> None:
            super().__init__(hold_open=True)
            self._close_event = asyncio.Event()

        def trigger_ws_close(self) -> None:
            self._close_event.set()

        async def receive(self) -> AsyncIterator[Any]:
            await self._close_event.wait()
            raise genai_errors.APIError(1000, "")
            yield  # pragma: no cover

    class _CloseOnExitContext(_FakeLiveContext):
        async def __aexit__(self, *_: object) -> None:
            assert isinstance(self._session, _CloseErrorLiveSession)
            self._session.trigger_ws_close()
            await super().__aexit__(*_)

    try:
        # Scenario A: __aexit__ triggers WS close while stop() cancels supervisor
        sess_a = _CloseErrorLiveSession()
        client_a = _FakeGenAIClient([_CloseOnExitContext(sess_a)])
        stt_a = GeminiLiveSTT(client=client_a)
        await stt_a.start()
        assert await stt_a.wait_connected(timeout=2.0)
        await stt_a.stop()

        # Scenario B: receiver raises APIError(1000) right as stop() runs
        sess_b = _CloseErrorLiveSession()
        client_b = _FakeGenAIClient([_CloseOnExitContext(sess_b)])
        stt_b = GeminiLiveSTT(client=client_b)
        await stt_b.start()
        assert await stt_b.wait_connected(timeout=2.0)
        sess_b.trigger_ws_close()
        await stt_b.stop()

        # Force GC and yield loop ticks so any unretrieved Task exception would fire
        del stt_a, stt_b, sess_a, sess_b, client_a, client_b
        gc.collect()
        await asyncio.sleep(0.05)
        gc.collect()
        await asyncio.sleep(0.02)

        assert loop_exceptions == [], f"Unexpected unretrieved loop exceptions: {loop_exceptions}"
    finally:
        loop.set_exception_handler(prev_handler)


async def test_openwakeword_single_thread_periodic_hygiene_and_bounded_buffers() -> None:
    """Verify single-worker thread serialization, 4096 raw_data_buffer cap, and 5-min quiet reset."""
    from collections import deque

    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    call_threads: list[tuple[str, int, str]] = []
    scripted_scores = [0.01, 0.25, 0.02, 0.01]

    class _FakePreprocessor:
        def __init__(self) -> None:
            self.raw_data_buffer: deque[int] = deque(maxlen=160_000)

        def reset(self) -> None:
            self.raw_data_buffer.clear()

    class _FakeOWWModel:
        def __init__(self) -> None:
            self.preprocessor = _FakePreprocessor()
            self.prediction_buffer: dict[str, deque[float]] = {"hey_jarvis": deque(maxlen=30)}
            self.reset_calls = 0

        def predict(self, audio: Any) -> dict[str, float]:
            t = threading.current_thread()
            call_threads.append(("predict", t.ident or 0, t.name))
            self.preprocessor.raw_data_buffer.extend(audio.tolist())
            score = scripted_scores.pop(0) if scripted_scores else 0.0
            self.prediction_buffer["hey_jarvis"].append(score)
            return {"hey_jarvis": score}

        def reset(self) -> None:
            t = threading.current_thread()
            call_threads.append(("reset", t.ident or 0, t.name))
            self.reset_calls += 1
            self.prediction_buffer["hey_jarvis"].clear()
            self.preprocessor.reset()

    fake_model = _FakeOWWModel()
    detector = OpenWakeWordDetector(
        phrase="hey jarvis",
        sensitivity=0.5,
        preroll_seconds=0.16,  # 5120 bytes cap
        reset_interval_s=300.0,
        quiet_reset_threshold=0.1,
        model=fake_model,
        clock=fake_clock,
    )
    main_tid = threading.get_ident()

    # On init, 160k raw_data_buffer is immediately shrunk to 4096
    assert fake_model.preprocessor.raw_data_buffer.maxlen == 4096

    frame_80ms = generate_tone(300.0, 80, amplitude=0.1)

    # Frame 1 at t=0 (score 0.01) -> no periodic reset yet
    await detector.process_pcm(frame_80ms)
    assert detector.reset_count == 0
    assert fake_model.reset_calls == 0

    # Advance past 5 min (t=305), but score=0.25 >= 0.1 (non-quiet) -> must NOT clip / reset
    now[0] = 305.0
    await detector.process_pcm(frame_80ms)
    assert detector.reset_count == 0
    assert fake_model.reset_calls == 0

    # Quiet frame (score=0.02 < 0.1) at t=306 -> triggers quiet-standby hygiene reset on oww thread
    now[0] = 306.0
    await detector.process_pcm(frame_80ms)
    assert detector.reset_count == 1
    assert fake_model.reset_calls == 1
    assert len(fake_model.prediction_buffer["hey_jarvis"]) == 0
    assert fake_model.preprocessor.raw_data_buffer.maxlen == 4096

    # Feed many 20ms chunks + an oversized burst -> preroll and frame buffer stay strictly bounded
    chunk_20ms = generate_silence(20)
    for _ in range(100):
        await detector.process_pcm(chunk_20ms)
    assert detector.preroll_bytes <= 5120
    assert len(detector._frame_buf) < OPENWAKEWORD_FRAME_BYTES

    # Shut down cleanly (runs final reset on oww thread and closes executor)
    await detector.stop()
    assert detector._executor is None

    # Every predict and worker-thread reset ran on the SAME dedicated "oww" thread (never main)
    worker_tids = {tid for _, tid, _ in call_threads}
    assert len(worker_tids) == 1
    assert main_tid not in worker_tids
    assert all(name.startswith("oww") for _, _, name in call_threads)


def test_classify_gemini_api_error_categories() -> None:
    from google.genai import errors as genai_errors

    spending_err = genai_errors.APIError(
        1011,
        "Your project has exceeded its monthly spending cap. Please visit https://aistudio.google.com/spend",
    )
    is_fatal, msg = classify_gemini_api_error(spending_err)
    assert is_fatal is True
    assert "aistudio.google.com/spend" in msg
    assert "spending cap" in msg.lower()

    quota_err = genai_errors.APIError(429, "RESOURCE_EXHAUSTED: Quota exceeded for quota metric")
    is_fatal_q, msg_q = classify_gemini_api_error(quota_err)
    assert is_fatal_q is True
    assert "quota" in msg_q.lower()

    auth_err = genai_errors.APIError(403, "PERMISSION_DENIED: API key not valid")
    is_fatal_a, msg_a = classify_gemini_api_error(auth_err)
    assert is_fatal_a is True
    assert "api key" in msg_a.lower()

    # Transient network/websocket error (with digits 401 embedded inside an ID) -> not fatal
    transient_err = ConnectionError("ws 1006 abnormal close req=994012")
    is_fatal_t, msg_t = classify_gemini_api_error(transient_err)
    assert is_fatal_t is False
    assert "1006" in msg_t


async def test_gemini_live_stt_spending_cap_fires_on_error_and_gentle_backoff() -> None:
    from google.genai import errors as genai_errors

    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    observed_errors: list[tuple[str, bool]] = []

    async def on_error(msg: str, is_billing_or_auth: bool) -> None:
        observed_errors.append((msg, is_billing_or_auth))

    cap_exc = genai_errors.APIError(
        1011,
        "Your project has exceeded its monthly spending cap. Visit https://aistudio.google.com/spend",
    )
    fake_client = _FakeGenAIClient(
        [
            _FakeLiveContext(None, connect_error=cap_exc),
            _FakeLiveContext(None, connect_error=cap_exc),
            _FakeLiveContext(None, connect_error=cap_exc),
        ]
    )

    stt = GeminiLiveSTT(
        client=fake_client,
        on_error=on_error,
        max_reconnect_attempts=2,
        fatal_initial_backoff_s=15.0,
        fatal_max_backoff_s=60.0,
        sleep_fn=fake_sleep,
    )
    await stt.start()

    # Drain until max_reconnect_attempts terminates the stream
    out = [c async for c in stt.chunks()]
    assert out == []

    # Gentle backoff (15s -> 30s) instead of hammering every 0.5s
    assert sleep_delays == [15.0, 30.0]
    assert len(observed_errors) == 3
    assert all(is_fatal is True for _, is_fatal in observed_errors)
    assert all("aistudio.google.com/spend" in msg for msg, _ in observed_errors)
    assert stt.last_error is not None
    assert "spending cap" in stt.last_error.lower()

    # Fresh start() clears last_error
    await stt.stop()
    stt._injected_client = _FakeGenAIClient([_FakeLiveContext(_FakeLiveSession(hold_open=True))])
    await stt.start()
    assert stt.last_error is None
    await stt.stop()

