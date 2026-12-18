"""Async host-side IPC client for the GTK4 Wayland transparent overlay."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from jarvis.config import JarvisConfig
from jarvis.protocol import (
    AddAnnotationCommand,
    AnnotationKind,
    AssistantState,
    ClearAnnotationsCommand,
    HideConfirmCommand,
    OverlayCommand,
    OverlayEvent,
    OverlayPlanItem,
    OverlayReadyEvent,
    QuitCommand,
    SetStateCommand,
    SetTranscriptCommand,
    ShowConfirmCommand,
    decode_overlay_event,
    encode_overlay_command,
)

logger = logging.getLogger(__name__)

GTK_OVERLAY_SCRIPT = Path(__file__).resolve().parent / "gtk_overlay.py"
_DEFAULT_LAYER_SHELL_SO = "/usr/lib/libgtk4-layer-shell.so"

_STANDBY_STATE_KEY: AssistantState | str = getattr(
    AssistantState, "STANDBY", "standby"
)

STATE_GLOW_COLORS: dict[AssistantState | str, str] = {
    AssistantState.IDLE: "#64748B",
    _STANDBY_STATE_KEY: "#475569",
    AssistantState.LISTENING: "#38BDF8",
    AssistantState.THINKING: "#A855F7",
    AssistantState.ACTING: "#22C55E",
    AssistantState.PAUSED: "#F59E0B",
    AssistantState.CONFIRMING: "#FB7185",
    AssistantState.ERROR: "#EF4444",
}


class BaseOverlayClient(ABC):
    """Shared async interface and convenience helpers for overlay clients."""

    def __init__(self, config: JarvisConfig | None = None) -> None:
        self._config = config or JarvisConfig()
        self._event_queue: asyncio.Queue[OverlayEvent | None] = asyncio.Queue()
        self._ready_signal = asyncio.Event()
        self._ready_event: OverlayReadyEvent | None = None
        self._sentinel_sent = False

    @property
    def config(self) -> JarvisConfig:
        return self._config

    @property
    def ready_event(self) -> OverlayReadyEvent | None:
        return self._ready_event

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Whether the overlay client is currently active."""

    @abstractmethod
    async def start(self) -> None:
        """Start the overlay backend."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop the overlay backend and release resources."""

    @abstractmethod
    async def send(self, command: OverlayCommand) -> None:
        """Send a validated ``OverlayCommand`` to the overlay."""

    async def __aenter__(self) -> BaseOverlayClient:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.stop()

    def _enqueue_event(self, event: OverlayEvent) -> None:
        if isinstance(event, OverlayReadyEvent):
            self._ready_event = event
            self._ready_signal.set()
        self._event_queue.put_nowait(event)

    def _close_event_stream(self) -> None:
        if not self._sentinel_sent:
            self._sentinel_sent = True
            self._ready_signal.set()
            self._event_queue.put_nowait(None)

    async def wait_ready(self, timeout: float = 5.0) -> OverlayReadyEvent | None:
        """Wait for ``OverlayReadyEvent`` or return ``None`` on timeout/shutdown."""
        if self._ready_event is not None:
            return self._ready_event
        try:
            await asyncio.wait_for(self._ready_signal.wait(), timeout=timeout)
        except TimeoutError:
            return None
        return self._ready_event

    async def next_event(self, timeout: float | None = None) -> OverlayEvent | None:
        """Return the next ``OverlayEvent``, or ``None`` on EOF or timeout."""
        if timeout is None:
            return await self._event_queue.get()
        try:
            return await asyncio.wait_for(self._event_queue.get(), timeout=timeout)
        except TimeoutError:
            return None

    async def events(self) -> AsyncIterator[OverlayEvent]:
        """Async iterator yielding validated ``OverlayEvent``s until closed."""
        while True:
            event = await self._event_queue.get()
            if event is None:
                break
            yield event

    # -- Convenience command helpers ----------------------------------------

    async def set_state(
        self,
        state: AssistantState | str,
        *,
        glow_color: str | None = None,
        glow_intensity: float | None = None,
        status_text: str = "",
    ) -> None:
        resolved_state = (
            state if isinstance(state, AssistantState) else AssistantState(state)
        )
        state_val = resolved_state.value
        color = (
            glow_color
            or STATE_GLOW_COLORS.get(resolved_state)
            or STATE_GLOW_COLORS.get(state_val, "#38BDF8")
        )
        intensity = (
            float(glow_intensity)
            if glow_intensity is not None
            else (0.0 if state_val in ("standby", "idle") else 0.7)
        )
        await self.send(
            SetStateCommand(
                state=resolved_state,
                glow_color=color,
                glow_intensity=intensity,
                status_text=status_text,
            )
        )

    async def set_audio_level(
        self,
        level: float,
        *,
        state: AssistantState | str = AssistantState.LISTENING,
        glow_color: str | None = None,
        status_text: str = "",
    ) -> None:
        """Drive real-time orb voice reactivity smoothly via ``glow_intensity``.

        Maps normalized voice volume ``level`` (``0.0..1.0``) into ``0.35..1.0``
        (or ``0.0`` if ``state`` is ``standby``/``idle``) using a standard
        ``SetStateCommand`` with zero protocol changes.
        """
        resolved_state = (
            state if isinstance(state, AssistantState) else AssistantState(state)
        )
        clamped = max(0.0, min(1.0, float(level)))
        intensity = (
            0.0
            if resolved_state.value in ("standby", "idle")
            else (0.35 + 0.65 * clamped)
        )
        await self.set_state(
            resolved_state,
            glow_color=glow_color,
            glow_intensity=intensity,
            status_text=status_text,
        )

    async def set_transcript(
        self,
        text: str = "",
        *,
        is_final: bool = False,
        assistant_status: str = "",
    ) -> None:
        await self.send(
            SetTranscriptCommand(
                text=text,
                is_final=is_final,
                assistant_status=assistant_status,
            )
        )

    async def add_annotation(
        self,
        annotation: AddAnnotationCommand | OverlayPlanItem | None = None,
        *,
        id: str | None = None,
        kind: AnnotationKind | str | None = None,
        x: int | None = None,
        y: int | None = None,
        width: int | None = None,
        height: int | None = None,
        x2: int | None = None,
        y2: int | None = None,
        radius: int | None = None,
        label: str = "",
        text: str = "",
        color: str = "#38BDF8",
        ttl_ms: int = 5000,
    ) -> str:
        """Send an ``AddAnnotationCommand`` and return its annotation ID."""
        if isinstance(annotation, AddAnnotationCommand):
            cmd = annotation
        elif isinstance(annotation, OverlayPlanItem):
            ann_id = id or f"ann-{uuid.uuid4().hex[:8]}"
            cmd = annotation.to_command(ann_id)
        else:
            if kind is None or x is None or y is None:
                raise ValueError(
                    "add_annotation requires either an AddAnnotationCommand/"
                    "OverlayPlanItem or explicit kind, x, and y arguments"
                )
            resolved_kind = (
                kind if isinstance(kind, AnnotationKind) else AnnotationKind(kind)
            )
            ann_id = id or f"ann-{uuid.uuid4().hex[:8]}"
            cmd = AddAnnotationCommand(
                id=ann_id,
                kind=resolved_kind,
                x=x,
                y=y,
                width=width,
                height=height,
                x2=x2,
                y2=y2,
                radius=radius,
                label=label,
                text=text,
                color=color,
                ttl_ms=ttl_ms,
            )
        await self.send(cmd)
        return cmd.id

    async def clear_annotations(self, ids: list[str] | None = None) -> None:
        await self.send(ClearAnnotationsCommand(ids=ids))

    async def show_confirm(
        self,
        action_id: str,
        summary: str,
        risk_reason: str = "",
    ) -> None:
        await self.send(
            ShowConfirmCommand(
                action_id=action_id,
                summary=summary,
                risk_reason=risk_reason,
            )
        )

    async def hide_confirm(self, action_id: str | None = None) -> None:
        await self.send(HideConfirmCommand(action_id=action_id))


class NoopOverlayClient(BaseOverlayClient):
    """Headless no-op overlay client used when overlay is disabled or no Wayland display."""

    def __init__(self, config: JarvisConfig | None = None) -> None:
        super().__init__(config=config)
        self._running = False
        self.sent_commands: list[OverlayCommand] = []

    @property
    def is_running(self) -> bool:
        return self._running

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._sentinel_sent = False
        self._ready_signal.set()

    async def stop(self) -> None:
        self._running = False
        self._close_event_stream()

    async def send(self, command: OverlayCommand) -> None:
        # Validate serialization even in no-op mode so protocol mismatches surface early
        encode_overlay_command(command)
        self.sent_commands.append(command)

    def push_event(self, event: OverlayEvent) -> None:
        """Inject a synthetic ``OverlayEvent`` (primarily for headless tests)."""
        self._enqueue_event(event)


class OverlayClient(BaseOverlayClient):
    """Async client managing the GTK4 layer-shell overlay subprocess via JSONL stdio."""

    def __init__(
        self,
        config: JarvisConfig | None = None,
        *,
        python_executable: str | None = None,
        script_path: str | Path | None = None,
        extra_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        stop_timeout_s: float = 2.0,
    ) -> None:
        super().__init__(config=config)
        self._python_executable = python_executable or self._config.overlay_python
        self._script_path = Path(script_path) if script_path is not None else GTK_OVERLAY_SCRIPT
        self._extra_args = tuple(extra_args)
        self._env_overrides = dict(env) if env is not None else None
        self._stop_timeout_s = max(0.1, float(stop_timeout_s))

        self._process: asyncio.subprocess.Process | None = None
        self._write_lock = asyncio.Lock()
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    def _build_env(self) -> dict[str, str]:
        child_env = dict(os.environ)
        if self._env_overrides:
            child_env.update(self._env_overrides)
        # Ensure libgtk4-layer-shell preloads ahead of libwayland-client for real overlay script
        if (
            self._script_path.resolve() == GTK_OVERLAY_SCRIPT.resolve()
            and os.path.exists(_DEFAULT_LAYER_SHELL_SO)
        ):
            existing = child_env.get("LD_PRELOAD", "").strip()
            if _DEFAULT_LAYER_SHELL_SO not in existing.split(":"):
                child_env["LD_PRELOAD"] = (
                    f"{_DEFAULT_LAYER_SHELL_SO}:{existing}"
                    if existing
                    else _DEFAULT_LAYER_SHELL_SO
                )
        return child_env

    def _build_argv(self) -> list[str]:
        argv = [
            self._python_executable,
            "-u",
            str(self._script_path),
        ]
        if self._script_path.resolve() == GTK_OVERLAY_SCRIPT.resolve():
            assistant_name = str(getattr(self._config, "assistant_name", "Jarvis"))
            wake_word = str(getattr(self._config, "wake_word", "hey jarvis"))
            argv.extend(
                [
                    "--double-esc-window",
                    str(self._config.double_esc_window_s),
                    "--name",
                    assistant_name,
                    "--wake-word",
                    wake_word,
                ]
            )
        argv.extend(self._extra_args)
        return argv

    async def start(self) -> None:
        if self.is_running:
            return
        self._sentinel_sent = False
        self._ready_event = None
        self._ready_signal.clear()

        argv = self._build_argv()
        child_env = self._build_env()
        logger.debug("Starting overlay subprocess: %s", argv)

        self._process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=child_env,
        )
        self._stdout_task = asyncio.create_task(
            self._read_stdout_loop(), name="overlay-stdout-reader"
        )
        self._stderr_task = asyncio.create_task(
            self._read_stderr_loop(), name="overlay-stderr-reader"
        )

    async def send(self, command: OverlayCommand) -> None:
        wire = encode_overlay_command(command) + "\n"
        proc = self._process
        if proc is None or proc.returncode is not None or proc.stdin is None:
            logger.debug(
                "Dropping overlay command %s: subprocess not running",
                getattr(command, "type", type(command).__name__),
            )
            return
        async with self._write_lock:
            stdin = proc.stdin
            if stdin is None or stdin.is_closing():
                return
            try:
                stdin.write(wire.encode("utf-8"))
                await stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                logger.warning("Overlay stdin write failed: %s", exc)

    async def stop(self) -> None:
        proc = self._process
        if proc is not None:
            if proc.returncode is None:
                with contextlib.suppress(Exception):
                    await self.send(QuitCommand())
                if proc.stdin is not None and not proc.stdin.is_closing():
                    with contextlib.suppress(Exception):
                        proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=self._stop_timeout_s)
                except TimeoutError:
                    logger.warning("Overlay did not exit on quit; terminating")
                    with contextlib.suppress(ProcessLookupError):
                        proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=1.0)
                    except TimeoutError:
                        with contextlib.suppress(ProcessLookupError):
                            proc.kill()
                        await proc.wait()

        for task in (self._stdout_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

        self._stdout_task = None
        self._stderr_task = None
        self._process = None
        self._close_event_stream()

    async def _read_stdout_loop(self) -> None:
        proc = self._process
        if proc is None or proc.stdout is None:
            self._close_event_stream()
            return
        try:
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                text = raw_line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    event = decode_overlay_event(text)
                except Exception as exc:
                    logger.warning(
                        "Ignoring malformed overlay event %r: %s", text, exc
                    )
                    continue
                self._enqueue_event(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Overlay stdout reader error: %s", exc)
        finally:
            self._close_event_stream()

    async def _read_stderr_loop(self) -> None:
        proc = self._process
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                raw_line = await proc.stderr.readline()
                if not raw_line:
                    break
                msg = raw_line.decode("utf-8", errors="replace").rstrip()
                if msg:
                    logger.debug("[gtk_overlay stderr] %s", msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Overlay stderr reader error: %s", exc)


def create_overlay_client(
    config: JarvisConfig | None = None,
    *,
    force_real: bool = False,
    **kwargs: Any,
) -> BaseOverlayClient:
    """Create an ``OverlayClient`` or fall back cleanly to ``NoopOverlayClient``.

    Falls back to ``NoopOverlayClient`` when ``config.overlay_enabled`` is
    ``False``, when no Wayland display (``WAYLAND_DISPLAY``) is present, or when
    ``config.overlay_python`` is missing (unless ``force_real=True``).
    """
    cfg = config or JarvisConfig()
    if not cfg.overlay_enabled:
        logger.info("Overlay disabled via config; using NoopOverlayClient")
        return NoopOverlayClient(config=cfg)

    if not force_real:
        wayland_display = os.environ.get("WAYLAND_DISPLAY", "").strip()
        if not wayland_display:
            logger.info(
                "WAYLAND_DISPLAY not set; falling back to NoopOverlayClient"
            )
            return NoopOverlayClient(config=cfg)
        python_bin = kwargs.get("python_executable") or cfg.overlay_python
        if not Path(python_bin).is_file():
            logger.warning(
                "Overlay python executable %r not found; falling back to NoopOverlayClient",
                python_bin,
            )
            return NoopOverlayClient(config=cfg)

    return OverlayClient(config=cfg, **kwargs)
