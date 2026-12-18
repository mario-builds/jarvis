"""Continuous Wayland/Hyprland screen capture and desktop context reader.

Captures live frames via ``grim -s <scale> -t jpeg -q <quality> -`` (downscaling
and JPEG-encoding natively in C for minimal latency, with automatic PPM fallback),
computes fast downscaled numpy L1 frame-diff scores, tracks frame age for fresh
frame reuse, and enriches each ``ScreenFrame`` with Hyprland monitor, active
window, and cursor metadata.
"""

from __future__ import annotations

import asyncio
import collections
import inspect
import io
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any, Literal

import numpy as np
from PIL import Image

from jarvis.config import JarvisConfig
from jarvis.desktop.hypr_ipc import HyprlandIPC
from jarvis.protocol import ActiveWindowInfo, MonitorInfo, ScreenFrame

logger = logging.getLogger(__name__)

# Downscaled grayscale thumbnail resolution used for fast L1 frame diffing.
DIFF_THUMB_SIZE: tuple[int, int] = (96, 54)
CaptureFormat = Literal["jpeg", "png"]

CommandRunner = Callable[[Sequence[str]], Awaitable[tuple[int, bytes, bytes]]]
CaptureProvider = Callable[[MonitorInfo | None], Awaitable[bytes]]
MonitorsProvider = Callable[[], Awaitable[list[MonitorInfo]]]
ActiveWindowProvider = Callable[[], Awaitable[ActiveWindowInfo | None]]
CursorProvider = Callable[[], Awaitable[tuple[int, int]]]
FrameCallback = Callable[[ScreenFrame], Any]


async def run_command_async(
    cmd: Sequence[str],
    *,
    stdin: bytes | None = None,
    timeout_s: float = 5.0,
    capture_stdout: bool = True,
) -> tuple[int, bytes, bytes]:
    """Execute a subprocess asynchronously without blocking the event loop."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE if capture_stdout else asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(input=stdin),
            timeout=timeout_s,
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        raise TimeoutError(f"Command timed out after {timeout_s:.1f}s: {' '.join(cmd)}")
    return (
        proc.returncode if proc.returncode is not None else -1,
        stdout or b"",
        stderr or b"",
    )


# ---------------------------------------------------------------------------
# Hyprland JSON parsers & grim command builder
# ---------------------------------------------------------------------------


def parse_monitors_json(raw: str | bytes | list[dict[str, Any]]) -> list[MonitorInfo]:
    """Parse ``hyprctl monitors -j`` JSON output into ``MonitorInfo`` models."""
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            return []
        data = json.loads(text)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        data = json.loads(text)
    else:
        data = raw

    if not isinstance(data, list):
        return []

    monitors: list[MonitorInfo] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        width = int(item.get("width", 0))
        height = int(item.get("height", 0))
        if not name or width <= 0 or height <= 0:
            continue

        reserved = item.get("reserved") or [0, 0, 0, 0]
        if isinstance(reserved, (list, tuple)) and len(reserved) == 4:
            # Hyprland reports reserved as [left, top, right, bottom].
            res_left = max(0, int(reserved[0]))
            res_top = max(0, int(reserved[1]))
            res_right = max(0, int(reserved[2]))
            res_bottom = max(0, int(reserved[3]))
        else:
            res_left = res_top = res_right = res_bottom = 0

        scale = float(item.get("scale", 1.0))
        if scale <= 0.0:
            scale = 1.0

        monitors.append(
            MonitorInfo(
                name=name,
                x=int(item.get("x", 0)),
                y=int(item.get("y", 0)),
                width=width,
                height=height,
                scale=scale,
                focused=bool(item.get("focused", False)),
                reserved_left=res_left,
                reserved_top=res_top,
                reserved_right=res_right,
                reserved_bottom=res_bottom,
            )
        )
    return monitors


def select_primary_monitor(monitors: Sequence[MonitorInfo]) -> MonitorInfo | None:
    """Return the currently focused monitor, falling back to the first monitor."""
    for monitor in monitors:
        if monitor.focused:
            return monitor
    return monitors[0] if monitors else None


def parse_active_window_json(
    raw: str | bytes | dict[str, Any],
) -> ActiveWindowInfo | None:
    """Parse ``hyprctl activewindow -j`` JSON output into ``ActiveWindowInfo``.

    Returns ``None`` when no window is currently focused (Hyprland outputs ``{}``).
    """
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            return None
        data = json.loads(text)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        data = json.loads(text)
    else:
        data = raw

    if not isinstance(data, dict) or not data:
        return None

    title = str(data.get("title") or "")
    window_class = str(data.get("class") or data.get("window_class") or "")
    address = str(data.get("address") or "")
    raw_pid = data.get("pid")
    pid = int(raw_pid) if isinstance(raw_pid, int) and raw_pid > 0 else None

    if not (title or window_class or address or pid is not None):
        return None

    at = data.get("at") or [0, 0]
    size = data.get("size") or [0, 0]
    x = int(at[0]) if isinstance(at, (list, tuple)) and len(at) >= 2 else int(data.get("x", 0))
    y = int(at[1]) if isinstance(at, (list, tuple)) and len(at) >= 2 else int(data.get("y", 0))
    width = (
        max(0, int(size[0]))
        if isinstance(size, (list, tuple)) and len(size) >= 2
        else max(0, int(data.get("width", 0)))
    )
    height = (
        max(0, int(size[1]))
        if isinstance(size, (list, tuple)) and len(size) >= 2
        else max(0, int(data.get("height", 0)))
    )

    workspace = data.get("workspace")
    workspace_id: int | None = None
    if isinstance(workspace, dict) and workspace.get("id") is not None:
        workspace_id = int(workspace["id"])
    elif data.get("workspace_id") is not None:
        workspace_id = int(data["workspace_id"])

    return ActiveWindowInfo(
        title=title,
        window_class=window_class,
        pid=pid,
        address=address,
        workspace_id=workspace_id,
        x=x,
        y=y,
        width=width,
        height=height,
    )


def parse_cursorpos_json(raw: str | bytes | dict[str, Any]) -> tuple[int, int]:
    """Parse ``hyprctl cursorpos -j`` JSON (or plain ``"x, y"``) into ``(x, y)``."""
    if isinstance(raw, dict):
        return int(raw["x"]), int(raw["y"])

    text = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, (bytes, bytearray)) else raw.strip()
    if not text:
        raise ValueError("Empty cursorpos output")

    if text.startswith("{"):
        data = json.loads(text)
        return int(data["x"]), int(data["y"])

    parts = text.split(",")
    if len(parts) == 2:
        return int(parts[0].strip()), int(parts[1].strip())

    raise ValueError(f"Unrecognized cursorpos output: {text!r}")


def build_grim_command(
    monitor: MonitorInfo | None,
    *,
    monitors_count: int = 1,
    max_width: int = 1280,
    jpeg_quality: int = 75,
    image_format: str = "jpeg",
    png_level: int = 1,
) -> list[str]:
    """Build a fast ``grim`` command that downscales and encodes natively in C.

    Supports fast JPEG (``-t jpeg -q <quality>``) for continuous streaming and
    fast low-compression PNG (``-t png -l <level>``) for multi-step Computer Use
    tool results without a ``JPEG -> PIL decode -> PIL PNG`` round-trip.
    """
    cmd: list[str] = ["grim"]

    if monitor is not None and monitors_count > 1:
        cmd.extend(["-o", monitor.name])

    if monitor is not None and monitor.width > max_width:
        mon_scale = monitor.scale if monitor.scale > 0.0 else 1.0
        logical_w = monitor.width / mon_scale
        factor = min(mon_scale, max_width / max(1.0, logical_w))
        if factor > 0.0 and abs(factor - mon_scale) > 1e-3:
            factor_str = f"{factor:.4f}".rstrip("0").rstrip(".")
            cmd.extend(["-s", factor_str])

    if image_format == "jpeg":
        cmd.extend(["-t", "jpeg", "-q", str(jpeg_quality), "-"])
    elif image_format == "png":
        level = max(0, min(9, int(png_level)))
        cmd.extend(["-t", "png", "-l", str(level), "-"])
    else:
        cmd.extend(["-t", image_format, "-"])
    return cmd


# ---------------------------------------------------------------------------
# Image processing & L1 diff scoring
# ---------------------------------------------------------------------------


def make_diff_thumbnail(image: Image.Image, size: tuple[int, int] = DIFF_THUMB_SIZE) -> np.ndarray:
    """Create a small float32 grayscale thumbnail for fast L1 diff scoring."""
    gray = image.convert("L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32)


def compute_frame_diff(prev_thumb: np.ndarray | None, curr_thumb: np.ndarray) -> float:
    """Compute normalized L1 difference in ``[0.0, 1.0]`` between two thumbnails.

    Returns ``1.0`` when ``prev_thumb`` is ``None`` (initial frame) or shapes differ.
    """
    if prev_thumb is None or prev_thumb.shape != curr_thumb.shape:
        return 1.0
    diff = float(np.mean(np.abs(curr_thumb - prev_thumb)) / 255.0)
    if diff < 0.0:
        return 0.0
    if diff > 1.0:
        return 1.0
    return diff


def process_captured_image(
    raw_bytes: bytes,
    *,
    max_width: int,
    jpeg_quality: int,
    prev_thumb: np.ndarray | None = None,
    output_format: CaptureFormat = "jpeg",
    png_level: int = 1,
) -> tuple[bytes, int, int, float, np.ndarray]:
    """Decode raw image (JPEG/PNG/PPM), resize if needed, encode target format & compute L1 diff.

    Fast paths:
    - When ``output_format == "jpeg"`` and ``raw_bytes`` is already a JPEG with
      ``width <= max_width``, preserves grim's C-encoded bytes directly and uses
      libjpeg-turbo DCT ``draft("L", ...)`` scaling for sub-millisecond diffing.
    - When ``output_format == "png"`` and ``raw_bytes`` is already a PNG with
      ``width <= max_width``, preserves grim's C-encoded PNG bytes directly
      without re-encoding in PIL.
    """
    is_jpeg = len(raw_bytes) >= 2 and raw_bytes[0] == 0xFF and raw_bytes[1] == 0xD8
    is_png = len(raw_bytes) >= 8 and raw_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        width, height = opened.size

        if output_format == "jpeg" and is_jpeg and width <= max_width:
            opened.draft("L", DIFF_THUMB_SIZE)
            thumb = make_diff_thumbnail(opened)
            diff_score = compute_frame_diff(prev_thumb, thumb)
            return raw_bytes, width, height, diff_score, thumb

        if output_format == "png" and is_png and width <= max_width:
            thumb = make_diff_thumbnail(opened)
            diff_score = compute_frame_diff(prev_thumb, thumb)
            return raw_bytes, width, height, diff_score, thumb

        img = opened.convert("RGB") if opened.mode != "RGB" else opened.copy()

    if img.width > max_width:
        scale = max_width / float(img.width)
        new_w = max_width
        new_h = max(1, round(img.height * scale))
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    width, height = img.size
    thumb = make_diff_thumbnail(img)
    diff_score = compute_frame_diff(prev_thumb, thumb)

    buf = io.BytesIO()
    if output_format == "png":
        img.save(buf, format="PNG", compress_level=max(0, min(9, int(png_level))))
    else:
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=False)
    return buf.getvalue(), width, height, diff_score, thumb


# ---------------------------------------------------------------------------
# ScreenReader
# ---------------------------------------------------------------------------


class ScreenReader:
    """Continuous async Wayland/Hyprland screen capture stream.

    Supports both background streaming (``start()`` / ``stop()`` / ``frames()``)
    and on-demand capture (``capture_now()`` / ``get_or_capture_frame()``). All
    external tools (``grim``, ``hyprctl``, ``cua-driver``) can be replaced via
    injected providers or ``command_runner`` for deterministic unit testing.
    """

    def __init__(
        self,
        config: JarvisConfig | None = None,
        *,
        buffer_size: int = 16,
        capture_provider: CaptureProvider | None = None,
        monitors_provider: MonitorsProvider | None = None,
        active_window_provider: ActiveWindowProvider | None = None,
        cursor_provider: CursorProvider | None = None,
        command_runner: CommandRunner | None = None,
        hypr_ipc: HyprlandIPC | None = None,
        on_frame: FrameCallback | None = None,
        monitor_refresh_interval_s: float = 10.0,
    ) -> None:
        self._config = config or JarvisConfig()
        self._has_custom_runner = command_runner is not None
        self._command_runner: CommandRunner = command_runner or run_command_async
        self._hypr_ipc: HyprlandIPC | None = (
            hypr_ipc if hypr_ipc is not None else (None if command_runner is not None else HyprlandIPC())
        )
        self._capture_provider = capture_provider
        self._monitors_provider = monitors_provider
        self._active_window_provider = active_window_provider
        self._cursor_provider = cursor_provider
        self._on_frame = on_frame
        self._monitor_refresh_interval_s = monitor_refresh_interval_s

        self._ring_buffer: collections.deque[ScreenFrame] = collections.deque(
            maxlen=max(1, buffer_size)
        )
        self._latest_frame: ScreenFrame | None = None
        self._latest_frame_monotonic: float | None = None
        self._last_thumb: np.ndarray | None = None
        self._monitors: list[MonitorInfo] = []
        self._primary_monitor: MonitorInfo | None = None
        self._last_monitor_refresh: float = 0.0
        self._grim_jpeg_supported: bool = True

        self._subscribers: set[asyncio.Queue[ScreenFrame]] = set()
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._capture_lock = asyncio.Lock()

    @property
    def config(self) -> JarvisConfig:
        return self._config

    @property
    def latest_frame(self) -> ScreenFrame | None:
        return self._latest_frame

    @property
    def latest_frame_age_s(self) -> float | None:
        """Age in seconds since the latest captured frame, or ``None`` if no frame yet."""
        if self._latest_frame is None:
            return None
        if self._latest_frame_monotonic is not None:
            return max(0.0, time.monotonic() - self._latest_frame_monotonic)
        return max(0.0, time.time() - self._latest_frame.timestamp)

    @property
    def recent_frames(self) -> list[ScreenFrame]:
        return list(self._ring_buffer)

    @property
    def monitors(self) -> list[MonitorInfo]:
        return list(self._monitors)

    @property
    def primary_monitor(self) -> MonitorInfo | None:
        return self._primary_monitor

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def is_frame_changed(self, frame: ScreenFrame) -> bool:
        """Return True if ``frame.diff_score`` meets or exceeds ``frame_diff_threshold``."""
        return frame.diff_score >= self._config.frame_diff_threshold

    def get_fresh_frame(self, max_age_s: float = 0.5) -> ScreenFrame | None:
        """Return ``latest_frame`` if it is at most ``max_age_s`` seconds old, else ``None``."""
        age = self.latest_frame_age_s
        if self._latest_frame is not None and age is not None and age <= max_age_s:
            return self._latest_frame
        return None

    async def get_or_capture_frame(
        self,
        max_age_s: float = 0.5,
        *,
        force: bool = False,
        image_format: CaptureFormat = "jpeg",
        max_width: int | None = None,
    ) -> ScreenFrame:
        """Return a fresh cached frame matching ``image_format`` and ``max_width`` if within ``max_age_s``."""
        effective_max_width = max_width if max_width is not None else self._config.capture_max_width
        if not force:
            fresh = self.get_fresh_frame(max_age_s=max_age_s)
            if fresh is not None and fresh.width <= effective_max_width:
                is_png = fresh.jpeg_bytes[:8] == b"\x89PNG\r\n\x1a\n"
                if (image_format == "png" and is_png) or (image_format == "jpeg" and not is_png):
                    return fresh
        return await self.capture_now(image_format=image_format, max_width=max_width)

    async def query_monitors(self) -> list[MonitorInfo]:
        """Query connected Hyprland monitors and update cached monitor state."""
        if self._monitors_provider is not None:
            monitors = list(await self._monitors_provider())
        elif self._hypr_ipc is not None and self._hypr_ipc.available:
            try:
                monitors = await self._hypr_ipc.get_monitors()
            except Exception as exc:
                logger.debug("HyprlandIPC j/monitors failed, falling back to hyprctl: %s", exc)
                rc, stdout, stderr = await self._command_runner(["hyprctl", "monitors", "-j"])
                if rc != 0:
                    raise RuntimeError(
                        f"hyprctl monitors -j failed (rc={rc}): "
                        f"{stderr.decode('utf-8', errors='replace').strip()}"
                    )
                monitors = parse_monitors_json(stdout)
        else:
            rc, stdout, stderr = await self._command_runner(["hyprctl", "monitors", "-j"])
            if rc != 0:
                raise RuntimeError(
                    f"hyprctl monitors -j failed (rc={rc}): "
                    f"{stderr.decode('utf-8', errors='replace').strip()}"
                )
            monitors = parse_monitors_json(stdout)

        self._monitors = monitors
        self._primary_monitor = select_primary_monitor(monitors)
        self._last_monitor_refresh = time.monotonic()
        return monitors

    async def query_primary_monitor(self, *, force_refresh: bool = False) -> MonitorInfo | None:
        """Return the focused/primary monitor, refreshing from Hyprland if stale."""
        now = time.monotonic()
        stale = (
            force_refresh
            or self._primary_monitor is None
            or (now - self._last_monitor_refresh) >= self._monitor_refresh_interval_s
        )
        if stale:
            try:
                await self.query_monitors()
            except Exception as exc:
                logger.warning("Failed to refresh Hyprland monitors: %s", exc)
        return self._primary_monitor

    async def query_active_window(self) -> ActiveWindowInfo | None:
        """Query currently focused Hyprland window metadata."""
        if self._active_window_provider is not None:
            return await self._active_window_provider()

        if self._hypr_ipc is not None and self._hypr_ipc.available:
            try:
                return await self._hypr_ipc.get_active_window()
            except Exception as exc:
                logger.debug("HyprlandIPC j/activewindow failed, falling back to hyprctl: %s", exc)

        rc, stdout, stderr = await self._command_runner(["hyprctl", "activewindow", "-j"])
        if rc != 0:
            logger.debug(
                "hyprctl activewindow -j returned rc=%d: %s",
                rc,
                stderr.decode("utf-8", errors="replace").strip(),
            )
            return None
        return parse_active_window_json(stdout)

    async def query_cursor_pos(self) -> tuple[int, int]:
        """Query current global cursor coordinates from Hyprland."""
        if self._cursor_provider is not None:
            x, y = await self._cursor_provider()
            return int(x), int(y)

        if self._hypr_ipc is not None and self._hypr_ipc.available:
            try:
                return await self._hypr_ipc.get_cursor_pos()
            except Exception as exc:
                logger.debug("HyprlandIPC j/cursorpos failed, falling back to hyprctl: %s", exc)

        rc, stdout, stderr = await self._command_runner(["hyprctl", "cursorpos", "-j"])
        if rc != 0:
            raise RuntimeError(
                f"hyprctl cursorpos -j failed (rc={rc}): "
                f"{stderr.decode('utf-8', errors='replace').strip()}"
            )
        return parse_cursorpos_json(stdout)

    async def _capture_raw_bytes(
        self,
        monitor: MonitorInfo | None,
        *,
        image_format: CaptureFormat = "jpeg",
        png_level: int = 1,
        max_width: int | None = None,
    ) -> bytes:
        if self._capture_provider is not None:
            return await self._capture_provider(monitor)

        effective_max_width = max_width if max_width is not None else self._config.capture_max_width
        if image_format == "png":
            img_fmt = "png"
        else:
            img_fmt = "jpeg" if self._grim_jpeg_supported else "ppm"

        cmd = build_grim_command(
            monitor,
            monitors_count=len(self._monitors),
            max_width=effective_max_width,
            jpeg_quality=self._config.capture_jpeg_quality,
            image_format=img_fmt,
            png_level=png_level,
        )

        rc, stdout, stderr = await self._command_runner(cmd)
        if (rc != 0 or not stdout) and img_fmt == "jpeg":
            # Automatic fallback to uncompressed PPM if grim lacks JPEG support.
            logger.debug(
                "grim JPEG capture failed (rc=%d), falling back to PPM: %s",
                rc,
                stderr.decode("utf-8", errors="replace").strip(),
            )
            self._grim_jpeg_supported = False
            fallback_cmd = build_grim_command(
                monitor,
                monitors_count=len(self._monitors),
                max_width=effective_max_width,
                jpeg_quality=self._config.capture_jpeg_quality,
                image_format="ppm",
            )
            rc, stdout, stderr = await self._command_runner(fallback_cmd)
            cmd = fallback_cmd

        if rc != 0 or not stdout:
            raise RuntimeError(
                f"{' '.join(cmd)} failed (rc={rc}): "
                f"{stderr.decode('utf-8', errors='replace').strip()}"
            )
        return stdout

    async def _safe_query_active_window(self) -> ActiveWindowInfo | None:
        try:
            return await self.query_active_window()
        except Exception as exc:
            logger.debug("Ignoring active window query failure: %s", exc)
            return None

    async def _safe_query_cursor_pos(self) -> tuple[int, int]:
        try:
            return await self.query_cursor_pos()
        except Exception as exc:
            logger.debug("Ignoring cursor position query failure: %s", exc)
            return (0, 0)

    async def capture_now(
        self,
        *,
        force_refresh_monitor: bool = False,
        image_format: CaptureFormat = "jpeg",
        png_level: int = 1,
        max_width: int | None = None,
    ) -> ScreenFrame:
        """Capture a single fresh ``ScreenFrame`` immediately.

        Pass ``image_format="png"`` to capture directly via ``grim -s <scale> -t png -l 1 -``
        (avoiding JPEG -> PIL -> PNG re-encoding for Computer Use tool results), and optional
        ``max_width`` (e.g. ``768`` for low-token Live streaming vs ``1280`` for precision clicks).
        """
        effective_max_width = max_width if max_width is not None else self._config.capture_max_width
        async with self._capture_lock:
            started_mono = time.monotonic()
            monitor = await self.query_primary_monitor(force_refresh=force_refresh_monitor)
            raw_bytes, active_window, cursor_pos = await asyncio.gather(
                self._capture_raw_bytes(
                    monitor,
                    image_format=image_format,
                    png_level=png_level,
                    max_width=effective_max_width,
                ),
                self._safe_query_active_window(),
                self._safe_query_cursor_pos(),
            )
            ts = time.time()

            jpeg_bytes, width, height, diff_score, thumb = await asyncio.to_thread(
                process_captured_image,
                raw_bytes,
                max_width=effective_max_width,
                jpeg_quality=self._config.capture_jpeg_quality,
                prev_thumb=self._last_thumb,
                output_format=image_format,
                png_level=png_level,
            )

            frame = ScreenFrame(
                timestamp=ts,
                width=width,
                height=height,
                jpeg_bytes=jpeg_bytes,
                active_window=active_window,
                cursor_x=cursor_pos[0],
                cursor_y=cursor_pos[1],
                diff_score=diff_score,
                monitor=monitor,
            )
            self._last_thumb = thumb
            self._latest_frame = frame
            self._latest_frame_monotonic = time.monotonic()
            self._ring_buffer.append(frame)
            logger.debug(
                "Captured %s frame %dx%d (%d bytes, diff=%.3f) in %.1fms",
                image_format,
                width,
                height,
                len(jpeg_bytes),
                diff_score,
                (self._latest_frame_monotonic - started_mono) * 1000.0,
            )

        self._publish(frame)
        if self._on_frame is not None:
            result = self._on_frame(frame)
            if inspect.isawaitable(result):
                await result
        return frame

    def _publish(self, frame: ScreenFrame) -> None:
        for queue in list(self._subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(frame)
            except asyncio.QueueFull:
                pass

    def subscribe(self, maxsize: int = 4) -> asyncio.Queue[ScreenFrame]:
        """Subscribe to live frames with a bounded drop-oldest queue."""
        queue: asyncio.Queue[ScreenFrame] = asyncio.Queue(maxsize=max(1, maxsize))
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[ScreenFrame]) -> None:
        """Remove a previously registered frame subscription queue."""
        self._subscribers.discard(queue)

    async def frames(self, *, only_changed: bool = False) -> AsyncIterator[ScreenFrame]:
        """Yield frames as they arrive while the reader is running."""
        queue = self.subscribe()
        try:
            while True:
                frame = await queue.get()
                if not only_changed or self.is_frame_changed(frame):
                    yield frame
        finally:
            self.unsubscribe(queue)

    async def start(self) -> None:
        """Start the background continuous capture loop at ``config.capture_fps``."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._capture_loop(), name="jarvis-screen-reader")

    async def stop(self) -> None:
        """Stop the background continuous capture loop cleanly."""
        self._stop_event.set()
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _capture_loop(self) -> None:
        interval = 1.0 / self._config.capture_fps
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                await self.capture_now()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Screen capture iteration failed: %s", exc)

            elapsed = time.monotonic() - started
            sleep_s = max(0.0, interval - elapsed)
            if sleep_s > 0:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_s)
                except asyncio.TimeoutError:
                    pass

    async def get_semantic_context(
        self,
        *,
        include_a11y: bool = False,
        a11y_timeout_s: float = 2.0,
    ) -> dict[str, Any]:
        """Gather lightweight desktop semantic context without blocking vision capture.

        Always includes active window title/class/bounds, monitor geometry, and cursor
        position. Only invokes ``cua-driver`` AT-SPI snapshot when ``include_a11y=True``.
        """
        monitor, active_window, cursor_pos = await asyncio.gather(
            self.query_primary_monitor(),
            self._safe_query_active_window(),
            self._safe_query_cursor_pos(),
        )

        context: dict[str, Any] = {
            "active_window": active_window.model_dump() if active_window is not None else None,
            "window_title": active_window.title if active_window is not None else "",
            "window_class": active_window.window_class if active_window is not None else "",
            "cursor": {"x": cursor_pos[0], "y": cursor_pos[1]},
            "monitor": monitor.model_dump() if monitor is not None else None,
            "a11y": None,
        }

        if include_a11y:
            try:
                rc, stdout, stderr = await asyncio.wait_for(
                    self._command_runner(["cua-driver", "snapshot", "--json"]),
                    timeout=a11y_timeout_s,
                )
                if rc == 0 and stdout:
                    text = stdout.decode("utf-8", errors="replace").strip()
                    try:
                        context["a11y"] = json.loads(text)
                    except json.JSONDecodeError:
                        context["a11y"] = text
                else:
                    context["a11y_error"] = (
                        stderr.decode("utf-8", errors="replace").strip()
                        or f"cua-driver exited with status {rc}"
                    )
            except Exception as exc:
                context["a11y_error"] = str(exc)

        return context

    async def __aenter__(self) -> ScreenReader:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()
