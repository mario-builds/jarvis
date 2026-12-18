"""Direct Hyprland Unix socket IPC (zero subprocess forks) and live event listener.

Connects directly to:
- ``$XDG_RUNTIME_DIR/hypr/$HYPRLAND_INSTANCE_SIGNATURE/.socket.sock`` for <2ms
  JSON queries (``j/monitors``, ``j/activewindow``, ``j/cursorpos``, ``j/clients``)
  and dispatchers (``dispatch ...``).
- ``$XDG_RUNTIME_DIR/hypr/$HYPRLAND_INSTANCE_SIGNATURE/.socket2.sock`` for
  persistent <1ms streaming window/workspace events (``event>>data``).
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from jarvis.protocol import ActiveWindowInfo, MonitorInfo

logger = logging.getLogger(__name__)

HyprDispatchSyntax = Literal["lua", "legacy"]


def is_hypr_reply_ok(reply: str) -> bool:
    """Return True if a Hyprland IPC dispatch reply indicates success."""
    text = reply.strip().lower()
    if text in ("ok", "true", "nil", ""):
        return True
    return False


def resolve_hyprland_socket_paths(
    *,
    env: dict[str, str] | os._Environ[str] | None = None,
) -> tuple[Path | None, Path | None]:
    """Resolve Hyprland ``.socket.sock`` and ``.socket2.sock`` paths from environment."""
    environ = os.environ if env is None else env
    runtime_dir = (environ.get("XDG_RUNTIME_DIR") or "").strip()
    signature = (environ.get("HYPRLAND_INSTANCE_SIGNATURE") or "").strip()
    if not runtime_dir or not signature:
        return None, None
    base = Path(runtime_dir) / "hypr" / signature
    return base / ".socket.sock", base / ".socket2.sock"


class HyprlandIPC:
    """Direct async Unix-socket client for Hyprland ``.socket.sock`` (<2ms latency)."""

    def __init__(
        self,
        socket_path: str | Path | None = None,
        *,
        timeout_s: float = 1.0,
    ) -> None:
        if socket_path is not None:
            self._socket_path: Path | None = Path(socket_path)
        else:
            cmd_sock, _ = resolve_hyprland_socket_paths()
            self._socket_path = cmd_sock
        self._timeout_s = max(0.05, float(timeout_s))

    @property
    def socket_path(self) -> Path | None:
        return self._socket_path

    @property
    def available(self) -> bool:
        """Return True if the Hyprland command socket path exists on disk."""
        path = self._socket_path
        if path is None:
            return False
        try:
            return path.exists()
        except OSError:
            return False

    async def request(self, command: str, *, timeout_s: float | None = None) -> str:
        """Send a single Hyprland IPC command and return the UTF-8 response string."""
        path = self._socket_path
        if path is None or not path.exists():
            raise FileNotFoundError(f"Hyprland IPC socket unavailable: {path}")

        effective_timeout = self._timeout_s if timeout_s is None else max(0.05, float(timeout_s))
        reader, writer = await asyncio.wait_for(
            asyncio.open_unix_connection(str(path)),
            timeout=effective_timeout,
        )
        try:
            writer.write(command.encode("utf-8"))
            await asyncio.wait_for(writer.drain(), timeout=effective_timeout)
            if writer.can_write_eof():
                with contextlib.suppress(OSError):
                    writer.write_eof()
            raw = await asyncio.wait_for(reader.read(), timeout=effective_timeout)
            return raw.decode("utf-8", errors="replace")
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def get_monitors(self) -> list[MonitorInfo]:
        """Query ``j/monitors`` directly over ``.socket.sock``."""
        from jarvis.desktop.screen import parse_monitors_json

        raw = await self.request("j/monitors")
        return parse_monitors_json(raw)

    async def get_active_window(self) -> ActiveWindowInfo | None:
        """Query ``j/activewindow`` directly over ``.socket.sock``."""
        from jarvis.desktop.screen import parse_active_window_json

        raw = await self.request("j/activewindow")
        return parse_active_window_json(raw)

    async def get_cursor_pos(self) -> tuple[int, int]:
        """Query ``j/cursorpos`` directly over ``.socket.sock``."""
        from jarvis.desktop.screen import parse_cursorpos_json

        raw = await self.request("j/cursorpos")
        return parse_cursorpos_json(raw)

    async def get_clients(self) -> list[dict[str, Any]]:
        """Query ``j/clients`` directly over ``.socket.sock``."""
        raw = await self.request("j/clients")
        text = raw.strip()
        if not text:
            return []
        data = json.loads(text)
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []

    async def get_active_workspace(self) -> int | None:
        """Query the currently active Hyprland workspace ID via ``j/activeworkspace``."""
        try:
            raw = await self.request("j/activeworkspace")
            text = raw.strip()
            if text:
                data = json.loads(text)
                if isinstance(data, dict) and data.get("id") is not None:
                    return int(data["id"])
        except Exception as exc:
            logger.debug("HyprlandIPC j/activeworkspace failed: %s", exc)

        # Fallback: derive active workspace from focused active window
        try:
            win = await self.get_active_window()
            if win is not None and win.workspace_id is not None:
                return win.workspace_id
        except Exception:
            pass
        return None

    async def dispatch(self, args: str) -> str:
        """Issue ``dispatch <args>`` directly over ``.socket.sock``."""
        return await self.request(f"dispatch {args}")

    async def move_cursor(
        self,
        px: int,
        py: int,
        *,
        syntax: HyprDispatchSyntax = "lua",
    ) -> str:
        """Move cursor to ``(px, py)`` via Hyprland 0.57+ Lua or legacy dispatcher."""
        if syntax == "lua":
            return await self.dispatch(f"hl.dsp.cursor.move({{ x = {int(px)}, y = {int(py)} }})")
        return await self.dispatch(f"movecursor {int(px)} {int(py)}")

    async def focus_workspace(
        self,
        workspace: int | str,
        *,
        syntax: HyprDispatchSyntax | None = None,
    ) -> str:
        """Focus a Hyprland workspace by ID or name (Lua-first with legacy fallback)."""
        syntaxes: tuple[HyprDispatchSyntax, ...] = (syntax,) if syntax is not None else ("lua", "legacy")
        last_reply = ""
        for mode in syntaxes:
            if mode == "lua":
                if isinstance(workspace, int):
                    expr = f"hl.dsp.focus({{ workspace = {workspace} }})"
                else:
                    escaped = str(workspace).replace("\\", "\\\\").replace('"', '\\"')
                    expr = f'hl.dsp.focus({{ workspace = "{escaped}" }})'
            else:
                expr = f"workspace {workspace}"
            last_reply = await self.dispatch(expr)
            if is_hypr_reply_ok(last_reply):
                return last_reply
        return last_reply

    async def focus_window(
        self,
        address: str,
        *,
        syntax: HyprDispatchSyntax | None = None,
    ) -> str:
        """Focus a Hyprland window by hex address (Hyprland 0.57+ Lua-first with legacy fallback)."""
        addr = address if address.startswith("0x") else f"0x{address}"
        escaped = addr.replace("\\", "\\\\").replace('"', '\\"')
        syntaxes: tuple[HyprDispatchSyntax, ...] = (syntax,) if syntax is not None else ("lua", "legacy")
        last_reply = ""
        for mode in syntaxes:
            if mode == "lua":
                expr = f'hl.dsp.focus({{ window = "address:{escaped}" }})'
            else:
                expr = f"focuswindow address:{addr}"
            last_reply = await self.dispatch(expr)
            if is_hypr_reply_ok(last_reply):
                return last_reply
        return last_reply

    async def close_window(
        self,
        address: str,
        *,
        syntax: HyprDispatchSyntax | None = None,
    ) -> str | None:
        """Close a specific Hyprland window by hex address.

        Uses verified Hyprland 0.57+ Lua ``hl.dsp.window.close(...)`` with automatic
        legacy ``closewindow address:...`` fallback. Never closes an unrelated window.
        """
        addr = address if address.startswith("0x") else f"0x{address}"
        escaped = addr.replace("\\", "\\\\").replace('"', '\\"')
        if syntax == "lua":
            exprs: tuple[str, ...] = (
                f'hl.dsp.window.close({{ window = "address:{escaped}" }})',
                f'hl.dsp.window.close("address:{escaped}")',
            )
        elif syntax == "legacy":
            exprs = (f"closewindow address:{addr}",)
        else:
            exprs = (
                f'hl.dsp.window.close({{ window = "address:{escaped}" }})',
                f'hl.dsp.window.close("address:{escaped}")',
                f"closewindow address:{addr}",
            )

        last_reply: str | None = None
        for expr in exprs:
            try:
                reply = await self.dispatch(expr)
            except Exception as exc:
                logger.debug("HyprlandIPC close_window (%s) failed: %s", expr, exc)
                continue
            last_reply = reply
            if is_hypr_reply_ok(reply):
                return reply
        return last_reply

    async def wait_for_window_focus(
        self,
        app_tokens: Sequence[str],
        *,
        previous_address: str = "",
        timeout_s: float = 2.0,
        poll_interval_s: float = 0.08,
    ) -> ActiveWindowInfo | None:
        """Poll ``j/activewindow`` until a window matching ``app_tokens`` is focused.

        Returns immediately once the newly launched/focused window maps, or ``None``
        if ``timeout_s`` elapses.
        """
        tokens = [t.strip().lower() for t in app_tokens if t and len(t.strip()) >= 2]
        deadline = time.monotonic() + max(0.01, float(timeout_s))
        interval = max(0.005, float(poll_interval_s))
        prev_norm = previous_address.strip().lower()

        while True:
            try:
                win = await self.get_active_window()
            except Exception:
                win = None

            if win is not None:
                win_addr = win.address.strip().lower()
                cls = win.window_class.lower()
                title = win.title.lower()
                addr_ok = (not prev_norm) or (win_addr and win_addr != prev_norm)
                token_ok = (not tokens) or any(tok in cls or tok in title for tok in tokens)
                if addr_ok and token_ok:
                    return win

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            await asyncio.sleep(min(interval, remaining))


# ---------------------------------------------------------------------------
# Event stream listener (.socket2.sock)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HyprlandEvent:
    """Parsed ``event>>data`` notification from Hyprland ``.socket2.sock``."""

    event: str
    data: str
    parsed: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    @property
    def name(self) -> str:
        """Backwards-compatible alias for ``self.event``."""
        return self.event


def parse_hyprland_event_line(line: str) -> HyprlandEvent | None:
    """Parse a single ``event>>data`` line from Hyprland ``.socket2.sock``."""
    stripped = line.rstrip("\r\n")
    if ">>" not in stripped:
        return None
    event, data = stripped.split(">>", 1)
    event = event.strip()
    if not event:
        return None

    parsed: dict[str, Any] = {}
    if event == "activewindow":
        window_class, _, title = data.partition(",")
        parsed = {"window_class": window_class, "title": title}
    elif event == "activewindowv2":
        addr = data.strip()
        parsed = {"address": f"0x{addr}" if addr and not addr.startswith("0x") else addr}
    elif event == "workspace":
        name = data.strip()
        ws_id = int(name) if name.lstrip("-").isdigit() else None
        parsed = {"workspace_name": name, "workspace_id": ws_id}
    elif event == "workspacev2":
        raw_id, _, name = data.partition(",")
        ws_id = int(raw_id.strip()) if raw_id.strip().lstrip("-").isdigit() else None
        parsed = {"workspace_id": ws_id, "workspace_name": name}
    elif event == "openwindow":
        parts = data.split(",", 3)
        if len(parts) == 4:
            raw_addr, ws_name, win_class, title = parts
            addr = f"0x{raw_addr}" if raw_addr and not raw_addr.startswith("0x") else raw_addr
            parsed = {
                "address": addr,
                "workspace_name": ws_name,
                "window_class": win_class,
                "title": title,
            }
    elif event == "closewindow":
        addr = data.strip()
        parsed = {"address": f"0x{addr}" if addr and not addr.startswith("0x") else addr}

    return HyprlandEvent(event=event, data=data, parsed=parsed)


class HyprlandEventListener:
    """Persistent async listener on Hyprland ``.socket2.sock`` updating live window state."""

    def __init__(
        self,
        socket2_path: str | Path | None = None,
        *,
        on_event: Callable[[HyprlandEvent], Any] | None = None,
        reconnect_delay_s: float = 0.5,
    ) -> None:
        if socket2_path is not None:
            self._socket2_path: Path | None = Path(socket2_path)
        else:
            _, ev_sock = resolve_hyprland_socket_paths()
            self._socket2_path = ev_sock
        self._on_event = on_event
        self._reconnect_delay_s = max(0.05, float(reconnect_delay_s))

        self.active_window_class: str = ""
        self.active_window_title: str = ""
        self.active_window_address: str = ""
        self.active_workspace_id: int | None = None
        self.active_workspace_name: str = ""
        self.open_windows: dict[str, dict[str, str]] = {}

        self._subscribers: set[asyncio.Queue[HyprlandEvent]] = set()
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    @property
    def socket2_path(self) -> Path | None:
        return self._socket2_path

    @property
    def available(self) -> bool:
        path = self._socket2_path
        if path is None:
            return False
        try:
            return path.exists()
        except OSError:
            return False

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def subscribe(self, maxsize: int = 32) -> asyncio.Queue[HyprlandEvent]:
        queue: asyncio.Queue[HyprlandEvent] = asyncio.Queue(maxsize=max(1, maxsize))
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[HyprlandEvent]) -> None:
        self._subscribers.discard(queue)

    async def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(
            self._listen_loop(),
            name="jarvis-hypr-events",
        )

    async def stop(self) -> None:
        self._stop_event.set()
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def __aenter__(self) -> HyprlandEventListener:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    def _apply_state(self, ev: HyprlandEvent) -> None:
        if ev.event == "activewindow":
            self.active_window_class = str(ev.parsed.get("window_class", ""))
            self.active_window_title = str(ev.parsed.get("title", ""))
        elif ev.event == "activewindowv2":
            self.active_window_address = str(ev.parsed.get("address", ""))
        elif ev.event in ("workspace", "workspacev2"):
            if ev.parsed.get("workspace_id") is not None:
                self.active_workspace_id = int(ev.parsed["workspace_id"])
            if "workspace_name" in ev.parsed:
                self.active_workspace_name = str(ev.parsed["workspace_name"])
        elif ev.event == "openwindow":
            addr = str(ev.parsed.get("address", ""))
            if addr:
                self.open_windows[addr] = {
                    "address": addr,
                    "workspace_name": str(ev.parsed.get("workspace_name", "")),
                    "window_class": str(ev.parsed.get("window_class", "")),
                    "title": str(ev.parsed.get("title", "")),
                }
        elif ev.event == "closewindow":
            addr = str(ev.parsed.get("address", ""))
            if addr:
                self.open_windows.pop(addr, None)

    def _publish(self, ev: HyprlandEvent) -> None:
        for queue in list(self._subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(ev)

    async def _handle_line(self, line: str) -> None:
        ev = parse_hyprland_event_line(line)
        if ev is None:
            return
        self._apply_state(ev)
        self._publish(ev)
        if self._on_event is not None:
            try:
                res = self._on_event(ev)
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.warning("HyprlandEventListener callback failed: %s", exc)

    async def _listen_loop(self) -> None:
        while not self._stop_event.is_set():
            path = self._socket2_path
            if path is None or not path.exists():
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=self._reconnect_delay_s,
                    )
                except asyncio.TimeoutError:
                    continue
                break

            writer: asyncio.StreamWriter | None = None
            try:
                reader, writer = await asyncio.open_unix_connection(str(path))
                while not self._stop_event.is_set():
                    raw_line = await reader.readline()
                    if not raw_line:
                        break
                    await self._handle_line(raw_line.decode("utf-8", errors="replace"))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not self._stop_event.is_set():
                    logger.debug("Hyprland event socket disconnected: %s", exc)
            finally:
                if writer is not None:
                    writer.close()
                    with contextlib.suppress(Exception):
                        await writer.wait_closed()

            if not self._stop_event.is_set():
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=self._reconnect_delay_s,
                    )
                except asyncio.TimeoutError:
                    pass
