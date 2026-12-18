"""Zero-cost local desktop semantic helper (Hyprland clients + AT-SPI + Browser CDP).

Provides fast, strictly non-blocking introspection, clickable element discovery,
and instant navigation:
- Queries open windows via ``HyprlandIPC.get_clients()`` (<2ms, zero subprocesses).
- Queries clickable UI elements via local Chromium CDP (port 9222, fast skip if
  closed) and ``cua-driver`` AT-SPI snapshot, strictly time-boxed (<=250ms) and
  cached for 1.0s per active window.
- Never raises or blocks the fast vision loop when CDP/AT-SPI are unavailable.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
import urllib.parse
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx
import websockets

from jarvis.desktop.grounding import UIElement
from jarvis.desktop.hypr_ipc import HyprlandIPC, is_hypr_reply_ok
from jarvis.desktop.screen import run_command_async
from jarvis.protocol import ActiveWindowInfo, MonitorInfo

logger = logging.getLogger(__name__)

_CHROMIUM_WINDOW_TOKENS: tuple[str, ...] = (
    "chrome",
    "chromium",
    "brave",
    "vivaldi",
    "edge",
    "opera",
)

_INTERACTIVE_ROLES: frozenset[str] = frozenset(
    {
        "button",
        "push button",
        "push-button",
        "toggle button",
        "link",
        "hyperlink",
        "tab",
        "page tab",
        "page-tab",
        "menuitem",
        "menu item",
        "menu-item",
        "menu",
        "checkbox",
        "check box",
        "check-box",
        "radio button",
        "radio",
        "textbox",
        "text",
        "entry",
        "searchbox",
        "combobox",
        "input",
        "select",
        "option",
        "listitem",
        "list item",
        "treeitem",
        "icon",
    }
)

_CDP_ELEMENTS_JS = """(() => {
  const vw = window.innerWidth || 1;
  const vh = window.innerHeight || 1;
  const ow = window.outerWidth || vw;
  const oh = window.outerHeight || vh;
  const sel = 'button,a,input,textarea,select,[role="button"],[role="link"],[role="tab"],[role="menuitem"],[aria-label]';
  const out = [];
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    if (r.width < 6 || r.height < 6 || r.right <= 0 || r.bottom <= 0 || r.left >= vw || r.top >= vh) continue;
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none' || style.opacity === '0') continue;
    const name = (el.getAttribute('aria-label') || el.getAttribute('title') || el.innerText || el.value || el.getAttribute('placeholder') || '').trim();
    if (!name) continue;
    const role = (el.getAttribute('role') || el.tagName.toLowerCase()).toLowerCase();
    out.push({
      name: name.slice(0, 80),
      role: role === 'a' ? 'link' : role,
      x: r.left,
      y: r.top,
      w: r.width,
      h: r.height,
      vw,
      vh,
      ow,
      oh
    });
    if (out.length >= 60) break;
  }
  return JSON.stringify(out);
})()"""


def _is_chromium_window(win: ActiveWindowInfo | None) -> bool:
    if win is None:
        return False
    cls = win.window_class.lower()
    if any(tok in cls for tok in _CHROMIUM_WINDOW_TOKENS):
        return True
    return False


def _clamp_norm(val: float) -> int:
    return max(0, min(1000, int(round(val))))


def _extract_bounds(node: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """Extract ``(x, y, width, height)`` from common AT-SPI / cua-driver JSON shapes."""
    for key in ("bounds", "bbox", "rect", "frame"):
        raw = node.get(key)
        if isinstance(raw, dict):
            x = raw.get("x", raw.get("left"))
            y = raw.get("y", raw.get("top"))
            w = raw.get("width", raw.get("w"))
            h = raw.get("height", raw.get("h"))
            if w is None and raw.get("right") is not None and x is not None:
                w = float(raw["right"]) - float(x)
            if h is None and raw.get("bottom") is not None and y is not None:
                h = float(raw["bottom"]) - float(y)
            if x is not None and y is not None and w is not None and h is not None:
                return float(x), float(y), float(w), float(h)
        elif isinstance(raw, (list, tuple)) and len(raw) == 4:
            return float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])

    if all(k in node for k in ("x", "y", "width", "height")):
        return float(node["x"]), float(node["y"]), float(node["width"]), float(node["height"])
    if all(k in node for k in ("x", "y", "w", "h")):
        return float(node["x"]), float(node["y"]), float(node["w"]), float(node["h"])
    return None


def _parse_at_spi_payload(payload: Any, monitor: MonitorInfo) -> list[UIElement]:
    """Parse ``cua-driver snapshot --json`` output into normalized ``UIElement``s."""
    scale = monitor.scale if monitor.scale > 0.0 else 1.0
    mon_w = max(1.0, monitor.width / scale)
    mon_h = max(1.0, monitor.height / scale)
    elements: list[UIElement] = []

    def _visit(node: Any) -> None:
        if len(elements) >= 80:
            return
        if isinstance(node, list):
            for item in node:
                _visit(item)
            return
        if not isinstance(node, dict):
            return

        role = str(node.get("role") or node.get("type") or "").strip().lower()
        name = str(node.get("name") or node.get("label") or node.get("text") or "").strip()
        bounds = _extract_bounds(node)
        if name and bounds is not None and (not role or role in _INTERACTIVE_ROLES or any(r in role for r in ("button", "link", "tab", "menu", "entry", "text", "check"))):
            x, y, w, h = bounds
            if w >= 4.0 and h >= 4.0:
                cx = x + (w / 2.0) - monitor.x
                cy = y + (h / 2.0) - monitor.y
                if 0.0 <= cx <= mon_w and 0.0 <= cy <= mon_h:
                    elements.append(
                        UIElement(
                            name=name[:80],
                            role=role or "button",
                            norm_x=_clamp_norm((cx / mon_w) * 1000.0),
                            norm_y=_clamp_norm((cy / mon_h) * 1000.0),
                            norm_w=_clamp_norm((w / mon_w) * 1000.0),
                            norm_h=_clamp_norm((h / mon_h) * 1000.0),
                            source="at_spi",
                            confidence=1.0,
                        )
                    )

        for child_key in ("children", "nodes", "elements", "items"):
            children = node.get(child_key)
            if isinstance(children, (list, dict)):
                _visit(children)

    _visit(payload)
    return elements


class DesktopSemanticHelper:
    """Non-blocking Hyprland clients + AT-SPI + optional Chromium CDP helper."""

    def __init__(
        self,
        hypr_ipc: HyprlandIPC | None = None,
        *,
        cdp_base_url: str = "http://127.0.0.1:9222",
        cdp_timeout_s: float = 0.15,
        http_client: httpx.AsyncClient | None = None,
        ws_connect: Callable[..., Any] | None = None,
        command_runner: Callable[[Sequence[str]], Awaitable[tuple[int, bytes, bytes]]] | None = None,
        which: Callable[[str], str | None] = shutil.which,
        elements_cache_ttl_s: float = 1.0,
    ) -> None:
        self._hypr_ipc = hypr_ipc if hypr_ipc is not None else HyprlandIPC()
        self._cdp_base_url = cdp_base_url.rstrip("/")
        self._cdp_timeout_s = max(0.02, float(cdp_timeout_s))
        self._http_client = http_client
        self._ws_connect = ws_connect or websockets.connect
        self._command_runner = command_runner
        self._which = which
        self._elements_cache_ttl_s = max(0.0, float(elements_cache_ttl_s))
        self._elements_cache: dict[tuple[str, str, int, int], tuple[float, list[UIElement]]] = {}

    async def get_open_apps(self) -> list[dict[str, Any]]:
        """Return currently open Hyprland windows (empty list if IPC unavailable)."""
        if not self._hypr_ipc.available:
            return []
        try:
            clients = await self._hypr_ipc.get_clients()
        except Exception as exc:
            logger.debug("Hyprland get_clients unavailable: %s", exc)
            return []

        apps: list[dict[str, Any]] = []
        for client in clients:
            workspace = client.get("workspace")
            ws_id = workspace.get("id") if isinstance(workspace, dict) else None
            apps.append(
                {
                    "address": str(client.get("address") or ""),
                    "title": str(client.get("title") or ""),
                    "window_class": str(client.get("class") or client.get("window_class") or ""),
                    "workspace_id": int(ws_id) if ws_id is not None else None,
                    "pid": client.get("pid"),
                    "focused": bool(client.get("focusHistoryID") == 0 or client.get("focused", False)),
                    "at": client.get("at"),
                    "size": client.get("size"),
                }
            )
        return apps

    async def focus_app(self, app_query: str) -> dict[str, Any] | None:
        """Focus a running Hyprland window matching ``app_query`` by class or title."""
        q = app_query.strip().lower()
        if not q or not self._hypr_ipc.available:
            return None
        apps = await self.get_open_apps()
        match: dict[str, Any] | None = None
        for app in apps:
            if app["window_class"].lower() == q:
                match = app
                break
        if match is None:
            for app in apps:
                if q in app["window_class"].lower() or q in app["title"].lower():
                    match = app
                    break
        if match is None or not match["address"]:
            return None
        try:
            reply = await self._hypr_ipc.focus_window(match["address"])
            if is_hypr_reply_ok(reply):
                return match
            logger.debug("Hyprland focus_window rejected %s: %r", match["address"], reply.strip())
            return None
        except Exception as exc:
            logger.debug("Hyprland focus_window failed for %s: %s", match["address"], exc)
            return None

    async def _http_request(
        self,
        method: str,
        path: str,
        *,
        timeout_s: float | None = None,
    ) -> httpx.Response | None:
        url = f"{self._cdp_base_url}{path}"
        eff_timeout = self._cdp_timeout_s if timeout_s is None else max(0.02, float(timeout_s))
        try:
            if self._http_client is not None:
                return await self._http_client.request(
                    method,
                    url,
                    timeout=eff_timeout,
                )
            async with httpx.AsyncClient(timeout=eff_timeout) as client:
                return await client.request(method, url)
        except Exception as exc:
            logger.debug("CDP %s %s unavailable: %s", method, url, exc)
            return None

    async def get_cdp_targets(self, *, timeout_s: float | None = None) -> list[dict[str, Any]]:
        """Query Chromium CDP ``/json`` page targets with a short timeout."""
        resp = await self._http_request("GET", "/json", timeout_s=timeout_s)
        if resp is None or resp.status_code != 200:
            return []
        try:
            payload = resp.json()
        except Exception:
            return []
        if not isinstance(payload, list):
            return []
        return [
            item
            for item in payload
            if isinstance(item, dict) and item.get("type") == "page"
        ]

    async def try_cdp_navigate(self, url: str, *, new_tab: bool = False) -> bool | None:
        """Navigate local Chromium via CDP if running; returns ``None`` if CDP is unavailable.

        Returns ``True`` when CDP navigated cleanly, or ``None`` when CDP is not listening
        so callers can fall back seamlessly to keyboard/hotkey navigation.
        """
        target_url = url.strip()
        if not target_url:
            return None

        if new_tab:
            quoted = urllib.parse.quote(target_url, safe=":/?&=#%+~")
            resp = await self._http_request("PUT", f"/json/new?{quoted}")
            if resp is None or resp.status_code >= 400:
                resp = await self._http_request("GET", f"/json/new?{quoted}")
            if resp is not None and resp.status_code == 200:
                return True
            return None

        targets = await self.get_cdp_targets()
        if not targets:
            return None

        ws_url = ""
        for target in targets:
            candidate = str(target.get("webSocketDebuggerUrl") or "")
            if candidate:
                ws_url = candidate
                break
        if not ws_url:
            return None

        try:
            async with self._ws_connect(
                ws_url,
                open_timeout=self._cdp_timeout_s,
                close_timeout=self._cdp_timeout_s,
            ) as ws:
                cmd = json.dumps(
                    {
                        "id": 1,
                        "method": "Page.navigate",
                        "params": {"url": target_url},
                    }
                )
                await asyncio.wait_for(ws.send(cmd), timeout=self._cdp_timeout_s)
                raw_reply = await asyncio.wait_for(ws.recv(), timeout=self._cdp_timeout_s)
                reply = json.loads(raw_reply) if isinstance(raw_reply, (str, bytes)) else {}
                if isinstance(reply, dict) and "error" not in reply:
                    return True
                return None
        except Exception as exc:
            logger.debug("CDP Page.navigate failed: %s", exc)
            return None

    async def _query_cdp_elements(
        self,
        monitor: MonitorInfo,
        *,
        active_window: ActiveWindowInfo | None = None,
        timeout_s: float,
    ) -> list[UIElement]:
        targets = await self.get_cdp_targets(timeout_s=min(timeout_s, self._cdp_timeout_s))
        if not targets:
            return []

        ws_url = ""
        for target in targets:
            candidate = str(target.get("webSocketDebuggerUrl") or "")
            if candidate:
                ws_url = candidate
                break
        if not ws_url:
            return []

        try:
            async with self._ws_connect(
                ws_url,
                open_timeout=timeout_s,
                close_timeout=timeout_s,
            ) as ws:
                req = json.dumps(
                    {
                        "id": 2,
                        "method": "Runtime.evaluate",
                        "params": {"expression": _CDP_ELEMENTS_JS, "returnByValue": True},
                    }
                )
                await asyncio.wait_for(ws.send(req), timeout=timeout_s)
                raw_reply = await asyncio.wait_for(ws.recv(), timeout=timeout_s)
                reply = json.loads(raw_reply) if isinstance(raw_reply, (str, bytes)) else {}
        except Exception as exc:
            logger.debug("CDP DOM element query failed: %s", exc)
            return []

        val = (
            reply.get("result", {}).get("result", {}).get("value")
            if isinstance(reply, dict)
            else None
        )
        if not isinstance(val, str) or not val:
            return []
        try:
            items = json.loads(val)
        except json.JSONDecodeError:
            return []
        if not isinstance(items, list):
            return []

        scale = monitor.scale if monitor.scale > 0.0 else 1.0
        mon_w = max(1.0, monitor.width / scale)
        mon_h = max(1.0, monitor.height / scale)
        has_win_geom = (
            active_window is not None
            and active_window.width > 0
            and active_window.height > 0
        )

        elements: list[UIElement] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            role = str(item.get("role") or "button").strip().lower()
            vw = max(1.0, float(item.get("vw", 1)))
            vh = max(1.0, float(item.get("vh", 1)))
            ow = float(item.get("ow", vw))
            oh = float(item.get("oh", vh))
            x = float(item.get("x", 0.0))
            y = float(item.get("y", 0.0))
            w = float(item.get("w", 0.0))
            h = float(item.get("h", 0.0))
            if not name or w <= 0.0 or h <= 0.0:
                continue

            if has_win_geom and active_window is not None:
                # Map viewport-relative CSS coordinates into full monitor-relative
                # logical coordinates using Hyprland window bounds + top browser chrome.
                chrome_top = max(0.0, oh - vh) if oh >= vh else 0.0
                chrome_left = max(0.0, (ow - vw) / 2.0) if ow >= vw else 0.0
                scale_x = active_window.width / max(1.0, ow) if ow > 0 else active_window.width / vw
                scale_y = active_window.height / max(1.0, oh) if oh > 0 else active_window.height / vh

                screen_cx = active_window.x + (chrome_left + x + w / 2.0) * scale_x - monitor.x
                screen_cy = active_window.y + (chrome_top + y + h / 2.0) * scale_y - monitor.y
                if not (0.0 <= screen_cx <= mon_w and 0.0 <= screen_cy <= mon_h):
                    continue
                norm_x = _clamp_norm((screen_cx / mon_w) * 1000.0)
                norm_y = _clamp_norm((screen_cy / mon_h) * 1000.0)
                norm_w = _clamp_norm(((w * scale_x) / mon_w) * 1000.0)
                norm_h = _clamp_norm(((h * scale_y) / mon_h) * 1000.0)
            else:
                cx = x + w / 2.0
                cy = y + h / 2.0
                norm_x = _clamp_norm((cx / vw) * 1000.0)
                norm_y = _clamp_norm((cy / vh) * 1000.0)
                norm_w = _clamp_norm((w / vw) * 1000.0)
                norm_h = _clamp_norm((h / vh) * 1000.0)

            elements.append(
                UIElement(
                    name=name[:80],
                    role=role,
                    norm_x=norm_x,
                    norm_y=norm_y,
                    norm_w=norm_w,
                    norm_h=norm_h,
                    source="cdp",
                    confidence=0.95,
                )
            )
        return elements

    async def _query_at_spi_elements(
        self,
        monitor: MonitorInfo,
        *,
        timeout_s: float,
    ) -> list[UIElement]:
        if self._command_runner is None:
            if not self._which("cua-driver"):
                return []
            runner: Callable[[Sequence[str]], Awaitable[tuple[int, bytes, bytes]]] = (
                lambda cmd: run_command_async(cmd, timeout_s=timeout_s)
            )
        else:
            runner = self._command_runner

        try:
            rc, stdout, _ = await asyncio.wait_for(
                runner(["cua-driver", "snapshot", "--json"]),
                timeout=timeout_s,
            )
        except Exception as exc:
            logger.debug("AT-SPI cua-driver snapshot unavailable/timed out: %s", exc)
            return []

        if rc != 0 or not stdout:
            return []
        try:
            payload = json.loads(stdout.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return []
        return _parse_at_spi_payload(payload, monitor)

    async def _get_active_window(self) -> ActiveWindowInfo | None:
        if not self._hypr_ipc.available:
            return None
        try:
            return await self._hypr_ipc.get_active_window()
        except Exception:
            return None

    async def find_clickable_elements(
        self,
        monitor: MonitorInfo,
        *,
        timeout_s: float = 0.25,
        active_window_key: str | None = None,
    ) -> list[UIElement]:
        """Discover clickable AT-SPI and Chrome CDP UI elements in ``<= timeout_s``.

        When Hyprland IPC is available, CDP is queried ONLY when the focused window is a
        Chromium-family browser (preventing background-tab cross-app bleed), and CDP
        viewport coordinates are projected into monitor-relative ``0..1000`` coordinates
        accounting for Hyprland window position and top browser chrome.
        """
        active_window = await self._get_active_window()
        if active_window_key is not None:
            win_key = active_window_key
        elif active_window is not None:
            win_key = f"{active_window.address}|{active_window.window_class}|{active_window.title}"
        else:
            win_key = "default"

        cache_key = (win_key, monitor.name, monitor.width, monitor.height)
        now = time.monotonic()
        cached = self._elements_cache.get(cache_key)
        if cached is not None and (now - cached[0]) <= self._elements_cache_ttl_s:
            return list(cached[1])

        budget = max(0.02, float(timeout_s))
        # Only query CDP when either Hyprland IPC is unavailable (fallback/test)
        # OR the currently focused window is actually a Chromium-family browser.
        should_query_cdp = (not self._hypr_ipc.available) or _is_chromium_window(active_window)

        async def _empty() -> list[UIElement]:
            return []

        cdp_coro = (
            self._query_cdp_elements(monitor, active_window=active_window, timeout_s=budget)
            if should_query_cdp
            else _empty()
        )
        try:
            cdp_res, spi_res = await asyncio.wait_for(
                asyncio.gather(
                    cdp_coro,
                    self._query_at_spi_elements(monitor, timeout_s=budget),
                    return_exceptions=True,
                ),
                timeout=budget + 0.05,
            )
        except asyncio.TimeoutError:
            cdp_res, spi_res = [], []

        merged: list[UIElement] = []
        seen: set[tuple[str, str, int, int]] = set()
        for source_list in (spi_res, cdp_res):
            if not isinstance(source_list, list):
                continue
            for elem in source_list:
                dedup_key = (elem.role, elem.name.lower(), elem.norm_x // 8, elem.norm_y // 8)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                merged.append(elem)

        self._elements_cache[cache_key] = (time.monotonic(), merged)
        return list(merged)
