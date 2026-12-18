"""Low-level Linux ``/dev/uinput`` + Hyprland PC control driver and safety controls.

Synthesizes pointer and keyboard events across Wayland and XWayland using:
- Pixel-accurate cursor positioning via ``hyprctl dispatch movecursor <x> <y>``
  (with automatic fallback to a dedicated ``INPUT_PROP_DIRECT`` ``EV_ABS`` uinput
  pointer device on non-Hyprland compositors).
- Separate, libinput-compliant ``evdev.UInput`` virtual devices:
  1. ``jarvis-virtual-mouse`` (``EV_REL`` + mouse buttons -> ``ID_INPUT_MOUSE``)
  2. ``jarvis-virtual-keyboard`` (``EV_KEY`` keyboard keys only -> ``ID_INPUT_KEYBOARD``)
  Separating mouse and keyboard avoids libinput misclassifying hybrid devices and
  includes a one-time udev/libinput hotplug settle delay (or explicit ``warmup()``)
  so initial actions are never dropped.
- Multi-tier Unicode text entry: ``wtype`` -> ``wl-copy`` + ``Ctrl+V`` -> uinput ASCII.
- Human-mouse-movement priority yield and double-``Esc`` ``KillSwitchTracker``.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import evdev
from evdev import AbsInfo, ecodes

from jarvis.config import JarvisConfig
from jarvis.desktop.apps import AppLauncher
from jarvis.desktop.hypr_ipc import HyprlandIPC
from jarvis.desktop.safety import validate_safe_http_url
from jarvis.desktop.screen import (
    parse_cursorpos_json,
    parse_monitors_json,
    run_command_async,
    select_primary_monitor,
)
from jarvis.protocol import (
    ActionResult,
    ClickAction,
    CloseAppAction,
    DoubleClickAction,
    DragAction,
    HotkeyAction,
    InputAction,
    KeyPressAction,
    LaunchAppAction,
    MonitorInfo,
    MoveAction,
    RightClickAction,
    ScrollAction,
    TypeTextAction,
    WaitAction,
)

if TYPE_CHECKING:
    from jarvis.desktop.screen import ScreenReader

logger = logging.getLogger(__name__)

UINPUT_ABS_MAX: int = 32767
NORMALIZED_MAX: int = 1000
DEFAULT_UINPUT_SETTLE_S: float = 0.25

MoveBackend = Literal["auto", "hyprctl", "uinput_abs"]
HyprctlMoveSyntax = Literal["lua", "legacy"]


def build_hyprctl_movecursor_command(
    px: int,
    py: int,
    *,
    syntax: HyprctlMoveSyntax = "lua",
) -> list[str]:
    """Build the ``hyprctl dispatch`` command to move the cursor to ``(px, py)``.

    Hyprland 0.57+ evaluates ``hyprctl dispatch <expr>`` as Lua ``return hl.dispatch(<expr>)``,
    requiring ``hl.dsp.cursor.move({ x = px, y = py })``. Older Hyprland releases use the
    legacy ``movecursor px py`` syntax.
    """
    if syntax == "lua":
        return ["hyprctl", "dispatch", f"hl.dsp.cursor.move({{ x = {int(px)}, y = {int(py)} }})"]
    return ["hyprctl", "dispatch", "movecursor", str(int(px)), str(int(py))]


def _is_hyprctl_dispatch_ok(rc: int, stdout: bytes) -> tuple[bool, bool]:
    """Return ``(ok, explicit_ok)`` for a ``hyprctl dispatch`` response.

    Hyprland can exit ``0`` even on dispatcher errors (writing error text to stdout),
    while successful dispatches return ``ok`` / ``true`` / ``nil`` or empty output.
    """
    if rc != 0:
        return False, False
    out_text = stdout.decode("utf-8", errors="replace").strip().lower()
    if out_text in ("ok", "true", "nil"):
        return True, True
    if out_text == "":
        return True, False
    return False, False

POINTER_ACTION_TYPES = (
    MoveAction,
    ClickAction,
    DoubleClickAction,
    RightClickAction,
    DragAction,
    ScrollAction,
)

BUTTON_ECODES: dict[str, int] = {
    "left": ecodes.BTN_LEFT,
    "right": ecodes.BTN_RIGHT,
    "middle": ecodes.BTN_MIDDLE,
}

_BROWSER_APP_TOKENS: tuple[str, ...] = (
    "browser",
    "chrome",
    "chromium",
    "firefox",
    "brave",
    "vivaldi",
    "edge",
    "zen",
)

def _is_browser_app_name(name: str) -> bool:
    low = name.strip().lower()
    return any(tok in low for tok in _BROWSER_APP_TOKENS)


def _is_address_or_new_tab_hotkey(action: InputAction) -> bool:
    if not isinstance(action, HotkeyAction):
        return False
    try:
        codes = parse_key_combo(action.keys)
    except ValueError:
        return False
    return codes in (
        [ecodes.KEY_LEFTCTRL, ecodes.KEY_L],
        [ecodes.KEY_LEFTCTRL, ecodes.KEY_T],
    )


def _fuse_browser_launch_and_url_actions(
    actions: Sequence[InputAction],
    call_ids: Sequence[str | None] | None,
) -> tuple[list[InputAction], list[str | None] | None]:
    """Fuse ``LaunchAppAction(browser, url='')`` + ``ctrl+l/ctrl+t`` + ``type_text(url, enter)``.

    Only fuses steps that carry no distinct Interactions API ``call_id`` so 1:1 tool-result
    pairing is never disrupted.
    """
    n = len(actions)
    fused_actions: list[InputAction] = []
    fused_cids: list[str | None] | None = [] if call_ids is not None else None

    i = 0
    while i < n:
        act = actions[i]
        cid = call_ids[i] if call_ids is not None and i < len(call_ids) else None
        if (
            isinstance(act, LaunchAppAction)
            and not act.url.strip()
            and _is_browser_app_name(act.app_name)
        ):
            j = i + 1
            while j < n and isinstance(actions[j], WaitAction):
                j += 1
            if j < n and _is_address_or_new_tab_hotkey(actions[j]):
                k = j + 1
                while k < n and isinstance(actions[k], WaitAction):
                    k += 1
                safe_url = (
                    validate_safe_http_url(actions[k].text)
                    if (
                        k < n
                        and isinstance(actions[k], TypeTextAction)
                        and actions[k].press_enter
                    )
                    else None
                )
                if safe_url is not None:
                    extra_cids = (
                        [call_ids[idx] for idx in range(i + 1, k + 1) if idx < len(call_ids)]
                        if call_ids is not None
                        else []
                    )
                    if not any(c is not None for c in extra_cids):
                        fused = LaunchAppAction(
                            app_name=act.app_name,
                            new_window=act.new_window,
                            url=safe_url,
                            reason=act.reason or f"Open {act.app_name} to {safe_url}",
                        )
                        fused_actions.append(fused)
                        if fused_cids is not None:
                            fused_cids.append(cid)
                        i = k + 1
                        continue
        fused_actions.append(act)
        if fused_cids is not None:
            fused_cids.append(cid)
        i += 1

    return fused_actions, fused_cids


# ---------------------------------------------------------------------------
# Coordinate normalization helpers
# ---------------------------------------------------------------------------


def _clamp_norm(value: int) -> int:
    return max(0, min(NORMALIZED_MAX, int(value)))


def _monitor_logical_size(monitor: MonitorInfo) -> tuple[float, float]:
    scale = monitor.scale if monitor.scale > 0.0 else 1.0
    return monitor.width / scale, monitor.height / scale


def normalized_to_monitor_pixels(
    x: int,
    y: int,
    monitor: MonitorInfo,
) -> tuple[int, int]:
    """Convert normalized ``0..1000`` coordinates to Hyprland logical monitor pixels."""
    nx = _clamp_norm(x)
    ny = _clamp_norm(y)
    logical_w, logical_h = _monitor_logical_size(monitor)
    px = monitor.x + round((nx / float(NORMALIZED_MAX)) * max(0.0, logical_w - 1.0))
    py = monitor.y + round((ny / float(NORMALIZED_MAX)) * max(0.0, logical_h - 1.0))
    return int(px), int(py)


def monitor_pixels_to_normalized(
    px: int,
    py: int,
    monitor: MonitorInfo,
) -> tuple[int, int]:
    """Convert Hyprland logical monitor pixels to normalized ``0..1000`` coordinates."""
    logical_w, logical_h = _monitor_logical_size(monitor)
    denom_x = max(1.0, logical_w - 1.0)
    denom_y = max(1.0, logical_h - 1.0)
    nx = round(((px - monitor.x) / denom_x) * NORMALIZED_MAX)
    ny = round(((py - monitor.y) / denom_y) * NORMALIZED_MAX)
    return _clamp_norm(nx), _clamp_norm(ny)


def normalized_to_uinput_abs(
    x: int,
    y: int,
    monitor: MonitorInfo | None = None,
    monitors: Sequence[MonitorInfo] | None = None,
) -> tuple[int, int]:
    """Map normalized ``0..1000`` coordinates to uinput ``EV_ABS`` ``0..32767``.

    On a single monitor (or when no monitor layout is supplied), ``0..1000`` maps
    directly across ``0..32767``. On multi-monitor layouts, coordinates on
    ``monitor`` are positioned within the combined virtual desktop bounding box.
    """
    nx = _clamp_norm(x)
    ny = _clamp_norm(y)

    if monitor is None or not monitors or len(monitors) <= 1:
        abs_x = round((nx / float(NORMALIZED_MAX)) * UINPUT_ABS_MAX)
        abs_y = round((ny / float(NORMALIZED_MAX)) * UINPUT_ABS_MAX)
        return max(0, min(UINPUT_ABS_MAX, abs_x)), max(0, min(UINPUT_ABS_MAX, abs_y))

    min_x = min(float(m.x) for m in monitors)
    min_y = min(float(m.y) for m in monitors)
    max_x = max(float(m.x) + _monitor_logical_size(m)[0] for m in monitors)
    max_y = max(float(m.y) + _monitor_logical_size(m)[1] for m in monitors)

    desktop_w = max(1.0, max_x - min_x)
    desktop_h = max(1.0, max_y - min_y)

    mon_w, mon_h = _monitor_logical_size(monitor)
    target_x = float(monitor.x) + (nx / float(NORMALIZED_MAX)) * mon_w
    target_y = float(monitor.y) + (ny / float(NORMALIZED_MAX)) * mon_h

    abs_x = round(((target_x - min_x) / desktop_w) * UINPUT_ABS_MAX)
    abs_y = round(((target_y - min_y) / desktop_h) * UINPUT_ABS_MAX)
    return max(0, min(UINPUT_ABS_MAX, abs_x)), max(0, min(UINPUT_ABS_MAX, abs_y))


# ---------------------------------------------------------------------------
# Key name -> Linux evdev keycode mapping
# ---------------------------------------------------------------------------

_KEY_ALIASES: dict[str, int] = {
    # Modifiers
    "ctrl": ecodes.KEY_LEFTCTRL,
    "control": ecodes.KEY_LEFTCTRL,
    "lctrl": ecodes.KEY_LEFTCTRL,
    "leftctrl": ecodes.KEY_LEFTCTRL,
    "left_ctrl": ecodes.KEY_LEFTCTRL,
    "control_l": ecodes.KEY_LEFTCTRL,
    "rctrl": ecodes.KEY_RIGHTCTRL,
    "rightctrl": ecodes.KEY_RIGHTCTRL,
    "right_ctrl": ecodes.KEY_RIGHTCTRL,
    "control_r": ecodes.KEY_RIGHTCTRL,
    "alt": ecodes.KEY_LEFTALT,
    "lalt": ecodes.KEY_LEFTALT,
    "leftalt": ecodes.KEY_LEFTALT,
    "left_alt": ecodes.KEY_LEFTALT,
    "alt_l": ecodes.KEY_LEFTALT,
    "option": ecodes.KEY_LEFTALT,
    "ralt": ecodes.KEY_RIGHTALT,
    "rightalt": ecodes.KEY_RIGHTALT,
    "right_alt": ecodes.KEY_RIGHTALT,
    "alt_r": ecodes.KEY_RIGHTALT,
    "altgr": ecodes.KEY_RIGHTALT,
    "shift": ecodes.KEY_LEFTSHIFT,
    "lshift": ecodes.KEY_LEFTSHIFT,
    "leftshift": ecodes.KEY_LEFTSHIFT,
    "left_shift": ecodes.KEY_LEFTSHIFT,
    "shift_l": ecodes.KEY_LEFTSHIFT,
    "rshift": ecodes.KEY_RIGHTSHIFT,
    "rightshift": ecodes.KEY_RIGHTSHIFT,
    "right_shift": ecodes.KEY_RIGHTSHIFT,
    "shift_r": ecodes.KEY_RIGHTSHIFT,
    "super": ecodes.KEY_LEFTMETA,
    "meta": ecodes.KEY_LEFTMETA,
    "cmd": ecodes.KEY_LEFTMETA,
    "command": ecodes.KEY_LEFTMETA,
    "win": ecodes.KEY_LEFTMETA,
    "windows": ecodes.KEY_LEFTMETA,
    "mod4": ecodes.KEY_LEFTMETA,
    "lsuper": ecodes.KEY_LEFTMETA,
    "leftsuper": ecodes.KEY_LEFTMETA,
    "leftmeta": ecodes.KEY_LEFTMETA,
    "super_l": ecodes.KEY_LEFTMETA,
    "meta_l": ecodes.KEY_LEFTMETA,
    "rsuper": ecodes.KEY_RIGHTMETA,
    "rightsuper": ecodes.KEY_RIGHTMETA,
    "rightmeta": ecodes.KEY_RIGHTMETA,
    "super_r": ecodes.KEY_RIGHTMETA,
    "meta_r": ecodes.KEY_RIGHTMETA,
    # Control / Navigation / Editing
    "enter": ecodes.KEY_ENTER,
    "return": ecodes.KEY_ENTER,
    "ret": ecodes.KEY_ENTER,
    "cr": ecodes.KEY_ENTER,
    "esc": ecodes.KEY_ESC,
    "escape": ecodes.KEY_ESC,
    "tab": ecodes.KEY_TAB,
    "space": ecodes.KEY_SPACE,
    "spacebar": ecodes.KEY_SPACE,
    " ": ecodes.KEY_SPACE,
    "backspace": ecodes.KEY_BACKSPACE,
    "bksp": ecodes.KEY_BACKSPACE,
    "bs": ecodes.KEY_BACKSPACE,
    "delete": ecodes.KEY_DELETE,
    "del": ecodes.KEY_DELETE,
    "insert": ecodes.KEY_INSERT,
    "ins": ecodes.KEY_INSERT,
    "home": ecodes.KEY_HOME,
    "end": ecodes.KEY_END,
    "pageup": ecodes.KEY_PAGEUP,
    "page_up": ecodes.KEY_PAGEUP,
    "pgup": ecodes.KEY_PAGEUP,
    "prior": ecodes.KEY_PAGEUP,
    "pagedown": ecodes.KEY_PAGEDOWN,
    "page_down": ecodes.KEY_PAGEDOWN,
    "pgdn": ecodes.KEY_PAGEDOWN,
    "pgdown": ecodes.KEY_PAGEDOWN,
    "next": ecodes.KEY_PAGEDOWN,
    "up": ecodes.KEY_UP,
    "arrowup": ecodes.KEY_UP,
    "arrow_up": ecodes.KEY_UP,
    "down": ecodes.KEY_DOWN,
    "arrowdown": ecodes.KEY_DOWN,
    "arrow_down": ecodes.KEY_DOWN,
    "left": ecodes.KEY_LEFT,
    "arrowleft": ecodes.KEY_LEFT,
    "arrow_left": ecodes.KEY_LEFT,
    "right": ecodes.KEY_RIGHT,
    "arrowright": ecodes.KEY_RIGHT,
    "arrow_right": ecodes.KEY_RIGHT,
    "capslock": ecodes.KEY_CAPSLOCK,
    "caps_lock": ecodes.KEY_CAPSLOCK,
    "caps": ecodes.KEY_CAPSLOCK,
    "numlock": ecodes.KEY_NUMLOCK,
    "scrolllock": ecodes.KEY_SCROLLLOCK,
    "print": ecodes.KEY_SYSRQ,
    "printscreen": ecodes.KEY_SYSRQ,
    "print_screen": ecodes.KEY_SYSRQ,
    "prtsc": ecodes.KEY_SYSRQ,
    "sysrq": ecodes.KEY_SYSRQ,
    "pause": ecodes.KEY_PAUSE,
    "menu": ecodes.KEY_COMPOSE,
    "contextmenu": ecodes.KEY_COMPOSE,
    # Media / volume keys (XF86Audio* & friendly names)
    "xf86audioraisevolume": ecodes.KEY_VOLUMEUP,
    "volumeup": ecodes.KEY_VOLUMEUP,
    "volume_up": ecodes.KEY_VOLUMEUP,
    "xf86audiolowervolume": ecodes.KEY_VOLUMEDOWN,
    "volumedown": ecodes.KEY_VOLUMEDOWN,
    "volume_down": ecodes.KEY_VOLUMEDOWN,
    "xf86audiomute": ecodes.KEY_MUTE,
    "mute": ecodes.KEY_MUTE,
    "xf86audioplay": ecodes.KEY_PLAYPAUSE,
    "xf86audiopause": ecodes.KEY_PLAYPAUSE,
    "playpause": ecodes.KEY_PLAYPAUSE,
    "play_pause": ecodes.KEY_PLAYPAUSE,
    "xf86audionext": ecodes.KEY_NEXTSONG,
    "nextsong": ecodes.KEY_NEXTSONG,
    "next_track": ecodes.KEY_NEXTSONG,
    "xf86audioprev": ecodes.KEY_PREVIOUSSONG,
    "previoussong": ecodes.KEY_PREVIOUSSONG,
    "prev_track": ecodes.KEY_PREVIOUSSONG,
    # Punctuation / symbols
    "-": ecodes.KEY_MINUS,
    "minus": ecodes.KEY_MINUS,
    "dash": ecodes.KEY_MINUS,
    "=": ecodes.KEY_EQUAL,
    "equal": ecodes.KEY_EQUAL,
    "equals": ecodes.KEY_EQUAL,
    "+": ecodes.KEY_EQUAL,
    "plus": ecodes.KEY_EQUAL,
    "kpplus": ecodes.KEY_KPPLUS,
    "numpad_add": ecodes.KEY_KPPLUS,
    "kpminus": ecodes.KEY_KPMINUS,
    "numpad_subtract": ecodes.KEY_KPMINUS,
    "[": ecodes.KEY_LEFTBRACE,
    "leftbrace": ecodes.KEY_LEFTBRACE,
    "bracketleft": ecodes.KEY_LEFTBRACE,
    "]": ecodes.KEY_RIGHTBRACE,
    "rightbrace": ecodes.KEY_RIGHTBRACE,
    "bracketright": ecodes.KEY_RIGHTBRACE,
    ";": ecodes.KEY_SEMICOLON,
    "semicolon": ecodes.KEY_SEMICOLON,
    "'": ecodes.KEY_APOSTROPHE,
    "apostrophe": ecodes.KEY_APOSTROPHE,
    "quote": ecodes.KEY_APOSTROPHE,
    "`": ecodes.KEY_GRAVE,
    "grave": ecodes.KEY_GRAVE,
    "backtick": ecodes.KEY_GRAVE,
    "\\": ecodes.KEY_BACKSLASH,
    "backslash": ecodes.KEY_BACKSLASH,
    ",": ecodes.KEY_COMMA,
    "comma": ecodes.KEY_COMMA,
    ".": ecodes.KEY_DOT,
    "dot": ecodes.KEY_DOT,
    "period": ecodes.KEY_DOT,
    "/": ecodes.KEY_SLASH,
    "slash": ecodes.KEY_SLASH,
}

# Add a-z, 0-9, and f1-f24
for _ch in "abcdefghijklmnopqrstuvwxyz":
    _KEY_ALIASES[_ch] = getattr(ecodes, f"KEY_{_ch.upper()}")
for _digit in "0123456789":
    _KEY_ALIASES[_digit] = getattr(ecodes, f"KEY_{_digit}")
for _fn in range(1, 25):
    _KEY_ALIASES[f"f{_fn}"] = getattr(ecodes, f"KEY_F{_fn}")

# US-layout ASCII character -> (evdev keycode, requires_shift) for uinput fallback typing
_ASCII_KEYMAP: dict[str, tuple[int, bool]] = {
    " ": (ecodes.KEY_SPACE, False),
    "\t": (ecodes.KEY_TAB, False),
    "\n": (ecodes.KEY_ENTER, False),
    "-": (ecodes.KEY_MINUS, False),
    "_": (ecodes.KEY_MINUS, True),
    "=": (ecodes.KEY_EQUAL, False),
    "+": (ecodes.KEY_EQUAL, True),
    "[": (ecodes.KEY_LEFTBRACE, False),
    "{": (ecodes.KEY_LEFTBRACE, True),
    "]": (ecodes.KEY_RIGHTBRACE, False),
    "}": (ecodes.KEY_RIGHTBRACE, True),
    "\\": (ecodes.KEY_BACKSLASH, False),
    "|": (ecodes.KEY_BACKSLASH, True),
    ";": (ecodes.KEY_SEMICOLON, False),
    ":": (ecodes.KEY_SEMICOLON, True),
    "'": (ecodes.KEY_APOSTROPHE, False),
    '"': (ecodes.KEY_APOSTROPHE, True),
    "`": (ecodes.KEY_GRAVE, False),
    "~": (ecodes.KEY_GRAVE, True),
    ",": (ecodes.KEY_COMMA, False),
    "<": (ecodes.KEY_COMMA, True),
    ".": (ecodes.KEY_DOT, False),
    ">": (ecodes.KEY_DOT, True),
    "/": (ecodes.KEY_SLASH, False),
    "?": (ecodes.KEY_SLASH, True),
    "!": (ecodes.KEY_1, True),
    "@": (ecodes.KEY_2, True),
    "#": (ecodes.KEY_3, True),
    "$": (ecodes.KEY_4, True),
    "%": (ecodes.KEY_5, True),
    "^": (ecodes.KEY_6, True),
    "&": (ecodes.KEY_7, True),
    "*": (ecodes.KEY_8, True),
    "(": (ecodes.KEY_9, True),
    ")": (ecodes.KEY_0, True),
}
for _ch in "abcdefghijklmnopqrstuvwxyz":
    _code = getattr(ecodes, f"KEY_{_ch.upper()}")
    _ASCII_KEYMAP[_ch] = (_code, False)
    _ASCII_KEYMAP[_ch.upper()] = (_code, True)
for _digit in "0123456789":
    _ASCII_KEYMAP[_digit] = (getattr(ecodes, f"KEY_{_digit}"), False)


def parse_key_name(name: str) -> int:
    """Resolve a human-readable key name (e.g. ``'ctrl'``, ``'Escape'``, ``'KEY_F5'``) to a Linux keycode."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid key name: {name!r}")

    if name == " ":
        return ecodes.KEY_SPACE

    cleaned = name.strip()
    if not cleaned:
        raise ValueError(f"Invalid key name: {name!r}")

    lowered = cleaned.lower()
    if lowered in _KEY_ALIASES:
        return _KEY_ALIASES[lowered]

    # Normalize hyphens/spaces for names like "page-up" or "Page Down"
    compact = lowered.replace("-", "_").replace(" ", "_")
    if compact in _KEY_ALIASES:
        return _KEY_ALIASES[compact]

    # Direct evdev KEY_* passthrough (e.g. "KEY_VOLUMEUP" or "volumeup")
    upper = compact.upper()
    if upper.startswith("KEY_"):
        candidate = getattr(ecodes, upper, None)
        if isinstance(candidate, int):
            return candidate
    else:
        candidate = getattr(ecodes, f"KEY_{upper}", None)
        if isinstance(candidate, int):
            return candidate

    raise ValueError(f"Unknown key name: {name!r}")


def parse_key_combo(keys: Sequence[str]) -> list[int]:
    """Parse a sequence of key names (also splitting accidental ``'ctrl+l'`` strings)."""
    if not keys:
        raise ValueError("Hotkey sequence cannot be empty")

    expanded: list[str] = []
    for raw in keys:
        if "+" in raw and raw.strip() != "+":
            parts = [part.strip() for part in raw.split("+") if part.strip()]
            if not parts:
                raise ValueError(f"Invalid key combo token: {raw!r}")
            expanded.extend(parts)
        else:
            expanded.append(raw)

    return [parse_key_name(k) for k in expanded]


# ---------------------------------------------------------------------------
# Libinput-compliant uinput capability builders
# ---------------------------------------------------------------------------


def build_uinput_mouse_capabilities() -> dict[int, list[Any]]:
    """Build clean ``ID_INPUT_MOUSE`` capabilities (mouse buttons + relative/wheel axes)."""
    return {
        ecodes.EV_KEY: [
            ecodes.BTN_LEFT,
            ecodes.BTN_RIGHT,
            ecodes.BTN_MIDDLE,
            ecodes.BTN_SIDE,
            ecodes.BTN_EXTRA,
        ],
        ecodes.EV_REL: [
            ecodes.REL_X,
            ecodes.REL_Y,
            ecodes.REL_WHEEL,
            ecodes.REL_HWHEEL,
        ],
    }


def build_uinput_keyboard_capabilities() -> dict[int, list[Any]]:
    """Build clean ``ID_INPUT_KEYBOARD`` capabilities (keyboard keys only)."""
    key_codes: set[int] = set(_KEY_ALIASES.values())
    for attr_name, code in ecodes.ecodes.items():
        if attr_name.startswith("KEY_") and isinstance(code, int) and 0 < code <= 255:
            key_codes.add(code)
    return {
        ecodes.EV_KEY: sorted(key_codes),
    }


def build_uinput_abs_pointer_capabilities() -> dict[int, list[Any]]:
    """Build dedicated ``INPUT_PROP_DIRECT`` absolute pointer capabilities (non-Hyprland fallback)."""
    return {
        ecodes.EV_KEY: [
            ecodes.BTN_LEFT,
            ecodes.BTN_RIGHT,
            ecodes.BTN_MIDDLE,
        ],
        ecodes.EV_ABS: [
            (
                ecodes.ABS_X,
                AbsInfo(value=0, min=0, max=UINPUT_ABS_MAX, fuzz=0, flat=0, resolution=0),
            ),
            (
                ecodes.ABS_Y,
                AbsInfo(value=0, min=0, max=UINPUT_ABS_MAX, fuzz=0, flat=0, resolution=0),
            ),
        ],
    }


def build_uinput_capabilities() -> dict[int, list[Any]]:
    """Return combined capability summary (retained for backwards compatibility)."""
    mouse_caps = build_uinput_mouse_capabilities()
    kb_caps = build_uinput_keyboard_capabilities()
    abs_caps = build_uinput_abs_pointer_capabilities()
    return {
        ecodes.EV_KEY: sorted(set(mouse_caps[ecodes.EV_KEY]) | set(kb_caps[ecodes.EV_KEY])),
        ecodes.EV_ABS: abs_caps[ecodes.EV_ABS],
        ecodes.EV_REL: mouse_caps[ecodes.EV_REL],
    }


# ---------------------------------------------------------------------------
# Safety primitives: HumanYieldInfo & KillSwitchTracker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HumanYieldInfo:
    """Details passed to ``on_human_yield`` when human mouse movement is detected."""

    expected_x: int
    expected_y: int
    actual_x: int
    actual_y: int
    distance_px: float
    threshold_px: int
    action: InputAction


class KillSwitchTracker:
    """Tracks ``Esc`` key presses within ``double_esc_window_s`` for immediate abort."""

    def __init__(
        self,
        window_s: float | None = None,
        *,
        config: JarvisConfig | None = None,
        on_trigger: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if window_s is not None:
            resolved = float(window_s)
        elif config is not None:
            resolved = float(config.double_esc_window_s)
        else:
            resolved = 1.0
        if resolved <= 0.0:
            raise ValueError("double_esc_window_s must be positive")

        self._window_s = resolved
        self._on_trigger = on_trigger
        self._clock = clock
        self._last_esc_ts: float | None = None
        self._triggered: bool = False

    @property
    def window_s(self) -> float:
        return self._window_s

    @property
    def triggered(self) -> bool:
        return self._triggered

    def record_escape(self, timestamp: float | None = None) -> bool:
        """Record an Escape press; returns True and triggers abort on double-Esc within window."""
        now = self._clock() if timestamp is None else float(timestamp)

        if self._last_esc_ts is not None and 0.0 <= (now - self._last_esc_ts) <= self._window_s:
            self._triggered = True
            self._last_esc_ts = None
            if self._on_trigger is not None:
                self._on_trigger()
            return True

        self._last_esc_ts = now
        return False

    def record_key(self, key: str | int, timestamp: float | None = None) -> bool:
        """Record an arbitrary key name or Linux keycode; only Escape advances the tracker."""
        if isinstance(key, int):
            is_esc = key == ecodes.KEY_ESC
        else:
            try:
                is_esc = parse_key_name(key) == ecodes.KEY_ESC
            except ValueError:
                is_esc = False
        if not is_esc:
            return False
        return self.record_escape(timestamp=timestamp)

    def reset(self) -> None:
        """Clear pending Escape timestamp and triggered state."""
        self._last_esc_ts = None
        self._triggered = False


# ---------------------------------------------------------------------------
# DesktopInputDriver
# ---------------------------------------------------------------------------


class DesktopInputDriver:
    """Synthesizes desktop pointer & keyboard input via Hyprland + separate ``/dev/uinput`` devices.

    Features:
    - Separate virtual mouse (``ID_INPUT_MOUSE``) and virtual keyboard (``ID_INPUT_KEYBOARD``)
      uinput devices so libinput/Hyprland always classify and attach them cleanly.
    - One-time hotplug settle delay (``uinput_settle_s``) + optional ``await warmup()``
      so udev/libinput attach virtual devices before the first event fires.
    - Pixel-accurate cursor positioning via ``hyprctl dispatch movecursor <x> <y>``,
      falling back automatically to a dedicated ``INPUT_PROP_DIRECT`` ``EV_ABS`` device.
    - Full support for all 10 ``InputAction`` models in ``protocol.py``.
    - Human-priority yield check before pointer actions using ``hyprctl cursorpos -j``.
    - Multi-tier Unicode text input: ``wtype`` -> ``wl-copy`` + ``Ctrl+V`` -> uinput ASCII.
    """

    def __init__(
        self,
        config: JarvisConfig | None = None,
        *,
        dry_run: bool | None = None,
        monitor: MonitorInfo | None = None,
        monitors: Sequence[MonitorInfo] | None = None,
        screen_reader: ScreenReader | None = None,
        uinput_factory: Callable[..., Any] | None = None,
        cursor_provider: Callable[[], Awaitable[tuple[int, int]]] | None = None,
        monitors_provider: Callable[[], Awaitable[list[MonitorInfo]]] | None = None,
        command_runner: Callable[..., Awaitable[tuple[int, bytes, bytes]]] | None = None,
        hypr_ipc: HyprlandIPC | None = None,
        app_launcher: AppLauncher | None = None,
        on_human_yield: Callable[..., Any] | None = None,
        action_delay_s: float = 0.008,
        double_click_interval_s: float = 0.045,
        uinput_settle_s: float = DEFAULT_UINPUT_SETTLE_S,
        move_backend: MoveBackend = "auto",
    ) -> None:
        self._config = config or JarvisConfig()
        self._dry_run = self._config.dry_run if dry_run is None else bool(dry_run)
        self._screen_reader = screen_reader
        self._uinput_factory = uinput_factory
        self._cursor_provider = cursor_provider
        self._monitors_provider = monitors_provider
        self._command_runner = command_runner
        self._hypr_ipc: HyprlandIPC | None = (
            hypr_ipc if hypr_ipc is not None else (None if command_runner is not None else HyprlandIPC())
        )
        self._app_launcher: AppLauncher | None = app_launcher
        self._on_human_yield = on_human_yield
        self._action_delay_s = max(0.0, float(action_delay_s))
        self._double_click_interval_s = max(0.0, float(double_click_interval_s))
        self._uinput_settle_s = max(0.0, float(uinput_settle_s))
        self._move_backend: MoveBackend = move_backend

        self._monitors: list[MonitorInfo] = list(monitors) if monitors is not None else []
        if monitor is not None and not self._monitors:
            self._monitors = [monitor]
        self._monitor: MonitorInfo | None = (
            monitor if monitor is not None else select_primary_monitor(self._monitors)
        )

        self._mouse_uinput: Any | None = None
        self._keyboard_uinput: Any | None = None
        self._abs_uinput: Any | None = None
        self._hyprctl_movecursor_available: bool = move_backend != "uinput_abs"
        self._hyprctl_move_syntax: HyprctlMoveSyntax | None = None
        self._last_agent_cursor: tuple[int, int] | None = None

    @property
    def config(self) -> JarvisConfig:
        return self._config

    @property
    def dry_run(self) -> bool:
        return self._dry_run

    @property
    def last_agent_cursor(self) -> tuple[int, int] | None:
        return self._last_agent_cursor

    def set_monitor(
        self,
        monitor: MonitorInfo | None,
        monitors: Sequence[MonitorInfo] | None = None,
    ) -> None:
        """Update cached monitor geometry used for coordinate projection."""
        if monitors is not None:
            self._monitors = list(monitors)
        elif monitor is not None and not self._monitors:
            self._monitors = [monitor]
        self._monitor = monitor if monitor is not None else select_primary_monitor(self._monitors)

    def reset_human_yield(self) -> None:
        """Reset tracked agent cursor position so control can resume after human yield."""
        self._last_agent_cursor = None

    def _create_uinput_device(
        self,
        capabilities: dict[int, Any],
        *,
        name: str,
        input_props: Sequence[int] | None = None,
    ) -> Any:
        if self._dry_run:
            raise RuntimeError("Attempted to open uinput device while dry_run=True")
        if self._uinput_factory is not None:
            sig = inspect.signature(self._uinput_factory)
            kwargs: dict[str, Any] = {}
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if "name" in sig.parameters or has_var_kw:
                kwargs["name"] = name
            if input_props is not None and ("input_props" in sig.parameters or has_var_kw):
                kwargs["input_props"] = input_props
            return self._uinput_factory(capabilities, **kwargs)
        return evdev.UInput(
            events=capabilities,
            name=name,
            input_props=input_props,
        )

    async def warmup(self) -> None:
        """Pre-open virtual mouse & keyboard uinput devices and wait once for udev/libinput attach."""
        if self._dry_run:
            return
        created_any = False
        if self._mouse_uinput is None:
            self._mouse_uinput = self._create_uinput_device(
                build_uinput_mouse_capabilities(),
                name="jarvis-virtual-mouse",
            )
            created_any = True
        if self._keyboard_uinput is None:
            self._keyboard_uinput = self._create_uinput_device(
                build_uinput_keyboard_capabilities(),
                name="jarvis-virtual-keyboard",
            )
            created_any = True
        if created_any and self._uinput_settle_s > 0:
            logger.debug(
                "Waiting %.0fms for udev/libinput to attach virtual mouse & keyboard",
                self._uinput_settle_s * 1000.0,
            )
            await asyncio.sleep(self._uinput_settle_s)

    async def _get_mouse_uinput(self) -> Any:
        if self._mouse_uinput is None:
            self._mouse_uinput = self._create_uinput_device(
                build_uinput_mouse_capabilities(),
                name="jarvis-virtual-mouse",
            )
            if self._uinput_settle_s > 0:
                await asyncio.sleep(self._uinput_settle_s)
        return self._mouse_uinput

    async def _get_keyboard_uinput(self) -> Any:
        if self._keyboard_uinput is None:
            self._keyboard_uinput = self._create_uinput_device(
                build_uinput_keyboard_capabilities(),
                name="jarvis-virtual-keyboard",
            )
            if self._uinput_settle_s > 0:
                await asyncio.sleep(self._uinput_settle_s)
        return self._keyboard_uinput

    async def _get_abs_uinput(self) -> Any:
        if self._abs_uinput is None:
            self._abs_uinput = self._create_uinput_device(
                build_uinput_abs_pointer_capabilities(),
                name="jarvis-virtual-pointer",
                input_props=[ecodes.INPUT_PROP_DIRECT],
            )
            if self._uinput_settle_s > 0:
                await asyncio.sleep(self._uinput_settle_s)
        return self._abs_uinput

    def close(self) -> None:
        """Close all opened virtual uinput devices cleanly."""
        for attr in ("_mouse_uinput", "_keyboard_uinput", "_abs_uinput"):
            dev = getattr(self, attr)
            if dev is not None:
                try:
                    dev.close()
                finally:
                    setattr(self, attr, None)

    def __enter__(self) -> DesktopInputDriver:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    async def __aenter__(self) -> DesktopInputDriver:
        return self

    async def __aexit__(self, *_: object) -> None:
        self.close()

    async def _invoke_command(
        self,
        cmd: Sequence[str],
        *,
        stdin: bytes | None = None,
        capture_stdout: bool = True,
    ) -> tuple[int, bytes, bytes]:
        if self._command_runner is None:
            return await run_command_async(
                cmd,
                stdin=stdin,
                capture_stdout=capture_stdout,
            )
        sig = inspect.signature(self._command_runner)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        kwargs: dict[str, Any] = {}
        if "stdin" in sig.parameters or has_var_kw:
            kwargs["stdin"] = stdin
        if not capture_stdout and ("capture_stdout" in sig.parameters or has_var_kw):
            kwargs["capture_stdout"] = capture_stdout
        return await self._command_runner(cmd, **kwargs)

    async def _get_monitor_layout(self) -> tuple[MonitorInfo | None, list[MonitorInfo]]:
        if self._monitor is not None:
            return self._monitor, self._monitors

        if self._monitors_provider is not None:
            monitors = list(await self._monitors_provider())
        elif self._screen_reader is not None:
            monitors = await self._screen_reader.query_monitors()
        elif self._hypr_ipc is not None and self._hypr_ipc.available:
            try:
                monitors = await self._hypr_ipc.get_monitors()
            except Exception as exc:
                logger.debug("HyprlandIPC get_monitors failed, falling back to hyprctl: %s", exc)
                try:
                    rc, stdout, _ = await self._invoke_command(["hyprctl", "monitors", "-j"])
                    monitors = parse_monitors_json(stdout) if rc == 0 else []
                except Exception:
                    monitors = []
        else:
            try:
                rc, stdout, _ = await self._invoke_command(["hyprctl", "monitors", "-j"])
                monitors = parse_monitors_json(stdout) if rc == 0 else []
            except Exception as exc:
                logger.debug("Could not query Hyprland monitors: %s", exc)
                monitors = []

        self._monitors = monitors
        self._monitor = select_primary_monitor(monitors)
        return self._monitor, self._monitors

    async def _query_cursor_pos(self) -> tuple[int, int] | None:
        try:
            if self._cursor_provider is not None:
                x, y = await self._cursor_provider()
                return int(x), int(y)
            if self._screen_reader is not None:
                return await self._screen_reader.query_cursor_pos()
            if self._hypr_ipc is not None and self._hypr_ipc.available:
                try:
                    return await self._hypr_ipc.get_cursor_pos()
                except Exception as exc:
                    logger.debug("HyprlandIPC get_cursor_pos failed, falling back to hyprctl: %s", exc)
            rc, stdout, _ = await self._invoke_command(["hyprctl", "cursorpos", "-j"])
            if rc == 0 and stdout:
                return parse_cursorpos_json(stdout)
        except Exception as exc:
            logger.debug("Cursor position query failed during human-yield check: %s", exc)
        return None

    async def _check_human_yield(self, action: InputAction) -> HumanYieldInfo | None:
        threshold = self._config.human_mouse_yield_px
        if threshold <= 0 or self._last_agent_cursor is None:
            return None
        current = await self._query_cursor_pos()
        if current is None:
            return None

        exp_x, exp_y = self._last_agent_cursor
        act_x, act_y = current
        dist = math.hypot(act_x - exp_x, act_y - exp_y)
        if dist > threshold:
            return HumanYieldInfo(
                expected_x=exp_x,
                expected_y=exp_y,
                actual_x=act_x,
                actual_y=act_y,
                distance_px=dist,
                threshold_px=threshold,
                action=action,
            )
        return None

    async def _notify_human_yield(self, info: HumanYieldInfo) -> None:
        if self._on_human_yield is None:
            return
        try:
            sig = inspect.signature(self._on_human_yield)
            params = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
            )
            if params or has_varargs:
                res = self._on_human_yield(info)
            else:
                res = self._on_human_yield()
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning("on_human_yield callback raised: %s", exc)

    def _validate_action(self, action: InputAction) -> None:
        """Validate action parameters (including key names) prior to dry-run or execution."""
        if isinstance(action, KeyPressAction):
            parse_key_name(action.key)
        elif isinstance(action, HotkeyAction):
            parse_key_combo(action.keys)
        elif isinstance(action, ClickAction):
            if action.button not in BUTTON_ECODES:
                raise ValueError(f"Unsupported mouse button: {action.button!r}")
        elif isinstance(action, LaunchAppAction):
            if not action.app_name.strip():
                raise ValueError("LaunchAppAction.app_name cannot be empty")
            if action.url.strip() and validate_safe_http_url(action.url) is None:
                raise ValueError(f"Blocked unsafe URL: {action.url!r}")
        elif isinstance(action, CloseAppAction):
            if not action.app_name.strip():
                raise ValueError("CloseAppAction.app_name cannot be empty")

    def _get_app_launcher(self) -> AppLauncher:
        if self._app_launcher is None:
            self._app_launcher = AppLauncher(hypr_ipc=self._hypr_ipc)
        return self._app_launcher

    async def _sync_last_agent_cursor(
        self,
        *,
        clear_on_failure: bool = False,
        settle: bool = True,
    ) -> None:
        """Sync ``_last_agent_cursor`` to the actual compositor cursor position.

        Prevents false-positive human-mouse-yield pauses caused by Hyprland edge
        clamping, fractional-scale rounding, or compositor focus-warp
        (``cursor:no_warps = false``) after pointer clicks or window-switching hotkeys.
        """
        if self._config.human_mouse_yield_px <= 0:
            return
        if settle and self._action_delay_s > 0:
            await asyncio.sleep(self._action_delay_s)
        actual = await self._query_cursor_pos()
        if actual is not None:
            self._last_agent_cursor = actual
        elif clear_on_failure:
            self._last_agent_cursor = None

    async def _try_hyprctl_movecursor(self, px: int, py: int) -> bool:
        if not self._hyprctl_movecursor_available:
            return False

        candidates: tuple[HyprctlMoveSyntax, ...] = (
            (self._hyprctl_move_syntax,)
            if self._hyprctl_move_syntax is not None
            else ("lua", "legacy")
        )
        last_failure = ""

        for syntax in candidates:
            # Prefer direct Hyprland Unix socket (<2ms, zero subprocess forks) when available.
            if self._hypr_ipc is not None and self._hypr_ipc.available:
                try:
                    reply = await self._hypr_ipc.move_cursor(px, py, syntax=syntax)
                    ok, explicit_ok = _is_hyprctl_dispatch_ok(0, reply.encode("utf-8"))
                    if ok:
                        if self._hyprctl_move_syntax is None and not explicit_ok:
                            actual = await self._query_cursor_pos()
                            if actual is not None and math.hypot(actual[0] - px, actual[1] - py) > 64.0:
                                last_failure = f"{syntax} ipc returned empty output without moving cursor"
                                continue
                        self._hyprctl_move_syntax = syntax
                        return True
                    last_failure = f"{syntax} ipc out={reply.strip()!r}"
                    logger.debug("HyprlandIPC cursor move (%s) failed: %s", syntax, last_failure)
                    continue
                except Exception as exc:
                    logger.debug("HyprlandIPC cursor move (%s) failed, trying hyprctl: %s", syntax, exc)

            cmd = build_hyprctl_movecursor_command(px, py, syntax=syntax)
            try:
                rc, stdout, stderr = await self._invoke_command(cmd)
            except Exception as exc:
                last_failure = f"{syntax} exception: {exc}"
                logger.debug("hyprctl cursor move (%s) unavailable: %s", syntax, exc)
                continue

            ok, explicit_ok = _is_hyprctl_dispatch_ok(rc, stdout)
            if ok:
                # On the initial syntax probe, if stdout is empty, verify the cursor
                # actually moved when cursorpos is available so silent no-op mocks/shells
                # fall through to the next candidate cleanly.
                if self._hyprctl_move_syntax is None and not explicit_ok:
                    actual = await self._query_cursor_pos()
                    if actual is not None and math.hypot(actual[0] - px, actual[1] - py) > 64.0:
                        last_failure = f"{syntax} returned empty stdout without moving cursor"
                        continue
                self._hyprctl_move_syntax = syntax
                return True

            out_text = stdout.decode("utf-8", errors="replace").strip()
            err_text = stderr.decode("utf-8", errors="replace").strip()
            last_failure = f"{syntax} rc={rc} out={out_text!r} err={err_text!r}"
            logger.debug("hyprctl cursor move (%s) failed: %s", syntax, last_failure)

        logger.warning(
            "hyprctl cursor move (%d, %d) failed across %s (%s); falling back to uinput_abs",
            px,
            py,
            "/".join(candidates),
            last_failure,
        )
        if self._move_backend == "hyprctl":
            raise RuntimeError(f"hyprctl cursor move {px} {py} failed: {last_failure}")
        self._hyprctl_movecursor_available = False
        return False

    async def _write_abs_move(self, abs_x: int, abs_y: int) -> None:
        ui = await self._get_abs_uinput()
        ui.write(ecodes.EV_ABS, ecodes.ABS_X, abs_x)
        ui.write(ecodes.EV_ABS, ecodes.ABS_Y, abs_y)
        ui.syn()

    async def _move_normalized(
        self,
        x: int,
        y: int,
        *,
        monitor: MonitorInfo | None = None,
        monitors: Sequence[MonitorInfo] | None = None,
    ) -> None:
        if monitor is None:
            monitor, monitors = await self._get_monitor_layout()

        moved_via_hyprctl = False
        if monitor is not None and self._hyprctl_movecursor_available:
            px, py = normalized_to_monitor_pixels(x, y, monitor)
            moved_via_hyprctl = await self._try_hyprctl_movecursor(px, py)
            if moved_via_hyprctl:
                self._last_agent_cursor = (px, py)
                return

        abs_x, abs_y = normalized_to_uinput_abs(x, y, monitor=monitor, monitors=monitors)
        await self._write_abs_move(abs_x, abs_y)
        if monitor is not None:
            self._last_agent_cursor = normalized_to_monitor_pixels(x, y, monitor)
        else:
            self._last_agent_cursor = (x, y)

    async def _click_button(self, button_code: int) -> None:
        ui = await self._get_mouse_uinput()
        if self._action_delay_s > 0:
            await asyncio.sleep(self._action_delay_s)
        ui.write(ecodes.EV_KEY, button_code, 1)
        ui.syn()
        if self._action_delay_s > 0:
            await asyncio.sleep(self._action_delay_s)
        ui.write(ecodes.EV_KEY, button_code, 0)
        ui.syn()

    async def _press_keys(self, keycodes: Sequence[int]) -> None:
        ui = await self._get_keyboard_uinput()
        for code in keycodes:
            ui.write(ecodes.EV_KEY, code, 1)
            ui.syn()
        if self._action_delay_s > 0:
            await asyncio.sleep(self._action_delay_s)
        for code in reversed(keycodes):
            ui.write(ecodes.EV_KEY, code, 0)
            ui.syn()

    async def _type_via_wtype(self, text: str) -> bool:
        try:
            rc, _, stderr = await self._invoke_command(["wtype", "--", text])
            if rc == 0:
                return True
            logger.debug(
                "wtype failed (rc=%d): %s",
                rc,
                stderr.decode("utf-8", errors="replace").strip(),
            )
            return False
        except Exception as exc:
            logger.debug("wtype invocation failed: %s", exc)
            return False

    async def _type_via_clipboard_paste(self, text: str) -> bool:
        try:
            rc, _, stderr = await self._invoke_command(
                ["wl-copy"],
                stdin=text.encode("utf-8"),
                capture_stdout=False,
            )
            if rc != 0:
                logger.debug(
                    "wl-copy failed (rc=%d): %s",
                    rc,
                    stderr.decode("utf-8", errors="replace").strip(),
                )
                return False
            if self._action_delay_s > 0:
                await asyncio.sleep(self._action_delay_s)
            await self._press_keys([ecodes.KEY_LEFTCTRL, ecodes.KEY_V])
            return True
        except Exception as exc:
            logger.debug("wl-copy + Ctrl+V fallback failed: %s", exc)
            return False

    async def _type_via_uinput_ascii(self, text: str) -> bool:
        if not text.isascii():
            return False
        mapped: list[tuple[int, bool]] = []
        for ch in text:
            if ch == "\r":
                continue
            entry = _ASCII_KEYMAP.get(ch)
            if entry is None:
                return False
            mapped.append(entry)

        ui = await self._get_keyboard_uinput()
        for code, shifted in mapped:
            if shifted:
                ui.write(ecodes.EV_KEY, ecodes.KEY_LEFTSHIFT, 1)
                ui.syn()
            ui.write(ecodes.EV_KEY, code, 1)
            ui.syn()
            ui.write(ecodes.EV_KEY, code, 0)
            ui.syn()
            if shifted:
                ui.write(ecodes.EV_KEY, ecodes.KEY_LEFTSHIFT, 0)
                ui.syn()
        return True

    async def _execute_type_text(self, action: TypeTextAction) -> None:
        if action.clear_before:
            await self._press_keys([ecodes.KEY_LEFTCTRL, ecodes.KEY_A])
            if self._action_delay_s > 0:
                await asyncio.sleep(self._action_delay_s)
            await self._press_keys([ecodes.KEY_BACKSPACE])
            if self._action_delay_s > 0:
                await asyncio.sleep(self._action_delay_s)

        text = action.text
        if text:
            is_multiline = "\n" in text or "\r" in text
            is_ascii = text.isascii()

            typed = False
            if is_multiline or not is_ascii:
                if not is_multiline:
                    typed = await self._type_via_wtype(text)
                if not typed:
                    typed = await self._type_via_clipboard_paste(text)
                if not typed and is_ascii:
                    typed = await self._type_via_uinput_ascii(text)
            else:
                typed = await self._type_via_wtype(text)
                if not typed:
                    typed = await self._type_via_clipboard_paste(text)
                if not typed:
                    typed = await self._type_via_uinput_ascii(text)

            if not typed:
                raise RuntimeError("All text input backends (wtype, wl-copy, uinput) failed")

        if action.press_enter:
            if self._action_delay_s > 0:
                await asyncio.sleep(self._action_delay_s)
            await self._press_keys([ecodes.KEY_ENTER])

    async def _execute_drag(self, action: DragAction) -> None:
        monitor, monitors = await self._get_monitor_layout()
        await self._move_normalized(action.x, action.y, monitor=monitor, monitors=monitors)

        mouse_ui = await self._get_mouse_uinput()
        mouse_ui.write(ecodes.EV_KEY, ecodes.BTN_LEFT, 1)
        mouse_ui.syn()

        try:
            if action.duration_ms <= 0:
                steps = 1
            elif self._hyprctl_movecursor_available and monitor is not None:
                steps = max(2, min(12, action.duration_ms // 25))
            else:
                steps = max(2, min(60, action.duration_ms // 16))
            step_sleep = (action.duration_ms / 1000.0) / steps if action.duration_ms > 0 else 0.0
            for idx in range(1, steps + 1):
                frac = idx / float(steps)
                cur_x = round(action.x + (action.end_x - action.x) * frac)
                cur_y = round(action.y + (action.end_y - action.y) * frac)
                await self._move_normalized(cur_x, cur_y, monitor=monitor, monitors=monitors)
                if step_sleep > 0:
                    await asyncio.sleep(step_sleep)
        finally:
            mouse_ui.write(ecodes.EV_KEY, ecodes.BTN_LEFT, 0)
            mouse_ui.syn()

    async def _execute_scroll(self, action: ScrollAction) -> None:
        await self._move_normalized(action.x, action.y)
        ui = await self._get_mouse_uinput()

        # Protocol: positive delta_y scrolls DOWN; Linux REL_WHEEL positive scrolls UP.
        if action.delta_y != 0:
            step_val = -1 if action.delta_y > 0 else 1
            for _ in range(abs(action.delta_y)):
                ui.write(ecodes.EV_REL, ecodes.REL_WHEEL, step_val)
                ui.syn()

        if action.delta_x != 0:
            step_val = 1 if action.delta_x > 0 else -1
            for _ in range(abs(action.delta_x)):
                ui.write(ecodes.EV_REL, ecodes.REL_HWHEEL, step_val)
                ui.syn()

    async def execute(
        self,
        action: InputAction,
        *,
        call_id: str | None = None,
        _sync_after_key: bool = True,
        _wait_for_focus: bool = False,
    ) -> ActionResult:
        """Execute a single typed ``InputAction`` with dry-run and human-yield protection."""
        started = time.monotonic()

        try:
            self._validate_action(action)
        except Exception as exc:
            return ActionResult(
                action=action,
                ok=False,
                dry_run=self._dry_run,
                error=str(exc),
                latency_ms=(time.monotonic() - started) * 1000.0,
                call_id=call_id,
            )

        if self._dry_run:
            return ActionResult(
                action=action,
                ok=True,
                dry_run=True,
                latency_ms=(time.monotonic() - started) * 1000.0,
                call_id=call_id,
            )

        if isinstance(action, POINTER_ACTION_TYPES):
            yield_info = await self._check_human_yield(action)
            if yield_info is not None:
                await self._notify_human_yield(yield_info)
                return ActionResult(
                    action=action,
                    ok=False,
                    dry_run=False,
                    yielded_to_human=True,
                    error=(
                        f"Yielded to human: cursor moved {yield_info.distance_px:.1f}px "
                        f"(threshold {yield_info.threshold_px}px)"
                    ),
                    latency_ms=(time.monotonic() - started) * 1000.0,
                    call_id=call_id,
                )

        try:
            if isinstance(action, MoveAction):
                await self._move_normalized(action.x, action.y)
                await self._sync_last_agent_cursor(settle=False)
            elif isinstance(action, ClickAction):
                await self._move_normalized(action.x, action.y)
                await self._click_button(BUTTON_ECODES[action.button])
                await self._sync_last_agent_cursor()
            elif isinstance(action, DoubleClickAction):
                await self._move_normalized(action.x, action.y)
                await self._click_button(ecodes.BTN_LEFT)
                if self._double_click_interval_s > 0:
                    await asyncio.sleep(self._double_click_interval_s)
                await self._click_button(ecodes.BTN_LEFT)
                await self._sync_last_agent_cursor()
            elif isinstance(action, RightClickAction):
                await self._move_normalized(action.x, action.y)
                await self._click_button(ecodes.BTN_RIGHT)
                await self._sync_last_agent_cursor()
            elif isinstance(action, DragAction):
                await self._execute_drag(action)
                await self._sync_last_agent_cursor()
            elif isinstance(action, ScrollAction):
                await self._execute_scroll(action)
                await self._sync_last_agent_cursor(settle=False)
            elif isinstance(action, TypeTextAction):
                await self._execute_type_text(action)
                if (
                    _sync_after_key
                    and self._last_agent_cursor is not None
                    and (action.press_enter or action.clear_before)
                ):
                    await self._sync_last_agent_cursor(clear_on_failure=True)
            elif isinstance(action, HotkeyAction):
                await self._press_keys(parse_key_combo(action.keys))
                if _sync_after_key and self._last_agent_cursor is not None:
                    await self._sync_last_agent_cursor(clear_on_failure=True)
            elif isinstance(action, KeyPressAction):
                await self._press_keys([parse_key_name(action.key)])
                if _sync_after_key and self._last_agent_cursor is not None:
                    await self._sync_last_agent_cursor(clear_on_failure=True)
            elif isinstance(action, LaunchAppAction):
                launcher = self._get_app_launcher()
                ok, msg = await launcher.launch_app(
                    action.app_name,
                    hypr_ipc=self._hypr_ipc,
                    focus_existing=not action.new_window,
                    new_window=action.new_window,
                    url=action.url,
                    wait_for_focus=_wait_for_focus,
                    dry_run=False,
                )
                if not ok:
                    raise RuntimeError(msg)
                if _sync_after_key and self._last_agent_cursor is not None:
                    await self._sync_last_agent_cursor(clear_on_failure=True)
            elif isinstance(action, CloseAppAction):
                launcher = self._get_app_launcher()
                ok, msg = await launcher.close_app(
                    action.app_name,
                    hypr_ipc=self._hypr_ipc,
                    dry_run=False,
                )
                if not ok:
                    raise RuntimeError(msg)
                if _sync_after_key and self._last_agent_cursor is not None:
                    await self._sync_last_agent_cursor(clear_on_failure=True)
            elif isinstance(action, WaitAction):
                if action.duration_ms > 0:
                    await asyncio.sleep(action.duration_ms / 1000.0)
            else:
                raise ValueError(f"Unsupported action type: {type(action).__name__}")
        except Exception as exc:
            logger.warning("Input action %s failed: %s", action.type, exc)
            return ActionResult(
                action=action,
                ok=False,
                dry_run=False,
                error=str(exc),
                latency_ms=(time.monotonic() - started) * 1000.0,
                call_id=call_id,
            )

        latency_ms = (time.monotonic() - started) * 1000.0
        logger.debug("Executed %s in %.1fms", action.type, latency_ms)
        return ActionResult(
            action=action,
            ok=True,
            dry_run=False,
            latency_ms=latency_ms,
            call_id=call_id,
        )

    async def execute_many(
        self,
        actions: Sequence[InputAction],
        *,
        call_ids: Sequence[str | None] | None = None,
    ) -> list[ActionResult]:
        """Execute a sequence of actions, aborting immediately on failure or human yield.

        Automatically fuses adjacent browser launch + ``ctrl+l/ctrl+t`` + URL typing into
        a single direct ``LaunchAppAction(url=...)``, waits for newly launched apps to
        focus before following keyboard actions, and coalesces post-key cursor syncs.
        """
        eff_actions, eff_call_ids = _fuse_browser_launch_and_url_actions(actions, call_ids)
        results: list[ActionResult] = []
        total = len(eff_actions)
        for idx, action in enumerate(eff_actions):
            cid = eff_call_ids[idx] if eff_call_ids is not None and idx < len(eff_call_ids) else None
            next_is_non_pointer = (idx + 1 < total) and not isinstance(
                eff_actions[idx + 1], POINTER_ACTION_TYPES
            )
            needs_focus_wait = isinstance(action, LaunchAppAction) and any(
                isinstance(later, (TypeTextAction, HotkeyAction, KeyPressAction))
                for later in eff_actions[idx + 1 :]
            )
            res = await self.execute(
                action,
                call_id=cid,
                _sync_after_key=not next_is_non_pointer,
                _wait_for_focus=needs_focus_wait,
            )
            results.append(res)
            if not res.ok or res.yielded_to_human:
                break
        return results
