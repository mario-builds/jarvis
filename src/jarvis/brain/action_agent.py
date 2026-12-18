"""Stage 2 stateful action + silent on-screen writing brain for Jarvis.

Provides:
- :class:`GeminiActionAgent`: Stateful Interactions API (``v1beta``,
  ``previous_interaction_id`` chaining) combining native desktop
  ``computer_use`` with custom on-screen overlay tools, plus a clean
  ``aio.models.generate_content`` fallback if ``interactions`` returns 400/404.
- :class:`LocalVLMActionAgent`: OpenAI-compatible ``/v1/chat/completions``
  client (``httpx.AsyncClient``) for Ollama / ``llama-server`` models such as
  ``gemma4:e4b`` or ``qwen3-vl:8b``.
- :class:`MockActionAgent`: Rich zero-API-key interactive demo brain supporting
  screen explanations, highlights, coaching arrows, safe actions, and
  destructive confirmation flows.
- :func:`create_action_agent`: Factory selecting the backend from
  :class:`~jarvis.config.JarvisConfig`.
"""

from __future__ import annotations

import asyncio
import base64
import io
import itertools
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from PIL import Image

from jarvis.config import JarvisConfig
from jarvis.desktop.safety import validate_safe_http_url
from jarvis.protocol import (
    INPUT_ACTION_ADAPTER,
    ActionResult,
    AddAnnotationCommand,
    AnnotationKind,
    BrainTurnResult,
    ClearAnnotationsCommand,
    ClickAction,
    CloseAppAction,
    DecisionIntent,
    DecisionVerdict,
    DoubleClickAction,
    DragAction,
    HotkeyAction,
    InputAction,
    KeyPressAction,
    LaunchAppAction,
    MoveAction,
    OverlayCommand,
    RightClickAction,
    RiskLevel,
    RouteTier,
    ScrollAction,
    ScreenFrame,
    TypeTextAction,
    WaitAction,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompts & tool definitions
# ---------------------------------------------------------------------------

DEFAULT_ASSISTANT_NAME = "Jarvis"


def build_system_prompt(assistant_name: str = DEFAULT_ASSISTANT_NAME) -> str:
    """Build the silent visual-first system prompt personalized for ``assistant_name``."""
    name = (assistant_name or DEFAULT_ASSISTANT_NAME).strip() or DEFAULT_ASSISTANT_NAME
    return f"""\
You are {name}, a real-time silent visual desktop assistant running on Omarchy / Hyprland Linux (Wayland).

CRITICAL RULES:
1. NEVER output audio or attempt spoken responses. You are 100% silent and visual-first.
2. ALWAYS communicate concisely via the on-screen overlay tools \
(`overlay_write_text`, `overlay_highlight_box`, `overlay_draw_arrow`, \
`overlay_draw_circle`, `overlay_clear`) and/or desktop actions (`desktop_action_sequence` \
and `computer_use`).
3. Keep every step fast, crisp, and minimal — prefer short actionable overlays and \
batched keyboard shortcuts over slow single-step round-trips.
4. All spatial coordinates use a normalized 0..1000 grid (`x=0` left to `x=1000` right, \
`y=0` top to `y=1000` bottom) matching the active monitor screenshot.
5. **Omarchy / Hyprland Linux shortcuts & app launching — ALWAYS prefer `open_app`, `close_app`, and exact hotkeys**:
   - **NEVER open GUI applications (browser, Chrome, Chromium, Firefox, Spotify, Discord, Files, etc.) by typing commands into a terminal!** Always call `open_app(app_name="...")` or include `{{"action": "open_app", "app_name": "..."}}` inside `desktop_action_sequence` (or `super+space` Omarchy app launcher only if searching visually).
   - When opening a browser and navigating to a website, pass `url` directly to `open_app(app_name="browser", url="https://...")` OR combine all steps cleanly in `desktop_action_sequence`!
   - Use `close_app(app_name="...")` to close a named app cleanly (NEVER press `Alt+F4`!).
   - `super+1` through `super+9`: switch directly to workspace 1..9 (**NEVER** click tiny workspace dots/pills on the top bar when asked to switch workspaces!).
   - `super+return`: open a new terminal.
   - `ctrl+t`: open a new browser tab; `ctrl+l`: focus browser address bar; `ctrl+w`: close current tab.
6. **Batch deterministic multi-step sequences in ONE turn using `desktop_action_sequence` (keyboard-first!)**:
   - Inside **Calculator, Terminal, Browser, or Editor**, ALWAYS use keyboard-first `desktop_action_sequence(..., done=true)` (e.g. inside Calculator, type `"45*12"` with `press_enter=true` in ONE call — NEVER click individual calculator buttons over multiple slow turns!).
   - Do NOT pause after every single keystroke or shortcut! Group deterministic steps back-to-back in `desktop_action_sequence`.
   - Set `done=true` when the request is fully completed by the batch and no further screenshot inspection is needed (e.g. "move to workspace 3 and open a terminal" -> `[hotkey(super+3), wait(180ms), hotkey(super+return)]` with `done=true`).
   - Set `done=false` ONLY when the next step genuinely requires visual coordinates from a newly loaded page or window (e.g. "open new tab, go to YouTube, and click the first video" -> Turn 1: `desktop_action_sequence(steps=[open_url(url="https://www.youtube.com", new_tab=True), wait(900ms)], done=false)`; Turn 2: click the first video once YouTube loads).
7. **Precision clicking & popup dismissal**:
   - If exact AT-SPI/CDP element coordinates are provided in `Desktop & session context` (e.g. `- [button] "Close" at (842, 194)`), use those exact `(x, y)` coordinates directly!
   - When asked to dismiss a popup/modal/dialog, prefer `Escape` if appropriate or click the exact `×` / Close / Dismiss button carefully.
8. Respect the routed intent when provided:
   - `overlay_answer`: Explain or answer silently on screen using `overlay_write_text` \
(and optional highlights). Do NOT invoke mouse or keyboard actions.
   - `coach_annotate`: Visually guide the user with boxes, circles, arrows, and brief \
labels. Do NOT take mouse or keyboard control.
   - `pc_control`: Prefer `desktop_action_sequence` for batched keyboard/navigation/multi-step \
sequences and `computer_use` (`click`, `type`, `scroll`, `hotkey`, `navigate`, etc.) \
for direct visual targets.
9. Never execute destructive operations (deleting files, sending messages/emails, \
purchases, credential or system changes) without explicit user confirmation.
"""


JARVIS_SYSTEM_PROMPT = build_system_prompt(DEFAULT_ASSISTANT_NAME)

LOCAL_VLM_JSON_INSTRUCTIONS = """\
Respond ONLY with a single valid JSON object (no markdown fences, no extra prose) \
matching this exact schema:
{
  "summary_text": "concise silent on-screen reply",
  "done": true,
  "requires_confirmation": false,
  "confirmation_reason": "",
  "clear_annotations": false,
  "annotations": [
    {
      "kind": "text_callout|box|circle|arrow|cursor_ring",
      "x": 500,
      "y": 500,
      "width": 160,
      "height": 60,
      "x2": 600,
      "y2": 600,
      "radius": 28,
      "label": "Short title",
      "text": "Concise text",
      "color": "#38BDF8",
      "ttl_ms": 6000
    }
  ],
  "actions": [
    {"type": "click", "x": 500, "y": 500, "button": "left", "reason": "Click target"}
  ]
}
Supported action types: move, click, double_click, right_click, drag (x,y,end_x,end_y), \
scroll (x,y,delta_x,delta_y where positive delta_y scrolls down), \
type_text (text,press_enter,clear_before), hotkey (keys list), key_press (key), wait (duration_ms).
All coordinates are integers in 0..1000. Keep annotations and actions minimal and accurate.
"""

COMPUTER_USE_TOOL: dict[str, Any] = {
    "type": "computer_use",
    "environment": "desktop",
    "enable_prompt_injection_detection": False,
}

DESKTOP_SEQUENCE_TOOL_NAME = "desktop_action_sequence"
OPEN_APP_TOOL_NAME = "open_app"
CLOSE_APP_TOOL_NAME = "close_app"

CLOSE_APP_TOOL: dict[str, Any] = {
    "type": "function",
    "name": CLOSE_APP_TOOL_NAME,
    "description": (
        "Close a specific running Linux/Omarchy desktop application cleanly by name "
        "(e.g. 'calculator', 'terminal', 'browser', 'chrome', 'spotify') without "
        "using Alt+F4 or closing unrelated windows."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "app_name": {
                "type": "string",
                "description": "Name of the running application to close.",
            },
        },
        "required": ["app_name"],
    },
}

OPEN_APP_TOOL: dict[str, Any] = {
    "type": "function",
    "name": OPEN_APP_TOOL_NAME,
    "description": (
        "Launch or focus a Linux/Omarchy desktop application on the CURRENT workspace "
        "cleanly without typing in a terminal (e.g. 'browser', 'chrome', 'chromium', "
        "'firefox', 'spotify', 'discord', 'files', 'code', 'obsidian'). Focuses an "
        "existing window on the current workspace, or launches a new window on the "
        "current workspace if the app is only open on another workspace (set "
        "new_window=true to always open a fresh window). For browsers, pass url to "
        "open a website directly in one step."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "app_name": {
                "type": "string",
                "description": "Application name to launch or focus (e.g. 'browser', 'chrome', 'spotify').",
            },
            "new_window": {
                "type": "boolean",
                "description": "When true, always launch a new window on the current workspace.",
            },
            "url": {
                "type": "string",
                "description": "Optional URL to open directly when launching/focusing a browser (e.g. 'https://www.youtube.com').",
            },
        },
        "required": ["app_name"],
    },
}

DESKTOP_ACTION_SEQUENCE_TOOL: dict[str, Any] = {
    "type": "function",
    "name": DESKTOP_SEQUENCE_TOOL_NAME,
    "description": (
        "Execute an ordered batch of deterministic desktop keyboard, mouse (move/hover, "
        "click, double_click, right_click, drag, scroll), app launch/close, wait, or browser "
        "URL steps in ONE turn without waiting for intermediate screenshots. "
        "Set done=true when no further visual inspection is needed after executing the "
        "batch, or done=false when you need a fresh screenshot afterward to inspect or "
        "click newly loaded UI."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "description": "Ordered array of desktop steps to execute back-to-back.",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "move",
                                "click",
                                "double_click",
                                "right_click",
                                "drag",
                                "scroll",
                                "type_text",
                                "hotkey",
                                "key_press",
                                "wait",
                                "open_url",
                                "open_app",
                                "close_app",
                            ],
                        },
                        "keys": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Key names for hotkey (e.g. ['super', '3'], ['ctrl', 't']).",
                        },
                        "key": {"type": "string", "description": "Single key name for key_press."},
                        "text": {"type": "string", "description": "Text to type for type_text."},
                        "url": {"type": "string", "description": "Destination URL for open_url or browser open_app."},
                        "new_tab": {
                            "type": "boolean",
                            "description": "When true, open a new browser tab (ctrl+t) before typing url.",
                        },
                        "app_name": {
                            "type": "string",
                            "description": "Application name for open_app or close_app (e.g. 'browser', 'calculator', 'chrome').",
                        },
                        "new_window": {
                            "type": "boolean",
                            "description": "When true, always open a new app window on the current workspace.",
                        },
                        "press_enter": {"type": "boolean"},
                        "clear_before": {"type": "boolean"},
                        "button": {"type": "string", "enum": ["left", "right", "middle"]},
                        "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "end_x": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "end_y": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "delta_x": {"type": "integer"},
                        "delta_y": {"type": "integer"},
                        "duration_ms": {"type": "integer", "minimum": 0, "maximum": 30000},
                    },
                    "required": ["action"],
                },
            },
            "summary": {
                "type": "string",
                "description": "Short human-readable summary of the batched action.",
            },
            "done": {
                "type": "boolean",
                "description": (
                    "True if no further screenshot inspection is needed after this batch; "
                    "false if another visual turn is required."
                ),
            },
        },
        "required": ["steps", "done"],
    },
}

OVERLAY_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "overlay_write_text",
        "description": (
            "Write a concise silent on-screen text callout card directly on the "
            "transparent desktop overlay at normalized (0..1000) coordinates."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                "text": {"type": "string", "description": "Concise body text to show on screen."},
                "label": {"type": "string", "description": "Optional short header label."},
                "color": {"type": "string", "description": "Hex accent color (default #38BDF8)."},
                "ttl_ms": {"type": "integer", "minimum": 0, "description": "Display lifetime in ms."},
                "id": {"type": "string", "description": "Optional stable annotation id."},
            },
            "required": ["x", "y", "text"],
        },
    },
    {
        "type": "function",
        "name": "overlay_highlight_box",
        "description": (
            "Draw a translucent highlight rectangle around a UI element on the "
            "transparent overlay using normalized 0..1000 coordinates."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                "width": {"type": "integer", "minimum": 1, "maximum": 1000},
                "height": {"type": "integer", "minimum": 1, "maximum": 1000},
                "label": {"type": "string"},
                "text": {"type": "string"},
                "color": {"type": "string"},
                "ttl_ms": {"type": "integer", "minimum": 0},
                "id": {"type": "string"},
            },
            "required": ["x", "y", "width", "height"],
        },
    },
    {
        "type": "function",
        "name": "overlay_draw_arrow",
        "description": (
            "Draw a directional arrow from (x, y) to (x2, y2) on the overlay "
            "to point at a target UI control."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                "x2": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y2": {"type": "integer", "minimum": 0, "maximum": 1000},
                "label": {"type": "string"},
                "color": {"type": "string"},
                "ttl_ms": {"type": "integer", "minimum": 0},
                "id": {"type": "string"},
            },
            "required": ["x", "y", "x2", "y2"],
        },
    },
    {
        "type": "function",
        "name": "overlay_draw_circle",
        "description": (
            "Draw a circle or pulsing cursor target ring centered at (x, y) "
            "on the transparent overlay."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                "radius": {"type": "integer", "minimum": 1, "maximum": 1000},
                "label": {"type": "string"},
                "color": {"type": "string"},
                "ttl_ms": {"type": "integer", "minimum": 0},
                "cursor_ring": {
                    "type": "boolean",
                    "description": "When true, render as a pulsing cursor_ring instead of a static circle.",
                },
                "id": {"type": "string"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "type": "function",
        "name": "overlay_clear",
        "description": "Clear specific annotation ids or all current annotations from the overlay.",
        "parameters": {
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of annotation ids to clear; omit to clear all.",
                },
            },
        },
    },
]

OVERLAY_TOOL_NAMES: frozenset[str] = frozenset(
    tool["name"] for tool in OVERLAY_TOOL_DEFINITIONS
)

# ---------------------------------------------------------------------------
# Public Protocol
# ---------------------------------------------------------------------------


class ActionAgent(Protocol):
    """Interface for Stage-2 stateful action & silent overlay brains."""

    async def run_turn(
        self,
        prompt: str,
        frame: ScreenFrame | None = None,
        *,
        verdict: DecisionVerdict | None = None,
        history: Sequence[str] | None = None,
        context_notes: str = "",
        crop_box: dict[str, float] | None = None,
    ) -> BrainTurnResult:
        """Process a user prompt + optional screenshot into overlay/input commands."""
        ...

    async def submit_action_results(
        self,
        results: Sequence[ActionResult],
        fresh_frame: ScreenFrame | None = None,
        *,
        interaction_id: str | None = None,
        on_partial_overlay: Callable[[OverlayCommand], Awaitable[None] | None] | None = None,
    ) -> BrainTurnResult:
        """Continue a multi-step turn with executed action results and a new frame."""
        ...

    async def refine_missed_click(
        self,
        *,
        goal: str,
        prev_norm_x: int,
        prev_norm_y: int,
        zoomed_png: bytes,
        crop_box: dict[str, float],
        active_window: str = "",
    ) -> tuple[int, int] | None:
        """Refine a missed click using a 2x zoomed crosshair crop."""
        ...

    def reset_session(self) -> None:
        """Reset multi-turn session state (e.g. after Stop/Cancel or new task)."""
        ...


# ---------------------------------------------------------------------------
# Shared translation helpers
# ---------------------------------------------------------------------------

_ANNOTATION_COUNTER = itertools.count(1)


def _next_annotation_id(prefix: str = "ann") -> str:
    return f"{prefix}-{next(_ANNOTATION_COUNTER)}"


def _clamp_int(value: Any, low: int = 0, high: int = 1000, default: int = 0) -> int:
    try:
        iv = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, iv))


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _normalize_key_list(raw_keys: Any) -> list[str]:
    if isinstance(raw_keys, list):
        parts = [str(k).strip() for k in raw_keys if str(k).strip()]
    else:
        text = str(raw_keys or "").strip()
        if not text:
            return []
        if "+" in text and text != "+":
            parts = [p.strip() for p in text.split("+") if p.strip()]
        else:
            parts = [text]
    return parts


def _scroll_deltas_from_args(args: dict[str, Any]) -> tuple[int, int]:
    if "delta_x" in args or "delta_y" in args:
        try:
            dx = int(round(float(args.get("delta_x", 0))))
        except (TypeError, ValueError):
            dx = 0
        try:
            dy = int(round(float(args.get("delta_y", 0))))
        except (TypeError, ValueError):
            dy = 0
        return dx, dy

    direction = str(args.get("direction", "down")).strip().lower()
    raw_mag = args.get("magnitude_in_pixels", args.get("magnitude", 300))
    try:
        mag_val = abs(int(round(float(raw_mag))))
    except (TypeError, ValueError):
        mag_val = 300
    steps = max(1, mag_val if mag_val <= 20 else round(mag_val / 100))

    if direction == "up":
        return 0, -steps
    if direction == "left":
        return -steps, 0
    if direction == "right":
        return steps, 0
    return 0, steps


def translate_overlay_tool_call(name: str, arguments: dict[str, Any]) -> OverlayCommand | None:
    """Translate a custom overlay tool call into a typed :data:`OverlayCommand`."""
    args = arguments or {}

    if name == "overlay_clear":
        raw_ids = args.get("ids")
        ids = [str(i) for i in raw_ids] if isinstance(raw_ids, list) else None
        return ClearAnnotationsCommand(ids=ids)

    ann_id = str(args.get("id") or _next_annotation_id("ovl"))
    color = str(args.get("color") or "")
    ttl_ms = max(0, _clamp_int(args.get("ttl_ms", 6000), low=0, high=600_000, default=6000))

    if name == "overlay_write_text":
        return AddAnnotationCommand(
            id=ann_id,
            kind=AnnotationKind.TEXT_CALLOUT,
            x=_clamp_int(args.get("x", 500), default=500),
            y=_clamp_int(args.get("y", 160), default=160),
            label=str(args.get("label") or ""),
            text=str(args.get("text") or ""),
            color=color or "#38BDF8",
            ttl_ms=ttl_ms,
        )

    if name == "overlay_highlight_box":
        return AddAnnotationCommand(
            id=ann_id,
            kind=AnnotationKind.BOX,
            x=_clamp_int(args.get("x", 400), default=400),
            y=_clamp_int(args.get("y", 400), default=400),
            width=_clamp_int(args.get("width", 160), low=1, high=1000, default=160),
            height=_clamp_int(args.get("height", 60), low=1, high=1000, default=60),
            label=str(args.get("label") or ""),
            text=str(args.get("text") or ""),
            color=color or "#F59E0B",
            ttl_ms=ttl_ms,
        )

    if name == "overlay_draw_arrow":
        return AddAnnotationCommand(
            id=ann_id,
            kind=AnnotationKind.ARROW,
            x=_clamp_int(args.get("x", 350), default=350),
            y=_clamp_int(args.get("y", 350), default=350),
            x2=_clamp_int(args.get("x2", 500), default=500),
            y2=_clamp_int(args.get("y2", 500), default=500),
            label=str(args.get("label") or ""),
            color=color or "#38BDF8",
            ttl_ms=ttl_ms,
        )

    if name == "overlay_draw_circle":
        kind = (
            AnnotationKind.CURSOR_RING
            if bool(args.get("cursor_ring", False))
            else AnnotationKind.CIRCLE
        )
        return AddAnnotationCommand(
            id=ann_id,
            kind=kind,
            x=_clamp_int(args.get("x", 500), default=500),
            y=_clamp_int(args.get("y", 500), default=500),
            radius=_clamp_int(args.get("radius", 32), low=1, high=1000, default=32),
            label=str(args.get("label") or ""),
            color=color or "#22C55E",
            ttl_ms=ttl_ms,
        )

    return None


def translate_computer_use_call(
    name: str,
    arguments: dict[str, Any],
) -> tuple[list[InputAction], bool, str]:
    """Translate a Gemini Computer Use predefined function call into ``InputAction``s.

    Returns ``(actions, requires_confirmation, confirmation_reason)``.
    """
    args = arguments or {}
    reason = str(args.get("intent") or args.get("reason") or "")

    requires_confirmation = False
    confirmation_reason = ""
    safety_decision = args.get("safety_decision")
    if isinstance(safety_decision, dict):
        decision = str(safety_decision.get("decision", "")).strip().lower()
        if decision == "require_confirmation":
            requires_confirmation = True
            confirmation_reason = str(
                safety_decision.get("explanation") or "Model requested safety confirmation."
            )

    fn = name.strip().lower()

    if fn in ("click_at", "click", "left_click", "left_click_at"):
        raw_btn = str(args.get("button", "left")).strip().lower()
        button = raw_btn if raw_btn in ("left", "right", "middle") else "left"
        return (
            [
                ClickAction(
                    x=_clamp_int(args.get("x", 500), default=500),
                    y=_clamp_int(args.get("y", 500), default=500),
                    button=button,  # type: ignore[arg-type]
                    reason=reason or fn,
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("middle_click_at", "middle_click"):
        return (
            [
                ClickAction(
                    x=_clamp_int(args.get("x", 500), default=500),
                    y=_clamp_int(args.get("y", 500), default=500),
                    button="middle",
                    reason=reason or fn,
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("double_click_at", "double_click", "left_double_click"):
        return (
            [
                DoubleClickAction(
                    x=_clamp_int(args.get("x", 500), default=500),
                    y=_clamp_int(args.get("y", 500), default=500),
                    reason=reason or fn,
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("triple_click_at", "triple_click"):
        cx = _clamp_int(args.get("x", 500), default=500)
        cy = _clamp_int(args.get("y", 500), default=500)
        return (
            [
                ClickAction(x=cx, y=cy, button="left", reason=reason or fn),
                ClickAction(x=cx, y=cy, button="left", reason=reason or fn),
                ClickAction(x=cx, y=cy, button="left", reason=reason or fn),
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("right_click_at", "right_click"):
        return (
            [
                RightClickAction(
                    x=_clamp_int(args.get("x", 500), default=500),
                    y=_clamp_int(args.get("y", 500), default=500),
                    reason=reason or fn,
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("move", "hover_at", "move_cursor", "move_mouse", "move_to", "mouse_move"):
        return (
            [
                MoveAction(
                    x=_clamp_int(args.get("x", 500), default=500),
                    y=_clamp_int(args.get("y", 500), default=500),
                    reason=reason or fn,
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "mouse_down":
        return (
            [
                ClickAction(
                    x=_clamp_int(args.get("x", 500), default=500),
                    y=_clamp_int(args.get("y", 500), default=500),
                    button="left",
                    reason=reason or "mouse_down",
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "mouse_up":
        return (
            [
                MoveAction(
                    x=_clamp_int(args.get("x", 500), default=500),
                    y=_clamp_int(args.get("y", 500), default=500),
                    reason=reason or "mouse_up",
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("type_text_at", "type_at", "type_text", "type"):
        actions: list[InputAction] = []
        if args.get("x") is not None and args.get("y") is not None:
            actions.append(
                ClickAction(
                    x=_clamp_int(args.get("x", 500), default=500),
                    y=_clamp_int(args.get("y", 500), default=500),
                    button="left",
                    reason=reason or f"Focus input for {fn}",
                )
            )
        actions.append(
            TypeTextAction(
                text=str(args.get("text", "")),
                press_enter=bool(args.get("press_enter", False)),
                clear_before=bool(
                    args.get("clear_before_typing", args.get("clear_before", False))
                ),
                reason=reason or fn,
            )
        )
        return actions, requires_confirmation, confirmation_reason

    if fn in ("drag_and_drop", "drag", "left_click_drag"):
        start_x = args.get("x", args.get("start_x", 500))
        start_y = args.get("y", args.get("start_y", 500))
        end_x = args.get("destination_x", args.get("end_x", start_x))
        end_y = args.get("destination_y", args.get("end_y", start_y))
        duration_ms = _clamp_int(args.get("duration_ms", 250), low=0, high=10000, default=250)
        return (
            [
                DragAction(
                    x=_clamp_int(start_x, default=500),
                    y=_clamp_int(start_y, default=500),
                    end_x=_clamp_int(end_x, default=500),
                    end_y=_clamp_int(end_y, default=500),
                    duration_ms=duration_ms,
                    reason=reason or "drag_and_drop",
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("scroll_at", "scroll"):
        dx, dy = _scroll_deltas_from_args(args)
        return (
            [
                ScrollAction(
                    x=_clamp_int(args.get("x", 500), default=500),
                    y=_clamp_int(args.get("y", 500), default=500),
                    delta_x=dx,
                    delta_y=dy,
                    reason=reason or fn,
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "scroll_document":
        dx, dy = _scroll_deltas_from_args(args)
        return (
            [
                ScrollAction(
                    x=500,
                    y=500,
                    delta_x=dx,
                    delta_y=dy,
                    reason=reason or "scroll_document",
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("key_combination", "hotkey", "press_keys"):
        keys = _normalize_key_list(args.get("keys", args.get("key", "")))
        if not keys:
            return [], requires_confirmation, confirmation_reason
        if len(keys) == 1:
            return (
                [KeyPressAction(key=keys[0], reason=reason or fn)],
                requires_confirmation,
                confirmation_reason,
            )
        return (
            [HotkeyAction(keys=keys, reason=reason or fn)],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("key_press", "press_key", "key"):
        raw_key = str(args.get("key", args.get("keys", ""))).strip()
        keys = _normalize_key_list(raw_key)
        if not keys:
            return [], requires_confirmation, confirmation_reason
        if len(keys) > 1:
            return (
                [HotkeyAction(keys=keys, reason=reason or fn)],
                requires_confirmation,
                confirmation_reason,
            )
        return (
            [KeyPressAction(key=keys[0], reason=reason or fn)],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("navigate", "navigate_to", "open_url"):
        raw_url = str(args.get("url") or args.get("uri") or args.get("address") or "").strip()
        if not raw_url:
            return [], requires_confirmation, confirmation_reason
        url = _normalize_url(raw_url)
        if url is None:
            return [], requires_confirmation, confirmation_reason
        if bool(args.get("new_tab", False)):
            return (
                [
                    HotkeyAction(keys=["ctrl", "t"], reason=reason or f"Open new tab for {url}"),
                    WaitAction(duration_ms=150, reason="Wait for new tab address bar"),
                    TypeTextAction(
                        text=url,
                        press_enter=True,
                        clear_before=False,
                        reason=reason or f"Navigate to {url}",
                    ),
                ],
                requires_confirmation,
                confirmation_reason,
            )
        return (
            [
                HotkeyAction(keys=["ctrl", "l"], reason=reason or f"Focus address bar for {url}"),
                WaitAction(duration_ms=80, reason="Wait for address bar focus"),
                TypeTextAction(
                    text=url,
                    press_enter=True,
                    clear_before=True,
                    reason=reason or f"Navigate to {url}",
                ),
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "search":
        query = str(args.get("query") or args.get("text") or args.get("q") or "").strip()
        target = query or "https://www.google.com"
        return (
            [
                HotkeyAction(keys=["ctrl", "l"], reason=reason or "Focus browser address bar"),
                WaitAction(duration_ms=80, reason="Wait for address bar focus"),
                TypeTextAction(
                    text=target,
                    press_enter=True,
                    clear_before=True,
                    reason=reason or f"Search: {target}",
                ),
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "open_web_browser":
        raw_url = str(args.get("url") or "").strip()
        url = ""
        if raw_url:
            norm = _normalize_url(raw_url)
            if norm is None:
                return [], requires_confirmation, confirmation_reason
            url = norm
        return (
            [
                LaunchAppAction(
                    app_name="browser",
                    new_window=bool(args.get("new_window", False)),
                    url=url,
                    reason=reason or "open_web_browser",
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("open_app", "launch_app"):
        app_name = str(
            args.get("app_name") or args.get("app") or args.get("name") or ""
        ).strip()
        if not app_name:
            return [], requires_confirmation, confirmation_reason
        raw_url = str(args.get("url") or "").strip()
        url = ""
        if raw_url:
            norm = _normalize_url(raw_url)
            if norm is None:
                return [], requires_confirmation, confirmation_reason
            url = norm
        return (
            [
                LaunchAppAction(
                    app_name=app_name,
                    new_window=bool(args.get("new_window", False)),
                    url=url,
                    reason=reason or f"Open {app_name}",
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "close_app":
        app_name = str(
            args.get("app_name") or args.get("app") or args.get("name") or ""
        ).strip()
        if not app_name:
            return [], requires_confirmation, confirmation_reason
        return (
            [
                CloseAppAction(
                    app_name=app_name,
                    reason=reason or f"Close {app_name}",
                )
            ],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "key_down":
        key = str(args.get("key", "")).strip()
        if not key:
            return [], requires_confirmation, confirmation_reason
        return (
            [KeyPressAction(key=key, reason=reason or "key_down")],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "key_up":
        return (
            [WaitAction(duration_ms=10, reason=reason or "key_up")],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("take_screenshot", "screenshot"):
        # Emit a minimal no-op wait so the execution loop captures and returns a fresh frame.
        return (
            [WaitAction(duration_ms=10, reason=reason or fn)],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "wait_5_seconds":
        return (
            [WaitAction(duration_ms=5000, reason=reason or "wait_5_seconds")],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "wait":
        if "duration_ms" in args:
            dur = _clamp_int(args.get("duration_ms", 500), low=0, high=30000, default=500)
        elif "seconds" in args:
            try:
                dur = _clamp_int(float(args["seconds"]) * 1000.0, low=0, high=30000, default=1000)
            except (TypeError, ValueError):
                dur = 1000
        else:
            dur = 500
        return (
            [WaitAction(duration_ms=dur, reason=reason or "wait")],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "go_back":
        return (
            [HotkeyAction(keys=["Alt", "Left"], reason=reason or "go_back")],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "go_forward":
        return (
            [HotkeyAction(keys=["Alt", "Right"], reason=reason or "go_forward")],
            requires_confirmation,
            confirmation_reason,
        )

    if fn in ("reload", "refresh"):
        return (
            [HotkeyAction(keys=["ctrl", "r"], reason=reason or fn)],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "new_tab":
        return (
            [HotkeyAction(keys=["ctrl", "t"], reason=reason or "new_tab")],
            requires_confirmation,
            confirmation_reason,
        )

    if fn == "close_tab":
        return (
            [HotkeyAction(keys=["ctrl", "w"], reason=reason or "close_tab")],
            requires_confirmation,
            confirmation_reason,
        )

    logger.warning("Unrecognized computer_use call dropped: %s(%s)", name, args)
    return [], requires_confirmation, confirmation_reason


_BROWSER_APP_TOKENS: frozenset[str] = frozenset(
    {
        "browser",
        "web browser",
        "internet",
        "chrome",
        "google chrome",
        "google-chrome",
        "chromium",
        "firefox",
        "brave",
        "edge",
        "vivaldi",
        "zen",
        "librewolf",
    }
)


def _normalize_url(raw_url: str) -> str | None:
    """Validate and normalize a model-emitted URL, blocking flag injection and unsafe schemes."""
    cleaned = str(raw_url or "").strip()
    if not cleaned:
        return None
    safe = validate_safe_http_url(cleaned)
    if safe is None:
        logger.warning("Blocked unsafe URL from model: %r", raw_url)
        return None
    return safe


def _is_browser_app_name(app_name: str) -> bool:
    low = (app_name or "").strip().lower()
    return any(tok in low for tok in _BROWSER_APP_TOKENS)


def translate_desktop_action_sequence(
    arguments: dict[str, Any],
) -> tuple[list[InputAction], str, bool]:
    """Translate a custom ``desktop_action_sequence`` tool call into ``InputAction``s.

    Returns ``(actions, summary, done)``.
    """
    args = arguments or {}
    raw_steps = args.get("steps")
    summary = str(args.get("summary") or "").strip()
    done = bool(args.get("done", False))
    if not isinstance(raw_steps, list):
        return [], summary, done

    actions: list[InputAction] = []
    for raw_step in raw_steps:
        if not isinstance(raw_step, dict):
            continue
        action_name = str(raw_step.get("action") or "").strip().lower()
        step_reason = str(raw_step.get("reason") or summary or action_name)

        if action_name == "hotkey":
            keys = _normalize_key_list(raw_step.get("keys", raw_step.get("key", "")))
            if len(keys) == 1:
                actions.append(KeyPressAction(key=keys[0], reason=step_reason))
            elif len(keys) > 1:
                actions.append(HotkeyAction(keys=keys, reason=step_reason))

        elif action_name == "key_press":
            keys = _normalize_key_list(raw_step.get("key", raw_step.get("keys", "")))
            if len(keys) == 1:
                actions.append(KeyPressAction(key=keys[0], reason=step_reason))
            elif len(keys) > 1:
                actions.append(HotkeyAction(keys=keys, reason=step_reason))

        elif action_name == "type_text":
            if raw_step.get("x") is not None and raw_step.get("y") is not None:
                actions.append(
                    ClickAction(
                        x=_clamp_int(raw_step.get("x", 500), default=500),
                        y=_clamp_int(raw_step.get("y", 500), default=500),
                        button="left",
                        reason=f"Focus input for {step_reason}",
                    )
                )
            actions.append(
                TypeTextAction(
                    text=str(raw_step.get("text", "")),
                    press_enter=bool(raw_step.get("press_enter", False)),
                    clear_before=bool(raw_step.get("clear_before", False)),
                    reason=step_reason,
                )
            )

        elif action_name in ("move", "hover"):
            actions.append(
                MoveAction(
                    x=_clamp_int(raw_step.get("x", 500), default=500),
                    y=_clamp_int(raw_step.get("y", 500), default=500),
                    reason=step_reason,
                )
            )

        elif action_name == "click":
            raw_btn = str(raw_step.get("button", "left")).strip().lower()
            button = raw_btn if raw_btn in ("left", "right", "middle") else "left"
            actions.append(
                ClickAction(
                    x=_clamp_int(raw_step.get("x", 500), default=500),
                    y=_clamp_int(raw_step.get("y", 500), default=500),
                    button=button,  # type: ignore[arg-type]
                    reason=step_reason,
                )
            )

        elif action_name == "double_click":
            actions.append(
                DoubleClickAction(
                    x=_clamp_int(raw_step.get("x", 500), default=500),
                    y=_clamp_int(raw_step.get("y", 500), default=500),
                    reason=step_reason,
                )
            )

        elif action_name == "right_click":
            actions.append(
                RightClickAction(
                    x=_clamp_int(raw_step.get("x", 500), default=500),
                    y=_clamp_int(raw_step.get("y", 500), default=500),
                    reason=step_reason,
                )
            )

        elif action_name in ("drag", "drag_and_drop"):
            start_x = raw_step.get("x", raw_step.get("start_x", 500))
            start_y = raw_step.get("y", raw_step.get("start_y", 500))
            end_x = raw_step.get("end_x", raw_step.get("destination_x", start_x))
            end_y = raw_step.get("end_y", raw_step.get("destination_y", start_y))
            duration_ms = _clamp_int(raw_step.get("duration_ms", 250), low=0, high=10000, default=250)
            actions.append(
                DragAction(
                    x=_clamp_int(start_x, default=500),
                    y=_clamp_int(start_y, default=500),
                    end_x=_clamp_int(end_x, default=500),
                    end_y=_clamp_int(end_y, default=500),
                    duration_ms=duration_ms,
                    reason=step_reason,
                )
            )

        elif action_name == "scroll":
            dx, dy = _scroll_deltas_from_args(raw_step)
            actions.append(
                ScrollAction(
                    x=_clamp_int(raw_step.get("x", 500), default=500),
                    y=_clamp_int(raw_step.get("y", 500), default=500),
                    delta_x=dx,
                    delta_y=dy,
                    reason=step_reason,
                )
            )

        elif action_name == "wait":
            if "duration_ms" in raw_step:
                dur = _clamp_int(raw_step.get("duration_ms", 200), low=0, high=30000, default=200)
            elif "seconds" in raw_step:
                try:
                    dur = _clamp_int(float(raw_step["seconds"]) * 1000.0, low=0, high=30000, default=500)
                except (TypeError, ValueError):
                    dur = 500
            else:
                dur = 200
            actions.append(WaitAction(duration_ms=dur, reason=step_reason))

        elif action_name == "open_url":
            raw_url = str(
                raw_step.get("url") or raw_step.get("uri") or raw_step.get("address") or ""
            ).strip()
            norm_url = _normalize_url(raw_url) if raw_url else None
            if norm_url is None:
                continue
            # Fuse consecutive browser open_app(url="") [+ wait] + open_url(url) into one LaunchAppAction!
            fused = False
            if actions:
                idx_back = len(actions) - 1
                while idx_back >= 0 and isinstance(actions[idx_back], WaitAction):
                    idx_back -= 1
                if idx_back >= 0 and isinstance(actions[idx_back], LaunchAppAction):
                    prev_launch = actions[idx_back]
                    if not prev_launch.url and _is_browser_app_name(prev_launch.app_name):
                        actions[idx_back] = prev_launch.model_copy(update={"url": norm_url})
                        del actions[idx_back + 1 :]
                        fused = True
            if not fused:
                nav_actions, _, _ = translate_computer_use_call(
                    "open_url", {**raw_step, "url": norm_url}
                )
                actions.extend(nav_actions)

        elif action_name in ("open_app", "launch_app"):
            app_name = str(
                raw_step.get("app_name") or raw_step.get("app") or raw_step.get("name") or ""
            ).strip()
            if app_name:
                raw_url = str(raw_step.get("url") or "").strip()
                norm_url = ""
                if raw_url:
                    validated = _normalize_url(raw_url)
                    if validated is None:
                        continue
                    norm_url = validated
                actions.append(
                    LaunchAppAction(
                        app_name=app_name,
                        new_window=bool(raw_step.get("new_window", False)),
                        url=norm_url,
                        reason=step_reason,
                    )
                )

        elif action_name == "close_app":
            app_name = str(
                raw_step.get("app_name") or raw_step.get("app") or raw_step.get("name") or ""
            ).strip()
            if app_name:
                actions.append(
                    CloseAppAction(
                        app_name=app_name,
                        reason=step_reason,
                    )
                )

        else:
            logger.warning("Ignoring unknown step action in desktop_action_sequence: %r", raw_step)

    return actions, summary, done


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_FALLBACK_1X1_PNG_BYTES: bytes | None = None


def _get_fallback_1x1_png_bytes() -> bytes:
    """Return a cached valid 1x1 PNG for computer_use function_result when no frame exists."""
    global _FALLBACK_1X1_PNG_BYTES
    if _FALLBACK_1X1_PNG_BYTES is None:
        buf = io.BytesIO()
        Image.new("RGB", (1, 1), color=(0, 0, 0)).save(buf, format="PNG", compress_level=1)
        _FALLBACK_1X1_PNG_BYTES = buf.getvalue()
    return _FALLBACK_1X1_PNG_BYTES


def _jpeg_to_png_bytes(raw_bytes: bytes | None) -> bytes:
    """Convert raw screenshot bytes (JPEG/other) to fast PNG (compress_level=1).

    Gemini Computer Use requires ``function_result`` images to have
    ``mime_type="image/png"``. Returns bytes unchanged if already PNG, or a
    minimal 1x1 PNG if ``raw_bytes`` is empty or undecodable.
    """
    if not raw_bytes:
        return _get_fallback_1x1_png_bytes()
    if raw_bytes.startswith(_PNG_MAGIC):
        return raw_bytes
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            out = io.BytesIO()
            img.save(out, format="PNG", compress_level=1)
            return out.getvalue()
    except Exception:
        return _get_fallback_1x1_png_bytes()


def remap_actions_from_crop_box(
    actions: list[InputAction],
    crop_box: dict[str, float] | None,
) -> list[InputAction]:
    """Remap crop-relative ``0..1000`` pointer coordinates back to full-screen ``0..1000``."""
    if not crop_box or not actions:
        return actions

    x0 = float(crop_box.get("x0", 0.0))
    y0 = float(crop_box.get("y0", 0.0))
    x1 = float(crop_box.get("x1", 1000.0))
    y1 = float(crop_box.get("y1", 1000.0))
    span_x = x1 - x0
    span_y = y1 - y0

    def _rx(cx: int) -> int:
        return _clamp_int(x0 + (cx / 1000.0) * span_x, low=0, high=1000, default=cx)

    def _ry(cy: int) -> int:
        return _clamp_int(y0 + (cy / 1000.0) * span_y, low=0, high=1000, default=cy)

    remapped: list[InputAction] = []
    for act in actions:
        if isinstance(act, (ClickAction, DoubleClickAction, RightClickAction, MoveAction, ScrollAction)):
            remapped.append(act.model_copy(update={"x": _rx(act.x), "y": _ry(act.y)}))
        elif isinstance(act, DragAction):
            remapped.append(
                act.model_copy(
                    update={
                        "x": _rx(act.x),
                        "y": _ry(act.y),
                        "end_x": _rx(act.end_x),
                        "end_y": _ry(act.end_y),
                    }
                )
            )
        else:
            remapped.append(act)
    return remapped


def _format_user_turn_text(
    prompt: str,
    frame: ScreenFrame | None,
    verdict: DecisionVerdict | None,
    history: Sequence[str] | None,
    context_notes: str = "",
    crop_box: dict[str, float] | None = None,
) -> str:
    parts = [f"User request: {prompt.strip()}"]
    if verdict is not None:
        parts.append(
            f"Routing verdict: intent={verdict.intent.value}, "
            f"risk={verdict.risk_level.value}, tier={verdict.route_tier.value}"
        )
    if frame is not None:
        parts.append(
            f"Screen: {frame.width}x{frame.height}, cursor=({frame.cursor_x}, {frame.cursor_y})"
        )
        if frame.active_window is not None:
            win = frame.active_window
            parts.append(
                f"Active window: {win.title or 'untitled'} "
                f"[class={win.window_class or 'unknown'}]"
            )
    if crop_box is not None:
        parts.append(
            "Screenshot note: image is cropped tightly around the active window; "
            "output 0..1000 coordinates relative to this cropped image (they will be "
            "remapped to full-screen automatically)."
        )
    if history:
        recent = [h.strip() for h in history[-4:] if h and h.strip()]
        if recent:
            parts.append("Recent context:\n" + "\n".join(f"- {item}" for item in recent))
    if context_notes and context_notes.strip():
        parts.append("Desktop & session context:\n" + context_notes.strip())
    return "\n".join(parts)


def _auto_callout_if_needed(
    overlay_commands: list[OverlayCommand],
    summary_text: str,
    intent: DecisionIntent | None,
    *,
    label: str = DEFAULT_ASSISTANT_NAME,
) -> None:
    """Ensure ``overlay_answer`` always renders a clean on-screen text callout."""
    if (
        intent == DecisionIntent.OVERLAY_ANSWER
        and summary_text.strip()
        and not overlay_commands
    ):
        overlay_commands.append(
            AddAnnotationCommand(
                id=_next_annotation_id("answer"),
                kind=AnnotationKind.TEXT_CALLOUT,
                x=500,
                y=150,
                label=label or DEFAULT_ASSISTANT_NAME,
                text=summary_text.strip(),
                color="#38BDF8",
                ttl_ms=8000,
            )
        )


_UNSUPPORTED_400_TOKENS: tuple[str, ...] = (
    "unsupported",
    "not supported",
    "unrecognized",
    "unknown field",
    "unknown name",
    "method not found",
    "invalid method",
    "invalid endpoint",
    "unimplemented",
    "not implemented",
    "does not support",
)


_THINKING_ERROR_SUBJECTS: tuple[str, ...] = (
    "thinking level",
    "thinking_level",
    "thinking_config",
)


def _is_thinking_level_unsupported_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    if code is not None and code != 400:
        return False
    msg = str(exc).lower()
    if not any(subj in msg for subj in _THINKING_ERROR_SUBJECTS):
        return False
    return any(
        tok in msg
        for tok in (
            "not supported",
            "unsupported",
            "invalid",
            "retry with other thinking level",
            "does not support",
        )
    )


def _next_thinking_level(current: str | None) -> tuple[bool, str | None]:
    """Step down an unsupported thinking level: minimal -> low -> None (omit)."""
    if current is None:
        return False, None
    norm = current.strip().lower()
    if norm == "minimal":
        return True, "low"
    if norm == "low":
        return True, None
    return True, "low"


def _is_prompt_injection_blocked_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    if code is not None and code != 400:
        return False
    msg = str(exc).lower()
    return "prompt injection" in msg or "input blocked" in msg


def _is_model_unavailable_error(exc: Exception) -> bool:
    """Detect errors indicating a fast-tier model id is unavailable / not found."""
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    if code in (404, 503):
        return True
    msg = str(exc).lower()
    if code == 400 and "model" in msg:
        if any(
            tok in msg
            for tok in ("not found", "does not exist", "not available", "unavailable", "not supported")
        ):
            return True
    if isinstance(exc, genai_errors.APIError) and "model" in msg:
        if any(tok in msg for tok in ("404", "not found", "unavailable", "does not exist")):
            return True
    return False


def _is_interactions_unsupported_error(exc: Exception) -> bool:
    if isinstance(exc, AttributeError):
        return True
    if _is_thinking_level_unsupported_error(exc) or _is_prompt_injection_blocked_error(exc):
        return False
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    if code in (404, 405, 501):
        return True
    msg = str(exc).lower()
    if code == 400:
        return any(tok in msg for tok in _UNSUPPORTED_400_TOKENS)
    if isinstance(exc, genai_errors.APIError):
        if any(tok in msg for tok in ("404", "not found", *_UNSUPPORTED_400_TOKENS)):
            return True
    return False


# ---------------------------------------------------------------------------
# GeminiActionAgent (Interactions API + Computer Use + Overlay Tools)
# ---------------------------------------------------------------------------


class GeminiActionAgent:
    """Stateful desktop action & silent overlay brain backed by Gemini Interactions API.

    Uses ``genai.Client(api_key=..., http_options={"api_version": "v1beta"})``
    and ``await client.aio.interactions.create(...)`` with ``previous_interaction_id``
    chaining, native desktop ``computer_use``, and custom overlay function tools.
    Automatically falls back to ``client.aio.models.generate_content`` if the
    Interactions endpoint returns a 400/404 unsupported-method error.
    """

    def __init__(
        self,
        config: JarvisConfig,
        *,
        client: Any | None = None,
        system_instruction: str | None = None,
    ) -> None:
        self.config = config
        self._assistant_name = (
            str(getattr(config, "assistant_name", DEFAULT_ASSISTANT_NAME) or DEFAULT_ASSISTANT_NAME).strip()
            or DEFAULT_ASSISTANT_NAME
        )
        self.system_instruction = (
            system_instruction
            if system_instruction is not None
            else build_system_prompt(self._assistant_name)
        )
        self.client = (
            client
            if client is not None
            else genai.Client(
                api_key=config.gemini_api_key,
                http_options={"api_version": "v1beta"},
            )
        )
        self._last_interaction_id: str | None = None
        self._last_intent: DecisionIntent | None = None
        self._last_model_used: str = config.action_model
        self._last_thinking_level: str | None = "low"
        self._resolved_thinking_levels: dict[tuple[str, str], str | None] = {}
        self._disabled_fast_models: set[str] = set()
        self._pending_call_names: dict[str, str] = {}
        self._pending_overlay_calls: list[tuple[str, str]] = []
        self._using_generate_content_fallback: bool = False
        self._fallback_history: list[str] = []
        self.last_metrics: dict[str, Any] = {}

    @property
    def last_interaction_id(self) -> str | None:
        return self._last_interaction_id

    def reset_session(self) -> None:
        self._last_interaction_id = None
        self._last_intent = None
        self._last_model_used = self.config.action_model
        self._last_thinking_level = "low"
        self._pending_call_names.clear()
        self._pending_overlay_calls.clear()
        self._fallback_history.clear()

    def _prompt_injection_detection_enabled(self) -> bool:
        return bool(getattr(self.config, "prompt_injection_detection", False))

    def _build_interaction_tools(self) -> list[dict[str, Any]]:
        computer_use_tool = {
            "type": "computer_use",
            "environment": "desktop",
            "enable_prompt_injection_detection": self._prompt_injection_detection_enabled(),
        }
        return [
            computer_use_tool,
            dict(DESKTOP_ACTION_SEQUENCE_TOOL),
            dict(OPEN_APP_TOOL),
            dict(CLOSE_APP_TOOL),
            *[dict(t) for t in OVERLAY_TOOL_DEFINITIONS],
        ]

    def _prompt_injection_blocked_result(
        self,
        exc: Exception,
        *,
        started_at: float | None = None,
    ) -> BrainTurnResult:
        self.reset_session()
        logger.warning(
            "Gemini prompt-injection filter blocked request (%s); reset session and returned notice.",
            exc,
        )
        summary = (
            "Blocked by Gemini prompt-injection filter "
            "(on-screen text triggered false positive)."
        )
        latency_ms = (
            round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 3)
            if started_at is not None
            else 0.0
        )
        self.last_metrics = {
            "model": self.config.action_model,
            "api": "generate_content" if self._using_generate_content_fallback else "interactions",
            "thinking_level": self._last_thinking_level,
            "latency_ms": latency_ms,
            "step_types": ["blocked_prompt_injection"],
            "action_count": 0,
            "overlay_count": 1,
            "dropped_calls": [],
            "blocked_by_prompt_injection": True,
        }
        return BrainTurnResult(
            overlay_commands=[
                AddAnnotationCommand(
                    id=_next_annotation_id("blocked"),
                    kind=AnnotationKind.TEXT_CALLOUT,
                    x=500,
                    y=150,
                    label=self._assistant_name,
                    text=summary,
                    color="#F59E0B",
                    ttl_ms=6500,
                )
            ],
            input_actions=[],
            summary_text=summary,
            done=True,
            interaction_id=None,
            backend="gemini",
        )

    def _resolve_cached_thinking_level(self, model: str, requested: str) -> str | None:
        cache_key = (model, requested)
        if cache_key in self._resolved_thinking_levels:
            return self._resolved_thinking_levels[cache_key]
        return requested

    def _select_model_and_thinking_level(
        self, verdict: DecisionVerdict | None
    ) -> tuple[str, str, str | None]:
        """Return ``(model, requested_level, effective_level)`` honoring ``fast_action_model``."""
        fast_model = str(getattr(self.config, "fast_action_model", "") or "").strip()
        use_fast = bool(
            verdict is not None
            and verdict.route_tier == RouteTier.FAST
            and fast_model
            and fast_model != self.config.action_model
            and fast_model not in self._disabled_fast_models
        )
        if use_fast:
            model = fast_model
            requested = "minimal"
        else:
            model = self.config.action_model
            configured = getattr(self.config, "thinking_level", None)
            if verdict is not None and verdict.route_tier == RouteTier.DEEP:
                requested = str(configured) if configured in ("medium", "high") else "low"
            elif configured in ("minimal", "low", "medium", "high"):
                requested = str(configured)
            else:
                requested = "low"

        return model, requested, self._resolve_cached_thinking_level(model, requested)

    def _select_thinking_level(self, verdict: DecisionVerdict | None) -> tuple[str, str | None]:
        """Return ``(requested_level, effective_level)`` applying any cached downgrade."""
        _, requested, effective = self._select_model_and_thinking_level(verdict)
        return requested, effective

    def _build_generation_config(self, thinking_level: str | None) -> dict[str, Any] | None:
        if thinking_level is None:
            return None
        return {
            "thinking_level": thinking_level,
            "thinking_summaries": "none",
        }

    async def _consume_interaction_stream(
        self,
        stream_or_interaction: Any,
        on_partial_overlay: Callable[[OverlayCommand], Awaitable[None] | None] | None,
    ) -> Any:
        """Consume an Interactions SSE async stream, invoking ``on_partial_overlay`` live."""
        if not hasattr(stream_or_interaction, "__aiter__"):
            return stream_or_interaction

        final_interaction: Any = None
        emitted_ids: set[str] = set()

        async for event in stream_or_interaction:
            ev_type = str(_get_field(event, "event_type", "") or "").lower()
            step = _get_field(event, "step", None)
            if step is not None and on_partial_overlay is not None:
                step_type = str(_get_field(step, "type", "")).strip().lower()
                if step_type == "function_call":
                    call_id = str(_get_field(step, "id", "") or "")
                    name = str(_get_field(step, "name", "") or "")
                    raw_args = _get_field(step, "arguments", None)
                    if (
                        name in OVERLAY_TOOL_NAMES
                        and isinstance(raw_args, dict)
                        and raw_args
                        and call_id not in emitted_ids
                    ):
                        cmd = translate_overlay_tool_call(name, raw_args)
                        if cmd is not None:
                            emitted_ids.add(call_id)
                            res = on_partial_overlay(cmd)
                            if asyncio.iscoroutine(res):
                                await res

            interaction_obj = _get_field(event, "interaction", None)
            if interaction_obj is not None and (
                ev_type == "interaction.completed" or final_interaction is None
            ):
                final_interaction = interaction_obj

        return final_interaction

    async def _create_interaction_with_thinking_retry(
        self,
        base_kwargs: dict[str, Any],
        *,
        requested_level: str,
        initial_level: str | None,
        on_partial_overlay: Callable[[OverlayCommand], Awaitable[None] | None] | None = None,
    ) -> tuple[Any, str | None]:
        model = str(base_kwargs.get("model") or self.config.action_model)
        current_level = initial_level
        want_stream = on_partial_overlay is not None
        while True:
            call_kwargs = dict(base_kwargs)
            if want_stream:
                call_kwargs["stream"] = True
            else:
                call_kwargs.pop("stream", None)
            gen_cfg = self._build_generation_config(current_level)
            if gen_cfg is not None:
                call_kwargs["generation_config"] = gen_cfg
            else:
                call_kwargs.pop("generation_config", None)

            try:
                raw_resp = await self.client.aio.interactions.create(**call_kwargs)
                interaction = await self._consume_interaction_stream(
                    raw_resp, on_partial_overlay if want_stream else None
                )
            except Exception as exc:
                if want_stream and "stream" in str(exc).lower():
                    logger.warning(
                        "Streaming Interactions unsupported (%s); retrying non-streaming",
                        exc,
                    )
                    want_stream = False
                    continue
                if _is_thinking_level_unsupported_error(exc):
                    can_retry, next_level = _next_thinking_level(current_level)
                    if can_retry:
                        logger.warning(
                            "Model %s rejected thinking_level=%s (%s); retrying with thinking_level=%s",
                            model,
                            current_level,
                            exc,
                            next_level or "default",
                        )
                        current_level = next_level
                        continue
                raise

            if current_level != requested_level:
                self._resolved_thinking_levels[(model, requested_level)] = current_level
            self._last_model_used = model
            self._last_thinking_level = current_level
            return interaction, current_level

    async def run_turn(
        self,
        prompt: str,
        frame: ScreenFrame | None = None,
        *,
        verdict: DecisionVerdict | None = None,
        history: Sequence[str] | None = None,
        context_notes: str = "",
        crop_box: dict[str, float] | None = None,
        on_partial_overlay: Callable[[OverlayCommand], Awaitable[None] | None] | None = None,
    ) -> BrainTurnResult:
        t0 = time.perf_counter()
        intent = verdict.intent if verdict is not None else None
        self._last_intent = intent
        model, requested_level, thinking_level = self._select_model_and_thinking_level(verdict)
        self._last_thinking_level = thinking_level

        user_text = _format_user_turn_text(
            prompt=prompt,
            frame=frame,
            verdict=verdict,
            history=history,
            context_notes=context_notes,
            crop_box=crop_box,
        )
        input_items: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        if frame is not None and frame.jpeg_bytes:
            input_items.append(
                {
                    "type": "image",
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
                }
            )

        if self._using_generate_content_fallback:
            return await self._run_generate_content_fallback(
                user_text=user_text,
                frame=frame,
                intent=intent,
                verdict=verdict,
                model=model,
                requested_level=requested_level,
                thinking_level=thinking_level,
                started_at=t0,
                crop_box=crop_box,
            )

        # Do not chain onto a prior interaction that still has unsubmitted computer_use calls
        # or belonged to a different model (e.g. fast tier vs deep tier).
        if self._pending_call_names or (
            self._last_interaction_id is not None and self._last_model_used != model
        ):
            self._last_interaction_id = None
            self._pending_call_names.clear()
            self._pending_overlay_calls.clear()

        request_input: list[dict[str, Any]]
        if self._last_interaction_id is not None and self._pending_overlay_calls:
            request_input = [
                {
                    "type": "function_result",
                    "call_id": ov_call_id,
                    "name": ov_name,
                    "result": [
                        {"type": "text", "text": json.dumps({"ok": True, "rendered": True})}
                    ],
                }
                for ov_call_id, ov_name in self._pending_overlay_calls
            ]
            request_input.append({"type": "user_input", "content": input_items})
            self._pending_overlay_calls.clear()
        else:
            request_input = input_items

        kwargs: dict[str, Any] = {
            "model": model,
            "input": request_input,
            "system_instruction": self.system_instruction,
            "tools": self._build_interaction_tools(),
            "response_modalities": ["text"],
        }
        if self._last_interaction_id is not None:
            kwargs["previous_interaction_id"] = self._last_interaction_id

        used_model = model
        try:
            interaction, used_level = await self._create_interaction_with_thinking_retry(
                kwargs,
                requested_level=requested_level,
                initial_level=thinking_level,
                on_partial_overlay=on_partial_overlay,
            )
        except Exception as exc:
            if _is_prompt_injection_blocked_error(exc):
                return self._prompt_injection_blocked_result(exc, started_at=t0)
            # If fast_action_model is unavailable / 404, disable it and fall back cleanly
            # to primary config.action_model on Interactions API before trying generate_content.
            if model != self.config.action_model and (
                _is_model_unavailable_error(exc) or _is_interactions_unsupported_error(exc)
            ):
                logger.warning(
                    "Fast action model %s unavailable (%s); falling back to %s",
                    model,
                    exc,
                    self.config.action_model,
                )
                self._disabled_fast_models.add(model)
                used_model = self.config.action_model
                configured = getattr(self.config, "thinking_level", None)
                fb_requested = (
                    str(configured) if configured in ("minimal", "low", "medium", "high") else "low"
                )
                fb_level = self._resolve_cached_thinking_level(used_model, fb_requested)
                fb_kwargs = dict(kwargs)
                fb_kwargs["model"] = used_model
                fb_kwargs.pop("previous_interaction_id", None)
                fb_kwargs["input"] = input_items
                try:
                    interaction, used_level = await self._create_interaction_with_thinking_retry(
                        fb_kwargs,
                        requested_level=fb_requested,
                        initial_level=fb_level,
                    )
                except Exception as fb_exc:
                    if _is_prompt_injection_blocked_error(fb_exc):
                        return self._prompt_injection_blocked_result(fb_exc, started_at=t0)
                    if _is_interactions_unsupported_error(fb_exc):
                        logger.warning(
                            "Interactions API unsupported (%s); falling back to generate_content",
                            fb_exc,
                        )
                        self._using_generate_content_fallback = True
                        return await self._run_generate_content_fallback(
                            user_text=user_text,
                            frame=frame,
                            intent=intent,
                            verdict=verdict,
                            model=used_model,
                            requested_level=fb_requested,
                            thinking_level=fb_level,
                            started_at=t0,
                            crop_box=crop_box,
                        )
                    raise
            elif _is_interactions_unsupported_error(exc):
                logger.warning(
                    "Interactions API unsupported (%s); falling back to generate_content",
                    exc,
                )
                self._using_generate_content_fallback = True
                return await self._run_generate_content_fallback(
                    user_text=user_text,
                    frame=frame,
                    intent=intent,
                    verdict=verdict,
                    model=model,
                    requested_level=requested_level,
                    thinking_level=thinking_level,
                    started_at=t0,
                    crop_box=crop_box,
                )
            else:
                raise

        result = self._parse_interaction_response(
            interaction,
            intent=intent,
            verdict=verdict,
            model=used_model,
            thinking_level=used_level,
            started_at=t0,
        )
        if crop_box and result.input_actions:
            return result.model_copy(
                update={
                    "input_actions": remap_actions_from_crop_box(result.input_actions, crop_box)
                }
            )
        return result

    async def submit_action_results(
        self,
        results: Sequence[ActionResult],
        fresh_frame: ScreenFrame | None = None,
        *,
        interaction_id: str | None = None,
        on_partial_overlay: Callable[[OverlayCommand], Awaitable[None] | None] | None = None,
    ) -> BrainTurnResult:
        t0 = time.perf_counter()
        prev_id = interaction_id or self._last_interaction_id
        model = self._last_model_used or self.config.action_model
        requested_level = self._last_thinking_level or "low"
        thinking_level = self._last_thinking_level

        if self._using_generate_content_fallback:
            summary_lines = [
                f"Action {r.action.type}: ok={r.ok}, dry_run={r.dry_run}, "
                f"yielded={r.yielded_to_human}, error={r.error}"
                for r in results
            ]
            user_text = "Previous desktop action results:\n" + "\n".join(summary_lines)
            return await self._run_generate_content_fallback(
                user_text=user_text,
                frame=fresh_frame,
                intent=self._last_intent,
                verdict=None,
                model=model,
                requested_level=requested_level,
                thinking_level=thinking_level,
                started_at=t0,
                image_as_png=True,
            )

        input_steps: list[dict[str, Any]] = []

        # Include acknowledgments for any overlay tool calls from the previous turn
        for ov_call_id, ov_name in self._pending_overlay_calls:
            input_steps.append(
                {
                    "type": "function_result",
                    "call_id": ov_call_id,
                    "name": ov_name,
                    "result": [{"type": "text", "text": json.dumps({"ok": True, "rendered": True})}],
                }
            )
        self._pending_overlay_calls.clear()

        # Group action results by call_id (handles multi-action calls like type_text_at / desktop_action_sequence)
        grouped: dict[str, list[ActionResult]] = {}
        order: list[str] = []
        for idx, res in enumerate(results):
            cid = res.call_id or f"action_{idx}"
            if cid not in grouped:
                grouped[cid] = []
                order.append(cid)
            grouped[cid].append(res)

        png_bytes = _jpeg_to_png_bytes(
            fresh_frame.jpeg_bytes if fresh_frame is not None else None
        )
        png_b64 = base64.b64encode(png_bytes).decode("ascii")

        for pos, cid in enumerate(order):
            group = grouped[cid]
            all_ok = all(r.ok for r in group)
            any_yielded = any(r.yielded_to_human for r in group)
            errors = [r.error for r in group if r.error]
            payload: dict[str, Any] = {
                "ok": all_ok,
                "dry_run": any(r.dry_run for r in group),
                "yielded_to_human": any_yielded,
            }
            if errors:
                payload["errors"] = errors
            if fresh_frame is not None and fresh_frame.active_window is not None:
                payload["active_window"] = fresh_frame.active_window.title

            # Attach the updated PNG screenshot ONLY on the final function_result in the batch
            # (earlier results in the same batch carry compact text status to cut upload & token cost).
            result_contents: list[dict[str, Any]] = [
                {"type": "text", "text": json.dumps(payload)}
            ]
            if pos == len(order) - 1:
                result_contents.append(
                    {
                        "type": "image",
                        "mime_type": "image/png",
                        "data": png_b64,
                    }
                )

            call_name = self._pending_call_names.get(cid, group[0].action.type)
            step_dict: dict[str, Any] = {
                "type": "function_result",
                "call_id": cid,
                "name": call_name,
                "result": result_contents,
            }
            if not all_ok:
                step_dict["is_error"] = True
            input_steps.append(step_dict)

        if not input_steps and fresh_frame is not None and fresh_frame.jpeg_bytes:
            input_steps.append(
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": png_b64,
                }
            )

        kwargs: dict[str, Any] = {
            "model": model,
            "input": input_steps,
            "system_instruction": self.system_instruction,
            "tools": self._build_interaction_tools(),
            "response_modalities": ["text"],
        }
        if prev_id is not None:
            kwargs["previous_interaction_id"] = prev_id

        try:
            interaction, used_level = await self._create_interaction_with_thinking_retry(
                kwargs,
                requested_level=requested_level,
                initial_level=thinking_level,
                on_partial_overlay=on_partial_overlay,
            )
        except Exception as exc:
            if _is_prompt_injection_blocked_error(exc):
                return self._prompt_injection_blocked_result(exc, started_at=t0)
            if _is_interactions_unsupported_error(exc):
                logger.warning(
                    "Interactions API unsupported on continuation (%s); falling back to generate_content",
                    exc,
                )
                self._using_generate_content_fallback = True
                return await self._run_generate_content_fallback(
                    user_text="Continue after executing previous actions.",
                    frame=fresh_frame,
                    intent=self._last_intent,
                    verdict=None,
                    model=model,
                    requested_level=requested_level,
                    thinking_level=thinking_level,
                    started_at=t0,
                    image_as_png=True,
                )
            raise

        return self._parse_interaction_response(
            interaction,
            intent=self._last_intent,
            verdict=None,
            model=model,
            thinking_level=used_level,
            started_at=t0,
        )

    def _parse_interaction_response(
        self,
        interaction: Any,
        *,
        intent: DecisionIntent | None,
        verdict: DecisionVerdict | None,
        model: str | None = None,
        thinking_level: str | None = "low",
        started_at: float | None = None,
    ) -> BrainTurnResult:
        used_model = model or self._last_model_used or self.config.action_model
        interaction_id = _get_field(interaction, "id", None)
        if interaction_id:
            self._last_interaction_id = str(interaction_id)

        overlay_commands: list[OverlayCommand] = []
        input_actions: list[InputAction] = []
        action_call_ids: list[str] = []
        text_chunks: list[str] = []
        step_types: list[str] = []
        dropped_calls: list[str] = []
        has_computer_use_calls = False
        sequence_done_flags: list[bool] = []
        requires_confirmation = bool(verdict.needs_confirmation) if verdict else False
        confirmation_reason = (
            "Destructive action flagged by decision safety gate."
            if requires_confirmation
            else ""
        )

        self._pending_call_names.clear()
        self._pending_overlay_calls.clear()

        steps = _get_field(interaction, "steps", None) or []
        for idx, step in enumerate(steps):
            step_type = str(_get_field(step, "type", "")).strip().lower()
            step_types.append(step_type or "unknown")

            if step_type == "function_call":
                call_id = str(_get_field(step, "id", None) or f"call_{idx}")
                name = str(_get_field(step, "name", "") or "")
                raw_args = _get_field(step, "arguments", None)
                args = raw_args if isinstance(raw_args, dict) else {}

                if name in OVERLAY_TOOL_NAMES:
                    cmd = translate_overlay_tool_call(name, args)
                    if cmd is not None:
                        overlay_commands.append(cmd)
                    self._pending_overlay_calls.append((call_id, name))
                elif name == DESKTOP_SEQUENCE_TOOL_NAME:
                    seq_actions, seq_summary, seq_done = translate_desktop_action_sequence(args)
                    if seq_summary and seq_summary not in text_chunks:
                        text_chunks.append(seq_summary)
                    if seq_actions:
                        input_actions.extend(seq_actions)
                        sequence_done_flags.append(seq_done)
                        if seq_done:
                            # Mark sequence acknowledged on next user turn; skip trailing round-trip now.
                            self._pending_overlay_calls.append((call_id, name))
                        else:
                            action_call_ids.extend([call_id] * len(seq_actions))
                            self._pending_call_names[call_id] = name
                    else:
                        dropped_calls.append(name)
                else:
                    actions, req_conf, conf_reason = translate_computer_use_call(name, args)
                    for act in actions:
                        input_actions.append(act)
                        action_call_ids.append(call_id)
                    if actions:
                        has_computer_use_calls = True
                        self._pending_call_names[call_id] = name
                    else:
                        dropped_calls.append(name)
                    if req_conf:
                        requires_confirmation = True
                        confirmation_reason = conf_reason or confirmation_reason

            elif step_type == "model_output":
                content_list = _get_field(step, "content", None) or []
                for item in content_list:
                    if str(_get_field(item, "type", "")).strip().lower() == "text":
                        txt = str(_get_field(item, "text", "") or "").strip()
                        if txt:
                            text_chunks.append(txt)
            elif step_type not in ("thought", "user_input", "system_input", "function_result"):
                logger.warning("Unhandled Interactions step type: %s", step_type)

        output_text = str(_get_field(interaction, "output_text", "") or "").strip()
        step_text = "\n".join(text_chunks).strip()
        summary_text = output_text or step_text

        _auto_callout_if_needed(
            overlay_commands, summary_text, intent, label=self._assistant_name
        )

        all_sequences_done = bool(
            not has_computer_use_calls
            and sequence_done_flags
            and all(sequence_done_flags)
        )
        if not input_actions or all_sequences_done:
            done = True
            if all_sequences_done:
                action_call_ids = []
        else:
            done = False

        latency_ms = (
            round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 3)
            if started_at is not None
            else 0.0
        )
        self.last_metrics = {
            "model": used_model,
            "api": "interactions",
            "thinking_level": thinking_level,
            "latency_ms": latency_ms,
            "step_types": step_types,
            "action_count": len(input_actions),
            "overlay_count": len(overlay_commands),
            "dropped_calls": dropped_calls,
        }
        logger.info(
            "ActionAgent[%s thinking=%s]: %.1fms steps=%s actions=%d overlays=%d done=%s dropped=%s",
            used_model,
            thinking_level,
            latency_ms,
            step_types,
            len(input_actions),
            len(overlay_commands),
            done,
            dropped_calls,
        )

        return BrainTurnResult(
            overlay_commands=overlay_commands,
            input_actions=input_actions,
            summary_text=summary_text,
            requires_confirmation=requires_confirmation,
            confirmation_reason=confirmation_reason,
            done=done,
            interaction_id=str(interaction_id) if interaction_id else None,
            action_call_ids=action_call_ids,
            backend="gemini",
        )

    async def _run_generate_content_fallback(
        self,
        *,
        user_text: str,
        frame: ScreenFrame | None,
        intent: DecisionIntent | None,
        verdict: DecisionVerdict | None,
        model: str | None = None,
        requested_level: str = "low",
        thinking_level: str | None = "low",
        started_at: float | None = None,
        image_as_png: bool = False,
        crop_box: dict[str, float] | None = None,
    ) -> BrainTurnResult:
        used_model = model or self.config.action_model
        func_decls = [
            genai_types.FunctionDeclaration(
                name=tool["name"],
                description=tool["description"],
                parameters_json_schema=tool["parameters"],
            )
            for tool in (
                DESKTOP_ACTION_SEQUENCE_TOOL,
                OPEN_APP_TOOL,
                CLOSE_APP_TOOL,
                *OVERLAY_TOOL_DEFINITIONS,
            )
        ]
        gc_tools = [
            genai_types.Tool(
                computer_use=genai_types.ComputerUse(
                    environment=genai_types.Environment.ENVIRONMENT_DESKTOP,
                    enable_prompt_injection_detection=self._prompt_injection_detection_enabled(),
                )
            ),
            genai_types.Tool(function_declarations=func_decls),
        ]

        parts: list[Any] = [genai_types.Part.from_text(text=user_text)]
        if image_as_png:
            png_bytes = _jpeg_to_png_bytes(frame.jpeg_bytes if frame is not None else None)
            parts.append(
                genai_types.Part.from_bytes(
                    data=png_bytes,
                    mime_type="image/png",
                )
            )
        elif frame is not None and frame.jpeg_bytes:
            parts.append(
                genai_types.Part.from_bytes(
                    data=frame.jpeg_bytes,
                    mime_type="image/jpeg",
                )
            )

        current_level = thinking_level
        while True:
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": self.system_instruction,
                "tools": gc_tools,
            }
            if current_level is not None:
                thinking_enum = getattr(
                    genai_types.ThinkingLevel,
                    current_level.upper(),
                    genai_types.ThinkingLevel.LOW,
                )
                cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                    thinking_level=thinking_enum,
                    include_thoughts=False,
                )
            gen_config = genai_types.GenerateContentConfig(**cfg_kwargs)

            try:
                response = await self.client.aio.models.generate_content(
                    model=used_model,
                    contents=parts,
                    config=gen_config,
                )
                break
            except Exception as exc:
                if _is_prompt_injection_blocked_error(exc):
                    return self._prompt_injection_blocked_result(exc, started_at=started_at)
                if _is_thinking_level_unsupported_error(exc):
                    can_retry, next_level = _next_thinking_level(current_level)
                    if can_retry:
                        logger.warning(
                            "generate_content(%s) rejected thinking_level=%s (%s); retrying with %s",
                            used_model,
                            current_level,
                            exc,
                            next_level or "default",
                        )
                        current_level = next_level
                        continue
                raise

        if current_level != requested_level:
            self._resolved_thinking_levels[(used_model, requested_level)] = current_level
        self._last_model_used = used_model
        self._last_thinking_level = current_level
        thinking_level = current_level

        overlay_commands: list[OverlayCommand] = []
        input_actions: list[InputAction] = []
        action_call_ids: list[str] = []
        text_chunks: list[str] = []
        dropped_calls: list[str] = []
        has_computer_use_calls = False
        sequence_done_flags: list[bool] = []
        requires_confirmation = bool(verdict.needs_confirmation) if verdict else False
        confirmation_reason = (
            "Destructive action flagged by decision safety gate."
            if requires_confirmation
            else ""
        )

        candidates = _get_field(response, "candidates", None) or []
        call_counter = 0
        for cand in candidates:
            content = _get_field(cand, "content", None)
            cand_parts = _get_field(content, "parts", None) or []
            for part in cand_parts:
                part_text = _get_field(part, "text", None)
                if part_text and str(part_text).strip():
                    text_chunks.append(str(part_text).strip())

                fc = _get_field(part, "function_call", None)
                if fc is not None:
                    call_counter += 1
                    fc_id = str(_get_field(fc, "id", None) or f"gc_call_{call_counter}")
                    fc_name = str(_get_field(fc, "name", "") or "")
                    fc_args = _get_field(fc, "args", None)
                    args = dict(fc_args) if isinstance(fc_args, dict) else {}

                    if fc_name in OVERLAY_TOOL_NAMES:
                        cmd = translate_overlay_tool_call(fc_name, args)
                        if cmd is not None:
                            overlay_commands.append(cmd)
                    elif fc_name == DESKTOP_SEQUENCE_TOOL_NAME:
                        seq_actions, seq_summary, seq_done = translate_desktop_action_sequence(args)
                        if seq_summary and seq_summary not in text_chunks:
                            text_chunks.append(seq_summary)
                        if seq_actions:
                            input_actions.extend(seq_actions)
                            sequence_done_flags.append(seq_done)
                            if not seq_done:
                                action_call_ids.extend([fc_id] * len(seq_actions))
                        else:
                            dropped_calls.append(fc_name)
                    else:
                        actions, req_conf, conf_reason = translate_computer_use_call(fc_name, args)
                        for act in actions:
                            input_actions.append(act)
                            action_call_ids.append(fc_id)
                        if actions:
                            has_computer_use_calls = True
                        else:
                            dropped_calls.append(fc_name)
                        if req_conf:
                            requires_confirmation = True
                            confirmation_reason = conf_reason or confirmation_reason

        resp_text = str(_get_field(response, "text", "") or "").strip()
        summary_text = "\n".join(text_chunks).strip() or resp_text
        _auto_callout_if_needed(
            overlay_commands, summary_text, intent, label=self._assistant_name
        )

        self._fallback_history.append(user_text)
        all_sequences_done = bool(
            not has_computer_use_calls
            and sequence_done_flags
            and all(sequence_done_flags)
        )
        done = not input_actions or all_sequences_done
        if all_sequences_done:
            action_call_ids = []

        latency_ms = (
            round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 3)
            if started_at is not None
            else 0.0
        )
        self.last_metrics = {
            "model": used_model,
            "api": "generate_content",
            "thinking_level": thinking_level,
            "latency_ms": latency_ms,
            "step_types": ["generate_content"],
            "action_count": len(input_actions),
            "overlay_count": len(overlay_commands),
            "dropped_calls": dropped_calls,
        }
        logger.info(
            "ActionAgent[%s generate_content thinking=%s]: %.1fms actions=%d overlays=%d done=%s dropped=%s",
            used_model,
            thinking_level,
            latency_ms,
            len(input_actions),
            len(overlay_commands),
            done,
            dropped_calls,
        )

        return BrainTurnResult(
            overlay_commands=overlay_commands,
            input_actions=remap_actions_from_crop_box(input_actions, crop_box),
            summary_text=summary_text,
            requires_confirmation=requires_confirmation,
            confirmation_reason=confirmation_reason,
            done=done,
            interaction_id=None,
            action_call_ids=action_call_ids,
            backend="gemini",
        )

    async def refine_missed_click(
        self,
        *,
        goal: str,
        prev_norm_x: int,
        prev_norm_y: int,
        zoomed_png: bytes,
        crop_box: dict[str, float],
        active_window: str = "",
    ) -> tuple[int, int] | None:
        """Refine a missed click using a 2x zoomed crosshair PNG without altering interaction state."""
        model = self.config.action_model
        requested = "low"
        current_level = self._resolve_cached_thinking_level(model, requested)

        prompt_lines = [
            f"Target goal: {goal.strip()}",
            f"Previous full-screen click at ({prev_norm_x}, {prev_norm_y}) missed (no UI change).",
            (
                "The attached image is a 2x zoomed crop around that click. "
                "The red crosshair and circle show the EXACT spot where click #1 landed."
            ),
            (
                "Locate the exact center of the intended clickable control inside THIS zoomed image "
                "using 0..1000 normalized coordinates relative to THIS zoomed image (0=left/top, 1000=right/bottom)."
            ),
            'Return ONLY JSON: {"x": <0..1000 int>, "y": <0..1000 int>, "found": true|false}.',
        ]
        if active_window:
            prompt_lines.insert(1, f"Active window: {active_window}")

        png_bytes = _jpeg_to_png_bytes(zoomed_png)
        parts: list[Any] = [
            genai_types.Part.from_text(text="\n".join(prompt_lines)),
            genai_types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
        ]

        while True:
            cfg_kwargs: dict[str, Any] = {
                "response_mime_type": "application/json",
                "temperature": 0.0,
            }
            if current_level is not None:
                thinking_enum = getattr(
                    genai_types.ThinkingLevel,
                    current_level.upper(),
                    genai_types.ThinkingLevel.LOW,
                )
                cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                    thinking_level=thinking_enum,
                    include_thoughts=False,
                )
            gen_config = genai_types.GenerateContentConfig(**cfg_kwargs)
            try:
                response = await self.client.aio.models.generate_content(
                    model=model,
                    contents=parts,
                    config=gen_config,
                )
                break
            except Exception as exc:
                if _is_thinking_level_unsupported_error(exc):
                    can_retry, next_level = _next_thinking_level(current_level)
                    if can_retry:
                        current_level = next_level
                        continue
                logger.warning("refine_missed_click failed: %s", exc)
                return None

        if current_level != requested:
            self._resolved_thinking_levels[(model, requested)] = current_level

        raw_text = str(_get_field(response, "text", "") or "").strip()
        if not raw_text:
            candidates = _get_field(response, "candidates", None) or []
            for cand in candidates:
                content = _get_field(cand, "content", None)
                for part in (_get_field(content, "parts", None) or []):
                    txt = _get_field(part, "text", None)
                    if txt and str(txt).strip():
                        raw_text = str(txt).strip()
                        break
                if raw_text:
                    break

        parsed = _extract_json_object(raw_text)
        if not parsed or not bool(parsed.get("found", False)):
            return None
        if parsed.get("x") is None or parsed.get("y") is None:
            return None

        crop_x = _clamp_int(parsed.get("x"), low=0, high=1000, default=500)
        crop_y = _clamp_int(parsed.get("y"), low=0, high=1000, default=500)
        x0 = float(crop_box.get("x0", 0.0))
        y0 = float(crop_box.get("y0", 0.0))
        x1 = float(crop_box.get("x1", 1000.0))
        y1 = float(crop_box.get("y1", 1000.0))
        full_x = _clamp_int(x0 + (crop_x / 1000.0) * (x1 - x0), low=0, high=1000, default=prev_norm_x)
        full_y = _clamp_int(y0 + (crop_y / 1000.0) * (y1 - y0), low=0, high=1000, default=prev_norm_y)
        return full_x, full_y


# ---------------------------------------------------------------------------
# LocalVLMActionAgent (OpenAI-compatible /v1/chat/completions for Ollama/llama-server)
# ---------------------------------------------------------------------------


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON object from raw model output, stripping code fences if present."""
    text = (raw_text or "").strip()
    if not text:
        return None

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def _coerce_local_action(raw: Any) -> InputAction | None:
    if not isinstance(raw, dict):
        return None
    data = dict(raw)
    act_type = str(data.get("type", "")).strip().lower()
    data["type"] = act_type

    for coord_field in ("x", "y", "end_x", "end_y"):
        if coord_field in data and data[coord_field] is not None:
            data[coord_field] = _clamp_int(data[coord_field], low=0, high=1000, default=500)

    if act_type == "hotkey" and isinstance(data.get("keys"), str):
        data["keys"] = _normalize_key_list(data["keys"])

    if act_type == "scroll":
        if "direction" in data and "delta_x" not in data and "delta_y" not in data:
            dx, dy = _scroll_deltas_from_args(data)
            data["delta_x"] = dx
            data["delta_y"] = dy
            data.pop("direction", None)
            data.pop("magnitude", None)

    try:
        return INPUT_ACTION_ADAPTER.validate_python(data)
    except Exception as exc:
        logger.debug("Skipping invalid local VLM action %r: %s", raw, exc)
        return None


def _coerce_local_annotation(raw: Any) -> AddAnnotationCommand | None:
    if not isinstance(raw, dict):
        return None
    kind_str = str(raw.get("kind", "text_callout")).strip().lower()
    try:
        kind = AnnotationKind(kind_str)
    except ValueError:
        kind = AnnotationKind.TEXT_CALLOUT

    kwargs: dict[str, Any] = {
        "id": str(raw.get("id") or _next_annotation_id("vlm")),
        "kind": kind,
        "x": _clamp_int(raw.get("x", 500), default=500),
        "y": _clamp_int(raw.get("y", 180), default=180),
        "label": str(raw.get("label") or ""),
        "text": str(raw.get("text") or ""),
        "color": str(raw.get("color") or "#38BDF8"),
        "ttl_ms": max(0, _clamp_int(raw.get("ttl_ms", 6000), low=0, high=600_000, default=6000)),
    }
    for opt in ("width", "height", "x2", "y2", "radius"):
        if raw.get(opt) is not None:
            kwargs[opt] = _clamp_int(raw[opt], low=0, high=1000, default=0)

    try:
        return AddAnnotationCommand(**kwargs)
    except Exception as exc:
        logger.debug("Skipping invalid local VLM annotation %r: %s", raw, exc)
        return None


class LocalVLMActionAgent:
    """OpenAI-compatible ``/v1/chat/completions`` client for Ollama / ``llama-server``."""

    def __init__(
        self,
        config: JarvisConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.config = config
        self._assistant_name = (
            str(getattr(config, "assistant_name", DEFAULT_ASSISTANT_NAME) or DEFAULT_ASSISTANT_NAME).strip()
            or DEFAULT_ASSISTANT_NAME
        )
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=timeout_s)
        self._messages: list[dict[str, Any]] = []
        self._last_intent: DecisionIntent | None = None

    @property
    def endpoint_url(self) -> str:
        base = (self.config.local_vlm_base_url or "http://127.0.0.1:8080/v1").rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def reset_session(self) -> None:
        self._messages.clear()
        self._last_intent = None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    async def run_turn(
        self,
        prompt: str,
        frame: ScreenFrame | None = None,
        *,
        verdict: DecisionVerdict | None = None,
        history: Sequence[str] | None = None,
        context_notes: str = "",
        crop_box: dict[str, float] | None = None,
    ) -> BrainTurnResult:
        intent = verdict.intent if verdict is not None else None
        self._last_intent = intent

        user_text = _format_user_turn_text(
            prompt=prompt,
            frame=frame,
            verdict=verdict,
            history=history,
            context_notes=context_notes,
            crop_box=crop_box,
        )
        res = await self._send_chat_turn(
            user_text=user_text,
            frame=frame,
            intent=intent,
            verdict=verdict,
        )
        if crop_box and res.input_actions:
            return res.model_copy(
                update={"input_actions": remap_actions_from_crop_box(res.input_actions, crop_box)}
            )
        return res

    async def refine_missed_click(
        self,
        *,
        goal: str,
        prev_norm_x: int,
        prev_norm_y: int,
        zoomed_png: bytes,
        crop_box: dict[str, float],
        active_window: str = "",
    ) -> tuple[int, int] | None:
        del goal, prev_norm_x, prev_norm_y, zoomed_png, crop_box, active_window
        return None

    async def submit_action_results(
        self,
        results: Sequence[ActionResult],
        fresh_frame: ScreenFrame | None = None,
        *,
        interaction_id: str | None = None,
        on_partial_overlay: Callable[[OverlayCommand], Awaitable[None] | None] | None = None,
    ) -> BrainTurnResult:
        del interaction_id
        summary_lines = [
            f"- {r.action.type}: ok={r.ok}, dry_run={r.dry_run}, "
            f"yielded={r.yielded_to_human}, error={r.error}"
            for r in results
        ]
        user_text = (
            "Executed previous actions:\n"
            + ("\n".join(summary_lines) if summary_lines else "- none")
            + "\nReview the updated screen and return the next JSON step (or set done=true)."
        )
        return await self._send_chat_turn(
            user_text=user_text,
            frame=fresh_frame,
            intent=self._last_intent,
            verdict=None,
        )

    async def _send_chat_turn(
        self,
        *,
        user_text: str,
        frame: ScreenFrame | None,
        intent: DecisionIntent | None,
        verdict: DecisionVerdict | None,
    ) -> BrainTurnResult:
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        if frame is not None and frame.jpeg_bytes:
            b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )

        system_msg = {
            "role": "system",
            "content": f"{build_system_prompt(self._assistant_name)}\n\n{LOCAL_VLM_JSON_INSTRUCTIONS}",
        }
        messages = [system_msg, *self._messages[-6:], {"role": "user", "content": user_content}]

        payload: dict[str, Any] = {
            "model": self.config.local_vlm_model or "gemma4:e4b",
            "messages": messages,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }

        resp = await self._http.post(self.endpoint_url, json=payload)
        resp.raise_for_status()
        body = resp.json()

        raw_content = ""
        choices = body.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            raw_content = str(msg.get("content") or "")

        # Keep compact text history (avoid storing large base64 images repeatedly)
        self._messages.append({"role": "user", "content": user_text})
        if raw_content:
            self._messages.append({"role": "assistant", "content": raw_content})

        return self._parse_json_reply(raw_content, intent=intent, verdict=verdict)

    def _parse_json_reply(
        self,
        raw_content: str,
        *,
        intent: DecisionIntent | None,
        verdict: DecisionVerdict | None,
    ) -> BrainTurnResult:
        parsed = _extract_json_object(raw_content)
        requires_confirmation = bool(verdict.needs_confirmation) if verdict else False
        confirmation_reason = (
            "Destructive action flagged by decision safety gate."
            if requires_confirmation
            else ""
        )

        if parsed is None:
            fallback_text = raw_content.strip() or "No response from local VLM."
            overlay_commands: list[OverlayCommand] = [
                AddAnnotationCommand(
                    id=_next_annotation_id("vlm"),
                    kind=AnnotationKind.TEXT_CALLOUT,
                    x=500,
                    y=150,
                    label="Local VLM",
                    text=fallback_text,
                    color="#38BDF8",
                    ttl_ms=7000,
                )
            ]
            return BrainTurnResult(
                overlay_commands=overlay_commands,
                input_actions=[],
                summary_text=fallback_text,
                requires_confirmation=requires_confirmation,
                confirmation_reason=confirmation_reason,
                done=True,
                backend="local_vlm",
            )

        overlay_commands = []
        if bool(parsed.get("clear_annotations", False)):
            overlay_commands.append(ClearAnnotationsCommand())

        for raw_ann in parsed.get("annotations") or []:
            cmd = _coerce_local_annotation(raw_ann)
            if cmd is not None:
                overlay_commands.append(cmd)

        input_actions: list[InputAction] = []
        action_call_ids: list[str] = []
        for idx, raw_act in enumerate(parsed.get("actions") or []):
            act = _coerce_local_action(raw_act)
            if act is not None:
                input_actions.append(act)
                action_call_ids.append(f"vlm_call_{idx + 1}")

        summary_text = str(parsed.get("summary_text") or "").strip()
        if bool(parsed.get("requires_confirmation", False)):
            requires_confirmation = True
            confirmation_reason = (
                str(parsed.get("confirmation_reason") or "").strip()
                or confirmation_reason
                or "Local VLM requested confirmation."
            )

        _auto_callout_if_needed(
            overlay_commands, summary_text, intent, label=self._assistant_name
        )

        done_raw = parsed.get("done")
        done = bool(done_raw) if done_raw is not None else (len(input_actions) == 0)
        if input_actions:
            done = False

        return BrainTurnResult(
            overlay_commands=overlay_commands,
            input_actions=input_actions,
            summary_text=summary_text,
            requires_confirmation=requires_confirmation,
            confirmation_reason=confirmation_reason,
            done=done,
            action_call_ids=action_call_ids,
            backend="local_vlm",
        )


# ---------------------------------------------------------------------------
# MockActionAgent (rich zero-API-key interactive demo brain)
# ---------------------------------------------------------------------------

_MOCK_DESTRUCTIVE_RE = re.compile(
    r"\b(?:delete|remove|rm\s+-rf|wipe|erase|format|send\s+email|send\s+message|purchase|buy)\b",
    re.IGNORECASE,
)

_DEMO_SITE_URLS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "reddit": "https://www.reddit.com",
    "wikipedia": "https://www.wikipedia.org",
    "hacker news": "https://news.ycombinator.com",
}


def _extract_demo_url(prompt: str) -> str | None:
    url_match = re.search(r"https?://[^\s\"']+", prompt, re.IGNORECASE)
    if url_match:
        return url_match.group(0).rstrip(".,!?)")
    domain_match = re.search(
        r"\b([a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|dev|ai|edu|gov)(?:/[^\s\"']*)?)\b",
        prompt,
        re.IGNORECASE,
    )
    if domain_match:
        return f"https://{domain_match.group(1).rstrip('.,!?)')}"
    low = prompt.lower()
    for name, url in _DEMO_SITE_URLS.items():
        if re.search(rf"\b{re.escape(name)}\b", low):
            return url
    return None


def _guess_demo_target(prompt: str, frame: ScreenFrame | None) -> tuple[int, int, str]:
    """Pick a plausible normalized (x, y) target region from prompt wording."""
    low = prompt.lower()
    if "search" in low or "address" in low or "url" in low:
        return 500, 95, "Search Bar"
    if "menu" in low or "file" in low or "top left" in low:
        return 90, 75, "Top Menu"
    if "close" in low or "top right" in low or "settings" in low:
        return 920, 75, "Controls"
    if "sidebar" in low or "left" in low:
        return 140, 420, "Sidebar"
    if "dock" in low or "bar" in low or "bottom" in low:
        return 500, 930, "Bottom Bar"
    if "submit" in low or "save" in low or "confirm" in low or "button" in low:
        return 620, 640, "Action Button"
    if frame is not None and frame.width > 0 and frame.height > 0:
        cx = _clamp_int((frame.cursor_x / frame.width) * 1000, low=120, high=880, default=500)
        cy = _clamp_int((frame.cursor_y / frame.height) * 1000, low=120, high=880, default=480)
        return cx, cy, "Target Area"
    return 500, 480, "Target Area"


class MockActionAgent:
    """Rich interactive demo brain that works with zero API keys."""

    def __init__(self, config: JarvisConfig) -> None:
        self.config = config
        self._assistant_name = (
            str(getattr(config, "assistant_name", DEFAULT_ASSISTANT_NAME) or DEFAULT_ASSISTANT_NAME).strip()
            or DEFAULT_ASSISTANT_NAME
        )
        self._turn_seq = 0

    def reset_session(self) -> None:
        self._turn_seq = 0

    async def run_turn(
        self,
        prompt: str,
        frame: ScreenFrame | None = None,
        *,
        verdict: DecisionVerdict | None = None,
        history: Sequence[str] | None = None,
        context_notes: str = "",
        crop_box: dict[str, float] | None = None,
    ) -> BrainTurnResult:
        del history, context_notes
        self._turn_seq += 1
        text = (prompt or "").strip()
        low = text.lower()
        tx, ty, target_label = _guess_demo_target(text, frame)
        win_label = (
            f"{frame.active_window.title or frame.active_window.window_class}"
            if frame is not None and frame.active_window is not None
            else "Current Workspace"
        )

        # 1. Clear annotations
        if re.search(r"\b(?:clear|hide)\s+(?:annotations?|overlay|screen)\b", low):
            return BrainTurnResult(
                overlay_commands=[ClearAnnotationsCommand()],
                input_actions=[],
                summary_text="Cleared on-screen annotations.",
                done=True,
                interaction_id=f"mock_int_{self._turn_seq}",
                backend="mock",
            )

        # 2. Destructive request -> triggers confirmation flow!
        is_destructive = bool(
            _MOCK_DESTRUCTIVE_RE.search(low)
            or (verdict is not None and verdict.needs_confirmation)
            or (verdict is not None and verdict.risk_level == RiskLevel.DESTRUCTIVE)
        )
        if is_destructive:
            reason = f"Potentially destructive request detected: '{text}'."
            commands: list[OverlayCommand] = [
                ClearAnnotationsCommand(),
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.BOX,
                    x=max(0, tx - 110),
                    y=max(0, ty - 45),
                    width=220,
                    height=90,
                    label="CONFIRM REQUIRED",
                    text=text,
                    color="#EF4444",
                    ttl_ms=10000,
                ),
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.TEXT_CALLOUT,
                    x=500,
                    y=150,
                    label="Safety Check",
                    text=f"Paused before destructive action: {text}. Approve or Cancel above.",
                    color="#EF4444",
                    ttl_ms=10000,
                ),
            ]
            proposed = KeyPressAction(key="Delete", reason=f"Proposed destructive action: {text}")
            return BrainTurnResult(
                overlay_commands=commands,
                input_actions=[proposed],
                summary_text=f"Confirmation required before executing: {text}",
                requires_confirmation=self.config.safety_confirm_destructive,
                confirmation_reason=reason,
                done=False,
                interaction_id=f"mock_int_{self._turn_seq}",
                action_call_ids=[f"mock_call_{self._turn_seq}_1"],
                backend="mock",
            )

        # 3. Explain screen / overlay answer
        if (
            "explain" in low
            or "what is on" in low
            or "what's on" in low
            or "describe" in low
            or (verdict is not None and verdict.intent == DecisionIntent.OVERLAY_ANSWER)
        ):
            res_info = (
                f"{frame.width}x{frame.height}"
                if frame is not None
                else "active monitor"
            )
            summary = (
                f"Viewing {win_label} ({res_info}). "
                "Jarvis is in silent visual demo mode — ask me to highlight, "
                "point to, click, or explain any area on screen."
            )
            commands = [
                ClearAnnotationsCommand(),
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.BOX,
                    x=120,
                    y=140,
                    width=760,
                    height=680,
                    label=win_label,
                    color="#38BDF8",
                    ttl_ms=6500,
                ),
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.TEXT_CALLOUT,
                    x=500,
                    y=120,
                    label="Screen Overview",
                    text=summary,
                    color="#38BDF8",
                    ttl_ms=8000,
                ),
            ]
            return BrainTurnResult(
                overlay_commands=commands,
                input_actions=[],
                summary_text=summary,
                done=True,
                interaction_id=f"mock_int_{self._turn_seq}",
                backend="mock",
            )

        # 4. Highlight / Circle
        if "highlight" in low or "circle" in low or "outline" in low:
            use_circle = "circle" in low
            shape_cmd = (
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.CIRCLE,
                    x=tx,
                    y=ty,
                    radius=55,
                    label=target_label,
                    color="#F59E0B",
                    ttl_ms=6500,
                )
                if use_circle
                else AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.BOX,
                    x=max(0, tx - 110),
                    y=max(0, ty - 38),
                    width=220,
                    height=76,
                    label=target_label,
                    color="#F59E0B",
                    ttl_ms=6500,
                )
            )
            summary = f"Highlighted {target_label} on {win_label}."
            commands = [
                shape_cmd,
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.TEXT_CALLOUT,
                    x=min(820, max(180, tx)),
                    y=min(860, ty + 85),
                    label=target_label,
                    text=summary,
                    color="#F59E0B",
                    ttl_ms=6500,
                ),
            ]
            return BrainTurnResult(
                overlay_commands=commands,
                input_actions=[],
                summary_text=summary,
                done=True,
                interaction_id=f"mock_int_{self._turn_seq}",
                backend="mock",
            )

        # 5. Point to / coach annotate
        if (
            "point to" in low
            or "point at" in low
            or "where is" in low
            or "show me" in low
            or (verdict is not None and verdict.intent == DecisionIntent.COACH_ANNOTATE)
        ):
            start_x = max(60, tx - 160) if tx > 240 else min(940, tx + 160)
            start_y = max(60, ty - 110) if ty > 200 else min(940, ty + 110)
            summary = f"Look here: {target_label}."
            commands = [
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.ARROW,
                    x=start_x,
                    y=start_y,
                    x2=tx,
                    y2=ty,
                    label=target_label,
                    color="#38BDF8",
                    ttl_ms=6500,
                ),
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.CURSOR_RING,
                    x=tx,
                    y=ty,
                    radius=30,
                    label=target_label,
                    color="#22C55E",
                    ttl_ms=6500,
                ),
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.TEXT_CALLOUT,
                    x=start_x,
                    y=max(80, start_y - 40),
                    label="Guide",
                    text=summary,
                    color="#38BDF8",
                    ttl_ms=6500,
                ),
            ]
            return BrainTurnResult(
                overlay_commands=commands,
                input_actions=[],
                summary_text=summary,
                done=True,
                interaction_id=f"mock_int_{self._turn_seq}",
                backend="mock",
            )

        # 6. PC control demo actions (navigate / click / double click / right click / scroll / type / press)
        demo_url = _extract_demo_url(text)
        wants_navigate = bool(
            demo_url
            and any(
                kw in low
                for kw in ("navigate", "go to", "open", "visit", "browse", "load", "browser")
            )
        )
        if (
            wants_navigate
            or any(
                kw in low
                for kw in ("click", "scroll", "type ", "press ", "hotkey", "drag", "hover", "navigate", "go to ")
            )
            or (verdict is not None and verdict.intent == DecisionIntent.PC_CONTROL)
        ):
            actions: list[InputAction] = []
            if wants_navigate and demo_url:
                tx, ty, target_label = 500, 95, "Address Bar"
                actions.extend(
                    [
                        HotkeyAction(keys=["ctrl", "l"], reason=f"Demo focus address bar for {demo_url}"),
                        WaitAction(duration_ms=80, reason="Demo wait for address bar"),
                        TypeTextAction(
                            text=demo_url,
                            press_enter=True,
                            clear_before=True,
                            reason=f"Demo navigate to {demo_url}",
                        ),
                    ]
                )
            elif "double click" in low or "double-click" in low:
                actions.append(DoubleClickAction(x=tx, y=ty, reason=f"Demo: {text}"))
            elif "right click" in low or "right-click" in low:
                actions.append(RightClickAction(x=tx, y=ty, reason=f"Demo: {text}"))
            elif "scroll up" in low:
                actions.append(ScrollAction(x=500, y=500, delta_y=-4, reason="Demo scroll up"))
            elif "scroll" in low:
                actions.append(ScrollAction(x=500, y=500, delta_y=4, reason="Demo scroll down"))
            elif "type " in low:
                typed = text[low.index("type ") + 5 :].strip().strip("\"'")
                actions.append(
                    TypeTextAction(
                        text=typed or "hello jarvis",
                        press_enter="enter" in low,
                        reason=f"Demo type: {typed}",
                    )
                )
            elif "press " in low:
                raw_key = text[low.index("press ") + 6 :].strip()
                keys = _normalize_key_list(raw_key)
                if len(keys) > 1:
                    actions.append(HotkeyAction(keys=keys, reason=f"Demo hotkey: {raw_key}"))
                else:
                    actions.append(KeyPressAction(key=keys[0] if keys else "Return", reason=f"Demo key: {raw_key}"))
            elif "hover" in low:
                actions.append(MoveAction(x=tx, y=ty, reason=f"Demo hover: {target_label}"))
            else:
                actions.append(ClickAction(x=tx, y=ty, button="left", reason=f"Demo click: {target_label}"))

            start_x = max(80, tx - 140)
            start_y = max(80, ty - 90)
            summary = f"Performing action on {target_label}: {text}"
            commands = [
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.ARROW,
                    x=start_x,
                    y=start_y,
                    x2=tx,
                    y2=ty,
                    color="#22C55E",
                    ttl_ms=4000,
                ),
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.CURSOR_RING,
                    x=tx,
                    y=ty,
                    radius=28,
                    label=target_label,
                    color="#22C55E",
                    ttl_ms=4000,
                ),
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.TEXT_CALLOUT,
                    x=500,
                    y=130,
                    label="Acting",
                    text=summary,
                    color="#22C55E",
                    ttl_ms=4500,
                ),
            ]
            call_ids = [f"mock_call_{self._turn_seq}_{i + 1}" for i in range(len(actions))]
            return BrainTurnResult(
                overlay_commands=commands,
                input_actions=actions,
                summary_text=summary,
                done=False,
                interaction_id=f"mock_int_{self._turn_seq}",
                action_call_ids=call_ids,
                backend="mock",
            )

        # 7. General silent on-screen reply
        summary = (
            f"Jarvis (demo): received \"{text}\" on {win_label}. "
            "Try 'explain this screen', 'highlight search bar', 'point to menu', "
            "'click submit', or 'delete temp files'."
        )
        commands = [
            AddAnnotationCommand(
                id=_next_annotation_id("mock"),
                kind=AnnotationKind.TEXT_CALLOUT,
                x=500,
                y=150,
                label="Jarvis Demo",
                text=summary,
                color="#38BDF8",
                ttl_ms=7000,
            ),
            AddAnnotationCommand(
                id=_next_annotation_id("mock"),
                kind=AnnotationKind.CURSOR_RING,
                x=tx,
                y=ty,
                radius=24,
                color="#38BDF8",
                ttl_ms=3500,
            ),
        ]
        return BrainTurnResult(
            overlay_commands=commands,
            input_actions=[],
            summary_text=summary,
            done=True,
            interaction_id=f"mock_int_{self._turn_seq}",
            backend="mock",
        )

    async def submit_action_results(
        self,
        results: Sequence[ActionResult],
        fresh_frame: ScreenFrame | None = None,
        *,
        interaction_id: str | None = None,
        on_partial_overlay: Callable[[OverlayCommand], Awaitable[None] | None] | None = None,
    ) -> BrainTurnResult:
        del fresh_frame
        if any(r.yielded_to_human for r in results):
            summary = "Mouse moved by user — yielded control immediately."
            color = "#F59E0B"
        else:
            dry = any(r.dry_run for r in results)
            ok_count = sum(1 for r in results if r.ok)
            prefix = "Dry-run simulated" if dry else "Completed"
            summary = f"{prefix} {ok_count}/{len(results)} action(s)."
            color = "#22C55E"

        return BrainTurnResult(
            overlay_commands=[
                AddAnnotationCommand(
                    id=_next_annotation_id("mock"),
                    kind=AnnotationKind.TEXT_CALLOUT,
                    x=500,
                    y=140,
                    label="Done",
                    text=summary,
                    color=color,
                    ttl_ms=4500,
                )
            ],
            input_actions=[],
            summary_text=summary,
            done=True,
            interaction_id=interaction_id or f"mock_int_{self._turn_seq}",
            backend="mock",
        )

    async def refine_missed_click(
        self,
        *,
        goal: str,
        prev_norm_x: int,
        prev_norm_y: int,
        zoomed_png: bytes,
        crop_box: dict[str, float],
        active_window: str = "",
    ) -> tuple[int, int] | None:
        del goal, prev_norm_x, prev_norm_y, zoomed_png, crop_box, active_window
        return None


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_action_agent(
    config: JarvisConfig,
    *,
    client: Any | None = None,
) -> ActionAgent:
    """Create the appropriate Stage-2 action agent for ``config.effective_mode``."""
    mode = config.effective_mode
    if mode == "gemini":
        return GeminiActionAgent(config, client=client)
    if mode == "local_vlm":
        return LocalVLMActionAgent(config)
    return MockActionAgent(config)
