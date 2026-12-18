"""Real-time full-duplex Gemini Live Multimodal session for Jarvis.

Implements :class:`GeminiLiveSession` using ``google-genai==3.10.0``
``v1beta`` Live WebSockets (``gemini-live-1`` with automatic fallback to
``gemini-4-live`` and ``gemini-3.8-live``):

- Streams 16 kHz mono PCM mic audio continuously *while awake*.
- Streams **change-gated** screen frames (rate-limited to ``config.live_video_fps``,
  sending ONLY on ``force=True``, active-window change, or ``diff_score >= threshold``)
  to eliminate static-frame token waste.
- Enables ``context_window_compression`` (``SlidingWindow``) so long sessions stay
  fast and inexpensive.
- **100% silent**: sets ``response_modalities=["AUDIO"]`` (required by Gemini Live
  multimodal models) + ``output_audio_transcription`` + ``input_audio_transcription``,
  **discards all incoming audio PCM bytes**, and surfaces visual captions and
  ``NON_BLOCKING`` tool calls via typed :data:`LiveSessionEvent` objects.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any, Literal, Union

from google import genai
from google.genai import types as genai_types
from pydantic import Field

from jarvis.brain.action_agent import (
    CLOSE_APP_TOOL,
    CLOSE_APP_TOOL_NAME,
    DEFAULT_ASSISTANT_NAME,
    DESKTOP_ACTION_SEQUENCE_TOOL,
    DESKTOP_SEQUENCE_TOOL_NAME,
    OPEN_APP_TOOL,
    OPEN_APP_TOOL_NAME,
    OVERLAY_TOOL_DEFINITIONS,
    OVERLAY_TOOL_NAMES,
    translate_computer_use_call,
    translate_desktop_action_sequence,
    translate_overlay_tool_call,
)
from jarvis.config import JarvisConfig
from jarvis.desktop.safety import (
    is_dangerous_hotkey,
    is_dangerous_text,
    validate_safe_http_url,
)
from jarvis.protocol import (
    CloseAppAction,
    HotkeyAction,
    InputAction,
    LaunchAppAction,
    OverlayCommand,
    ProtocolModel,
    ScreenFrame,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exceptions & Constants
# ---------------------------------------------------------------------------

DELEGATE_DEEP_TOOL_NAME = "delegate_deep_task"
CLICK_ELEMENT_TOOL_NAME = "click_element"
DEFAULT_LIVE_MODEL = "gemini-live-1"
DEFAULT_LIVE_FALLBACK_MODELS: tuple[str, ...] = ("gemini-4-live", "gemini-3.8-live")


class LiveUnsupportedError(RuntimeError):
    """Raised when no Gemini Live multimodal model could be connected."""


# ---------------------------------------------------------------------------
# Typed Live Session Events
# ---------------------------------------------------------------------------


class InputTranscriptEvent(ProtocolModel):
    type: Literal["input_transcript"] = "input_transcript"
    text: str
    is_final: bool = False
    timestamp: float = Field(default_factory=time.time)


class OutputCaptionEvent(ProtocolModel):
    type: Literal["output_caption"] = "output_caption"
    text: str
    is_final: bool = False
    timestamp: float = Field(default_factory=time.time)


class ToolCallEvent(ProtocolModel):
    type: Literal["tool_call"] = "tool_call"
    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    overlay_commands: list[OverlayCommand] = Field(default_factory=list)
    input_actions: list[InputAction] = Field(default_factory=list)
    is_delegate_deep: bool = False
    delegate_goal: str = ""
    is_destructive: bool = False
    app_to_open: str | None = None
    app_new_window: bool = False
    app_to_close: str | None = None
    click_element_description: str | None = None
    click_element_button: str = "left"
    click_element_clicks: int = 1
    summary: str = ""
    done: bool = False
    timestamp: float = Field(default_factory=time.time)


class ToolCancelEvent(ProtocolModel):
    type: Literal["tool_cancel"] = "tool_cancel"
    call_ids: list[str] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)


class TurnCompleteEvent(ProtocolModel):
    type: Literal["turn_complete"] = "turn_complete"
    timestamp: float = Field(default_factory=time.time)


class InterruptedEvent(ProtocolModel):
    type: Literal["interrupted"] = "interrupted"
    timestamp: float = Field(default_factory=time.time)


LiveSessionEvent = Union[
    InputTranscriptEvent,
    OutputCaptionEvent,
    ToolCallEvent,
    ToolCancelEvent,
    TurnCompleteEvent,
    InterruptedEvent,
]

# ---------------------------------------------------------------------------
# Live System Prompt & NON_BLOCKING Tool Declarations
# ---------------------------------------------------------------------------

_DESTRUCTIVE_TEXT_RE = re.compile(
    r"(?:\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\b|\b(?:delete|remove|erase|wipe|shred|format|purge|destroy|drop\s+table|empty\s+trash|uninstall|permanently)\b|\b(?:send\s+(?:this\s+|the\s+)?(?:email|mail|message|reply|dm|post|tweet)|submit\s+(?:payment|order)|purchase|buy\s+now|checkout|transfer\s+money|wire\s+funds)\b|\b(?:change\s+password|reset\s+password|revoke\s+(?:key|token|access)|chmod\s+777|kill\s+-9|dd\s+if=)\b)",
    re.IGNORECASE,
)


def build_live_system_prompt(assistant_name: str = DEFAULT_ASSISTANT_NAME) -> str:
    """System instruction for full-duplex silent visual Gemini Live Jarvis."""
    name = (assistant_name or DEFAULT_ASSISTANT_NAME).strip() or DEFAULT_ASSISTANT_NAME
    return f"""\
You are {name}, a real-time visual desktop assistant on Omarchy / Hyprland Linux (Wayland).
Your spoken output is muted and rendered ONLY as a short on-screen caption above a glowing orb.

CRITICAL RULES:
1. Keep every spoken/caption reply ultra-brief (at most 1 short sentence, ~5-15 words).
2. Always prefer `open_app`, `close_app`, and exact Omarchy / Hyprland hotkeys over typing in a terminal or clicking tiny top-bar icons:
   - **NEVER open GUI applications (browser, Chrome, Chromium, Firefox, Spotify, Discord, Files, etc.) by typing commands into a terminal!** Always call `open_app(app_name="...")` or include `{{"action": "open_app", "app_name": "..."}}` in `desktop_action_sequence` (or `super+space` Omarchy launcher only when searching visually).
   - **Use `close_app(app_name="...")`** to close a single named app cleanly (NEVER press `Alt+F4`!).
   - **When opening a browser and navigating to a website**, pass `url` directly to `open_app(app_name="browser", url="https://...")` for a single step, OR for **multi-step deterministic commands** (e.g. close one app AND open a browser/URL, or open a new tab AND search) prefer **ONE single `desktop_action_sequence`** containing all deterministic steps in order.
   - **NEVER duplicate or re-wrap tool calls**: do NOT emit separate standalone `close_app`/`open_app` calls AND then also emit a `desktop_action_sequence` repeating those same steps. Wait for pending tool results and the fresh screen update, and emit ONLY the *remaining* next step (if a tool response includes `already_executed: true`, treat that step as done and move on).
   - `super+1`..`super+9`: switch directly to workspace 1..9 (NEVER click workspace dots on the bar).
   - `super+return`: open a new terminal.
   - `ctrl+t`: new browser tab; `ctrl+l`: address bar; `ctrl+w`: close tab.
3. All coordinates use a normalized 0..1000 grid matching the live video frame.
4. **Dual-Brain routing — ACT DIRECTLY (fast ~300ms) for keyboardable tasks, NEVER over-delegate**:
   - Act directly whenever the focused app accepts direct keyboard input:
     - **Calculator**: call `type_text("45*12", press_enter=True)` directly — **NEVER** click calculator buttons or delegate math!
     - **Terminal**: call `type_text` / `hotkey` directly.
     - **Browser URL/search**: call `desktop_action_sequence` (`ctrl+l` + `type_text(..., press_enter=True)` or `open_url`).
     - **Editor / Chat text entry**: call `type_text` directly.
     - **Popups / dialogs**: try `desktop_action_sequence` with `key_press("escape")` first.
     - Scrolling, hotkeys, `open_app`, quick overlay answers (`overlay_write_text`), and batched deterministic sequences (`desktop_action_sequence` with `done=true`).
   - For **clicking specific small UI elements** (popup `×`/Close, icons, menu items, links, form fields) when keyboard shortcuts cannot do it: **PREFER `click_element(description=...)`** (uses exact AT-SPI/CDP coordinates or sharp 1280x720 precision click + zoomed crosshair retry) instead of guessing raw `click(x, y)` on a downscaled video frame!
   - Use direct `move` / `click` / `drag` only when coordinates are unmistakably large and clear.
5. For visual coaching or silent on-screen explanations, call `overlay_write_text`, `overlay_highlight_box`, `overlay_draw_arrow`, `overlay_draw_circle`, or `overlay_clear`.
6. Reserve `delegate_deep_task(goal=..., reason=...)` **STRICTLY** for tasks that genuinely cannot be done via keyboard/typing or a single `click_element` and require complex multi-step visual planning across screens (e.g. multi-page form filling or complex cross-app UI workflows)!
7. Never perform destructive actions (deleting files, sending messages/emails, purchases, credential/system changes) without explicit confirmation.
"""


LIVE_DIRECT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    DESKTOP_ACTION_SEQUENCE_TOOL,
    OPEN_APP_TOOL,
    CLOSE_APP_TOOL,
    {
        "name": CLICK_ELEMENT_TOOL_NAME,
        "description": (
            "Click a specific UI element by description (e.g. 'popup close X button', "
            "'Sign in button', 'Compose', 'search bar'). Resolves exact AT-SPI/CDP "
            "accessibility/DOM coordinates or runs a sharp 1280px precision click with "
            "automatic 2x zoomed crosshair retry."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Clear visual or text description of the target UI element.",
                },
                "button": {
                    "type": "string",
                    "enum": ["left", "right", "middle"],
                },
                "clicks": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 3,
                },
            },
            "required": ["description"],
        },
    },
    {
        "name": "move",
        "description": "Move/hover the mouse cursor to normalized (0..1000) desktop coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                "intent": {"type": "string"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "click",
        "description": (
            "Click at normalized (0..1000) desktop coordinates. Supports left/right/middle "
            "button and single, double (clicks=2 or double=true), or triple clicks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                "button": {"type": "string", "enum": ["left", "right", "middle"]},
                "clicks": {"type": "integer", "minimum": 1, "maximum": 3},
                "double": {"type": "boolean"},
                "intent": {"type": "string"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "drag",
        "description": "Drag the mouse from normalized (x, y) to (end_x, end_y) (0..1000).",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                "end_x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "end_y": {"type": "integer", "minimum": 0, "maximum": 1000},
                "duration_ms": {"type": "integer", "minimum": 0, "maximum": 10000},
                "intent": {"type": "string"},
            },
            "required": ["x", "y", "end_x", "end_y"],
        },
    },
    {
        "name": "type_text",
        "description": "Type text (optionally clicking normalized x,y first to focus).",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                "press_enter": {"type": "boolean"},
                "clear_before": {"type": "boolean"},
                "intent": {"type": "string"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "hotkey",
        "description": "Press a desktop keyboard shortcut (e.g. ['super', '3'] or ['ctrl', 't']).",
        "parameters": {
            "type": "object",
            "properties": {
                "keys": {"type": "array", "items": {"type": "string"}},
                "intent": {"type": "string"},
            },
            "required": ["keys"],
        },
    },
    {
        "name": "scroll",
        "description": "Scroll at normalized (0..1000) coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                "magnitude_in_pixels": {"type": "integer"},
                "delta_x": {"type": "integer"},
                "delta_y": {"type": "integer"},
                "intent": {"type": "string"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": DELEGATE_DEEP_TOOL_NAME,
        "description": (
            "Delegate a complex multi-step visual UI task requiring high-precision "
            "grounding or multi-turn verification to the deep desktop planner."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "Exact user goal for the deep planner."},
                "reason": {"type": "string", "description": "Why deep visual planning is needed."},
            },
            "required": ["goal"],
        },
    },
]


def build_live_function_declarations() -> list[genai_types.FunctionDeclaration]:
    """Return all Live session ``NON_BLOCKING`` ``FunctionDeclaration`` objects."""
    decls: list[genai_types.FunctionDeclaration] = []
    for schema in (*LIVE_DIRECT_TOOL_SCHEMAS, *OVERLAY_TOOL_DEFINITIONS):
        decls.append(
            genai_types.FunctionDeclaration(
                name=schema["name"],
                description=schema["description"],
                parameters_json_schema=schema["parameters"],
                behavior=genai_types.Behavior.NON_BLOCKING,
            )
        )
    return decls


def _normalize_url(raw_url: str) -> str | None:
    """Validate and normalize a Live tool URL via ``validate_safe_http_url``."""
    cleaned = str(raw_url or "").strip()
    if not cleaned:
        return None
    safe = validate_safe_http_url(cleaned)
    if safe is None:
        logger.warning("Blocked unsafe URL in Live tool call: %r", raw_url)
        return None
    return safe


def _is_tool_call_destructive(
    name: str,
    arguments: dict[str, Any],
    input_actions: Sequence[InputAction],
) -> bool:
    if name in OVERLAY_TOOL_NAMES:
        return False
    if bool(arguments.get("destructive", False)):
        return True
    safety = arguments.get("safety_decision")
    if isinstance(safety, dict) and str(safety.get("decision", "")).lower() == "require_confirmation":
        return True

    for act in input_actions:
        if isinstance(act, HotkeyAction):
            is_bad_hk, _ = is_dangerous_hotkey(act.keys)
            if is_bad_hk:
                return True

    raw_keys = arguments.get("keys")
    if isinstance(raw_keys, str) and raw_keys.strip():
        parts = [p.strip() for p in re.split(r"[+,\s]+", raw_keys) if p.strip()]
        if parts and is_dangerous_hotkey(parts)[0]:
            return True
    elif isinstance(raw_keys, (list, tuple)):
        parts = [str(p).strip() for p in raw_keys if str(p).strip()]
        if parts and is_dangerous_hotkey(parts)[0]:
            return True

    texts_to_scan: list[str] = []
    for key in ("text", "summary", "intent", "reason", "goal", "url", "description", "target"):
        val = arguments.get(key)
        if isinstance(val, str) and val.strip():
            texts_to_scan.append(val)
    for act in input_actions:
        if getattr(act, "reason", ""):
            texts_to_scan.append(str(act.reason))
        if getattr(act, "text", ""):
            texts_to_scan.append(str(act.text))
    combined = " ".join(texts_to_scan)
    if not combined:
        return False
    if is_dangerous_text(combined)[0]:
        return True
    return bool(_DESTRUCTIVE_TEXT_RE.search(combined))


def _translate_live_function_call(
    call_id: str,
    name: str,
    arguments: dict[str, Any],
) -> ToolCallEvent:
    args = dict(arguments) if isinstance(arguments, dict) else {}
    overlay_commands: list[OverlayCommand] = []
    input_actions: list[InputAction] = []
    is_delegate_deep = False
    delegate_goal = ""
    app_to_open: str | None = None
    app_new_window = False
    app_to_close: str | None = None
    click_element_description: str | None = None
    click_element_button = "left"
    click_element_clicks = 1
    summary = str(args.get("summary") or args.get("intent") or "").strip()
    done = False

    if name in OVERLAY_TOOL_NAMES:
        cmd = translate_overlay_tool_call(name, args)
        if cmd is not None:
            overlay_commands.append(cmd)
        done = True
    elif name == DELEGATE_DEEP_TOOL_NAME:
        is_delegate_deep = True
        delegate_goal = str(args.get("goal") or "").strip()
        summary = str(args.get("reason") or delegate_goal).strip()
        done = False
    elif name == CLICK_ELEMENT_TOOL_NAME:
        desc = str(args.get("description") or args.get("target") or "").strip()
        raw_btn = str(args.get("button", "left")).strip().lower()
        click_element_button = raw_btn if raw_btn in ("left", "right", "middle") else "left"
        raw_clicks = args.get("clicks", 1)
        try:
            click_element_clicks = max(1, min(3, int(raw_clicks)))
        except (TypeError, ValueError):
            click_element_clicks = 1
        click_element_description = desc or None
        summary = summary or (f"Clicking {desc}" if desc else "Clicking target element")
        done = False
    elif name == OPEN_APP_TOOL_NAME:
        app_name = str(args.get("app_name") or args.get("app") or args.get("name") or "").strip()
        app_new_window = bool(args.get("new_window", False))
        raw_url = str(args.get("url") or "").strip()
        url_blocked = False
        norm_url = ""
        if raw_url:
            validated = _normalize_url(raw_url)
            if validated is None:
                url_blocked = True
                summary = f"Blocked unsafe URL: {raw_url}"
            else:
                norm_url = validated
        if app_name and not url_blocked:
            app_to_open = app_name
            input_actions.append(
                LaunchAppAction(
                    app_name=app_name,
                    new_window=app_new_window,
                    url=norm_url,
                    reason=summary or (f"Open {app_name} ({norm_url})" if norm_url else f"Open {app_name}"),
                )
            )
            summary = summary or (f"Opening {app_name} ({norm_url})" if norm_url else f"Opening {app_name}")
        done = True
    elif name == CLOSE_APP_TOOL_NAME:
        app_name = str(args.get("app_name") or args.get("app") or args.get("name") or "").strip()
        if app_name:
            app_to_close = app_name
            input_actions.append(
                CloseAppAction(
                    app_name=app_name,
                    reason=summary or f"Close {app_name}",
                )
            )
            summary = summary or f"Closing {app_name}"
        done = True
    elif name == DESKTOP_SEQUENCE_TOOL_NAME:
        input_actions, seq_summary, seq_done = translate_desktop_action_sequence(args)
        summary = seq_summary or summary
        done = seq_done
    else:
        call_name = name
        if name == "click":
            raw_clicks = args.get("clicks")
            clicks = int(raw_clicks) if isinstance(raw_clicks, (int, float)) else (2 if bool(args.get("double", False)) else 1)
            raw_btn = str(args.get("button", "left")).strip().lower()
            if clicks >= 3:
                call_name = "triple_click"
            elif clicks == 2:
                call_name = "double_click"
            elif raw_btn == "right":
                call_name = "right_click"
            elif raw_btn == "middle":
                call_name = "middle_click"
        actions, req_conf, conf_reason = translate_computer_use_call(call_name, args)
        input_actions.extend(actions)
        if call_name == "open_web_browser" and actions:
            app_to_open = "browser"
            app_new_window = bool(args.get("new_window", False))
        if req_conf and not summary:
            summary = conf_reason

    is_destructive = _is_tool_call_destructive(name, args, input_actions)

    return ToolCallEvent(
        call_id=call_id,
        name=name,
        arguments=args,
        overlay_commands=overlay_commands,
        input_actions=input_actions,
        is_delegate_deep=is_delegate_deep,
        delegate_goal=delegate_goal,
        is_destructive=is_destructive,
        app_to_open=app_to_open,
        app_new_window=app_new_window,
        app_to_close=app_to_close,
        click_element_description=click_element_description,
        click_element_button=click_element_button,
        click_element_clicks=click_element_clicks,
        summary=summary,
        done=done,
    )


def _is_live_config_rejected_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "1007" in msg or (
        "invalid" in msg
        and any(
            tok in msg
            for tok in (
                "compression",
                "realtime_input",
                "automatic_activity",
                "behavior",
                "non_blocking",
            )
        )
    )


def _window_signature(frame: ScreenFrame) -> tuple[str, str, int | None] | None:
    win = frame.active_window
    if win is None:
        return None
    return (win.title, win.window_class, win.workspace_id)


# ---------------------------------------------------------------------------
# GeminiLiveSession
# ---------------------------------------------------------------------------


class GeminiLiveSession:
    """Single persistent full-duplex v1beta Gemini Live multimodal session.

    Streams mic PCM + change-gated screen frames, discards all incoming audio PCM
    bytes (100% silent), and emits typed :data:`LiveSessionEvent` events.
    """

    def __init__(
        self,
        config: JarvisConfig,
        *,
        client: Any | None = None,
        fallback_models: Sequence[str] = DEFAULT_LIVE_FALLBACK_MODELS,
        video_diff_threshold: float | None = None,
        connect_timeout_s: float = 12.0,
        on_event: Callable[[LiveSessionEvent], Awaitable[None] | None] | None = None,
    ) -> None:
        self.config = config
        self._assistant_name = (
            str(getattr(config, "assistant_name", DEFAULT_ASSISTANT_NAME) or DEFAULT_ASSISTANT_NAME).strip()
            or DEFAULT_ASSISTANT_NAME
        )
        self.client = (
            client
            if client is not None
            else genai.Client(
                api_key=config.gemini_api_key,
                http_options={"api_version": "v1beta"},
            )
        )
        self._fallback_models = tuple(fallback_models)
        self._video_diff_threshold = (
            float(video_diff_threshold)
            if video_diff_threshold is not None
            else float(config.frame_diff_threshold)
        )
        self._connect_timeout_s = connect_timeout_s
        self._on_event = on_event

        self._session_cm: Any | None = None
        self._session: Any | None = None
        self._active_model: str | None = None
        self._stop_event = asyncio.Event()
        self._recv_task: asyncio.Task[None] | None = None
        self._event_queue: asyncio.Queue[LiveSessionEvent | None] = asyncio.Queue()

        self._running = False
        self._audio_sent_since_flush = False
        self._frames_sent = 0
        self._frames_skipped = 0
        self._audio_bytes_discarded = 0
        self._last_frame_sent_at: float = 0.0
        self._last_window_sig: tuple[str, str, int | None] | None = None
        self._last_error: Exception | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def active_model(self) -> str | None:
        return self._active_model

    @property
    def last_error(self) -> Exception | None:
        return self._last_error

    @property
    def frames_sent(self) -> int:
        return self._frames_sent

    @property
    def frames_skipped(self) -> int:
        return self._frames_skipped

    @property
    def audio_bytes_discarded(self) -> int:
        return self._audio_bytes_discarded

    def _candidate_models(self) -> list[str]:
        primary = (
            str(getattr(self.config, "live_multimodal_model", DEFAULT_LIVE_MODEL) or DEFAULT_LIVE_MODEL).strip()
            or DEFAULT_LIVE_MODEL
        )
        models = [primary]
        for fb in self._fallback_models:
            if fb and fb not in models:
                models.append(fb)
        return models

    def _build_live_config(
        self,
        *,
        include_compression: bool = True,
        include_realtime_vad: bool = True,
        include_non_blocking: bool = True,
    ) -> genai_types.LiveConnectConfig:
        decls = build_live_function_declarations()
        if not include_non_blocking:
            decls = [
                genai_types.FunctionDeclaration(
                    name=d.name,
                    description=d.description,
                    parameters_json_schema=d.parameters_json_schema,
                )
                for d in decls
            ]

        kwargs: dict[str, Any] = {
            "response_modalities": ["AUDIO"],
            "system_instruction": build_live_system_prompt(self._assistant_name),
            "input_audio_transcription": genai_types.AudioTranscriptionConfig(),
            "output_audio_transcription": genai_types.AudioTranscriptionConfig(),
            "tools": [genai_types.Tool(function_declarations=decls)],
        }
        if include_realtime_vad:
            kwargs["realtime_input_config"] = genai_types.RealtimeInputConfig(
                automatic_activity_detection=genai_types.AutomaticActivityDetection(
                    start_of_speech_sensitivity=genai_types.StartSensitivity.START_SENSITIVITY_HIGH,
                    end_of_speech_sensitivity=genai_types.EndSensitivity.END_SENSITIVITY_HIGH,
                    prefix_padding_ms=100,
                    silence_duration_ms=350,
                )
            )
        if include_compression:
            kwargs["context_window_compression"] = genai_types.ContextWindowCompressionConfig(
                sliding_window=genai_types.SlidingWindow(),
            )
        return genai_types.LiveConnectConfig(**kwargs)

    async def start(self) -> None:
        """Connect to the first available Gemini Live multimodal model."""
        if self._running:
            return

        self._stop_event = asyncio.Event()
        self._event_queue = asyncio.Queue()
        self._audio_sent_since_flush = False
        self._frames_sent = 0
        self._frames_skipped = 0
        self._audio_bytes_discarded = 0
        self._last_frame_sent_at = 0.0
        self._last_window_sig = None
        self._last_error = None

        errors: list[str] = []
        for model in self._candidate_models():
            configs_to_try = [
                self._build_live_config(
                    include_compression=True,
                    include_realtime_vad=True,
                    include_non_blocking=True,
                ),
            ]
            idx = 0
            while idx < len(configs_to_try):
                live_cfg = configs_to_try[idx]
                idx += 1
                cm = self.client.aio.live.connect(model=model, config=live_cfg)
                try:
                    session = await asyncio.wait_for(
                        cm.__aenter__(),
                        timeout=self._connect_timeout_s,
                    )
                except Exception as exc:
                    errors.append(f"{model}: {exc}")
                    logger.warning("Gemini Live connect failed for %s: %s", model, exc)
                    if idx == 1 and _is_live_config_rejected_error(exc):
                        # Retry same model with minimal LiveConnectConfig before trying fallback model
                        configs_to_try.append(
                            self._build_live_config(
                                include_compression=False,
                                include_realtime_vad=False,
                                include_non_blocking=False,
                            )
                        )
                        continue
                    break

                self._session_cm = cm
                self._session = session
                self._active_model = model
                self._running = True
                self._recv_task = asyncio.create_task(
                    self._receiver_loop(),
                    name=f"jarvis-live-{model}",
                )
                logger.info("GeminiLiveSession connected (model=%s)", model)
                return

        raise LiveUnsupportedError(
            "Unable to open Gemini Live multimodal session: " + "; ".join(errors)
        )

    async def stop(self) -> None:
        """Close the Live session and cancel receiver tasks cleanly with zero leaks."""
        self._stop_event.set()
        self._running = False

        recv_task = self._recv_task
        self._recv_task = None
        if recv_task is not None:
            if not recv_task.done():
                recv_task.cancel()
            await asyncio.gather(recv_task, return_exceptions=True)

        cm = self._session_cm
        self._session_cm = None
        self._session = None
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception as exc:
                logger.debug("Ignoring Live session close error: %s", exc)

        self._event_queue.put_nowait(None)

    async def __aenter__(self) -> GeminiLiveSession:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()

    async def send_audio_pcm(self, pcm16_bytes: bytes) -> None:
        """Stream a raw 16 kHz mono s16le PCM chunk into the Live WebSocket."""
        if not self._running or self._session is None or not pcm16_bytes:
            return
        await self._session.send_realtime_input(
            audio=genai_types.Blob(
                data=pcm16_bytes,
                mime_type="audio/pcm;rate=16000",
            )
        )
        self._audio_sent_since_flush = True

    async def flush_audio(self) -> None:
        """Signal end-of-speech audio stream flush (coalesced when no audio sent)."""
        if not self._running or self._session is None or not self._audio_sent_since_flush:
            return
        self._audio_sent_since_flush = False
        await self._session.send_realtime_input(audio_stream_end=True)

    async def send_text(self, text: str) -> None:
        """Send an explicit typed user prompt into the active Live session."""
        cleaned = (text or "").strip()
        if not self._running or self._session is None or not cleaned:
            return
        if hasattr(self._session, "send_client_content"):
            await self._session.send_client_content(
                turns=genai_types.Content(
                    role="user",
                    parts=[genai_types.Part.from_text(text=cleaned)],
                ),
                turn_complete=True,
            )
        else:
            await self._session.send_realtime_input(text=cleaned)

    async def send_context_note(self, text: str) -> None:
        """Send a lightweight non-turn-completing context note into the Live session."""
        cleaned = (text or "").strip()
        if not self._running or self._session is None or not cleaned:
            return
        if hasattr(self._session, "send_client_content"):
            await self._session.send_client_content(
                turns=genai_types.Content(
                    role="user",
                    parts=[genai_types.Part.from_text(text=f"[Context] {cleaned}")],
                ),
                turn_complete=False,
            )
        else:
            await self._session.send_realtime_input(text=f"[Context] {cleaned}")

    async def send_screen_frame(
        self,
        frame: ScreenFrame,
        *,
        force: bool = False,
    ) -> bool:
        """Send a change-gated JPEG screen frame to the Live session.

        Returns ``True`` if the frame was transmitted, or ``False`` if skipped by
        rate-limiting or static-frame gating (zero wasted video tokens).
        """
        if not self._running or self._session is None or not frame.jpeg_bytes:
            return False

        now = time.monotonic()
        max_fps = float(getattr(self.config, "live_video_fps", 1.0) or 1.0)
        min_interval = 1.0 / max(0.1, max_fps)
        win_sig = _window_signature(frame)
        window_changed = (
            self._frames_sent > 0
            and win_sig is not None
            and win_sig != self._last_window_sig
        )

        if not force:
            if self._frames_sent > 0 and (now - self._last_frame_sent_at) < min_interval:
                self._frames_skipped += 1
                return False
            if (
                self._frames_sent > 0
                and not window_changed
                and frame.diff_score < self._video_diff_threshold
            ):
                self._frames_skipped += 1
                return False

        mime_type = (
            "image/png"
            if frame.jpeg_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            else "image/jpeg"
        )
        await self._session.send_realtime_input(
            video=genai_types.Blob(
                data=frame.jpeg_bytes,
                mime_type=mime_type,
            )
        )
        self._frames_sent += 1
        self._last_frame_sent_at = now
        self._last_window_sig = win_sig
        return True

    async def send_tool_result(
        self,
        call_id: str,
        name: str,
        response_dict: dict[str, Any],
        *,
        scheduling: str | None = None,
    ) -> None:
        """Return a ``FunctionResponse`` back into the active Live session."""
        if not self._running or self._session is None:
            return
        fr_kwargs: dict[str, Any] = {
            "id": call_id,
            "name": name,
            "response": dict(response_dict),
        }
        if scheduling:
            sched_enum = getattr(genai_types.FunctionResponseScheduling, scheduling.upper(), None)
            if sched_enum is not None:
                fr_kwargs["scheduling"] = sched_enum
        func_resp = genai_types.FunctionResponse(**fr_kwargs)
        await self._session.send_tool_response(function_responses=[func_resp])

    async def next_event(self, timeout: float | None = None) -> LiveSessionEvent | None:
        """Wait for the next :data:`LiveSessionEvent` (returns ``None`` on EOF/timeout)."""
        try:
            if timeout is None:
                return await self._event_queue.get()
            return await asyncio.wait_for(self._event_queue.get(), timeout=timeout)
        except TimeoutError:
            return None

    async def events(self) -> AsyncIterator[LiveSessionEvent]:
        """Async iterator yielding :data:`LiveSessionEvent` items until session stops."""
        while True:
            ev = await self._event_queue.get()
            if ev is None:
                break
            yield ev

    async def _emit(self, event: LiveSessionEvent) -> None:
        self._event_queue.put_nowait(event)
        if self._on_event is not None:
            res = self._on_event(event)
            if asyncio.iscoroutine(res):
                await res

    async def _receiver_loop(self) -> None:
        assert self._session is not None
        try:
            while not self._stop_event.is_set():
                received_any = False
                async for msg in self._session.receive():
                    if self._stop_event.is_set():
                        return
                    received_any = True
                    await self._handle_server_message(msg)
                if not received_any:
                    # Clean EOF from transport / mock iterator
                    break
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if not self._stop_event.is_set():
                self._last_error = exc
                logger.warning("GeminiLiveSession receiver ended with error: %s", exc)
        finally:
            self._running = False
            self._event_queue.put_nowait(None)

    async def _handle_server_message(self, msg: Any) -> None:
        # 1. Tool calls
        tool_call = getattr(msg, "tool_call", None)
        if tool_call is not None:
            function_calls = getattr(tool_call, "function_calls", None) or []
            for idx, fc in enumerate(function_calls):
                call_id = str(getattr(fc, "id", None) or f"live_call_{idx}")
                name = str(getattr(fc, "name", "") or "")
                raw_args = getattr(fc, "args", None)
                args = dict(raw_args) if isinstance(raw_args, dict) else {}
                ev = _translate_live_function_call(call_id, name, args)
                await self._emit(ev)

        # 2. Tool call cancellations (barge-in)
        tool_cancel = getattr(msg, "tool_call_cancellation", None)
        if tool_cancel is not None:
            ids = [str(cid) for cid in (getattr(tool_cancel, "ids", None) or [])]
            if ids:
                await self._emit(ToolCancelEvent(call_ids=ids))

        # 3. Server content: transcripts, captions, audio discard, interrupts, turn completion
        sc = getattr(msg, "server_content", None)
        if sc is None:
            return

        if getattr(sc, "interrupted", False):
            await self._emit(InterruptedEvent())

        interim_in = getattr(sc, "interim_input_transcription", None)
        if interim_in is not None:
            txt = str(getattr(interim_in, "text", "") or "").strip()
            if txt:
                await self._emit(InputTranscriptEvent(text=txt, is_final=False))

        input_tr = getattr(sc, "input_transcription", None)
        if input_tr is not None:
            txt = str(getattr(input_tr, "text", "") or "").strip()
            if txt:
                finished = getattr(input_tr, "finished", None)
                is_final = True if finished is None else bool(finished)
                await self._emit(InputTranscriptEvent(text=txt, is_final=is_final))

        output_tr = getattr(sc, "output_transcription", None)
        if output_tr is not None:
            txt = str(getattr(output_tr, "text", "") or "").strip()
            if txt:
                finished = getattr(output_tr, "finished", None)
                is_final = bool(finished) if finished is not None else False
                await self._emit(OutputCaptionEvent(text=txt, is_final=is_final))

        model_turn = getattr(sc, "model_turn", None)
        if model_turn is not None:
            parts = getattr(model_turn, "parts", None) or []
            for part in parts:
                # 100% SILENT: explicitly discard any incoming audio PCM bytes!
                inline = getattr(part, "inline_data", None)
                if inline is not None:
                    data = getattr(inline, "data", None)
                    if isinstance(data, (bytes, bytearray)):
                        self._audio_bytes_discarded += len(data)
                    continue
                part_text = getattr(part, "text", None)
                if isinstance(part_text, str) and part_text.strip():
                    await self._emit(
                        OutputCaptionEvent(text=part_text.strip(), is_final=False)
                    )

        if getattr(sc, "turn_complete", False):
            await self._emit(TurnCompleteEvent())
