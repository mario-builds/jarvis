"""Frozen shared Pydantic v2 protocol contracts for Jarvis.

All four parallel subsystems (``overlay``, ``desktop``, ``audio``, ``brain``)
and the orchestrator ``runtime`` communicate exclusively through the types
defined in this module.

Coordinate convention:
- Spatial coordinates for annotations and input actions use a normalized
  ``0..1000`` grid relative to the active monitor (matching Gemini Computer Use).
- ``MonitorInfo``, ``ActiveWindowInfo``, and ``ScreenFrame.cursor_x/y`` use
  physical/logical monitor pixels reported by Hyprland.
"""

from __future__ import annotations

import base64
import time
from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_serializer,
    field_validator,
)

# ---------------------------------------------------------------------------
# Base frozen model
# ---------------------------------------------------------------------------


class ProtocolModel(BaseModel):
    """Immutable strict Pydantic v2 base for all protocol messages."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AssistantState(str, Enum):
    STANDBY = "standby"
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    ACTING = "acting"
    PAUSED = "paused"
    CONFIRMING = "confirming"
    ERROR = "error"


OverlayState = AssistantState


class AnnotationKind(str, Enum):
    TEXT_CALLOUT = "text_callout"
    BOX = "box"
    CIRCLE = "circle"
    ARROW = "arrow"
    CURSOR_RING = "cursor_ring"


class DecisionIntent(str, Enum):
    IGNORE = "ignore"
    OVERLAY_ANSWER = "overlay_answer"
    PC_CONTROL = "pc_control"
    COACH_ANNOTATE = "coach_annotate"
    STOP_CANCEL = "stop_cancel"


class RiskLevel(str, Enum):
    SAFE = "safe"
    CAUTION = "caution"
    DESTRUCTIVE = "destructive"


class RouteTier(str, Enum):
    FAST = "fast"
    DEEP = "deep"


# ---------------------------------------------------------------------------
# Overlay IPC: Host -> Overlay commands (JSON-lines wire format)
# ---------------------------------------------------------------------------


class SetStateCommand(ProtocolModel):
    type: Literal["set_state"] = "set_state"
    state: AssistantState
    glow_color: str = "#38BDF8"
    glow_intensity: float = Field(default=0.7, ge=0.0, le=1.0)
    status_text: str = ""


class SetTranscriptCommand(ProtocolModel):
    type: Literal["set_transcript"] = "set_transcript"
    text: str = ""
    is_final: bool = False
    assistant_status: str = ""


class AddAnnotationCommand(ProtocolModel):
    type: Literal["add_annotation"] = "add_annotation"
    id: str
    kind: AnnotationKind
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    width: int | None = Field(default=None, ge=0, le=1000)
    height: int | None = Field(default=None, ge=0, le=1000)
    x2: int | None = Field(default=None, ge=0, le=1000)
    y2: int | None = Field(default=None, ge=0, le=1000)
    radius: int | None = Field(default=None, ge=0, le=1000)
    label: str = ""
    text: str = ""
    color: str = "#38BDF8"
    ttl_ms: int = Field(default=5000, ge=0)


class ClearAnnotationsCommand(ProtocolModel):
    type: Literal["clear_annotations"] = "clear_annotations"
    ids: list[str] | None = None


class ShowConfirmCommand(ProtocolModel):
    type: Literal["show_confirm"] = "show_confirm"
    action_id: str
    summary: str
    risk_reason: str = ""


class HideConfirmCommand(ProtocolModel):
    type: Literal["hide_confirm"] = "hide_confirm"
    action_id: str | None = None


class QuitCommand(ProtocolModel):
    type: Literal["quit"] = "quit"


OverlayCommand = Annotated[
    Union[
        SetStateCommand,
        SetTranscriptCommand,
        AddAnnotationCommand,
        ClearAnnotationsCommand,
        ShowConfirmCommand,
        HideConfirmCommand,
        QuitCommand,
    ],
    Field(discriminator="type"),
]

OVERLAY_COMMAND_ADAPTER: TypeAdapter[OverlayCommand] = TypeAdapter(OverlayCommand)


# ---------------------------------------------------------------------------
# Overlay IPC: Overlay -> Host events (JSON-lines wire format)
# ---------------------------------------------------------------------------


class StopClickedEvent(ProtocolModel):
    type: Literal["stop_clicked"] = "stop_clicked"
    timestamp: float = Field(default_factory=time.time)


class PauseToggledEvent(ProtocolModel):
    type: Literal["pause_toggled"] = "pause_toggled"
    paused: bool
    timestamp: float = Field(default_factory=time.time)


class PromptSubmittedEvent(ProtocolModel):
    type: Literal["prompt_submitted"] = "prompt_submitted"
    text: str
    timestamp: float = Field(default_factory=time.time)


class ConfirmResponseEvent(ProtocolModel):
    type: Literal["confirm_response"] = "confirm_response"
    action_id: str
    approved: bool
    timestamp: float = Field(default_factory=time.time)


class OverlayReadyEvent(ProtocolModel):
    type: Literal["overlay_ready"] = "overlay_ready"
    width: int = 0
    height: int = 0
    timestamp: float = Field(default_factory=time.time)


OverlayEvent = Annotated[
    Union[
        StopClickedEvent,
        PauseToggledEvent,
        PromptSubmittedEvent,
        ConfirmResponseEvent,
        OverlayReadyEvent,
    ],
    Field(discriminator="type"),
]

OVERLAY_EVENT_ADAPTER: TypeAdapter[OverlayEvent] = TypeAdapter(OverlayEvent)


def encode_overlay_command(command: OverlayCommand) -> str:
    """Serialize a Host -> Overlay command to a single JSON line (no trailing newline)."""
    return OVERLAY_COMMAND_ADAPTER.dump_json(command).decode("utf-8")


def decode_overlay_command(raw: str | bytes) -> OverlayCommand:
    """Deserialize a single JSON line into a typed Host -> Overlay command."""
    return OVERLAY_COMMAND_ADAPTER.validate_json(raw)


def encode_overlay_event(event: OverlayEvent) -> str:
    """Serialize an Overlay -> Host event to a single JSON line (no trailing newline)."""
    return OVERLAY_EVENT_ADAPTER.dump_json(event).decode("utf-8")


def decode_overlay_event(raw: str | bytes) -> OverlayEvent:
    """Deserialize a single JSON line into a typed Overlay -> Host event."""
    return OVERLAY_EVENT_ADAPTER.validate_json(raw)


# ---------------------------------------------------------------------------
# Screen & Input models
# ---------------------------------------------------------------------------


class MonitorInfo(ProtocolModel):
    name: str
    x: int = 0
    y: int = 0
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    scale: float = Field(default=1.0, gt=0.0)
    focused: bool = True
    reserved_top: int = Field(default=0, ge=0)
    reserved_bottom: int = Field(default=0, ge=0)
    reserved_left: int = Field(default=0, ge=0)
    reserved_right: int = Field(default=0, ge=0)


class ActiveWindowInfo(ProtocolModel):
    title: str = ""
    window_class: str = ""
    pid: int | None = None
    address: str = ""
    workspace_id: int | None = None
    x: int = 0
    y: int = 0
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)


class ScreenFrame(ProtocolModel):
    timestamp: float
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    jpeg_bytes: bytes
    active_window: ActiveWindowInfo | None = None
    cursor_x: int = 0
    cursor_y: int = 0
    diff_score: float = Field(default=0.0, ge=0.0, le=1.0)
    monitor: MonitorInfo | None = None

    @field_validator("jpeg_bytes", mode="before")
    @classmethod
    def _decode_jpeg_bytes(cls, value: object) -> object:
        if isinstance(value, str):
            return base64.b64decode(value.encode("ascii"))
        if isinstance(value, bytearray):
            return bytes(value)
        return value

    @field_serializer("jpeg_bytes", when_used="json")
    def _encode_jpeg_bytes(self, value: bytes) -> str:
        return base64.b64encode(value).decode("ascii")


class MoveAction(ProtocolModel):
    type: Literal["move"] = "move"
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    reason: str = ""


class ClickAction(ProtocolModel):
    type: Literal["click"] = "click"
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    button: Literal["left", "right", "middle"] = "left"
    reason: str = ""


class DoubleClickAction(ProtocolModel):
    type: Literal["double_click"] = "double_click"
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    reason: str = ""


class RightClickAction(ProtocolModel):
    type: Literal["right_click"] = "right_click"
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    reason: str = ""


class DragAction(ProtocolModel):
    type: Literal["drag"] = "drag"
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    end_x: int = Field(ge=0, le=1000)
    end_y: int = Field(ge=0, le=1000)
    duration_ms: int = Field(default=250, ge=0, le=10000)
    reason: str = ""


class ScrollAction(ProtocolModel):
    """Scroll at normalized (x, y). Positive delta_y scrolls down; negative scrolls up."""

    type: Literal["scroll"] = "scroll"
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    delta_x: int = 0
    delta_y: int = 0
    reason: str = ""


class TypeTextAction(ProtocolModel):
    type: Literal["type_text"] = "type_text"
    text: str
    press_enter: bool = False
    clear_before: bool = False
    reason: str = ""


class HotkeyAction(ProtocolModel):
    type: Literal["hotkey"] = "hotkey"
    keys: list[str] = Field(min_length=1)
    reason: str = ""


class KeyPressAction(ProtocolModel):
    type: Literal["key_press"] = "key_press"
    key: str = Field(min_length=1)
    reason: str = ""


class WaitAction(ProtocolModel):
    type: Literal["wait"] = "wait"
    duration_ms: int = Field(default=500, ge=0, le=30000)
    reason: str = ""


class LaunchAppAction(ProtocolModel):
    type: Literal["launch_app"] = "launch_app"
    app_name: str = Field(min_length=1)
    new_window: bool = False
    url: str = ""
    reason: str = ""


class CloseAppAction(ProtocolModel):
    type: Literal["close_app"] = "close_app"
    app_name: str = Field(min_length=1)
    reason: str = ""


InputAction = Annotated[
    Union[
        MoveAction,
        ClickAction,
        DoubleClickAction,
        RightClickAction,
        DragAction,
        ScrollAction,
        TypeTextAction,
        HotkeyAction,
        KeyPressAction,
        WaitAction,
        LaunchAppAction,
        CloseAppAction,
    ],
    Field(discriminator="type"),
]

INPUT_ACTION_ADAPTER: TypeAdapter[InputAction] = TypeAdapter(InputAction)


class ActionResult(ProtocolModel):
    action: InputAction
    ok: bool
    dry_run: bool = False
    yielded_to_human: bool = False
    error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    call_id: str | None = None


# ---------------------------------------------------------------------------
# Audio & STT models
# ---------------------------------------------------------------------------


class TranscriptChunk(ProtocolModel):
    text: str
    is_final: bool
    timestamp: float = Field(default_factory=time.time)
    backend: str = "mock"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class VoiceActivityEvent(ProtocolModel):
    speaking: bool
    rms: float = Field(ge=0.0)
    timestamp: float = Field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Decision & Brain models
# ---------------------------------------------------------------------------


class DecisionVerdict(ProtocolModel):
    should_act: bool
    intent: DecisionIntent
    risk_level: RiskLevel = RiskLevel.SAFE
    needs_confirmation: bool = False
    route_tier: RouteTier = RouteTier.FAST
    scores: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = Field(default=0.0, ge=0.0)


class OverlayPlanItem(ProtocolModel):
    kind: AnnotationKind
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    width: int | None = Field(default=None, ge=0, le=1000)
    height: int | None = Field(default=None, ge=0, le=1000)
    x2: int | None = Field(default=None, ge=0, le=1000)
    y2: int | None = Field(default=None, ge=0, le=1000)
    radius: int | None = Field(default=None, ge=0, le=1000)
    label: str = ""
    text: str = ""
    color: str = "#38BDF8"
    ttl_ms: int = Field(default=5000, ge=0)

    def to_command(self, annotation_id: str) -> AddAnnotationCommand:
        return AddAnnotationCommand(
            id=annotation_id,
            kind=self.kind,
            x=self.x,
            y=self.y,
            width=self.width,
            height=self.height,
            x2=self.x2,
            y2=self.y2,
            radius=self.radius,
            label=self.label,
            text=self.text,
            color=self.color,
            ttl_ms=self.ttl_ms,
        )


class BrainTurnResult(ProtocolModel):
    overlay_commands: list[OverlayCommand] = Field(default_factory=list)
    input_actions: list[InputAction] = Field(default_factory=list)
    summary_text: str = ""
    requires_confirmation: bool = False
    confirmation_reason: str = ""
    done: bool = True
    interaction_id: str | None = None
    action_call_ids: list[str] = Field(default_factory=list)
    backend: str = "gemini"
