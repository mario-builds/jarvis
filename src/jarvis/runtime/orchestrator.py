"""Async real-time orchestrator wiring overlay, screen, input, audio/STT, and brain."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import io
import logging
import math
import time
import uuid
from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np
from google import genai
from PIL import Image

from jarvis.audio import (
    AdaptiveVAD,
    GeminiLiveSTT,
    MicStream,
    OpenWakeWordDetector,
    PCMStream,
    StreamingSTT,
    TranscriptWakeMatcher,
    WakeWordEvent,
    classify_gemini_api_error,
    create_stt_backend,
    create_wake_detector,
)
from jarvis.brain import (
    ActionAgent,
    DecisionGate,
    GeminiDecisionGate,
    GeminiLiveSession,
    HeuristicDecisionGate,
    InputTranscriptEvent,
    InterruptedEvent,
    LiveSessionEvent,
    LiveUnsupportedError,
    LocalGUIGrounder,
    OutputCaptionEvent,
    ToolCallEvent,
    ToolCancelEvent,
    TurnCompleteEvent,
    create_action_agent,
    create_decision_gate,
)
from jarvis.config import JarvisConfig
from jarvis.desktop import (
    AppLauncher,
    DesktopInputDriver,
    DesktopSemanticHelper,
    HumanYieldInfo,
    HyprlandEvent,
    HyprlandEventListener,
    HyprlandIPC,
    LocalReflexRouter,
    ScreenReader,
    UIElement,
    classify_active_window,
    compute_frame_diff,
    detect_click_miss,
    format_elements_context,
    is_dangerous_hotkey,
    is_dangerous_text,
    is_popup_dismiss_request,
    make_active_window_crop,
    make_zoomed_crosshair_crop,
    match_ui_element,
    validate_safe_http_url,
)
from jarvis.overlay import BaseOverlayClient, create_overlay_client
from jarvis.protocol import (
    ActionResult,
    ActiveWindowInfo,
    AddAnnotationCommand,
    AnnotationKind,
    AssistantState,
    BrainTurnResult,
    ClickAction,
    CloseAppAction,
    ConfirmResponseEvent,
    DecisionIntent,
    DecisionVerdict,
    DoubleClickAction,
    DragAction,
    HotkeyAction,
    InputAction,
    KeyPressAction,
    LaunchAppAction,
    MoveAction,
    OverlayEvent,
    OverlayReadyEvent,
    PauseToggledEvent,
    PromptSubmittedEvent,
    RightClickAction,
    RouteTier,
    ScreenFrame,
    ScrollAction,
    StopClickedEvent,
    TranscriptChunk,
    TypeTextAction,
    WaitAction,
)

logger = logging.getLogger(__name__)

_POINTER_ACTION_TYPES = (
    MoveAction,
    ClickAction,
    DoubleClickAction,
    RightClickAction,
    DragAction,
    ScrollAction,
)

_FAST_STOP_PHRASES = frozenset(
    {
        "stop",
        "cancel",
        "abort",
        "halt",
        "stop now",
        "stop jarvis",
        "stop jarvis",
        "never mind",
        "nevermind",
    }
)

_FOCUS_SWITCH_HOTKEYS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"ctrl", "t"}),
        frozenset({"ctrl", "l"}),
        frozenset({"ctrl", "n"}),
        frozenset({"ctrl", "k"}),
        frozenset({"alt", "d"}),
        frozenset({"ctrl", "shift", "t"}),
    }
)

_NEW_TAB_HOTKEYS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"ctrl", "t"}),
        frozenset({"ctrl", "n"}),
    }
)

_LIVE_TOOL_DEDUP_WINDOW_S: float = 15.0
_LIVE_SAME_FIELD_TYPE_DEDUP_S: float = 5.0
_MIN_REFINED_CLICK_DISPLACEMENT: float = 10.0

_BROWSER_APP_ALIASES: frozenset[str] = frozenset(
    {
        "browser",
        "web browser",
        "chrome",
        "google chrome",
        "google-chrome",
        "chromium",
        "brave",
        "firefox",
        "edge",
        "microsoft edge",
        "vivaldi",
        "zen",
        "librewolf",
    }
)


def _frame_l1_diff(
    frame_a: ScreenFrame | None,
    frame_b: ScreenFrame | None,
) -> float:
    """Compute fast (<1ms) normalized L1 pixel difference between two frames."""
    if frame_a is None or frame_b is None:
        return 1.0
    if not frame_a.jpeg_bytes or not frame_b.jpeg_bytes:
        return 1.0
    if frame_a.jpeg_bytes == frame_b.jpeg_bytes:
        return 0.0
    try:
        with Image.open(io.BytesIO(frame_a.jpeg_bytes)) as img_a:
            arr_a = np.asarray(
                img_a.convert("RGB").resize((160, 90), Image.Resampling.BILINEAR),
                dtype=np.int16,
            )
        with Image.open(io.BytesIO(frame_b.jpeg_bytes)) as img_b:
            arr_b = np.asarray(
                img_b.convert("RGB").resize((160, 90), Image.Resampling.BILINEAR),
                dtype=np.int16,
            )
        return compute_frame_diff(arr_a, arr_b)
    except Exception:
        return 1.0


def _is_url_navigation_actions(actions: list[InputAction]) -> bool:
    """Return True if ``actions`` launches a browser URL or submits a URL/domain navigation."""
    for act in actions:
        if isinstance(act, LaunchAppAction) and bool((act.url or "").strip()):
            return True
        if isinstance(act, TypeTextAction) and act.press_enter:
            txt = act.text.strip().lower()
            if not txt or " " in txt:
                continue
            if txt.startswith(("http://", "https://", "www.")):
                return True
            if "." in txt and any(
                txt.endswith(tld) or f"{tld}/" in txt
                for tld in (".com", ".org", ".net", ".io", ".dev", ".app", ".gov", ".edu", ".ai")
            ):
                return True
    return False


def _normalized_hotkey_set(action: HotkeyAction) -> frozenset[str]:
    norm: set[str] = set()
    for raw in action.keys:
        k = raw.strip().lower()
        if k in ("control", "ctrl_l", "ctrl_r", "leftctrl", "rightctrl"):
            k = "ctrl"
        elif k in ("alt_l", "alt_r", "leftalt", "rightalt"):
            k = "alt"
        elif k in ("shift_l", "shift_r", "leftshift", "rightshift"):
            k = "shift"
        norm.add(k)
    return frozenset(norm)


def _is_focus_switch_hotkey(action: InputAction) -> bool:
    return isinstance(action, HotkeyAction) and _normalized_hotkey_set(action) in _FOCUS_SWITCH_HOTKEYS


def _single_action_dedup_key(action: InputAction) -> str | None:
    """Return an action-level same-utterance dedup key for idempotent/non-repeatable steps.

    Matches across tool boundaries (e.g. standalone ``close_app`` + ``open_app`` vs
    a subsequent ``desktop_action_sequence`` wrapping the exact same actions).
    Returns ``None`` for naturally repeatable actions (clicks, scrolls, drags, plain typing).
    """
    if isinstance(action, CloseAppAction):
        app = action.app_name.strip().lower()
        return f"close:{app}" if app else None
    if isinstance(action, LaunchAppAction):
        app = action.app_name.strip().lower()
        url = action.url.strip().lower().rstrip("/")
        if url and app in _BROWSER_APP_ALIASES:
            app = "browser"
        return f"launch:{app}:{url}" if app else None
    if isinstance(action, HotkeyAction):
        kset = _normalized_hotkey_set(action)
        if kset in _NEW_TAB_HOTKEYS:
            return f"hotkey:{'+'.join(sorted(kset))}"
        return None
    if isinstance(action, TypeTextAction) and action.press_enter:
        if _is_url_navigation_actions([action]):
            return f"nav_url:{action.text.strip().lower().rstrip('/')}"
    return None


def _live_action_dedup_fingerprint(actions: list[InputAction]) -> str | None:
    """Return a dedup key for non-repeatable Live tab/app/submit actions, else None."""
    if not actions:
        return None
    non_repeatable = False
    parts: list[str] = []
    for act in actions:
        single_key = _single_action_dedup_key(act)
        if single_key is not None:
            non_repeatable = True
            parts.append(single_key)
        elif isinstance(act, HotkeyAction):
            kset = _normalized_hotkey_set(act)
            parts.append(f"hotkey:{'+'.join(sorted(kset))}")
        elif isinstance(act, TypeTextAction):
            if act.press_enter:
                non_repeatable = True
            parts.append(f"type:{act.text.strip().lower()}:{int(act.press_enter)}")
        elif isinstance(act, KeyPressAction):
            parts.append(f"key:{act.key.strip().lower()}")
        else:
            parts.append(act.type)
    return "|".join(parts) if non_repeatable else None

_UNSET: Any = object()


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _is_fast_stop(text: str) -> bool:
    norm = _normalize_text(text).rstrip(".!?")
    return norm in _FAST_STOP_PHRASES


def _summarize_actions(actions: list[InputAction]) -> str:
    parts: list[str] = []
    for act in actions[:4]:
        if act.reason:
            parts.append(act.reason)
        elif isinstance(act, (ClickAction, DoubleClickAction, RightClickAction, MoveAction)):
            parts.append(f"{act.type} at ({act.x}, {act.y})")
        elif isinstance(act, DragAction):
            parts.append(f"drag ({act.x},{act.y})->({act.end_x},{act.end_y})")
        elif isinstance(act, ScrollAction):
            parts.append(f"scroll ({act.delta_x},{act.delta_y}) at ({act.x},{act.y})")
        elif isinstance(act, LaunchAppAction):
            parts.append(
                f"open {act.url} in {act.app_name}" if act.url else f"open {act.app_name}"
            )
        elif isinstance(act, CloseAppAction):
            parts.append(f"close {act.app_name}")
        else:
            parts.append(act.type)
    if len(actions) > 4:
        parts.append(f"+{len(actions) - 4} more")
    return "; ".join(parts) or "Execute planned desktop action"


class JarvisOrchestrator:
    """Real-time concurrent Jarvis loop coordinating all four subsystems.

    All collaborators can be injected for deterministic unit/integration testing,
    or constructed automatically from ``JarvisConfig``.
    """

    def __init__(
        self,
        config: JarvisConfig | None = None,
        *,
        overlay: BaseOverlayClient | None = None,
        screen: ScreenReader | None = None,
        input_driver: DesktopInputDriver | None = None,
        mic: PCMStream | None = None,
        vad: AdaptiveVAD | None = None,
        stt: StreamingSTT | None = None,
        wake_detector: Any = _UNSET,
        wake_matcher: TranscriptWakeMatcher | None = None,
        app_launcher: AppLauncher | None = None,
        reflex_router: LocalReflexRouter | None = None,
        live_session: Any = _UNSET,
        hypr_ipc: HyprlandIPC | None = None,
        hypr_events: Any = _UNSET,
        semantic_helper: DesktopSemanticHelper | None = None,
        local_grounder: Any = _UNSET,
        decision_gate: DecisionGate | None = None,
        action_agent: ActionAgent | None = None,
        enable_mic: bool = True,
        enable_screen_loop: bool = True,
        max_steps: int = 8,
        interim_debounce_s: float = 0.20,
        fresh_frame_max_age_s: float = 0.5,
        confirm_timeout_s: float = 30.0,
        post_action_settle_s: float = 0.18,
        url_load_wait_s: float = 2.5,
        popup_settle_s: float = 0.12,
        click_verify_settle_s: float = 0.35,
        post_launch_refresh_delay_s: float = 0.35,
        max_history: int = 20,
    ) -> None:
        self.config = config or JarvisConfig()
        self.enable_mic = enable_mic
        self.enable_screen_loop = enable_screen_loop
        self.max_steps = max(1, int(max_steps))
        self.interim_debounce_s = max(0.0, float(interim_debounce_s))
        self.fresh_frame_max_age_s = max(0.0, float(fresh_frame_max_age_s))
        self.confirm_timeout_s = max(0.1, float(confirm_timeout_s))
        self.post_action_settle_s = max(0.0, float(post_action_settle_s))
        self.url_load_wait_s = max(0.0, float(url_load_wait_s))
        self.popup_settle_s = max(0.0, float(popup_settle_s))
        self.click_verify_settle_s = max(0.0, float(click_verify_settle_s))
        self.post_launch_refresh_delay_s = max(0.0, float(post_launch_refresh_delay_s))

        self.overlay: BaseOverlayClient = (
            overlay if overlay is not None else create_overlay_client(self.config)
        )
        self.screen: ScreenReader = (
            screen if screen is not None else ScreenReader(self.config)
        )
        self.hypr_ipc: HyprlandIPC = (
            hypr_ipc if hypr_ipc is not None else HyprlandIPC()
        )
        self.app_launcher: AppLauncher = (
            app_launcher if app_launcher is not None else AppLauncher()
        )
        self.input_driver: DesktopInputDriver = (
            input_driver
            if input_driver is not None
            else DesktopInputDriver(
                self.config,
                screen_reader=self.screen,
                hypr_ipc=self.hypr_ipc,
                app_launcher=self.app_launcher,
                on_human_yield=self._on_human_yield,
            )
        )
        self.vad: AdaptiveVAD = vad if vad is not None else AdaptiveVAD()
        self.mic: PCMStream | None = (
            mic if mic is not None else (MicStream() if enable_mic else None)
        )
        self.stt: StreamingSTT | None = (
            stt
            if stt is not None
            else (
                create_stt_backend(self.config, on_error=self._on_stt_error)
                if enable_mic
                else None
            )
        )
        if self.stt is not None and hasattr(self.stt, "on_error"):
            if getattr(self.stt, "on_error", None) is None:
                setattr(self.stt, "on_error", self._on_stt_error)
        self.wake_word_active: bool = bool(
            self.config.wake_word_enabled and self.enable_mic
        )
        if wake_detector is _UNSET:
            self.wake_detector: OpenWakeWordDetector | None = (
                create_wake_detector(self.config) if self.wake_word_active else None
            )
        else:
            self.wake_detector = wake_detector
        self.wake_matcher: TranscriptWakeMatcher = (
            wake_matcher
            if wake_matcher is not None
            else TranscriptWakeMatcher(self.config.wake_word)
        )
        self._shared_genai_client: Any = None
        if (
            (decision_gate is None or action_agent is None or live_session is _UNSET)
            and self.config.effective_mode == "gemini"
            and self.config.has_gemini_key
        ):
            self._shared_genai_client = genai.Client(
                api_key=self.config.gemini_api_key,
                http_options={"api_version": "v1beta"},
            )

        if hypr_events is _UNSET:
            self.hypr_events: HyprlandEventListener | None = (
                HyprlandEventListener(on_event=self._on_hyprland_event)
                if self.hypr_ipc.available
                else None
            )
        else:
            self.hypr_events = hypr_events
        self.semantic_helper: DesktopSemanticHelper = (
            semantic_helper
            if semantic_helper is not None
            else DesktopSemanticHelper(hypr_ipc=self.hypr_ipc)
        )
        self.reflex_router: LocalReflexRouter = (
            reflex_router
            if reflex_router is not None
            else LocalReflexRouter(app_launcher=self.app_launcher)
        )

        if live_session is _UNSET:
            self.live_session: GeminiLiveSession | None = (
                GeminiLiveSession(
                    self.config, client=self._shared_genai_client
                )
                if self._should_use_live_pipeline()
                else None
            )
        else:
            self.live_session = live_session

        self._live_fallback_for_session: bool = False
        self._active_api_error: str | None = None
        self._live_running: bool = False
        self._live_event_task: asyncio.Task[None] | None = None
        self._live_video_task: asyncio.Task[None] | None = None
        self._live_tool_queue: asyncio.Queue[ToolCallEvent] = asyncio.Queue()
        self._live_tool_worker_task: asyncio.Task[None] | None = None
        self._active_live_tool_call_id: str | None = None
        self._active_live_tool_task: asyncio.Task[None] | None = None
        self._cancelled_live_call_ids: set[str] = set()
        self._live_tool_tasks: dict[str, asyncio.Task[None]] = {}
        self._live_turn_handled_summary: str | None = None
        self._live_turn_tool_dispatched: bool = False
        self._last_live_tool_dispatched_at: float = 0.0
        self._recent_live_tool_fingerprints: dict[str, float] = {}
        self._recent_live_action_keys: dict[str, float] = {}
        self._live_tool_dedup_counts: dict[str, int] = {}
        self._consecutive_live_dedups: int = 0
        self._last_live_typed_text: tuple[str, float] | None = None
        self._cached_active_window: ActiveWindowInfo | None = None
        self._last_app_context_key: tuple[str, str] | None = None
        self._post_launch_task: asyncio.Task[None] | None = None
        self._last_cursor_ring_ids: list[str] = []
        self._last_orb_level_at: float = 0.0

        self.decision_gate: DecisionGate = (
            decision_gate
            if decision_gate is not None
            else create_decision_gate(self.config, client=self._shared_genai_client)
        )
        self.action_agent: ActionAgent = (
            action_agent
            if action_agent is not None
            else create_action_agent(self.config, client=self._shared_genai_client)
        )
        if local_grounder is _UNSET:
            self.local_grounder: LocalGUIGrounder | None = (
                LocalGUIGrounder(self.config)
                if self.config.local_grounder_enabled
                else None
            )
        else:
            self.local_grounder = local_grounder

        self.state: AssistantState = AssistantState.IDLE
        self.in_standby: bool = False
        self.paused: bool = False
        self.recent_history: deque[str] = deque(maxlen=max_history)
        self._memory: deque[str] = deque(maxlen=8)
        self.last_turn_metrics: dict[str, Any] = {}
        self._typed_heuristic_gate = HeuristicDecisionGate(self.config)

        self._running: bool = False
        self._stop_event = asyncio.Event()
        self._bg_tasks: list[asyncio.Task[None]] = []
        self._stt_running: bool = False
        self._stt_task: asyncio.Task[None] | None = None
        self._standby_timer_task: asyncio.Task[None] | None = None
        self._wake_lock = asyncio.Lock()
        self._turn_task: asyncio.Task[BrainTurnResult | None] | None = None
        self._turn_generation: int = 0
        self._schedule_lock = asyncio.Lock()
        self._interim_task: asyncio.Task[None] | None = None
        self._last_acted_interim: str = ""
        self._last_acted_at: float = 0.0

        self._pending_confirm_id: str | None = None
        self._pending_confirm_future: asyncio.Future[bool] | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def idle_state(self) -> AssistantState:
        return AssistantState.LISTENING if self.enable_mic else AssistantState.IDLE

    @property
    def _live_mode_active(self) -> bool:
        return self.live_session is not None and not self._live_fallback_for_session

    @_live_mode_active.setter
    def _live_mode_active(self, value: bool) -> None:
        self._live_fallback_for_session = not bool(value)

    @property
    def _live_turn_popup_handled(self) -> bool:
        return self._live_turn_handled_summary is not None

    @_live_turn_popup_handled.setter
    def _live_turn_popup_handled(self, value: bool) -> None:
        self._live_turn_handled_summary = "Popup already dismissed" if value else None

    def _should_use_live_pipeline(self) -> bool:
        if self.config.pipeline == "classic":
            return False
        if self.config.pipeline == "live":
            return self.enable_mic
        return self.enable_mic and self.config.effective_mode == "gemini"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start overlay, screen reader, optional mic/STT, and event loops."""
        if self._running:
            return
        self._running = True
        self._stop_event.clear()

        await self.overlay.start()
        await self.overlay.wait_ready(timeout=2.0)

        if self.wake_word_active and self.wake_detector is not None:
            try:
                await self.wake_detector.start()
            except Exception as exc:
                logger.warning(
                    "Local openWakeWord detector unavailable (%s); falling back to "
                    "transcript wake matching. Run `uv run jarvis wake-setup` "
                    "for $0 local standby.",
                    exc,
                )
                self.wake_detector = None

        if self.wake_word_active:
            self.in_standby = True
            self.paused = False
            await self._set_state(
                AssistantState.STANDBY,
                status_text=self._standby_status_text(),
            )
        else:
            self.in_standby = False
            await self._set_state(
                self.idle_state,
                status_text="Listening" if self.enable_mic else "Ready (silent mode)",
            )

        # Standby privacy & VRAM guarantee: NEVER start screen capture or local GPU
        # grounder while asleep in standby (zero grim captures, 0 MB VRAM).
        if self.enable_screen_loop and not self.in_standby:
            try:
                await self.screen.start()
            except Exception as exc:
                logger.warning(
                    "ScreenReader background start failed (will capture on demand): %s",
                    exc,
                )

        if self.local_grounder is not None and not self.in_standby:
            try:
                await self.local_grounder.start()
            except Exception as exc:
                logger.debug("Local GPU grounder start skipped: %s", exc)

        if not self.config.dry_run:
            warmup = getattr(self.input_driver, "warmup", None)
            if callable(warmup):
                try:
                    res = warmup()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception as exc:
                    logger.warning(
                        "DesktopInputDriver warmup skipped (will attach lazily): %s",
                        exc,
                    )

        if self.hypr_events is not None:
            try:
                await self.hypr_events.start()
            except Exception as exc:
                logger.debug("HyprlandEventListener unavailable: %s", exc)

        self._bg_tasks = [
            asyncio.create_task(
                self._overlay_event_loop(), name="jarvis-overlay-events"
            )
        ]

        if self.enable_mic:
            if self.in_standby:
                # In local openWakeWord standby ($0), keep cloud STT & Live stopped.
                # Privacy guarantee: when wake_engine != "transcript", NEVER silently
                # fall back to streaming mic audio to Google Cloud during standby!
                if self.wake_detector is None and self.stt is not None:
                    if self._can_run_standby_stt():
                        await self._start_stt()
                    else:
                        logger.warning(
                            "Local wake model missing and wake_engine=%r; "
                            "cloud STT standby disabled for privacy. Run "
                            "`uv run jarvis wake-setup` (or pass "
                            "`--wake-engine transcript` to opt in).",
                            self.config.wake_engine,
                        )
                        await self.overlay.set_transcript(
                            assistant_status=(
                                "Local wake model missing — run wake-setup "
                                "(cloud standby disabled for privacy)"
                            )
                        )
            elif self._live_mode_active:
                await self._start_live_or_fallback()
            elif self.stt is not None:
                await self._start_stt()

            if self.mic is not None:
                try:
                    await self.mic.start()
                    self._bg_tasks.append(
                        asyncio.create_task(self._mic_loop(), name="jarvis-mic-loop")
                    )
                except Exception as exc:
                    logger.warning(
                        "MicStream failed to start (silent prompt still active): %s",
                        exc,
                    )
                    await self.overlay.set_transcript(
                        assistant_status="Mic unavailable — type prompts in HUD"
                    )

    async def stop(self) -> None:
        """Cancel active turns and cleanly shut down all subsystems."""
        if not self._running:
            return
        self._running = False
        self._stop_event.set()

        await self._cancel_standby_timer()
        await self._cancel_interim_task()
        await self._cancel_post_launch_task()
        await self._cancel_active_turn()
        self._cancel_pending_confirm()

        for task in self._bg_tasks:
            if not task.done():
                task.cancel()
        for task in self._bg_tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._bg_tasks.clear()

        if self.mic is not None:
            with contextlib.suppress(Exception):
                await self.mic.stop()
        await self._stop_live()
        await self._stop_stt()
        if self.wake_detector is not None:
            with contextlib.suppress(Exception):
                await self.wake_detector.stop()
        if self.hypr_events is not None:
            with contextlib.suppress(Exception):
                await self.hypr_events.stop()
        if self.local_grounder is not None:
            with contextlib.suppress(Exception):
                aclose = getattr(self.local_grounder, "aclose", None)
                if callable(aclose):
                    res = aclose()
                    if asyncio.iscoroutine(res):
                        await res
                else:
                    await self.local_grounder.stop()
        with contextlib.suppress(Exception):
            await self.screen.stop()
        with contextlib.suppress(Exception):
            self.input_driver.close()
        for component in (self.action_agent, self.decision_gate):
            aclose = getattr(component, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    res = aclose()
                    if asyncio.iscoroutine(res):
                        await res
        with contextlib.suppress(Exception):
            await self.overlay.stop()

    async def __aenter__(self) -> JarvisOrchestrator:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.stop()

    def request_stop(self) -> None:
        """Signal ``run_forever`` to exit cleanly."""
        self._stop_event.set()

    async def run_forever(self) -> None:
        """Start subsystems and run until ``request_stop()`` is called."""
        await self.start()
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    # ------------------------------------------------------------------
    # Public turn entrypoint (also used by single-shot `prompt` CLI)
    # ------------------------------------------------------------------

    async def handle_prompt(
        self,
        text: str,
        *,
        is_final: bool = True,
        auto_confirm: bool | None = None,
        from_typed_prompt: bool = True,
    ) -> BrainTurnResult | None:
        """Evaluate and execute a single user prompt synchronously in a turn."""
        cleaned = text.strip()
        if not cleaned:
            return None
        if self.paused and is_final:
            self.paused = False
            self.input_driver.reset_human_yield()
        await self.overlay.set_transcript(cleaned, is_final=is_final)
        return await self._execute_turn(
            cleaned,
            is_final=is_final,
            auto_confirm=auto_confirm,
            from_typed_prompt=from_typed_prompt,
        )

    # ------------------------------------------------------------------
    # Background loops
    # ------------------------------------------------------------------

    async def _overlay_event_loop(self) -> None:
        try:
            async for event in self.overlay.events():
                await self._handle_overlay_event(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Overlay event loop error: %s", exc)

    async def _handle_overlay_event(self, event: OverlayEvent) -> None:
        if isinstance(event, OverlayReadyEvent):
            if self.in_standby:
                await self._set_state(
                    AssistantState.STANDBY,
                    status_text=self._standby_status_text(),
                )
            elif self._active_api_error is not None:
                await self._set_state(
                    AssistantState.ERROR,
                    status_text=self._active_api_error,
                )
            else:
                target = AssistantState.PAUSED if self.paused else self.idle_state
                await self._set_state(target)
        elif isinstance(event, StopClickedEvent):
            await self._abort_and_pause("Stopped by user")
        elif isinstance(event, PauseToggledEvent):
            if event.paused:
                await self._abort_and_pause("Paused")
            else:
                self.paused = False
                self.input_driver.reset_human_yield()
                if self.in_standby:
                    await self._wake_up(reason="Resumed by user")
                else:
                    await self._set_state(self.idle_state, status_text="Resumed")
                    await self.overlay.set_transcript(assistant_status="Resumed")
                    if self.wake_word_active:
                        self._reset_standby_timer()
        elif isinstance(event, ConfirmResponseEvent):
            if (
                self._pending_confirm_future is not None
                and not self._pending_confirm_future.done()
                and (
                    self._pending_confirm_id is None
                    or self._pending_confirm_id == event.action_id
                )
            ):
                self._pending_confirm_future.set_result(event.approved)
        elif isinstance(event, PromptSubmittedEvent):
            prompt = event.text.strip()
            if not prompt:
                return
            self._reset_live_dedup_state()
            self._last_live_typed_text = None
            if self.in_standby:
                await self._wake_up(reason="Typed prompt")
            self.paused = False
            self.input_driver.reset_human_yield()
            await self.overlay.set_transcript(prompt, is_final=True)
            if is_popup_dismiss_request(prompt):
                await self._handle_popup_dismiss(prompt)
                return
            if await self._try_execute_reflex(
                prompt, active_window=self._get_active_window()
            ):
                return
            if self._live_mode_active and self._live_running and self.live_session is not None:
                await self._push_live_screen_frame(force=True, sharp=True)
                await self.live_session.send_text(prompt)
                return
            await self._schedule_turn(prompt, is_final=True, from_typed_prompt=True)

    # ------------------------------------------------------------------
    # Wake-word & lazy STT lifecycle
    # ------------------------------------------------------------------

    def _standby_status_text(self) -> str:
        phrase = self.config.wake_word.strip().title() or "Hey Jarvis"
        return f"Standby — say '{phrase}'"

    def _is_cloud_stt(self) -> bool:
        if self.stt is None:
            return False
        if isinstance(self.stt, GeminiLiveSTT):
            return True
        name = str(getattr(self.stt, "name", "") or "").strip().lower()
        return name in ("gemini_live", "gemini", "gemini-live")

    def _can_run_standby_stt(self) -> bool:
        """Return True only when standby transcript STT is privacy-safe or explicitly requested."""
        if self.stt is None:
            return False
        if self.config.wake_engine == "transcript":
            return True
        return not self._is_cloud_stt()

    @staticmethod
    def _find_unsafe_launch_url(actions: Sequence[InputAction]) -> str | None:
        for act in actions:
            if isinstance(act, LaunchAppAction):
                raw_url = str(act.url or "").strip()
                if raw_url and validate_safe_http_url(raw_url) is None:
                    return raw_url
        return None

    def _check_actions_safety(
        self,
        actions: Sequence[InputAction],
        active_window: ActiveWindowInfo | None,
    ) -> tuple[bool, str]:
        """Execution-time safety inspection over AI-emitted desktop actions.

        Returns ``(needs_confirmation, reason)`` when actions contain dangerous
        text/commands, risky hotkeys, or terminal typing/Enter submission.
        """
        active_category = classify_active_window(active_window).category
        for act in actions:
            if isinstance(act, TypeTextAction):
                if self.config.safety_confirm_destructive:
                    dangerous, reason = is_dangerous_text(act.text)
                    if dangerous:
                        return True, f"Dangerous text input: {reason}"
                if (
                    self.config.safety_confirm_terminal_input
                    and active_category == "terminal"
                ):
                    return True, "Terminal command typing requires confirmation"
            elif isinstance(act, KeyPressAction):
                if (
                    self.config.safety_confirm_terminal_input
                    and active_category == "terminal"
                    and act.key.strip().lower()
                    in ("enter", "return", "kp_enter", "ret", "key_enter")
                ):
                    return True, "Terminal command submission (Enter) requires confirmation"
            elif isinstance(act, HotkeyAction):
                if self.config.safety_confirm_destructive:
                    dangerous, reason = is_dangerous_hotkey(
                        act.keys, active_category=active_category
                    )
                    if dangerous:
                        return True, f"Dangerous hotkey: {reason}"
        return False, ""

    async def _start_stt(self) -> None:
        if self.stt is None or self._stt_running:
            return
        try:
            await self.stt.start()
            self._stt_running = True
            self._stt_task = asyncio.create_task(
                self._stt_loop(), name="jarvis-stt-loop"
            )
        except Exception as exc:
            logger.warning("STT backend failed to start: %s", exc)
            await self.overlay.set_transcript(
                assistant_status=f"STT unavailable: {exc}"
            )

    async def _stop_stt(self) -> None:
        was_running = self._stt_running
        self._stt_running = False
        task = self._stt_task
        self._stt_task = None
        if self.stt is not None and was_running:
            with contextlib.suppress(Exception):
                await self.stt.stop()
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _wake_up(
        self,
        *,
        reason: str = "Wake word",
        wake_event: WakeWordEvent | None = None,
    ) -> None:
        async with self._wake_lock:
            if not self.in_standby:
                if self.wake_word_active:
                    self._reset_standby_timer()
                return
            logger.info(
                "%s waking from standby (%s)",
                self.config.assistant_name,
                reason,
            )
            self.in_standby = False
            self.paused = False
            # Auto-recover Live mode & clear any prior session API error on fresh wake
            self._live_fallback_for_session = False
            self._active_api_error = None
            self.input_driver.reset_human_yield()
            if self.wake_detector is not None:
                self.wake_detector.drain_preroll()
                self.wake_detector.reset()
            if self.enable_screen_loop:
                try:
                    await self.screen.start()
                except Exception as exc:
                    logger.warning(
                        "ScreenReader start on wake failed (will capture on demand): %s",
                        exc,
                    )
            if self.local_grounder is not None:
                try:
                    # Non-blocking background load into GPU VRAM (guarded against gaming VRAM)
                    await self.local_grounder.start()
                except Exception as exc:
                    logger.debug("Local GPU grounder start on wake skipped: %s", exc)
            if self.enable_mic:
                if self._live_mode_active:
                    # Stop standby transcript STT before opening Live Multimodal session
                    await self._stop_stt()
                    await self._start_live_or_fallback()
                elif self.stt is not None and not self._stt_running:
                    await self._start_stt()
            if self._active_api_error is None:
                await self._set_state(
                    self.idle_state,
                    status_text=f"{self.config.assistant_name} listening",
                )
                await self.overlay.set_transcript(
                    "",
                    is_final=False,
                    assistant_status=f"{self.config.assistant_name} listening",
                )
            if self.wake_word_active:
                self._reset_standby_timer()

    async def _enter_standby(self, *, reason: str = "") -> None:
        async with self._wake_lock:
            if not self.wake_word_active or self.in_standby:
                return
            logger.info(
                "%s entering standby (%s)",
                self.config.assistant_name,
                reason or "idle",
            )
            await self._cancel_standby_timer()
            await self._cancel_interim_task()
            await self._cancel_active_turn()
            self.in_standby = True
            self.paused = False
            self._live_fallback_for_session = False
            self._active_api_error = None
            self._reset_live_dedup_state()
            self._last_live_typed_text = None
            self.action_agent.reset_session()
            if self.live_session is not None:
                # Zero-cost standby: close Live Multimodal WebSocket while sleeping
                await self._stop_live()
            # Standby privacy & VRAM guarantee: stop grim screen capture and unload
            # local GPU grounder immediately on standby (0 grim frames, 0 MB VRAM).
            with contextlib.suppress(Exception):
                await self.screen.stop()
            if self.local_grounder is not None:
                with contextlib.suppress(Exception):
                    await self.local_grounder.stop()
            if self.wake_detector is not None:
                # Zero-cost standby: close cloud STT WebSocket while sleeping
                await self._stop_stt()
                self.wake_detector.reset()
            elif self.enable_mic and self.stt is not None:
                if self._can_run_standby_stt():
                    if not self._stt_running:
                        # Explicit transcript wake standby: keep STT active to hear Wake #2
                        await self._start_stt()
                else:
                    await self._stop_stt()
            with contextlib.suppress(Exception):
                await self.overlay.hide_confirm()
            with contextlib.suppress(Exception):
                await self.overlay.clear_annotations()
            with contextlib.suppress(Exception):
                await self.overlay.set_transcript("", is_final=False, assistant_status="")
            await self._set_state(
                AssistantState.STANDBY,
                status_text=reason or self._standby_status_text(),
            )

    def _reset_standby_timer(self) -> None:
        if not self.wake_word_active or self.in_standby or not self._running:
            return
        task = self._standby_timer_task
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()
        self._standby_timer_task = asyncio.create_task(
            self._standby_timeout_loop(), name="jarvis-standby-timer"
        )

    async def _cancel_standby_timer(self) -> None:
        task = self._standby_timer_task
        self._standby_timer_task = None
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _standby_timeout_loop(self) -> None:
        try:
            await asyncio.sleep(self.config.wake_active_timeout_s)
            if not self._running or not self.wake_word_active or self.in_standby:
                return
            # Never cut off an actively executing turn or Live tool; wait another window
            has_live_tools = self._has_pending_live_tools()
            if (self._turn_task is not None and not self._turn_task.done()) or has_live_tools:
                self._reset_standby_timer()
                return
            await self._enter_standby(reason=self._standby_status_text())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Standby timer error: %s", exc)

    # ------------------------------------------------------------------
    # Persistent Live Multimodal pipeline + Hyprland push events
    # ------------------------------------------------------------------

    async def _surface_api_error(
        self,
        friendly_msg: str,
        *,
        is_billing_or_auth: bool,
    ) -> None:
        """Surface Gemini billing/quota/auth errors prominently on the orb HUD."""
        msg = (friendly_msg or "Gemini API error").strip()
        if is_billing_or_auth:
            self._active_api_error = msg
            if not self.in_standby:
                await self._set_state(AssistantState.ERROR, status_text=msg)
                await self.overlay.set_transcript(assistant_status=msg)
        elif not self.in_standby and self._active_api_error is None:
            await self.overlay.set_transcript(assistant_status=msg)

    async def _on_stt_error(
        self,
        friendly_msg: str,
        is_billing_or_auth: bool,
    ) -> None:
        """Callback invoked by GeminiLiveSTT on billing/quota/auth or reconnect errors."""
        if not self._running or (self.in_standby and not is_billing_or_auth):
            return
        await self._surface_api_error(
            friendly_msg, is_billing_or_auth=is_billing_or_auth
        )

    async def _start_live_or_fallback(self) -> bool:
        if self.live_session is None:
            return False
        if self._live_running:
            return True
        try:
            await self.live_session.start()
            self._live_running = True
            self._live_fallback_for_session = False
            self._active_api_error = None
            self._drain_live_tool_queue()
            self._cancelled_live_call_ids.clear()
            self._live_tool_worker_task = asyncio.create_task(
                self._live_tool_worker(), name="jarvis-live-tool-worker"
            )
            self._live_event_task = asyncio.create_task(
                self._live_event_loop(), name="jarvis-live-events"
            )
            self._live_video_task = asyncio.create_task(
                self._live_video_loop(), name="jarvis-live-video"
            )
            await self._push_live_screen_frame(force=True)
            await self._maybe_push_app_context(push_frame=False)
            logger.info(
                "Jarvis Live Multimodal active (model=%s, video<=%dpx@%.1ffps)",
                self.live_session.active_model,
                self.config.live_video_max_width,
                self.config.live_video_fps,
            )
            return True
        except Exception as exc:
            is_fatal, friendly_msg = classify_gemini_api_error(exc)
            if is_fatal:
                logger.warning(
                    "Gemini Live API billing/auth error: %s (%s)", friendly_msg, exc
                )
                await self._stop_live()
                self._live_fallback_for_session = True
                await self._surface_api_error(friendly_msg, is_billing_or_auth=True)
                return False
            if self.config.pipeline == "live":
                logger.warning("Live Multimodal session failed: %s", exc)
                await self.overlay.set_transcript(
                    assistant_status=f"Live session failed: {exc}"
                )
                return False
            await self._fallback_live_to_classic(str(exc))
            return False

    async def _fallback_live_to_classic(self, reason: str) -> None:
        """Fall back to classic STT for the current awake window (auto-retries Live on next wake)."""
        logger.warning(
            "Live Multimodal unavailable (%s); falling back to classic pipeline for this wake session",
            reason,
        )
        await self._stop_live()
        self._live_fallback_for_session = True
        if self.stt is None and self.enable_mic:
            self.stt = create_stt_backend(self.config, on_error=self._on_stt_error)
        if self.stt is not None and not self._stt_running:
            await self._start_stt()

    async def _stop_live(self) -> None:
        was_running = self._live_running
        self._live_running = False
        self._live_turn_handled_summary = None
        self._live_turn_tool_dispatched = False
        self._last_live_tool_dispatched_at = 0.0
        self._reset_live_dedup_state()
        self._last_live_typed_text = None
        self._last_app_context_key = None
        await self._cancel_post_launch_task()
        await self._cancel_all_live_tools(stop_worker=True)
        current = asyncio.current_task()
        for task in (self._live_video_task, self._live_event_task):
            if task is not None and task is not current and not task.done():
                task.cancel()
        for task in (self._live_video_task, self._live_event_task):
            if task is not None and task is not current:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._live_video_task = None
        self._live_event_task = None
        if self.live_session is not None and was_running:
            with contextlib.suppress(Exception):
                await self.live_session.stop()

    def _has_pending_live_tools(self) -> bool:
        if self._active_live_tool_task is not None and not self._active_live_tool_task.done():
            return True
        if not self._live_tool_queue.empty():
            return True
        return any(not t.done() for t in self._live_tool_tasks.values())

    def _drain_live_tool_queue(self) -> None:
        while not self._live_tool_queue.empty():
            try:
                self._live_tool_queue.get_nowait()
                self._live_tool_queue.task_done()
            except asyncio.QueueEmpty:
                break

    def _enqueue_live_tool_call(self, event: ToolCallEvent) -> None:
        """Enqueue a Live tool call onto the strict sequential FIFO worker."""
        self._cancelled_live_call_ids.discard(event.call_id)
        self._live_tool_queue.put_nowait(event)
        if self._live_tool_worker_task is None or self._live_tool_worker_task.done():
            self._live_tool_worker_task = asyncio.create_task(
                self._live_tool_worker(), name="jarvis-live-tool-worker"
            )

    async def _live_tool_worker(self) -> None:
        """Execute Live ToolCallEvents strictly one-by-one in FIFO order."""
        try:
            while self._running and self._live_running:
                event = await self._live_tool_queue.get()
                try:
                    if event.call_id in self._cancelled_live_call_ids:
                        self._cancelled_live_call_ids.discard(event.call_id)
                        continue
                    if not self._running or not self._live_running or self.in_standby:
                        continue
                    self._active_live_tool_call_id = event.call_id
                    task = asyncio.create_task(
                        self._handle_live_tool_call(event),
                        name=f"jarvis-live-tool-{event.call_id}",
                    )
                    self._active_live_tool_task = task
                    self._live_tool_tasks[event.call_id] = task
                    try:
                        await task
                    except asyncio.CancelledError:
                        # Single-call ToolCancelEvent / InterruptedEvent cancels only
                        # the active call task; worker shutdown cancels the worker itself.
                        if (
                            event.call_id in self._cancelled_live_call_ids
                            and self._running
                            and self._live_running
                        ):
                            continue
                        raise
                    finally:
                        self._live_tool_tasks.pop(event.call_id, None)
                        self._active_live_tool_task = None
                        self._active_live_tool_call_id = None
                        self._cancelled_live_call_ids.discard(event.call_id)
                finally:
                    self._live_tool_queue.task_done()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Live tool worker exited: %s", exc)

    async def _cancel_live_tool_calls(self, call_ids: list[str]) -> None:
        """Cancel queued or currently executing Live tool calls matching ``call_ids``."""
        current = asyncio.current_task()
        for cid in call_ids:
            self._cancelled_live_call_ids.add(cid)
            if (
                self._active_live_tool_call_id == cid
                and self._active_live_tool_task is not None
                and self._active_live_tool_task is not current
                and not self._active_live_tool_task.done()
            ):
                task = self._active_live_tool_task
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            else:
                t = self._live_tool_tasks.pop(cid, None)
                if t is not None and t is not current and not t.done():
                    t.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await t

    async def _cancel_all_live_tools(self, *, stop_worker: bool = False) -> None:
        current = asyncio.current_task()
        self._drain_live_tool_queue()
        if self._active_live_tool_call_id is not None:
            self._cancelled_live_call_ids.add(self._active_live_tool_call_id)
        tasks = list(self._live_tool_tasks.values())
        if (
            self._active_live_tool_task is not None
            and self._active_live_tool_task not in tasks
        ):
            tasks.append(self._active_live_tool_task)
        self._live_tool_tasks.clear()
        for task in tasks:
            if task is not current and not task.done():
                task.cancel()
        for task in tasks:
            if task is not current:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._active_live_tool_task = None
        self._active_live_tool_call_id = None
        if stop_worker:
            worker = self._live_tool_worker_task
            self._live_tool_worker_task = None
            if worker is not None and worker is not current and not worker.done():
                worker.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await worker
            self._cancelled_live_call_ids.clear()

    async def _send_live_tool_result(
        self,
        call_id: str,
        name: str,
        response: dict[str, Any],
        *,
        scheduling: str | None = "WHEN_IDLE",
    ) -> None:
        if self.live_session is None or not self._live_running:
            return
        try:
            await self.live_session.send_tool_result(
                call_id,
                name,
                response,
                scheduling=scheduling,
            )
        except TypeError as exc:
            if "scheduling" not in str(exc):
                raise
            await self.live_session.send_tool_result(call_id, name, response)

    async def _wait_for_launched_app_focus(
        self,
        app_name: str,
        *,
        previous_address: str = "",
        previous_window: ActiveWindowInfo | None = None,
        new_window: bool = False,
        timeout_s: float = 1.5,
    ) -> ActiveWindowInfo | None:
        """Wait briefly for a freshly launched app window to map & focus on Hyprland."""
        if self.config.dry_run or not self.hypr_ipc.available:
            return None
        wait_fn = getattr(self.hypr_ipc, "wait_for_window_focus", None)
        if not callable(wait_fn):
            return None
        tokens: list[str] = []
        with contextlib.suppress(Exception):
            collect_fn = getattr(self.app_launcher, "collect_match_tokens", None)
            if callable(collect_fn):
                tokens.extend(collect_fn(app_name))
            else:
                priv_collect = getattr(self.app_launcher, "_collect_match_tokens", None)
                entry = self.app_launcher.find_app(app_name)
                if callable(priv_collect):
                    tokens.extend(priv_collect(entry, app_name))
                else:
                    cleaned = (app_name or "").strip().lower()
                    if cleaned:
                        tokens.append(cleaned)
                    if entry is not None:
                        for cand in (
                            entry.startup_wm_class,
                            entry.desktop_id,
                            entry.name,
                            entry.exec_cmd[0] if entry.exec_cmd else "",
                        ):
                            c = (cand or "").strip().lower()
                            if c and c not in tokens:
                                tokens.append(c)
        if not tokens:
            cleaned = (app_name or "").strip().lower()
            if cleaned:
                tokens.append(cleaned)
        if not tokens:
            return None

        # Only require a brand-new window address when opening a new window OR when
        # the previously focused window does NOT already match the launched app
        # (avoids a 1.5s dead stall when opening a URL tab in an already-focused browser!).
        effective_prev_addr = previous_address
        if (
            effective_prev_addr
            and not new_window
            and previous_window is not None
        ):
            haystack = (
                f"{previous_window.window_class} {previous_window.title}"
            ).lower()
            if any(tok in haystack for tok in tokens):
                effective_prev_addr = ""

        with contextlib.suppress(Exception):
            aw = await wait_fn(
                tokens,
                previous_address=effective_prev_addr,
                timeout_s=timeout_s,
            )
            if aw is not None:
                self._cached_active_window = aw
                await self._maybe_push_app_context(aw, push_frame=False)
                return aw
        return None

    def _reset_live_dedup_state(self) -> None:
        self._recent_live_tool_fingerprints.clear()
        self._recent_live_action_keys.clear()
        self._live_tool_dedup_counts.clear()
        self._consecutive_live_dedups = 0

    def _prune_live_tool_fingerprints(self, now_mono: float) -> None:
        expired = [
            fp
            for fp, ts in self._recent_live_tool_fingerprints.items()
            if (now_mono - ts) >= _LIVE_TOOL_DEDUP_WINDOW_S
        ]
        for fp in expired:
            self._recent_live_tool_fingerprints.pop(fp, None)
            self._live_tool_dedup_counts.pop(fp, None)
        expired_actions = [
            akey
            for akey, ts in self._recent_live_action_keys.items()
            if (now_mono - ts) >= _LIVE_TOOL_DEDUP_WINDOW_S
        ]
        for akey in expired_actions:
            self._recent_live_action_keys.pop(akey, None)

    def _live_result_scheduling(self, *, prefer_when_idle: bool = True) -> str:
        """Return ``SILENT`` while another Live tool is already queued so Live waits for the batch."""
        if not prefer_when_idle or not self._live_tool_queue.empty():
            return "SILENT"
        return "WHEN_IDLE"

    async def _wait_for_page_load_settle(
        self,
        *,
        before_frame: ScreenFrame | None = None,
    ) -> ScreenFrame | None:
        """Wait for a navigated web page to paint and stabilize before pushing to Live.

        Waits an initial paint window (~1.2s in production), then polls up to
        ``self.url_load_wait_s`` (~2.5s total) every ~0.45s until the screen has
        changed from ``before_frame`` and stops changing heavily (settled).
        Automatically scales down cleanly when ``post_action_settle_s <= 0.05``
        so unit tests remain fast.
        """
        if self.config.dry_run or self.url_load_wait_s <= 0 or self.post_action_settle_s <= 0:
            return None

        if self.post_action_settle_s <= 0.05:
            max_wait = min(self.url_load_wait_s, self.post_action_settle_s * 3.0)
            initial_wait = min(max_wait * 0.5, self.post_action_settle_s)
            poll_interval = max(0.005, min(max_wait * 0.25, self.post_action_settle_s))
        else:
            max_wait = self.url_load_wait_s
            initial_wait = min(1.2, max_wait * 0.48)
            poll_interval = min(0.45, max(0.05, max_wait * 0.2))

        deadline = time.monotonic() + max_wait
        if initial_wait > 0:
            await asyncio.sleep(initial_wait)

        prev_frame = await self._get_frame(
            force_capture=True,
            image_format="jpeg",
            max_width=self.config.live_action_frame_width,
        )
        if prev_frame is None:
            return None

        changed_from_before = (
            before_frame is None
            or _frame_l1_diff(before_frame, prev_frame) >= 0.02
        )

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.01:
                break
            await asyncio.sleep(min(poll_interval, remaining))
            curr_frame = await self._get_frame(
                force_capture=True,
                image_format="jpeg",
                max_width=self.config.live_action_frame_width,
            )
            if curr_frame is None:
                break
            step_diff = _frame_l1_diff(prev_frame, curr_frame)
            if not changed_from_before and before_frame is not None:
                changed_from_before = _frame_l1_diff(before_frame, curr_frame) >= 0.02
            prev_frame = curr_frame
            if changed_from_before and step_diff < 0.025:
                return curr_frame

        return prev_frame

    async def _push_live_screen_frame(
        self,
        *,
        force: bool = False,
        sharp: bool = False,
    ) -> bool:
        if not self._live_running or self.live_session is None or self.in_standby:
            return False
        width = (
            self.config.live_action_frame_width
            if sharp
            else self.config.live_video_max_width
        )
        frame = await self._get_frame(
            force_capture=force or sharp,
            image_format="jpeg",
            max_width=width,
        )
        if frame is None:
            return False
        try:
            return await self.live_session.send_screen_frame(frame, force=force or sharp)
        except Exception as exc:
            logger.debug("Live screen frame push failed: %s", exc)
            return False

    async def _live_video_loop(self) -> None:
        interval_s = 1.0 / max(0.2, float(self.config.live_video_fps))
        try:
            while self._running and self._live_running:
                await asyncio.sleep(interval_s)
                if not self._running or not self._live_running or self.in_standby:
                    break
                if self._has_pending_live_tools():
                    # Pause passive 1fps frame pushes while a Live tool is executing/loading;
                    # the tool handler pushes a guaranteed sharp settled frame when done.
                    continue
                await self._push_live_screen_frame(force=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Live video loop stopped: %s", exc)

    def _get_active_window(self) -> ActiveWindowInfo | None:
        """Return the latest known active window in 0ms (cached from Hyprland/frames)."""
        if self._cached_active_window is not None:
            return self._cached_active_window
        latest = getattr(self.screen, "latest_frame", None)
        if latest is not None and latest.active_window is not None:
            return latest.active_window
        if self.hypr_events is not None:
            cls = str(getattr(self.hypr_events, "active_window_class", "") or "")
            title = str(getattr(self.hypr_events, "active_window_title", "") or "")
            addr = str(getattr(self.hypr_events, "active_window_address", "") or "")
            if cls or title:
                self._cached_active_window = ActiveWindowInfo(
                    window_class=cls,
                    title=title,
                    address=addr,
                )
                return self._cached_active_window
        return None

    async def _maybe_push_app_context(
        self,
        active_window: ActiveWindowInfo | None = None,
        *,
        push_frame: bool = True,
        force_frame: bool = True,
    ) -> bool:
        """Push a concise keyboard-first app context note into Live when focused app changes."""
        aw = active_window or self._get_active_window()
        if aw is None and self.hypr_ipc.available:
            with contextlib.suppress(Exception):
                aw = await self.hypr_ipc.get_active_window()
            if aw is not None:
                self._cached_active_window = aw
        if aw is None:
            return False

        hint = classify_active_window(aw)
        key = (hint.category, (hint.window_class or "").strip().lower())
        if not (
            self._live_mode_active
            and self._live_running
            and not self.in_standby
            and self.live_session is not None
        ):
            return False
        if key == self._last_app_context_key:
            return False

        self._last_app_context_key = key
        send_note = getattr(self.live_session, "send_context_note", None)
        if callable(send_note):
            cls_label = hint.window_class or aw.title or hint.category
            note = f"Active app: {cls_label} ({hint.category}). {hint.hint_text}"
            with contextlib.suppress(Exception):
                await send_note(note)
        if push_frame:
            await self._push_live_screen_frame(force=force_frame)
        return True

    async def _handle_active_window_change(self, event: HyprlandEvent) -> None:
        aw = self._cached_active_window
        if self.hypr_ipc.available and (
            event.event == "activewindowv2"
            or aw is None
            or (aw.width <= 0 and aw.height <= 0)
        ):
            with contextlib.suppress(Exception):
                queried = await self.hypr_ipc.get_active_window()
                if queried is not None:
                    self._cached_active_window = queried
                    aw = queried
        can_push_frame = not self._has_pending_live_tools()
        pushed = await self._maybe_push_app_context(
            aw, push_frame=can_push_frame, force_frame=True
        )
        if can_push_frame and not pushed:
            await self._push_live_screen_frame(force=True)

    async def _cancel_post_launch_task(self) -> None:
        task = self._post_launch_task
        self._post_launch_task = None
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    def _schedule_post_launch_refresh(self, *, launched_app: str = "") -> None:
        """Schedule a non-blocking post-launch window/context refresh (~350ms)."""
        if not self._running:
            return
        prev = self._post_launch_task
        current = asyncio.current_task()
        if prev is not None and prev is not current and not prev.done():
            prev.cancel()
        try:
            loop = asyncio.get_running_loop()
            self._post_launch_task = loop.create_task(
                self._post_launch_refresh_loop(launched_app=launched_app),
                name="jarvis-post-launch-refresh",
            )
        except RuntimeError:
            pass

    async def _post_launch_refresh_loop(self, *, launched_app: str = "") -> None:
        try:
            if self.post_launch_refresh_delay_s > 0:
                await asyncio.sleep(self.post_launch_refresh_delay_s)
            if not self._running:
                return
            aw: ActiveWindowInfo | None = None
            if self.hypr_ipc.available:
                with contextlib.suppress(Exception):
                    aw = await self.hypr_ipc.get_active_window()
            if aw is None:
                frame = await self._get_frame(force_capture=True)
                if frame is not None and frame.active_window is not None:
                    aw = frame.active_window
            if aw is not None:
                self._cached_active_window = aw
            if (
                self._live_mode_active
                and self._live_running
                and not self.in_standby
                and self.live_session is not None
            ):
                can_push_frame = not self._has_pending_live_tools()
                pushed = await self._maybe_push_app_context(
                    aw, push_frame=can_push_frame, force_frame=True
                )
                if can_push_frame and not pushed:
                    await self._push_live_screen_frame(force=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(
                "Post-launch refresh for %r skipped: %s", launched_app, exc
            )

    def _on_hyprland_event(self, event: HyprlandEvent) -> None:
        """Cache focused window in 0ms and push app context + frame when Live is awake."""
        if event.event == "activewindow":
            w_cls = str(event.parsed.get("window_class", "") or "")
            w_title = str(event.parsed.get("title", "") or "")
            if w_cls or w_title:
                prev = self._cached_active_window
                same_cls = (
                    prev is not None
                    and prev.window_class.lower() == w_cls.lower()
                )
                self._cached_active_window = ActiveWindowInfo(
                    window_class=w_cls,
                    title=w_title,
                    address=prev.address if same_cls and prev is not None else "",
                    x=prev.x if same_cls and prev is not None else 0,
                    y=prev.y if same_cls and prev is not None else 0,
                    width=prev.width if same_cls and prev is not None else 0,
                    height=prev.height if same_cls and prev is not None else 0,
                )
        elif event.event == "activewindowv2":
            addr = str(event.parsed.get("address", "") or "")
            if addr and self._cached_active_window is not None:
                self._cached_active_window = self._cached_active_window.model_copy(
                    update={"address": addr}
                )

        if not self._running or not self._live_running or self.in_standby:
            return
        if event.event in ("activewindow", "activewindowv2"):
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(
                    self._handle_active_window_change(event),
                    name="jarvis-hypr-activewin",
                )
            except RuntimeError:
                pass
        elif (
            event.event
            in (
                "workspace",
                "workspacev2",
                "openwindow",
                "closewindow",
            )
            and not self._has_pending_live_tools()
        ):
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(
                    self._push_live_screen_frame(force=True),
                    name="jarvis-hypr-frame-push",
                )
            except RuntimeError:
                pass

    async def _live_event_loop(self) -> None:
        if self.live_session is None:
            return
        unexpected_error: Exception | None = None
        try:
            async for event in self.live_session.events():
                if not self._running or not self._live_running:
                    break
                await self._handle_live_event(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            unexpected_error = exc
            logger.warning("Live Multimodal event loop error: %s", exc)

        # Handle unexpected post-handshake Live WebSocket disconnect while still awake
        if self._running and self._live_running and not self.in_standby:
            last_err = unexpected_error or getattr(
                self.live_session, "last_error", None
            )
            reason = str(last_err) if last_err else "Live session disconnected unexpectedly"
            is_fatal, friendly_msg = classify_gemini_api_error(
                last_err if last_err is not None else reason
            )
            if is_fatal:
                logger.warning(
                    "Live Multimodal terminated on billing/auth error: %s (%s)",
                    friendly_msg,
                    reason,
                )
                await self._stop_live()
                self._live_fallback_for_session = True
                await self._surface_api_error(friendly_msg, is_billing_or_auth=True)
            elif self.config.pipeline == "auto":
                await self._fallback_live_to_classic(reason)
            else:
                await self._stop_live()
                await self.overlay.set_transcript(
                    assistant_status=f"Live disconnected: {reason}"
                )

    async def _handle_live_event(self, event: LiveSessionEvent) -> None:
        if self.in_standby:
            return
        if isinstance(event, InputTranscriptEvent):
            text = event.text.strip()
            if not text:
                return
            if self.wake_word_active and not self.in_standby:
                self._reset_standby_timer()
            await self.overlay.set_transcript(text, is_final=event.is_final)
            if _is_fast_stop(text):
                await self._cancel_all_live_tools()
                await self._abort_and_pause("Stopped by voice")
                return
            if self.wake_word_active and self.wake_matcher.is_sleep_phrase(text):
                await self._enter_standby(reason=self._standby_status_text())
                return
            if event.is_final:
                self._remember(f"User: {text}")
                # Guard against Gemini Live concurrent input_transcription lag:
                # if ToolCallEvent (and possibly TurnCompleteEvent) already fired for
                # this utterance before InputTranscriptEvent(is_final=True) arrived,
                # skip popup dismiss / Local Reflex so we NEVER double-execute!
                now_mono = time.monotonic()
                tool_already_fired = self._live_turn_tool_dispatched or (
                    self._last_live_tool_dispatched_at > 0.0
                    and (now_mono - self._last_live_tool_dispatched_at) < 2.0
                )
                if tool_already_fired:
                    self._live_turn_tool_dispatched = False
                    self._last_live_tool_dispatched_at = 0.0
                    logger.debug(
                        "Skipping reflex/popup fast-path for lagging final transcript %r "
                        "(Live ToolCallEvent already dispatched)",
                        text[:80],
                    )
                    return
                # Genuinely new user utterance: allow fresh Live tool calls
                self._reset_live_dedup_state()
                self._last_live_typed_text = None
                # Upgrade #1: Esc-first popup dismiss fast-path before Live guesses a tiny X
                if is_popup_dismiss_request(text):
                    self._live_turn_handled_summary = "Popup already dismissed"
                    await self._handle_popup_dismiss(text)
                    return
                # Upgrade #2: Context-aware <15ms $0 Local Reflex BEFORE Live delegates
                if self.config.local_reflex_enabled:
                    reflex_res = await self._try_execute_reflex(
                        text, active_window=self._get_active_window()
                    )
                    if reflex_res is not None:
                        self._live_turn_handled_summary = (
                            reflex_res.summary_text or "Handled by local reflex"
                        )
                        return
                self._live_turn_handled_summary = None
                # Upgrade #4: Push a sharp 1280px keyframe right on final user speech
                await self._push_live_screen_frame(force=True, sharp=True)
        elif isinstance(event, OutputCaptionEvent):
            text = event.text.strip()
            if not text:
                return
            if self.wake_word_active and not self.in_standby:
                self._reset_standby_timer()
            if event.is_final:
                self._remember(f"{self.config.assistant_name}: {text}")
            # Visual-only silent caption above orb (zero audio output!)
            await self.overlay.set_transcript(assistant_status=text)
        elif isinstance(event, ToolCallEvent):
            if self.wake_word_active and not self.in_standby:
                self._reset_standby_timer()
            if self._live_turn_handled_summary is not None:
                # Popup dismiss or <15ms Local Reflex already handled this utterance on
                # InputTranscriptEvent; short-circuit any trailing Live tool call cleanly!
                await self._send_live_tool_result(
                    event.call_id,
                    event.name,
                    {
                        "ok": True,
                        "already_handled": True,
                        "summary": self._live_turn_handled_summary,
                    },
                    scheduling="SILENT",
                )
                return
            self._live_turn_tool_dispatched = True
            self._last_live_tool_dispatched_at = time.monotonic()
            self._enqueue_live_tool_call(event)
        elif isinstance(event, ToolCancelEvent):
            await self._cancel_live_tool_calls(list(event.call_ids))
        elif isinstance(event, InterruptedEvent):
            self._live_turn_handled_summary = None
            self._live_turn_tool_dispatched = False
            self._last_live_tool_dispatched_at = 0.0
            self._reset_live_dedup_state()
            self._last_live_typed_text = None
            await self._cancel_all_live_tools(stop_worker=False)
            if not self.paused and not self.in_standby and self._active_api_error is None:
                await self._set_state(self.idle_state)
        elif isinstance(event, TurnCompleteEvent):
            self._live_turn_handled_summary = None
            self._live_turn_tool_dispatched = False
            has_tools = self._has_pending_live_tools()
            if (
                not self.paused
                and not self.in_standby
                and not has_tools
                and self._active_api_error is None
            ):
                await self._set_state(self.idle_state)
                if self.wake_word_active:
                    self._reset_standby_timer()

    async def _run_deep_task(
        self,
        goal: str,
        *,
        is_destructive: bool = False,
    ) -> BrainTurnResult | None:
        """Execute a delegated deep task with parallel pre-flight capture+grounding & active-window crop."""
        self._remember(f"Delegate: {goal}")
        await self._set_state(
            AssistantState.THINKING,
            status_text=f"Deep task ({self.config.action_model})...",
        )
        deep_verdict = DecisionVerdict(
            should_act=True,
            intent=DecisionIntent.PC_CONTROL,
            route_tier=RouteTier.DEEP,
            needs_confirmation=is_destructive,
        )
        return await self._execute_turn(
            goal,
            is_final=True,
            precomputed_verdict=deep_verdict,
            force_capture=True,
            capture_max_width=self.config.live_action_frame_width,
        )

    async def _handle_live_tool_call(self, event: ToolCallEvent) -> None:
        try:
            for cmd in event.overlay_commands:
                await self.overlay.send(cmd)

            if event.click_element_description:
                await self._handle_live_click_element(event)
                return

            if event.is_delegate_deep:
                goal = event.delegate_goal or event.summary or "Complete desktop task"
                deep_res = await self._run_deep_task(
                    goal, is_destructive=event.is_destructive
                )
                if self._live_tool_queue.empty():
                    await self._push_live_screen_frame(force=True, sharp=True)
                await self._send_live_tool_result(
                    event.call_id,
                    event.name,
                    {
                        "ok": deep_res is not None,
                        "summary": (
                            deep_res.summary_text
                            if deep_res is not None
                            else "Delegated task cancelled or failed"
                        ),
                    },
                    scheduling=self._live_result_scheduling(prefer_when_idle=True),
                )
                return

            actions_to_run = list(event.input_actions)
            app_to_close = getattr(event, "app_to_close", None)
            if not actions_to_run and app_to_close:
                actions_to_run = [
                    CloseAppAction(
                        app_name=app_to_close,
                        reason=f"Close {app_to_close}",
                    )
                ]
            elif not actions_to_run and event.app_to_open:
                actions_to_run = [
                    LaunchAppAction(
                        app_name=event.app_to_open,
                        new_window=event.app_new_window,
                        url=str(getattr(event, "app_url", "") or ""),
                        reason=f"Open {event.app_to_open}",
                    )
                ]

            if actions_to_run:
                bad_url = self._find_unsafe_launch_url(actions_to_run)
                if bad_url is not None:
                    logger.warning(
                        "Blocked Live LaunchAppAction with unsafe URL: %r", bad_url
                    )
                    await self.overlay.set_transcript(
                        assistant_status=f"Blocked unsafe URL: {bad_url}"
                    )
                    await self._send_live_tool_result(
                        event.call_id,
                        event.name,
                        {
                            "ok": False,
                            "blocked": True,
                            "reason": f"Blocked unsafe URL: {bad_url!r}",
                        },
                        scheduling="WHEN_IDLE",
                    )
                    return

                now_mono = time.monotonic()
                self._prune_live_tool_fingerprints(now_mono)
                dedup_fp = _live_action_dedup_fingerprint(actions_to_run)
                is_dup_tool = (
                    dedup_fp is not None
                    and dedup_fp in self._recent_live_tool_fingerprints
                )
                # Cross-tool action-level dedup: catch desktop_action_sequence wrapping
                # close_app / open_app / URL nav steps that ALREADY ran in this utterance!
                skipped_action_keys: list[str] = []
                if not is_dup_tool and self._recent_live_action_keys:
                    filtered_actions: list[InputAction] = []
                    for act in actions_to_run:
                        akey = _single_action_dedup_key(act)
                        if akey is not None and akey in self._recent_live_action_keys:
                            skipped_action_keys.append(akey)
                        else:
                            filtered_actions.append(act)
                    has_real_remaining = any(
                        not isinstance(a, WaitAction) for a in filtered_actions
                    )
                    if skipped_action_keys and not has_real_remaining:
                        is_dup_tool = True
                    elif skipped_action_keys:
                        while filtered_actions and isinstance(
                            filtered_actions[0], WaitAction
                        ):
                            filtered_actions.pop(0)
                        logger.info(
                            "Filtered %d already-executed action(s) (%s) from Live tool %s; "
                            "executing remaining %d action(s)",
                            len(skipped_action_keys),
                            ", ".join(skipped_action_keys),
                            event.name,
                            len(filtered_actions),
                        )
                        actions_to_run = filtered_actions
                        dedup_fp = _live_action_dedup_fingerprint(actions_to_run)
                # Also prevent typing the exact same string twice in a row into the
                # same focused field (e.g. "hello Mariohello Mario") without a click/focus change.
                is_dup_same_field_type = (
                    not is_dup_tool
                    and len(actions_to_run) == 1
                    and isinstance(actions_to_run[0], TypeTextAction)
                    and len(actions_to_run[0].text.strip()) >= 2
                    and not actions_to_run[0].clear_before
                    and self._last_live_typed_text is not None
                    and self._last_live_typed_text[0]
                    == actions_to_run[0].text.strip().lower()
                    and (now_mono - self._last_live_typed_text[1])
                    < _LIVE_SAME_FIELD_TYPE_DEDUP_S
                )
                if is_dup_tool or is_dup_same_field_type:
                    self._consecutive_live_dedups += 1
                    fp_dedups = 1
                    if is_dup_tool and dedup_fp is not None:
                        fp_dedups = self._live_tool_dedup_counts.get(dedup_fp, 0) + 1
                        self._live_tool_dedup_counts[dedup_fp] = fp_dedups
                    dup_label = dedup_fp or (
                        f"same_field_type:{actions_to_run[0].text.strip().lower()}"
                        if isinstance(actions_to_run[0], TypeTextAction)
                        else event.name
                    )
                    is_app_lifecycle_tool = event.name in (
                        "open_app",
                        "close_app",
                    ) or any(
                        isinstance(a, (LaunchAppAction, CloseAppAction))
                        for a in actions_to_run
                    )
                    # On the 1st dedup of open_app, close_app, or an unfinished
                    # multi-step call (done=False) — AND only when no more tools
                    # are queued behind it — push a fresh sharp frame and reply
                    # WHEN_IDLE so Live inspects the loaded screen and proceeds
                    # straight to the NEXT step (e.g. Gmail Compose).
                    # On 2nd+ dedup, queued batch items, or repeated completed
                    # single-step sequences, return SILENT to prevent loops.
                    allow_next_step = (
                        is_dup_tool
                        and (not event.done or is_app_lifecycle_tool)
                        and fp_dedups == 1
                        and self._consecutive_live_dedups <= 2
                        and self._live_tool_queue.empty()
                    )
                    dup_scheduling = "WHEN_IDLE" if allow_next_step else "SILENT"
                    logger.info(
                        "Skipping duplicate Live tool call %s (%s) within same utterance (scheduling=%s)",
                        event.name,
                        dup_label,
                        dup_scheduling,
                    )
                    if allow_next_step:
                        if not self.config.dry_run and self.post_action_settle_s > 0:
                            await asyncio.sleep(min(0.6, self.post_action_settle_s * 3.0))
                        await self._push_live_screen_frame(force=True, sharp=True)
                    await self._send_live_tool_result(
                        event.call_id,
                        event.name,
                        {
                            "ok": True,
                            "already_executed": True,
                            "summary": (
                                "Already opened/completed — do NOT repeat it. "
                                "Inspect the fresh screen and proceed directly to the NEXT step (or stop if done)."
                                if allow_next_step
                                else "Action already completed — do not repeat."
                            ),
                        },
                        scheduling=dup_scheduling,
                    )
                    return

                prev_aw = self._get_active_window()
                query_aw = getattr(self.screen, "query_active_window", None)
                if callable(query_aw):
                    with contextlib.suppress(Exception):
                        fresh_aw = await query_aw()
                        if fresh_aw is not None:
                            prev_aw = fresh_aw
                            self._cached_active_window = fresh_aw
                safety_confirm, safety_reason = self._check_actions_safety(
                    actions_to_run, prev_aw
                )
                needs_confirm = (
                    self.config.safety_confirm_destructive and event.is_destructive
                ) or safety_confirm
                if needs_confirm:
                    confirm_reason = (
                        safety_reason
                        if safety_confirm
                        else "Destructive desktop action flagged by Live tool"
                    )
                    approved = await self._request_confirmation(
                        summary=event.summary or _summarize_actions(actions_to_run),
                        risk_reason=confirm_reason,
                    )
                    if not approved:
                        await self.overlay.set_transcript(
                            assistant_status="Cancelled destructive action"
                        )
                        await self._send_live_tool_result(
                            event.call_id,
                            event.name,
                            {
                                "ok": False,
                                "cancelled": True,
                                "reason": f"User rejected action ({confirm_reason})",
                            },
                            scheduling="WHEN_IDLE",
                        )
                        return

                prefix = "[dry-run] " if self.config.dry_run else ""
                summary = event.summary or _summarize_actions(actions_to_run)
                prev_addr = prev_aw.address if prev_aw is not None else ""
                is_url_nav = _is_url_navigation_actions(actions_to_run)
                before_frame = (
                    await self._get_frame(
                        force_capture=False,
                        max_width=self.config.live_action_frame_width,
                    )
                    if (
                        (self.config.click_miss_recovery or is_url_nav)
                        and not self.config.dry_run
                    )
                    else None
                )
                await self._set_state(
                    AssistantState.ACTING,
                    status_text=f"{prefix}{summary}",
                )
                self.input_driver.reset_human_yield()
                turn_stub = BrainTurnResult(
                    input_actions=actions_to_run,
                    summary_text=summary,
                    done=event.done,
                    backend="gemini_live",
                )
                step_results, yielded = await self._execute_actions_with_click_recovery(
                    turn_stub,
                    goal=summary,
                    before_frame=before_frame,
                )
                if yielded:
                    await self._send_live_tool_result(
                        event.call_id,
                        event.name,
                        {"ok": False, "yielded_to_human": True},
                        scheduling="WHEN_IDLE",
                    )
                    return

                all_ok = all(r.ok for r in step_results)
                self._consecutive_live_dedups = 0
                self._live_tool_dedup_counts.clear()
                exec_done_ts = time.monotonic()
                if dedup_fp is not None and all_ok:
                    self._recent_live_tool_fingerprints[dedup_fp] = exec_done_ts
                for act_res in step_results:
                    if act_res.ok:
                        akey = _single_action_dedup_key(act_res.action)
                        if akey is not None:
                            self._recent_live_action_keys[akey] = exec_done_ts
                if all_ok:
                    last_act = actions_to_run[-1]
                    if (
                        isinstance(last_act, TypeTextAction)
                        and len(last_act.text.strip()) >= 2
                    ):
                        self._last_live_typed_text = (
                            last_act.text.strip().lower(),
                            time.monotonic(),
                        )
                    elif any(
                        isinstance(
                            a,
                            (
                                ClickAction,
                                DoubleClickAction,
                                RightClickAction,
                                HotkeyAction,
                                LaunchAppAction,
                                CloseAppAction,
                            ),
                        )
                        for a in actions_to_run
                    ):
                        self._last_live_typed_text = None
                self._remember(f"Tool({event.name}): {summary}")
                launched_act = next(
                    (a for a in actions_to_run if isinstance(a, LaunchAppAction)),
                    None,
                )
                settled_frame: ScreenFrame | None = None
                if launched_act is not None:
                    # Always wait for the launched app window to map/focus BEFORE
                    # capturing the post-tool screenshot for Live (even when the
                    # queue is currently empty — e.g. Chrome opening Gmail).
                    if not self.config.dry_run:
                        await self._wait_for_launched_app_focus(
                            launched_act.app_name,
                            previous_address=prev_addr,
                            previous_window=prev_aw,
                            new_window=launched_act.new_window,
                        )
                    if is_url_nav:
                        settled_frame = await self._wait_for_page_load_settle(
                            before_frame=before_frame
                        )
                    elif not self.config.dry_run and self.post_action_settle_s > 0:
                        await asyncio.sleep(min(0.35, self.post_action_settle_s * 2.0))
                elif not self.config.dry_run and self.post_action_settle_s > 0:
                    if is_url_nav:
                        settled_frame = await self._wait_for_page_load_settle(
                            before_frame=before_frame
                        )
                    else:
                        settle_s = self._compute_post_action_settle(actions_to_run)
                        if settle_s > 0:
                            await asyncio.sleep(settle_s)
                result_scheduling = self._live_result_scheduling(prefer_when_idle=True)
                if result_scheduling == "WHEN_IDLE":
                    if (
                        settled_frame is not None
                        and self._live_running
                        and self.live_session is not None
                        and not self.in_standby
                    ):
                        with contextlib.suppress(Exception):
                            await self.live_session.send_screen_frame(
                                settled_frame, force=True
                            )
                    else:
                        await self._push_live_screen_frame(force=True, sharp=True)
                logger.info(
                    "Live tool executed: %s (%d/%d ok, done=%s, scheduling=%s)",
                    event.name,
                    sum(1 for r in step_results if r.ok),
                    len(step_results),
                    event.done,
                    result_scheduling,
                )
                await self._send_live_tool_result(
                    event.call_id,
                    event.name,
                    {
                        "ok": all_ok,
                        "executed": len(step_results),
                        "dry_run": self.config.dry_run,
                    },
                    scheduling=result_scheduling,
                )
            else:
                await self._send_live_tool_result(
                    event.call_id,
                    event.name,
                    {"ok": True, "overlay_commands": len(event.overlay_commands)},
                    scheduling=self._live_result_scheduling(prefer_when_idle=True),
                )

            if not self.paused and not self.in_standby and not self._has_pending_live_tools():
                await self._set_state(self.idle_state)
                if self.wake_word_active:
                    self._reset_standby_timer()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Live tool call %s failed: %s", event.name, exc)
            with contextlib.suppress(Exception):
                await self._send_live_tool_result(
                    event.call_id,
                    event.name,
                    {"ok": False, "error": str(exc)},
                    scheduling="WHEN_IDLE",
                )
        finally:
            self._live_tool_tasks.pop(event.call_id, None)

    def _build_click_action(
        self,
        x: int,
        y: int,
        *,
        button: str = "left",
        clicks: int = 1,
        reason: str = "",
    ) -> InputAction:
        btn = (button or "left").strip().lower()
        if btn == "right":
            return RightClickAction(x=x, y=y, reason=reason)
        if clicks >= 2 and btn == "left":
            return DoubleClickAction(x=x, y=y, reason=reason)
        valid_btn = btn if btn in ("left", "right", "middle") else "left"
        return ClickAction(x=x, y=y, button=valid_btn, reason=reason)  # type: ignore[arg-type]

    async def _handle_live_click_element(self, event: ToolCallEvent) -> None:
        """Upgrade #3: Resolve click_element(description) via AT-SPI/CDP or 1280px precision brain."""
        self._consecutive_live_dedups = 0
        self._live_tool_dedup_counts.clear()
        self._last_live_typed_text = None
        desc = (event.click_element_description or "").strip()
        if not desc:
            await self._send_live_tool_result(
                event.call_id,
                event.name,
                {"ok": False, "error": "Empty element description"},
                scheduling="WHEN_IDLE",
            )
            return

        # Gate destructive click_element BEFORE both semantic fast-path and deep fallback
        dangerous_click, click_danger_reason = (
            is_dangerous_text(desc)
            if self.config.safety_confirm_destructive
            else (False, "")
        )
        if self.config.safety_confirm_destructive and (
            event.is_destructive or dangerous_click
        ):
            approved = await self._request_confirmation(
                summary=event.summary or f"Click {desc}",
                risk_reason=(
                    click_danger_reason
                    or "Destructive UI element click flagged by Live tool"
                ),
            )
            if not approved:
                await self.overlay.set_transcript(
                    assistant_status="Cancelled destructive action"
                )
                await self._send_live_tool_result(
                    event.call_id,
                    event.name,
                    {
                        "ok": False,
                        "cancelled": True,
                        "reason": "User rejected destructive action",
                    },
                    scheduling="WHEN_IDLE",
                )
                if not self.paused and not self.in_standby:
                    await self._set_state(self.idle_state)
                return

        before_frame = await self._get_frame(
            force_capture=False,
            max_width=self.config.live_action_frame_width,
        )
        monitor = (
            before_frame.monitor
            if before_frame is not None and before_frame.monitor is not None
            else getattr(self.screen, "primary_monitor", None)
        )

        # Fast path: exact AT-SPI / Chrome CDP bounding box (~30ms, $0)
        if self.config.semantic_grounding_enabled and monitor is not None:
            elements = await self.semantic_helper.find_clickable_elements(
                monitor, timeout_s=0.25
            )
            matched = match_ui_element(elements, desc)
            if matched is not None:
                action = self._build_click_action(
                    matched.norm_x,
                    matched.norm_y,
                    button=event.click_element_button,
                    clicks=event.click_element_clicks,
                    reason=f"Click {matched.name}",
                )
                prefix = "[dry-run] " if self.config.dry_run else ""
                summary = f"Clicked {matched.name} ({matched.source})"
                await self._set_state(
                    AssistantState.ACTING, status_text=f"{prefix}{summary}"
                )
                self.input_driver.reset_human_yield()
                stub = BrainTurnResult(
                    input_actions=[action],
                    summary_text=summary,
                    done=True,
                    backend=matched.source,
                )
                step_results, yielded = await self._execute_actions_with_click_recovery(
                    stub,
                    goal=f"Click {desc}",
                    before_frame=before_frame,
                )
                self._remember(
                    f"Clicked '{matched.name}' via {matched.source} at ({matched.norm_x},{matched.norm_y})"
                )
                if self._live_tool_queue.empty():
                    await self._push_live_screen_frame(force=True, sharp=True)
                await self._send_live_tool_result(
                    event.call_id,
                    event.name,
                    {
                        "ok": (not yielded) and all(r.ok for r in step_results),
                        "source": matched.source,
                        "element": matched.name,
                        "x": matched.norm_x,
                        "y": matched.norm_y,
                        "yielded_to_human": yielded,
                    },
                    scheduling=self._live_result_scheduling(prefer_when_idle=True),
                )
                if not self.paused and not self.in_standby and not self._has_pending_live_tools():
                    await self._set_state(self.idle_state)
                return

        # Fast path 2: On-demand local RTX 3060 Qwen3.5-9B GPU grounder (~500-850ms, $0)
        sharp_frame: ScreenFrame | None = None
        if self.local_grounder is not None and bool(
            getattr(self.local_grounder, "is_ready", False)
        ):
            sharp_frame = await self._get_frame(
                force_capture=True,
                max_width=self.config.live_action_frame_width,
            )
            if sharp_frame is not None:
                ground_frame, crop_box = self._prepare_active_window_crop(sharp_frame)
                active_win_str = ""
                if sharp_frame.active_window is not None:
                    active_win_str = (
                        sharp_frame.active_window.title
                        or sharp_frame.active_window.window_class
                        or ""
                    )
                local_xy: tuple[int, int] | None = None
                try:
                    local_xy = await self.local_grounder.ground_click(
                        ground_frame or sharp_frame,
                        desc,
                        active_window=active_win_str,
                        crop_box=crop_box,
                    )
                except Exception as exc:
                    logger.debug("Local GPU ground_click failed (falling back): %s", exc)
                    local_xy = None

                if local_xy is not None:
                    gx, gy = local_xy
                    action = self._build_click_action(
                        gx,
                        gy,
                        button=event.click_element_button,
                        clicks=event.click_element_clicks,
                        reason=f"Click {desc}",
                    )
                    prefix = "[dry-run] " if self.config.dry_run else ""
                    summary = f"Clicked {desc} (local GPU)"
                    await self._set_state(
                        AssistantState.ACTING, status_text=f"{prefix}{summary}"
                    )
                    self.input_driver.reset_human_yield()
                    stub = BrainTurnResult(
                        input_actions=[action],
                        summary_text=summary,
                        done=True,
                        backend="local_grounder",
                    )
                    step_results, yielded = await self._execute_actions_with_click_recovery(
                        stub,
                        goal=f"Click {desc}",
                        before_frame=sharp_frame,
                    )
                    self._remember(
                        f"Clicked '{desc}' via local GPU grounder at ({gx},{gy})"
                    )
                    if self._live_tool_queue.empty():
                        await self._push_live_screen_frame(force=True, sharp=True)
                    await self._send_live_tool_result(
                        event.call_id,
                        event.name,
                        {
                            "ok": (not yielded) and all(r.ok for r in step_results),
                            "source": "local_grounder",
                            "element": desc,
                            "x": gx,
                            "y": gy,
                            "yielded_to_human": yielded,
                        },
                        scheduling=self._live_result_scheduling(prefer_when_idle=True),
                    )
                    if (
                        not self.paused
                        and not self.in_standby
                        and not self._has_pending_live_tools()
                    ):
                        await self._set_state(self.idle_state)
                    return

        # Fallback: sharp 1280px parallel pre-flight + gemini-4-hydrogen precision click
        goal = (
            f"Click the UI element described as: {desc}"
            + (
                f" (button={event.click_element_button}, clicks={event.click_element_clicks})"
                if (event.click_element_button != "left" or event.click_element_clicks != 1)
                else ""
            )
        )
        deep_verdict = DecisionVerdict(
            should_act=True,
            intent=DecisionIntent.PC_CONTROL,
            route_tier=RouteTier.DEEP,
            needs_confirmation=False,
        )
        deep_res = await self._execute_turn(
            goal,
            is_final=True,
            precomputed_verdict=deep_verdict,
            precomputed_frame=sharp_frame,
            force_capture=sharp_frame is None,
            capture_max_width=self.config.live_action_frame_width,
        )
        if self._live_tool_queue.empty():
            await self._push_live_screen_frame(force=True, sharp=True)
        await self._send_live_tool_result(
            event.call_id,
            event.name,
            {
                "ok": deep_res is not None,
                "source": self.config.action_model,
                "summary": (
                    deep_res.summary_text
                    if deep_res is not None
                    else f"Could not click {desc}"
                ),
            },
            scheduling=self._live_result_scheduling(prefer_when_idle=True),
        )

    async def _handle_popup_dismiss(self, text: str) -> BrainTurnResult | None:
        """Upgrade #1: Esc-first popup dismiss (~150ms, $0) with precision X fallback."""
        prefix = "[dry-run] " if self.config.dry_run else ""
        # Transition overlay state BEFORE capturing before_frame so orb state change
        # does not add diff noise between before_frame and after_frame.
        await self._set_state(
            AssistantState.ACTING,
            status_text=f"{prefix}Dismissing popup (Esc)...",
        )
        before_frame = await self._get_frame(
            force_capture=True,
            max_width=self.config.live_action_frame_width,
        )
        esc_action = KeyPressAction(key="Escape", reason="Dismiss popup")
        self.input_driver.reset_human_yield()
        await self.input_driver.execute(esc_action)

        if self.config.dry_run:
            self._remember("Dismissed popup (Esc, dry-run)")
            if not self.paused:
                await self._set_state(self.idle_state)
            return BrainTurnResult(
                input_actions=[esc_action],
                summary_text="Dismissed popup with Escape (dry-run)",
                done=True,
                backend="reflex",
            )

        if self.popup_settle_s > 0:
            await asyncio.sleep(self.popup_settle_s)
        after_frame = await self._get_frame(
            force_capture=True,
            max_width=self.config.live_action_frame_width,
        )
        diff = 0.0
        dismissed = False
        if before_frame is not None and after_frame is not None:
            try:
                unchanged, diff = detect_click_miss(
                    before_frame,
                    after_frame,
                    500,
                    500,
                    local_threshold=0.008,
                    global_threshold=0.008,
                )
                dismissed = not unchanged
            except Exception:
                diff = after_frame.diff_score
                dismissed = diff >= 0.008
        elif after_frame is not None:
            diff = after_frame.diff_score
            dismissed = diff >= 0.008

        if dismissed:
            logger.info("Popup dismissed cleanly with Escape (diff=%.4f, $0)", diff)
            self._remember("Dismissed popup with Escape")
            await self.overlay.set_transcript(
                assistant_status="Dismissed popup (Esc)"
            )
            if self._live_mode_active and self._live_running:
                await self._push_live_screen_frame(force=True, sharp=True)
            if not self.paused:
                await self._set_state(self.idle_state)
                if self.wake_word_active and not self.in_standby:
                    self._reset_standby_timer()
            return BrainTurnResult(
                input_actions=[esc_action],
                summary_text="Dismissed popup with Escape",
                done=True,
                backend="reflex",
            )

        logger.info(
            "Popup ignored Escape (diff=%.4f); delegating precision close to %s",
            diff,
            self.config.action_model,
        )
        fallback_goal = (
            "Close the popup/modal currently visible on screen by clicking "
            "its close (X) or dismiss button."
        )
        deep_verdict = DecisionVerdict(
            should_act=True,
            intent=DecisionIntent.PC_CONTROL,
            route_tier=RouteTier.DEEP,
        )
        result = await self._execute_turn(
            fallback_goal,
            is_final=True,
            precomputed_verdict=deep_verdict,
            precomputed_frame=after_frame,
        )
        if self._live_mode_active and self._live_running:
            await self._push_live_screen_frame(force=True, sharp=True)
        return result

    async def _update_orb_voice_level(self, rms: float, *, speaking: bool) -> None:
        if self.in_standby or self.paused or self.state != AssistantState.LISTENING:
            return
        now = time.monotonic()
        if (now - self._last_orb_level_at) < 0.065:  # ~15 Hz smooth cap
            return
        self._last_orb_level_at = now
        level = min(1.0, max(0.0, rms / 0.12)) if speaking else 0.0
        set_audio_level = getattr(self.overlay, "set_audio_level", None)
        if callable(set_audio_level):
            with contextlib.suppress(Exception):
                await set_audio_level(level, state=AssistantState.LISTENING)

    async def _mic_loop(self) -> None:
        if self.mic is None:
            return
        prev_vad_speaking = False
        try:
            async for pcm in self.mic.chunks():
                if not self._running:
                    break
                if self.in_standby and self.wake_detector is not None:
                    wake_event = await self.wake_detector.process_pcm(pcm)
                    if wake_event is not None:
                        await self._wake_up(
                            reason=f"Wake word ({wake_event.keyword})",
                            wake_event=wake_event,
                        )
                    continue

                vad_ev = self.vad.process(pcm)
                if vad_ev.speaking and not prev_vad_speaking and not self.in_standby:
                    # Fresh human speech onset: clear prior Live tool dedup fingerprints
                    self._reset_live_dedup_state()
                    self._last_live_typed_text = None
                prev_vad_speaking = vad_ev.speaking
                if vad_ev.speaking and not self.in_standby and self.wake_word_active:
                    self._reset_standby_timer()
                if not self.in_standby and not self.paused:
                    await self._update_orb_voice_level(
                        vad_ev.rms, speaking=vad_ev.speaking
                    )

                if (
                    self._live_mode_active
                    and self._live_running
                    and not self.in_standby
                    and self.live_session is not None
                ):
                    if self.paused:
                        continue
                    try:
                        await self.live_session.send_audio_pcm(pcm)
                        if self.vad.speech_ended:
                            await self.live_session.flush_audio()
                    except Exception as exc:
                        logger.debug("Live audio send failed (continuing mic loop): %s", exc)
                    continue

                if self.stt is None:
                    continue
                notify = getattr(self.stt, "notify_vad", None)
                if callable(notify) and self._stt_running:
                    notify(vad_ev.speaking)
                if self.paused or not self._stt_running:
                    continue
                try:
                    await self.stt.feed_pcm(pcm)
                    if self.vad.speech_ended:
                        await self.stt.flush()
                except Exception as exc:
                    logger.debug("STT audio feed failed (continuing mic loop): %s", exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Mic capture loop stopped: %s", exc)

    async def _stt_loop(self) -> None:
        if self.stt is None:
            return
        try:
            async for chunk in self.stt.chunks():
                if not self._running or not self._stt_running:
                    break
                await self._handle_transcript_chunk(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("STT stream loop stopped: %s", exc)

    async def _handle_transcript_chunk(self, chunk: TranscriptChunk) -> None:
        text = chunk.text.strip()
        if not text:
            return
        if self._active_api_error is not None and not self.in_standby:
            self._active_api_error = None
            await self._set_state(self.idle_state)

        # Standby transcript wake-phrase matching (when wake_detector is None)
        if self.in_standby:
            matched, trailing = self.wake_matcher.match(text)
            if not matched:
                return
            await self._wake_up(reason=f"Wake phrase ({self.config.wake_word})")
            if not trailing:
                return
            if self._live_mode_active and self._live_running and self.live_session is not None:
                await self.overlay.set_transcript(trailing, is_final=chunk.is_final)
                if chunk.is_final and await self._try_execute_reflex(
                    trailing, active_window=self._get_active_window()
                ):
                    return
                if chunk.is_final:
                    await self._push_live_screen_frame(force=True)
                    await self.live_session.send_text(trailing)
                return
            text = trailing

        # Active mode: refresh inactivity timeout & check sleep / redundant wake phrase
        if self.wake_word_active:
            self._reset_standby_timer()
            if self.wake_matcher.is_sleep_phrase(text):
                await self._cancel_interim_task()
                await self._enter_standby(reason=self._standby_status_text())
                return
            matched_again, trailing_again = self.wake_matcher.match(text)
            if matched_again:
                if not trailing_again:
                    await self.overlay.set_transcript(
                        text,
                        is_final=chunk.is_final,
                        assistant_status=f"{self.config.assistant_name} listening",
                    )
                    return
                text = trailing_again

        # Visual-only live transcript update (never audio output)
        await self.overlay.set_transcript(text, is_final=chunk.is_final)

        # Immediate fast-path voice stop / barge-in even before debounce
        if _is_fast_stop(text):
            await self._cancel_interim_task()
            await self._abort_and_pause("Stopped by voice")
            return

        if self.paused:
            return

        if not chunk.is_final:
            await self._cancel_interim_task()
            self._interim_task = asyncio.create_task(
                self._debounced_interim_eval(text),
                name="jarvis-interim-debounce",
            )
            return

        # Final transcript arrived: cancel pending interim debounce
        await self._cancel_interim_task()
        norm = _normalize_text(text)
        # Skip duplicate execution if act-while-speaking just executed the same phrase
        if (
            norm
            and norm == self._last_acted_interim
            and (time.monotonic() - self._last_acted_at) < 2.5
        ):
            self._last_acted_interim = ""
            return
        self._last_acted_interim = ""
        await self._schedule_turn(text, is_final=True)

    async def _debounced_interim_eval(self, text: str) -> None:
        try:
            if self.interim_debounce_s > 0:
                await asyncio.sleep(self.interim_debounce_s)
            if not self._running or self.paused:
                return
            frame = await self._get_frame()
            verdict = await self.decision_gate.evaluate(
                text,
                is_final=False,
                frame=frame,
                recent_history=list(self.recent_history),
            )
            if verdict.intent == DecisionIntent.STOP_CANCEL:
                await self._abort_and_pause("Stopped by voice")
                return
            if verdict.should_act and verdict.intent != DecisionIntent.IGNORE:
                self._last_acted_interim = _normalize_text(text)
                self._last_acted_at = time.monotonic()
                await self._schedule_turn(
                    text,
                    is_final=False,
                    precomputed_verdict=verdict,
                    precomputed_frame=frame,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Interim evaluation error: %s", exc)

    # ------------------------------------------------------------------
    # Turn scheduling & barge-in cancellation
    # ------------------------------------------------------------------

    async def _schedule_turn(
        self,
        text: str,
        *,
        is_final: bool,
        from_typed_prompt: bool = False,
        precomputed_verdict: Any | None = None,
        precomputed_frame: ScreenFrame | None = None,
    ) -> None:
        """Start a turn, cancelling any currently running turn (barge-in)."""
        async with self._schedule_lock:
            await self._cancel_active_turn()
            self._turn_generation += 1
            gen = self._turn_generation

            async def _runner() -> BrainTurnResult | None:
                try:
                    return await self._execute_turn(
                        text,
                        is_final=is_final,
                        from_typed_prompt=from_typed_prompt,
                        precomputed_verdict=precomputed_verdict,
                        precomputed_frame=precomputed_frame,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception("Turn execution failed: %s", exc)
                    if self._turn_generation == gen:
                        await self._set_state(
                            AssistantState.ERROR, status_text=f"Error: {exc}"
                        )
                        await self.overlay.set_transcript(
                            assistant_status=f"Error: {exc}"
                        )
                    return None

            self._turn_task = asyncio.create_task(
                _runner(), name=f"jarvis-turn-{gen}"
            )

    async def _cancel_active_turn(self) -> None:
        self._cancel_pending_confirm()
        task = self._turn_task
        self._turn_task = None
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _cancel_interim_task(self) -> None:
        task = self._interim_task
        self._interim_task = None
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _abort_and_pause(self, reason: str) -> None:
        self.paused = True
        self._turn_generation += 1
        await self._cancel_interim_task()
        await self._cancel_active_turn()
        self.action_agent.reset_session()
        with contextlib.suppress(Exception):
            await self.overlay.hide_confirm()
        with contextlib.suppress(Exception):
            await self.overlay.clear_annotations()
        await self._set_state(AssistantState.PAUSED, status_text=reason)
        await self.overlay.set_transcript(assistant_status=reason)

    # ------------------------------------------------------------------
    # Core two-stage execution loop
    # ------------------------------------------------------------------

    async def _try_execute_reflex(
        self,
        text: str,
        *,
        active_window: ActiveWindowInfo | None = None,
    ) -> BrainTurnResult | None:
        """Attempt <15ms $0 local reflex execution for deterministic safe commands."""
        if not self.config.local_reflex_enabled:
            return None
        open_apps: list[dict[str, Any]] | None = None
        low = text.lower()
        if self.hypr_ipc.available and ("focus" in low or "switch to" in low):
            with contextlib.suppress(Exception):
                open_apps = await self.semantic_helper.get_open_apps()
        aw = active_window if active_window is not None else self._get_active_window()
        try:
            match = self.reflex_router.match(
                text, open_apps=open_apps, active_window=aw
            )
        except TypeError:
            match = self.reflex_router.match(text, open_apps=open_apps)
        if match is None:
            return None

        t0 = time.perf_counter()
        prefix = "[dry-run] " if self.config.dry_run else ""
        await self._set_state(
            AssistantState.ACTING,
            status_text=f"{prefix}{match.summary}",
        )
        await self.overlay.set_transcript(assistant_status=f"{prefix}{match.summary}")
        self.input_driver.reset_human_yield()

        executed_ok = 0
        executed_total = 0
        if match.focus_address and self.hypr_ipc.available and not self.config.dry_run:
            focused = await self.hypr_ipc.focus_window(match.focus_address)
            executed_total += 1
            if focused:
                executed_ok += 1

        if match.actions:
            stub = BrainTurnResult(
                input_actions=match.actions,
                summary_text=match.summary,
                done=True,
                backend="reflex",
            )
            step_results, yielded = await self._execute_actions(stub)
            executed_total += len(step_results)
            executed_ok += sum(1 for r in step_results if r.ok)
            if yielded or self.paused:
                return stub

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._record_history(text, match.summary)
        self._log_turn_metrics(
            intent="pc_control",
            tier="reflex",
            backend="reflex",
            capture_ms=0.0,
            gate_ms=0.0,
            brain_ms=0.0,
            exec_ms=elapsed_ms,
            actions_ok=executed_ok,
            actions_total=executed_total,
            total_ms=elapsed_ms,
        )
        logger.info(
            "Reflex executed %s in %.1fms ($0 cloud tokens)",
            match.matched_rules,
            elapsed_ms,
        )
        launched = next(
            (a.app_name for a in match.actions if isinstance(a, LaunchAppAction)),
            "",
        )
        if launched:
            self._schedule_post_launch_refresh(launched_app=launched)
        elif self._live_mode_active and self._live_running and not self.in_standby:
            await self._push_live_screen_frame(force=True)
        if not self.paused:
            await self._set_state(self.idle_state)
            if self.wake_word_active and not self.in_standby:
                self._reset_standby_timer()
        return BrainTurnResult(
            input_actions=match.actions,
            summary_text=match.summary,
            done=True,
            backend="reflex",
        )

    async def _execute_turn(
        self,
        text: str,
        *,
        is_final: bool = True,
        auto_confirm: bool | None = None,
        from_typed_prompt: bool = False,
        precomputed_verdict: Any | None = None,
        precomputed_frame: ScreenFrame | None = None,
        force_capture: bool = False,
        capture_max_width: int | None = None,
    ) -> BrainTurnResult | None:
        turn_start = time.perf_counter()

        # Layer 1: Popup dismiss Esc-first fast-path & <15ms $0 Local Reflex
        if is_final and precomputed_verdict is None:
            if is_popup_dismiss_request(text):
                return await self._handle_popup_dismiss(text)
            if self.config.local_reflex_enabled:
                reflex_res = await self._try_execute_reflex(
                    text, active_window=self._get_active_window()
                )
                if reflex_res is not None:
                    return reflex_res

        if is_final or from_typed_prompt:
            await self._set_state(AssistantState.THINKING, status_text="Routing...")

        # Upgrade #4: Parallel pre-flight capture + AT-SPI/CDP elements + open apps
        t_cap0 = time.perf_counter()
        frame, preflight_apps, preflight_elements = (
            await self._preflight_capture_and_grounding(
                precomputed_frame=precomputed_frame,
                force_capture=force_capture,
                capture_max_width=capture_max_width,
            )
        )
        capture_ms = (time.perf_counter() - t_cap0) * 1000.0

        history_snapshot = list(self.recent_history)
        full_context_notes = self._format_context_notes(
            frame,
            open_apps=preflight_apps,
            elements=preflight_elements,
            crop_box=None,
        )
        use_fast_typed = (
            from_typed_prompt
            and self.config.fast_typed_prompts
            and isinstance(self.decision_gate, GeminiDecisionGate)
        )
        use_speculative = (
            self.config.speculative_routing
            and precomputed_verdict is None
            and is_final
            and not use_fast_typed
            and not self.in_standby
            and not self.paused
        )

        # Prepare active-window crop lazily for PC_CONTROL turns (remapped back to 0..1000)
        cropped_frame: ScreenFrame | None = frame
        active_crop_box: dict[str, float] | None = None
        crop_prepared = False

        def _get_pc_control_inputs() -> tuple[ScreenFrame | None, str, dict[str, float] | None]:
            nonlocal cropped_frame, active_crop_box, crop_prepared
            if not crop_prepared:
                cropped_frame, active_crop_box = self._prepare_active_window_crop(frame)
                crop_prepared = True
            if active_crop_box is not None:
                notes = self._format_context_notes(
                    frame,
                    open_apps=preflight_apps,
                    elements=preflight_elements,
                    crop_box=active_crop_box,
                )
                return cropped_frame, notes, active_crop_box
            return frame, full_context_notes, None

        spec_brain_task: asyncio.Task[BrainTurnResult] | None = None
        spec_used_crop = False
        t_gate0 = time.perf_counter()
        t_brain0 = t_gate0
        brain_ms = 0.0
        result: BrainTurnResult | None = None

        try:
            if precomputed_verdict is not None:
                verdict = precomputed_verdict
            elif use_fast_typed:
                # User explicitly typed/submitted this prompt: use <1ms local router & safety gate
                verdict = await self._typed_heuristic_gate.evaluate(
                    text,
                    is_final=is_final,
                    frame=frame,
                    recent_history=history_snapshot,
                )
                if verdict.intent == DecisionIntent.IGNORE:
                    # Explicit typed prompts should never be silently dropped as chatter
                    verdict = verdict.model_copy(
                        update={
                            "should_act": True,
                            "intent": DecisionIntent.PC_CONTROL,
                        }
                    )
            elif use_speculative:
                # Speculative parallel gate + fast brain planning hides ~600ms gate latency
                spec_model = self._display_model_for_tier(RouteTier.FAST)
                await self._set_state(
                    AssistantState.THINKING,
                    status_text=f"Planning ({spec_model})...",
                )
                spec_verdict = DecisionVerdict(
                    should_act=True,
                    intent=DecisionIntent.PC_CONTROL,
                    route_tier=RouteTier.FAST,
                )
                spec_frame, spec_notes, spec_crop = _get_pc_control_inputs()
                spec_used_crop = spec_crop is not None
                gate_task = asyncio.create_task(
                    self.decision_gate.evaluate(
                        text,
                        is_final=is_final,
                        frame=frame,
                        recent_history=history_snapshot,
                    ),
                    name="jarvis-spec-gate",
                )
                spec_brain_task = asyncio.create_task(
                    self._call_action_agent_run_turn(
                        text,
                        spec_frame,
                        verdict=spec_verdict,
                        history=history_snapshot,
                        context_notes=spec_notes,
                        crop_box=spec_crop,
                    ),
                    name="jarvis-spec-brain",
                )
                try:
                    verdict = await gate_task
                except BaseException:
                    await self._cancel_speculative_task(spec_brain_task)
                    spec_brain_task = None
                    raise
            else:
                verdict = await self.decision_gate.evaluate(
                    text,
                    is_final=is_final,
                    frame=frame,
                    recent_history=history_snapshot,
                )
            gate_ms = (time.perf_counter() - t_gate0) * 1000.0

            if verdict.intent == DecisionIntent.STOP_CANCEL:
                await self._cancel_speculative_task(spec_brain_task, reset_agent=True)
                spec_brain_task = None
                await self._abort_and_pause("Stopped by voice")
                return None

            if verdict.intent == DecisionIntent.IGNORE or not verdict.should_act:
                await self._cancel_speculative_task(spec_brain_task, reset_agent=True)
                spec_brain_task = None
                logger.info(
                    "Ignored transcript %r (intent=%s should_act=%s gate=%.0fms)",
                    text[:80],
                    verdict.intent.value,
                    verdict.should_act,
                    gate_ms,
                )
                if not self.paused:
                    await self._set_state(self.idle_state)
                return None

            model_label = self._display_model_for_tier(verdict.route_tier)
            if spec_brain_task is not None:
                spec_result = await spec_brain_task
                spec_brain_task = None
                brain_ms = (time.perf_counter() - t_brain0) * 1000.0

                needs_deep_rerun = (
                    verdict.intent == DecisionIntent.PC_CONTROL
                    and verdict.route_tier == RouteTier.DEEP
                    and bool(self.config.fast_action_model)
                    and self.config.fast_action_model != self.config.action_model
                    and not spec_result.input_actions
                )
                needs_overlay_rerun = verdict.intent in (
                    DecisionIntent.OVERLAY_ANSWER,
                    DecisionIntent.COACH_ANNOTATE,
                ) and (
                    (not spec_result.overlay_commands and not spec_result.summary_text)
                    or (spec_used_crop and bool(spec_result.overlay_commands))
                )
                if needs_deep_rerun or needs_overlay_rerun:
                    self.action_agent.reset_session()
                    await self._set_state(
                        AssistantState.THINKING,
                        status_text=f"Planning ({model_label})...",
                    )
                    if verdict.intent == DecisionIntent.PC_CONTROL:
                        rerun_frame, rerun_notes, rerun_crop = _get_pc_control_inputs()
                    else:
                        rerun_frame, rerun_notes, rerun_crop = (
                            frame,
                            full_context_notes,
                            None,
                        )
                    t_rerun0 = time.perf_counter()
                    result = await self._call_action_agent_run_turn(
                        text,
                        rerun_frame,
                        verdict=verdict,
                        history=history_snapshot,
                        context_notes=rerun_notes,
                        crop_box=rerun_crop,
                    )
                    brain_ms += (time.perf_counter() - t_rerun0) * 1000.0
                else:
                    result = spec_result
            else:
                await self._set_state(
                    AssistantState.THINKING,
                    status_text=f"Planning ({model_label})...",
                )
                if verdict.intent == DecisionIntent.PC_CONTROL:
                    turn_frame, turn_notes, turn_crop = _get_pc_control_inputs()
                else:
                    turn_frame, turn_notes, turn_crop = (
                        frame,
                        full_context_notes,
                        None,
                    )
                t_brain0 = time.perf_counter()
                result = await self._call_action_agent_run_turn(
                    text,
                    turn_frame,
                    verdict=verdict,
                    history=history_snapshot,
                    context_notes=turn_notes,
                    crop_box=turn_crop,
                )
                brain_ms = (time.perf_counter() - t_brain0) * 1000.0
        finally:
            if spec_brain_task is not None:
                await self._cancel_speculative_task(spec_brain_task)

        # Pure visual-only overlay answer or coaching annotation: never inject input
        if verdict.intent in (
            DecisionIntent.OVERLAY_ANSWER,
            DecisionIntent.COACH_ANNOTATE,
        ):
            await self._apply_overlay_commands(result)
            self._record_history(text, result.summary_text)
            self._log_turn_metrics(
                intent=verdict.intent.value,
                tier=verdict.route_tier.value,
                backend=result.backend,
                capture_ms=capture_ms,
                gate_ms=gate_ms,
                brain_ms=brain_ms,
                exec_ms=0.0,
                actions_ok=0,
                actions_total=0,
                total_ms=(time.perf_counter() - turn_start) * 1000.0,
            )
            if not self.paused:
                await self._set_state(self.idle_state)
                if self.wake_word_active and not self.in_standby:
                    self._reset_standby_timer()
            return result

        # PC control loop (multi-step with safety confirmation & human-yield checks).
        # Clear any stale agent cursor baseline from a previous completed turn so
        # normal human mouse movement *between* turns does not false-trigger yield,
        # while still detecting mid-turn mouse grabs across actions and steps.
        self.input_driver.reset_human_yield()
        current_result = result
        current_step_frame = frame
        total_actions = 0
        ok_actions = 0
        exec_ms = 0.0
        for step in range(self.max_steps):
            await self._apply_overlay_commands(current_result)

            if not current_result.input_actions:
                if step == 0:
                    agent_metrics = getattr(self.action_agent, "last_metrics", {}) or {}
                    dropped = agent_metrics.get("dropped_calls") or []
                    logger.warning(
                        "PC control turn returned 0 executable actions "
                        "(backend=%s summary=%r dropped_calls=%s)",
                        current_result.backend,
                        current_result.summary_text,
                        dropped,
                    )
                    if not current_result.summary_text:
                        await self.overlay.set_transcript(
                            assistant_status="No desktop actions returned by model"
                        )
                break

            bad_url = self._find_unsafe_launch_url(current_result.input_actions)
            if bad_url is not None:
                logger.warning(
                    "Blocked LaunchAppAction with unsafe URL in turn: %r", bad_url
                )
                self.action_agent.reset_session()
                await self.overlay.set_transcript(
                    assistant_status=f"Blocked unsafe URL: {bad_url}"
                )
                if not self.paused:
                    await self._set_state(
                        self.idle_state, status_text="Blocked unsafe URL"
                    )
                self._record_history(text, f"Blocked unsafe URL: {bad_url}")
                return BrainTurnResult(
                    overlay_commands=current_result.overlay_commands,
                    input_actions=[],
                    summary_text=f"Blocked unsafe URL: {bad_url}",
                    requires_confirmation=False,
                    confirmation_reason="",
                    done=True,
                    interaction_id=None,
                    action_call_ids=[],
                    backend=current_result.backend,
                )

            step_active_window = (
                current_step_frame.active_window
                if current_step_frame is not None
                else None
            ) or self._get_active_window()
            safety_confirm, safety_reason = self._check_actions_safety(
                current_result.input_actions, step_active_window
            )
            needs_confirm = (
                self.config.safety_confirm_destructive
                and (
                    (step == 0 and verdict.needs_confirmation)
                    or current_result.requires_confirmation
                )
            ) or safety_confirm
            if needs_confirm:
                summary = (
                    current_result.summary_text
                    or _summarize_actions(current_result.input_actions)
                )
                reason = (
                    current_result.confirmation_reason
                    or safety_reason
                    or f"Risk level: {verdict.risk_level.value}"
                )
                approved = await self._request_confirmation(
                    summary=summary,
                    risk_reason=reason,
                    auto_confirm=auto_confirm,
                )
                if not approved:
                    self.action_agent.reset_session()
                    await self.overlay.set_transcript(
                        assistant_status="Cancelled destructive action"
                    )
                    if not self.paused:
                        await self._set_state(self.idle_state, status_text="Cancelled")
                    self._record_history(text, "Cancelled destructive action")
                    return BrainTurnResult(
                        overlay_commands=current_result.overlay_commands,
                        input_actions=[],
                        summary_text="Cancelled destructive action",
                        requires_confirmation=True,
                        confirmation_reason=reason,
                        done=True,
                        interaction_id=None,
                        action_call_ids=[],
                        backend=current_result.backend,
                    )

            prefix = "[dry-run] " if self.config.dry_run else ""
            action_summary = (
                current_result.summary_text
                or _summarize_actions(current_result.input_actions)
            )
            await self._set_state(
                AssistantState.ACTING,
                status_text=f"{prefix}{action_summary}",
            )
            step_before_frame = frame if step == 0 else current_step_frame
            t_exec0 = time.perf_counter()
            step_results, yielded = await self._execute_actions_with_click_recovery(
                current_result,
                goal=text,
                before_frame=step_before_frame,
            )
            exec_ms += (time.perf_counter() - t_exec0) * 1000.0
            total_actions += len(step_results)
            ok_actions += sum(1 for r in step_results if r.ok)

            if yielded or self.paused:
                self.action_agent.reset_session()
                self._record_history(text, "Paused (human took control)")
                self._log_turn_metrics(
                    intent=verdict.intent.value,
                    tier=verdict.route_tier.value,
                    backend=current_result.backend,
                    capture_ms=capture_ms,
                    gate_ms=gate_ms,
                    brain_ms=brain_ms,
                    exec_ms=exec_ms,
                    actions_ok=ok_actions,
                    actions_total=total_actions,
                    total_ms=(time.perf_counter() - turn_start) * 1000.0,
                )
                return current_result

            launched_in_step = next(
                (
                    a.app_name
                    for a in current_result.input_actions
                    if isinstance(a, LaunchAppAction)
                ),
                "",
            )
            if launched_in_step:
                self._schedule_post_launch_refresh(launched_app=launched_in_step)

            if current_result.done or step + 1 >= self.max_steps:
                break

            settle_s = self._compute_post_action_settle(current_result.input_actions)
            if settle_s > 0:
                await asyncio.sleep(settle_s)
            t_fcap0 = time.perf_counter()
            fresh_frame = await self._get_frame(
                force_capture=True,
                image_format="png",
            )
            current_step_frame = fresh_frame
            capture_ms += (time.perf_counter() - t_fcap0) * 1000.0
            await self._set_state(
                AssistantState.THINKING,
                status_text=f"Checking screen ({model_label})...",
            )
            t_fbrain0 = time.perf_counter()
            current_result = await self.action_agent.submit_action_results(
                step_results,
                fresh_frame,
                interaction_id=current_result.interaction_id,
            )
            brain_ms += (time.perf_counter() - t_fbrain0) * 1000.0

        self._record_history(text, current_result.summary_text)
        self._log_turn_metrics(
            intent=verdict.intent.value,
            tier=verdict.route_tier.value,
            backend=current_result.backend,
            capture_ms=capture_ms,
            gate_ms=gate_ms,
            brain_ms=brain_ms,
            exec_ms=exec_ms,
            actions_ok=ok_actions,
            actions_total=total_actions,
            total_ms=(time.perf_counter() - turn_start) * 1000.0,
        )
        if not self.paused:
            await self._set_state(self.idle_state)
            if self.wake_word_active and not self.in_standby:
                self._reset_standby_timer()
        return current_result

    async def _execute_actions(
        self,
        result: BrainTurnResult,
    ) -> tuple[list[ActionResult], bool]:
        step_results: list[ActionResult] = []
        ring_ids: list[str] = []
        self._last_cursor_ring_ids = ring_ids
        call_ids = result.action_call_ids
        for idx, action in enumerate(result.input_actions):
            if self.paused:
                return step_results, True

            if isinstance(action, _POINTER_ACTION_TYPES):
                ring_id = f"cursor-{uuid.uuid4().hex[:6]}"
                ring_ids.append(ring_id)
                await self.overlay.send(
                    AddAnnotationCommand(
                        id=ring_id,
                        kind=AnnotationKind.CURSOR_RING,
                        x=action.x,
                        y=action.y,
                        radius=24,
                        label=action.reason[:32] if action.reason else "",
                        color="#22C55E",
                        ttl_ms=900,
                    )
                )

            call_id = call_ids[idx] if idx < len(call_ids) else None
            prev_aw = self._get_active_window() if isinstance(action, LaunchAppAction) else None
            prev_addr = prev_aw.address if prev_aw is not None else ""
            action_res = await self.input_driver.execute(action, call_id=call_id)
            step_results.append(action_res)

            if action_res.yielded_to_human:
                await self._handle_human_yield(action_res.error or "Mouse moved by user")
                return step_results, True

            if not action_res.ok:
                err_msg = action_res.error or "Unknown input driver error"
                logger.warning("Input action %s failed: %s", action.type, err_msg)
                await self.overlay.set_transcript(
                    assistant_status=f"Action failed ({action.type}): {err_msg}"
                )
            elif (
                isinstance(action, LaunchAppAction)
                and idx + 1 < len(result.input_actions)
            ):
                # Wait for launched window to map/focus before running subsequent chained actions
                await self._wait_for_launched_app_focus(
                    action.app_name, previous_address=prev_addr
                )
            elif (
                _is_focus_switch_hotkey(action)
                and idx + 1 < len(result.input_actions)
                and isinstance(result.input_actions[idx + 1], TypeTextAction)
                and not self.config.dry_run
                and self.post_action_settle_s > 0
            ):
                # Allow browser new-tab / address-bar focus (Ctrl+T / Ctrl+L) to settle
                # before wtype types so opening characters are never dropped.
                await asyncio.sleep(min(0.12, self.post_action_settle_s))

        return step_results, False

    async def _execute_actions_with_click_recovery(
        self,
        result: BrainTurnResult,
        *,
        goal: str,
        before_frame: ScreenFrame | None,
    ) -> tuple[list[ActionResult], bool]:
        """Upgrade #2: Execute actions and perform at most 1 zoomed-crosshair re-click on miss."""
        step_results, yielded = await self._execute_actions(result)
        ring_ids = list(self._last_cursor_ring_ids)
        if (
            yielded
            or self.paused
            or self.config.dry_run
            or not self.config.click_miss_recovery
            or before_frame is None
        ):
            return step_results, yielded

        click_actions = [
            (r.action, r)
            for r in step_results
            if r.ok
            and isinstance(
                r.action, (ClickAction, DoubleClickAction, RightClickAction)
            )
        ]
        if len(click_actions) != 1 or len(step_results) != 1:
            return step_results, yielded

        click_act, _ = click_actions[0]
        # Clear temporary cursor ring BEFORE settle & grim capture so the overlay ring
        # does not inflate roi_diff and mask a real click miss!
        if ring_ids:
            await self.overlay.clear_annotations(ids=ring_ids)
        if self.click_verify_settle_s > 0:
            await asyncio.sleep(self.click_verify_settle_s)
        after_frame = await self._get_frame(
            force_capture=True,
            max_width=self.config.live_action_frame_width,
        )
        if after_frame is None:
            return step_results, yielded

        try:
            missed, roi_diff = detect_click_miss(
                before_frame, after_frame, click_act.x, click_act.y
            )
        except Exception as exc:
            logger.debug("Click-miss diff skipped: %s", exc)
            return step_results, yielded

        if not missed:
            return step_results, yielded

        local_refine_fn = (
            getattr(self.local_grounder, "refine_missed_click", None)
            if (
                self.local_grounder is not None
                and bool(getattr(self.local_grounder, "is_ready", False))
            )
            else None
        )
        agent_refine_fn = getattr(self.action_agent, "refine_missed_click", None)
        if not callable(local_refine_fn) and not callable(agent_refine_fn):
            return step_results, yielded

        try:
            zoomed_png, crop_box = make_zoomed_crosshair_crop(
                after_frame, click_act.x, click_act.y
            )
            active_win = (
                after_frame.active_window.title
                if after_frame.active_window is not None
                else ""
            )
            refined: tuple[int, int] | None = None
            if callable(local_refine_fn):
                try:
                    refined = await local_refine_fn(
                        goal=goal,
                        prev_norm_x=click_act.x,
                        prev_norm_y=click_act.y,
                        zoomed_png=zoomed_png,
                        crop_box=crop_box,
                        active_window=active_win,
                    )
                except Exception as exc:
                    logger.debug(
                        "Local GPU click-miss refinement failed (falling back): %s", exc
                    )
                    refined = None
            if refined is None and callable(agent_refine_fn):
                refined = await agent_refine_fn(
                    goal=goal,
                    prev_norm_x=click_act.x,
                    prev_norm_y=click_act.y,
                    zoomed_png=zoomed_png,
                    crop_box=crop_box,
                    active_window=active_win,
                )
        except Exception as exc:
            logger.debug("Click-miss refinement failed: %s", exc)
            return step_results, yielded

        if refined is None or refined == (click_act.x, click_act.y):
            return step_results, yielded

        rx, ry = refined
        # Guard 1: Skip same-button jitter (< 10 normalized units, e.g. (48,230)->(50,225))
        # so we never double-click a button like Gmail 'Compose'!
        if math.hypot(rx - click_act.x, ry - click_act.y) < _MIN_REFINED_CLICK_DISPLACEMENT:
            logger.debug(
                "Skipping refined click (%d,%d)->(%d,%d): displacement < %.1f units",
                click_act.x,
                click_act.y,
                rx,
                ry,
                _MIN_REFINED_CLICK_DISPLACEMENT,
            )
            return step_results, yielded

        # Guard 2: Re-verify screen diff right before firing the retry click.
        # Slow web modals (e.g. Gmail Compose) often finish painting during the ~900ms
        # refine_missed_click call — abort retry if Click #1 already took effect!
        pre_retry_frame = await self._get_frame(
            force_capture=True,
            max_width=self.config.live_action_frame_width,
        )
        if pre_retry_frame is not None:
            try:
                still_missed, _ = detect_click_miss(
                    before_frame, pre_retry_frame, click_act.x, click_act.y
                )
                if not still_missed:
                    logger.info(
                        "Click at (%d, %d) took effect during refinement; skipping retry click at (%d, %d)",
                        click_act.x,
                        click_act.y,
                        rx,
                        ry,
                    )
                    return step_results, yielded
            except Exception:
                pass
        if isinstance(click_act, RightClickAction):
            retry_act: InputAction = RightClickAction(
                x=rx, y=ry, reason=f"Refined {click_act.reason or 'click'}"
            )
        elif isinstance(click_act, DoubleClickAction):
            retry_act = DoubleClickAction(
                x=rx, y=ry, reason=f"Refined {click_act.reason or 'double-click'}"
            )
        else:
            retry_act = ClickAction(
                x=rx,
                y=ry,
                button=click_act.button,
                reason=f"Refined {click_act.reason or 'click'}",
            )

        logger.info(
            "Click miss detected at (%d, %d) (roi_diff=%.4f); refined click at (%d, %d)",
            click_act.x,
            click_act.y,
            roi_diff,
            rx,
            ry,
        )
        retry_res = await self.input_driver.execute(
            retry_act, call_id=step_results[0].call_id
        )
        if retry_res.yielded_to_human:
            await self._handle_human_yield(retry_res.error or "Mouse moved by user")
            return [retry_res], True
        self._remember(f"Refined missed click ({click_act.x},{click_act.y})->({rx},{ry})")
        return [retry_res], False

    def _remember(self, entry: str) -> None:
        cleaned = " ".join(entry.strip().split())
        if cleaned:
            self._memory.append(cleaned[:180])

    async def _safe_get_open_apps(self) -> list[dict[str, Any]] | None:
        if not self.hypr_ipc.available:
            return None
        with contextlib.suppress(Exception):
            return await self.semantic_helper.get_open_apps()
        return None

    async def _safe_find_clickable_elements(
        self, monitor: Any
    ) -> list[UIElement] | None:
        if not self.config.semantic_grounding_enabled or monitor is None:
            return None
        with contextlib.suppress(Exception):
            return await self.semantic_helper.find_clickable_elements(
                monitor, timeout_s=0.25
            )
        return None

    async def _preflight_capture_and_grounding(
        self,
        *,
        precomputed_frame: ScreenFrame | None = None,
        force_capture: bool = False,
        capture_max_width: int | None = None,
    ) -> tuple[ScreenFrame | None, list[dict[str, Any]] | None, list[UIElement] | None]:
        """Run screen capture, open-apps query, and AT-SPI/CDP grounding concurrently."""
        latest = getattr(self.screen, "latest_frame", None)
        known_monitor = (
            (
                precomputed_frame.monitor
                if precomputed_frame is not None and precomputed_frame.monitor is not None
                else None
            )
            or getattr(self.screen, "primary_monitor", None)
            or (latest.monitor if latest is not None else None)
        )

        async def _resolve_frame() -> ScreenFrame | None:
            if precomputed_frame is not None:
                if precomputed_frame.active_window is not None:
                    self._cached_active_window = precomputed_frame.active_window
                return precomputed_frame
            return await self._get_frame(
                force_capture=force_capture,
                max_width=capture_max_width,
            )

        frame, open_apps, elements = await asyncio.gather(
            _resolve_frame(),
            self._safe_get_open_apps(),
            self._safe_find_clickable_elements(known_monitor),
        )
        if (
            elements is None
            and known_monitor is None
            and self.config.semantic_grounding_enabled
            and frame is not None
            and frame.monitor is not None
        ):
            elements = await self._safe_find_clickable_elements(frame.monitor)
        return frame, open_apps, elements

    def _prepare_active_window_crop(
        self, frame: ScreenFrame | None
    ) -> tuple[ScreenFrame | None, dict[str, float] | None]:
        """Crop a focused tiled/floating window for sharper/faster deep vision turns."""
        if not self.config.active_window_crop_enabled or frame is None:
            return frame, None
        monitor = frame.monitor or getattr(self.screen, "primary_monitor", None)
        aw = frame.active_window or self._get_active_window()
        if monitor is None or aw is None:
            return frame, None
        try:
            cropped = make_active_window_crop(frame, monitor, aw)
        except Exception as exc:
            logger.debug("Active-window crop skipped: %s", exc)
            return frame, None
        if cropped is None:
            return frame, None
        crop_jpeg, crop_box = cropped
        span_x = max(1.0, float(crop_box["x1"]) - float(crop_box["x0"]))
        span_y = max(1.0, float(crop_box["y1"]) - float(crop_box["y0"]))
        crop_w = max(1, int(round(frame.width * (span_x / 1000.0))))
        crop_h = max(1, int(round(frame.height * (span_y / 1000.0))))
        cropped_frame = frame.model_copy(
            update={
                "jpeg_bytes": crop_jpeg,
                "image_mime": "image/jpeg",
                "width": crop_w,
                "height": crop_h,
            }
        )
        return cropped_frame, crop_box

    @staticmethod
    def _project_elements_to_crop_box(
        elements: list[UIElement],
        crop_box: dict[str, float] | None,
    ) -> list[UIElement]:
        if not crop_box or not elements:
            return elements
        x0 = float(crop_box.get("x0", 0.0))
        y0 = float(crop_box.get("y0", 0.0))
        x1 = float(crop_box.get("x1", 1000.0))
        y1 = float(crop_box.get("y1", 1000.0))
        span_x = x1 - x0
        span_y = y1 - y0
        if span_x <= 0.0 or span_y <= 0.0:
            return elements
        projected: list[UIElement] = []
        for el in elements:
            cx = int(round(((el.norm_x - x0) / span_x) * 1000.0))
            cy = int(round(((el.norm_y - y0) / span_y) * 1000.0))
            if 0 <= cx <= 1000 and 0 <= cy <= 1000:
                cw = max(1, min(1000, int(round((el.norm_w / span_x) * 1000.0))))
                ch = max(1, min(1000, int(round((el.norm_h / span_y) * 1000.0))))
                projected.append(
                    UIElement(
                        name=el.name,
                        role=el.role,
                        norm_x=cx,
                        norm_y=cy,
                        norm_w=cw,
                        norm_h=ch,
                        source=el.source,
                        confidence=el.confidence,
                    )
                )
        return projected

    def _format_context_notes(
        self,
        frame: ScreenFrame | None = None,
        *,
        open_apps: list[dict[str, Any]] | None = None,
        elements: list[UIElement] | None = None,
        crop_box: dict[str, float] | None = None,
    ) -> str:
        sections: list[str] = []
        aw = (
            frame.active_window
            if frame is not None and frame.active_window is not None
            else self._get_active_window()
        )
        if aw is not None:
            hint = classify_active_window(aw)
            sections.append(
                f"Active window: {aw.title or 'untitled'} [{aw.window_class or '?'}] ({hint.category})"
            )
            sections.append(f"App hint: {hint.hint_text}")
        if self._memory:
            mem_lines = "\n".join(f"- {m}" for m in list(self._memory)[-8:])
            sections.append(f"Recent session memory:\n{mem_lines}")
        if open_apps:
            app_desc = ", ".join(
                f"{a.get('window_class') or a.get('class') or a.get('title')}(ws{a.get('workspace_id', '?')})"
                for a in open_apps[:8]
            )
            sections.append(f"Open apps: {app_desc}")
        if elements:
            proj = self._project_elements_to_crop_box(elements, crop_box)
            elem_block = format_elements_context(proj, max_items=20)
            if elem_block:
                coord_label = (
                    "crop-relative 0..1000 coords"
                    if crop_box is not None
                    else "exact 0..1000 coords"
                )
                sections.append(
                    f"Detected clickable UI elements ({coord_label}):\n{elem_block}"
                )
        return "\n".join(sections)

    async def _build_context_notes(
        self,
        frame: ScreenFrame | None = None,
        *,
        crop_box: dict[str, float] | None = None,
    ) -> str:
        """Upgrade #5: Build rolling memory + open apps + AT-SPI/CDP element context."""
        monitor = (
            frame.monitor
            if frame is not None and frame.monitor is not None
            else getattr(self.screen, "primary_monitor", None)
        )
        apps, elements = await asyncio.gather(
            self._safe_get_open_apps(),
            self._safe_find_clickable_elements(monitor),
        )
        return self._format_context_notes(
            frame, open_apps=apps, elements=elements, crop_box=crop_box
        )

    async def _call_action_agent_run_turn(
        self,
        prompt: str,
        frame: ScreenFrame | None,
        *,
        verdict: DecisionVerdict | None,
        history: list[str],
        context_notes: str,
        crop_box: dict[str, float] | None = None,
    ) -> BrainTurnResult:
        kwargs: dict[str, Any] = {"verdict": verdict, "history": history}
        try:
            sig = inspect.signature(self.action_agent.run_turn)
            params = sig.parameters
            has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if has_varkw or "context_notes" in params:
                kwargs["context_notes"] = context_notes
            if has_varkw or "crop_box" in params:
                kwargs["crop_box"] = crop_box
        except (TypeError, ValueError):
            kwargs["context_notes"] = context_notes
            kwargs["crop_box"] = crop_box
        try:
            return await self.action_agent.run_turn(prompt, frame, **kwargs)
        except TypeError as exc:
            msg = str(exc)
            if "unexpected keyword argument" not in msg:
                raise
            # Graceful fallback for wrapper stubs forwarding *args/**kwargs to minimal run_turn
            fallback_kwargs = dict(kwargs)
            if "crop_box" in msg:
                fallback_kwargs.pop("crop_box", None)
                try:
                    return await self.action_agent.run_turn(
                        prompt, frame, **fallback_kwargs
                    )
                except TypeError as exc2:
                    if "unexpected keyword argument" not in str(exc2):
                        raise
            fallback_kwargs.pop("crop_box", None)
            fallback_kwargs.pop("context_notes", None)
            return await self.action_agent.run_turn(prompt, frame, **fallback_kwargs)

    async def _handle_human_yield(self, reason: str) -> None:
        self.paused = True
        await self._set_state(
            AssistantState.PAUSED,
            status_text="Yielded to human mouse",
        )
        await self.overlay.set_transcript(
            assistant_status=f"Paused: {reason}"
        )

    def _on_human_yield(self, info: HumanYieldInfo) -> None:
        logger.info(
            "Human mouse priority yield triggered (distance=%.1fpx > %dpx)",
            info.distance_px,
            info.threshold_px,
        )

    async def _request_confirmation(
        self,
        *,
        summary: str,
        risk_reason: str,
        auto_confirm: bool | None = None,
    ) -> bool:
        action_id = f"confirm-{uuid.uuid4().hex[:8]}"
        await self._set_state(
            AssistantState.CONFIRMING,
            status_text="Awaiting confirmation",
        )
        await self.overlay.show_confirm(
            action_id=action_id,
            summary=summary,
            risk_reason=risk_reason,
        )

        if auto_confirm is not None:
            await self.overlay.hide_confirm(action_id=action_id)
            return bool(auto_confirm)

        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        self._pending_confirm_id = action_id
        self._pending_confirm_future = future

        try:
            approved = await asyncio.wait_for(future, timeout=self.confirm_timeout_s)
        except TimeoutError:
            approved = False
        finally:
            self._pending_confirm_id = None
            self._pending_confirm_future = None
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await self.overlay.hide_confirm(action_id=action_id)
        return approved

    def _cancel_pending_confirm(self) -> None:
        fut = self._pending_confirm_future
        if fut is not None and not fut.done():
            fut.cancel()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _display_model_for_tier(self, tier: RouteTier) -> str:
        if tier == RouteTier.FAST and self.config.fast_action_model:
            return self.config.fast_action_model
        return self.config.action_model

    def _compute_post_action_settle(self, actions: list[InputAction]) -> float:
        if self.post_action_settle_s <= 0:
            return 0.0
        for act in actions:
            if isinstance(
                act, (ClickAction, DoubleClickAction, LaunchAppAction, CloseAppAction)
            ):
                return self.post_action_settle_s
            if isinstance(act, TypeTextAction) and act.press_enter:
                return self.post_action_settle_s
            if isinstance(act, KeyPressAction) and act.key.lower() in ("return", "enter"):
                return self.post_action_settle_s
        return min(self.post_action_settle_s, 0.06)

    async def _cancel_speculative_task(
        self,
        task: asyncio.Task[BrainTurnResult] | None,
        *,
        reset_agent: bool = False,
    ) -> None:
        if task is None:
            return
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        if reset_agent:
            self.action_agent.reset_session()

    async def _get_frame(
        self,
        *,
        force_capture: bool = False,
        image_format: str = "jpeg",
        max_width: int | None = None,
    ) -> ScreenFrame | None:
        frame: ScreenFrame | None = None
        get_or_capture = getattr(self.screen, "get_or_capture_frame", None)
        if callable(get_or_capture):
            try:
                kwargs: dict[str, Any] = {
                    "max_age_s": self.fresh_frame_max_age_s,
                    "force": force_capture,
                }
                if image_format != "jpeg":
                    kwargs["image_format"] = image_format
                if max_width is not None:
                    kwargs["max_width"] = max_width
                try:
                    frame = await get_or_capture(**kwargs)
                except TypeError:
                    frame = await get_or_capture(
                        max_age_s=self.fresh_frame_max_age_s,
                        force=force_capture,
                    )
            except Exception as exc:
                logger.debug("Screen capture unavailable: %s", exc)
                frame = self.screen.latest_frame
        elif not force_capture and self.screen.latest_frame is not None:
            frame = self.screen.latest_frame
        else:
            try:
                cap_kwargs: dict[str, Any] = {}
                if image_format != "jpeg":
                    cap_kwargs["image_format"] = image_format
                if max_width is not None:
                    cap_kwargs["max_width"] = max_width
                if cap_kwargs:
                    try:
                        frame = await self.screen.capture_now(**cap_kwargs)
                    except TypeError:
                        frame = await self.screen.capture_now()
                else:
                    frame = await self.screen.capture_now()
            except Exception as exc:
                logger.debug("Screen capture unavailable: %s", exc)
                frame = self.screen.latest_frame
        if frame is not None and frame.active_window is not None:
            self._cached_active_window = frame.active_window
        return frame

    def _log_turn_metrics(
        self,
        *,
        intent: str,
        tier: str,
        backend: str,
        capture_ms: float,
        gate_ms: float,
        brain_ms: float,
        exec_ms: float,
        actions_ok: int,
        actions_total: int,
        total_ms: float,
    ) -> None:
        self.last_turn_metrics = {
            "intent": intent,
            "tier": tier,
            "backend": backend,
            "capture_ms": round(capture_ms, 1),
            "gate_ms": round(gate_ms, 1),
            "brain_ms": round(brain_ms, 1),
            "exec_ms": round(exec_ms, 1),
            "actions_ok": actions_ok,
            "actions_total": actions_total,
            "total_ms": round(total_ms, 1),
            "dry_run": self.config.dry_run,
        }
        logger.info(
            "Turn complete [intent=%s tier=%s backend=%s]: capture=%.0fms gate=%.0fms "
            "brain=%.0fms exec=%.0fms total=%.0fms actions=%d/%d (dry_run=%s)",
            intent,
            tier,
            backend,
            capture_ms,
            gate_ms,
            brain_ms,
            exec_ms,
            total_ms,
            actions_ok,
            actions_total,
            self.config.dry_run,
        )

    async def _apply_overlay_commands(self, result: BrainTurnResult) -> None:
        for cmd in result.overlay_commands:
            await self.overlay.send(cmd)
        if result.summary_text:
            await self.overlay.set_transcript(assistant_status=result.summary_text)

    async def _set_state(
        self,
        state: AssistantState,
        *,
        status_text: str = "",
    ) -> None:
        self.state = state
        if state == AssistantState.STANDBY:
            await self.overlay.set_state(
                state, glow_intensity=0.0, status_text=status_text
            )
        else:
            await self.overlay.set_state(state, status_text=status_text)

    def _record_history(self, user_text: str, assistant_summary: str) -> None:
        self.recent_history.append(f"user: {user_text}")
        self._remember(f"User: {user_text}")
        if assistant_summary:
            self.recent_history.append(f"assistant: {assistant_summary}")
            self._remember(f"{self.config.assistant_name}: {assistant_summary}")
