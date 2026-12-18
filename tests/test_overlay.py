"""Unit tests for the transparent GTK4 overlay subsystem and async IPC client."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jarvis.config import JarvisConfig
from jarvis.overlay import (
    GTK_OVERLAY_SCRIPT,
    STATE_GLOW_COLORS,
    NoopOverlayClient,
    OverlayClient,
    create_overlay_client,
)
from jarvis.protocol import (
    AddAnnotationCommand,
    AnnotationKind,
    AssistantState,
    ClearAnnotationsCommand,
    ConfirmResponseEvent,
    HideConfirmCommand,
    OverlayPlanItem,
    OverlayReadyEvent,
    OverlayState,
    PauseToggledEvent,
    PromptSubmittedEvent,
    QuitCommand,
    SetStateCommand,
    SetTranscriptCommand,
    ShowConfirmCommand,
    StopClickedEvent,
    decode_overlay_command,
)

# ---------------------------------------------------------------------------
# Fake overlay subprocess for deterministic IPC tests
# ---------------------------------------------------------------------------

FAKE_OVERLAY_SOURCE = """\
import json
import sys
import time

log_path = sys.argv[1]

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

emit({"type": "overlay_ready", "width": 2560, "height": 1440, "timestamp": 100.0})

with open(log_path, "w", encoding="utf-8") as log_fh:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        log_fh.write(line + "\\n")
        log_fh.flush()
        cmd = json.loads(line)
        t = cmd["type"]
        if t == "show_confirm":
            # Inject an invalid line first to verify client resilience
            sys.stdout.write("not-valid-json\\n")
            sys.stdout.flush()
            emit({
                "type": "confirm_response",
                "action_id": cmd["action_id"],
                "approved": True,
                "timestamp": 101.0,
            })
        elif t == "set_transcript" and cmd.get("text") == "trigger-events":
            emit({"type": "prompt_submitted", "text": "highlight button", "timestamp": 102.0})
            emit({"type": "pause_toggled", "paused": True, "timestamp": 103.0})
            emit({"type": "stop_clicked", "timestamp": 104.0})
        elif t == "quit":
            break
"""


# ---------------------------------------------------------------------------
# System /usr/bin/python3 gtk_overlay.py --check & pure-stdlib parser tests
# ---------------------------------------------------------------------------


def test_gtk_overlay_headless_self_check() -> None:
    cfg = JarvisConfig()
    assert GTK_OVERLAY_SCRIPT.is_file()
    result = subprocess.run(
        [cfg.overlay_python, str(GTK_OVERLAY_SCRIPT), "--check"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, (
        f"--check failed (rc={result.returncode}):\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )
    assert result.stderr.strip() == "", f"Unexpected stderr warnings: {result.stderr!r}"
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["layer_shell"] is True
    assert payload["cairo_region"] is True
    assert payload["orb_verified"] is True
    assert payload["commands_verified"] >= 7


def test_gtk_overlay_stdlib_parser_and_animation_math() -> None:
    spec = importlib.util.spec_from_file_location("gtk_overlay_mod", GTK_OVERLAY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gtk_overlay_mod"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("gtk_overlay_mod", None)

    parsed = mod.parse_command_line(
        '{"type":"add_annotation","id":"a1","kind":"box","x":250,"y":500,"width":100,"height":50}'
    )
    assert parsed["id"] == "a1"
    assert parsed["kind"] == "box"
    assert parsed["x"] == 250

    with pytest.raises(ValueError):
        mod.parse_command_line('{"type":"unknown_cmd"}')

    with pytest.raises(ValueError):
        mod.parse_command_line('{"type":"set_state","state":"invalid_state"}')

    with pytest.raises(ValueError):
        mod.parse_command_line(
            '{"type":"add_annotation","id":"bad","kind":"box","x":1500,"y":0}'
        )

    assert mod.norm_to_px(500, 2560) == pytest.approx(1280.0)
    assert mod.norm_to_px(-10, 1000) == pytest.approx(0.0)
    assert mod.norm_to_px(1200, 1000) == pytest.approx(1000.0)

    r, g, b = mod.parse_hex_color("#22C55E")
    assert (r, g, b) == pytest.approx((0x22 / 255.0, 0xC5 / 255.0, 0x5E / 255.0))
    assert mod.parse_hex_color("#F0F") == pytest.approx((1.0, 0.0, 1.0))

    # Annotation TTL fade-in, steady, fade-out, and expiry
    ann = mod.AnnotationItem(
        id="t1",
        kind="cursor_ring",
        x=500,
        y=500,
        width=None,
        height=None,
        x2=None,
        y2=None,
        radius=20,
        label="",
        text="",
        color="#38BDF8",
        color_rgb=(0.22, 0.74, 0.97),
        ttl_ms=1000,
        created_at=10.0,
    )
    assert ann.alpha_at(10.0) == pytest.approx(0.0)
    assert ann.alpha_at(10.5) == pytest.approx(1.0)
    assert 0.0 < ann.alpha_at(10.9) < 1.0
    assert ann.alpha_at(11.0) == pytest.approx(0.0)
    assert ann.is_expired(11.0) is True

    persistent = mod.AnnotationItem(
        id="p1",
        kind="text_callout",
        x=100,
        y=100,
        width=None,
        height=None,
        x2=None,
        y2=None,
        radius=None,
        label="Pinned",
        text="Stays visible",
        color="#38BDF8",
        color_rgb=(0.22, 0.74, 0.97),
        ttl_ms=0,
        created_at=10.0,
    )
    assert persistent.is_expired(1000.0) is False
    assert persistent.alpha_at(1000.0) == pytest.approx(1.0)


def test_gtk_overlay_transcript_preservation_and_status_precedence() -> None:
    spec = importlib.util.spec_from_file_location("gtk_overlay_hud_mod", GTK_OVERLAY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gtk_overlay_hud_mod"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("gtk_overlay_hud_mod", None)

    class _DummyLabel:
        def __init__(self) -> None:
            self.label = ""
            self.visible = False
            self.classes: set[str] = set()

        def set_label(self, text: str) -> None:
            self.label = text

        def set_visible(self, visible: bool) -> None:
            self.visible = visible

        def add_css_class(self, cls: str) -> None:
            self.classes.add(cls)

        def remove_css_class(self, cls: str) -> None:
            self.classes.discard(cls)

    class _DummyApp:
        def connect(self, *_args: object) -> None:
            pass

    class _DummyGtk:
        @staticmethod
        def Application(**_kwargs: object) -> _DummyApp:
            return _DummyApp()

    class _DummyGLib:
        @staticmethod
        def idle_add(_fn: object, *_args: object) -> int:
            return 1

    fake_mods = {
        "cairo": None,
        "Gtk": _DummyGtk,
        "Gdk": None,
        "GLib": _DummyGLib,
        "Pango": None,
        "PangoCairo": None,
        "Gtk4LayerShell": None,
    }
    app = mod.JarvisOverlayApp(fake_mods)
    app._state_label = _DummyLabel()
    app._status_label = _DummyLabel()
    app._transcript_label = _DummyLabel()

    # 1. set_state sets initial status_text
    app.handle_command(
        mod.parse_command_dict(
            {"type": "set_state", "state": "acting", "status_text": "Executing step 1"}
        )
    )
    assert app._state_label.label == "ACTING"
    assert app._status_label.label == "Executing step 1"
    assert app._status_label.visible is True

    # 2. User transcript appears without clobbering state status
    app.handle_command(
        mod.parse_command_dict(
            {"type": "set_transcript", "text": "open terminal", "is_final": True}
        )
    )
    assert app._transcript_label.label == "open terminal"
    assert app._transcript_label.visible is True
    assert "jarvis-transcript-interim" not in app._transcript_label.classes
    assert app._status_label.label == "Executing step 1"

    # 3. Status-only set_transcript(assistant_status=...) preserves transcript
    #    AND takes precedence over older set_state.status_text
    app.handle_command(
        mod.parse_command_dict(
            {
                "type": "set_transcript",
                "text": "",
                "is_final": False,
                "assistant_status": "Paused: yielded to human mouse",
            }
        )
    )
    assert app._transcript_label.label == "open terminal"
    assert app._transcript_label.visible is True
    assert app._status_label.label == "Paused: yielded to human mouse"
    assert app._status_label.visible is True

    # 4. Subsequent set_state with non-empty status_text takes precedence back
    app.handle_command(
        mod.parse_command_dict(
            {"type": "set_state", "state": "paused", "status_text": "Paused"}
        )
    )
    assert app._status_label.label == "Paused"
    assert app._transcript_label.label == "open terminal"

    # 5. Empty text + empty assistant_status clears both transcript and assistant_status
    app.handle_command(
        mod.parse_command_dict(
            {"type": "set_transcript", "text": "", "assistant_status": ""}
        )
    )
    assert app._transcript_label.label == ""
    assert app._transcript_label.visible is False
    assert app._assistant_status == ""
    assert app._status_label.label == "Paused"


# ---------------------------------------------------------------------------
# OverlayClient async IPC tests with fake subprocess
# ---------------------------------------------------------------------------


async def test_overlay_client_ipc_framing_and_events(tmp_path: Path) -> None:
    fake_script = tmp_path / "fake_overlay.py"
    fake_script.write_text(FAKE_OVERLAY_SOURCE, encoding="utf-8")
    cmd_log = tmp_path / "commands.jsonl"

    client = OverlayClient(
        config=JarvisConfig(overlay_enabled=True),
        python_executable=sys.executable,
        script_path=fake_script,
        extra_args=(str(cmd_log),),
    )

    async with client:
        assert client.is_running is True

        ready = await client.wait_ready(timeout=3.0)
        assert isinstance(ready, OverlayReadyEvent)
        assert ready.width == 2560
        assert ready.height == 1440

        first_ev = await client.next_event(timeout=2.0)
        assert first_ev == ready

        # Exercise all convenience command helpers
        await client.set_state(AssistantState.ACTING, status_text="Clicking Submit")
        await client.set_transcript("trigger-events", is_final=True, assistant_status="Running")
        ann_id_1 = await client.add_annotation(
            id="box-1",
            kind=AnnotationKind.BOX,
            x=100,
            y=200,
            width=120,
            height=60,
            label="Submit",
            color="#22C55E",
            ttl_ms=3000,
        )
        assert ann_id_1 == "box-1"

        plan_item = OverlayPlanItem(
            kind=AnnotationKind.TEXT_CALLOUT,
            x=500,
            y=300,
            label="Info",
            text="Silent visual answer on screen",
        )
        ann_id_2 = await client.add_annotation(plan_item)
        assert ann_id_2.startswith("ann-")

        await client.clear_annotations(["box-1"])
        await client.show_confirm("act-42", "Delete temp files", risk_reason="Irreversible")
        await client.hide_confirm("act-42")

        # Collect emitted events (malformed line should be skipped cleanly)
        received = []
        for _ in range(4):
            ev = await client.next_event(timeout=3.0)
            assert ev is not None
            received.append(ev)

        assert isinstance(received[0], PromptSubmittedEvent)
        assert received[0].text == "highlight button"
        assert isinstance(received[1], PauseToggledEvent)
        assert received[1].paused is True
        assert isinstance(received[2], StopClickedEvent)
        assert isinstance(received[3], ConfirmResponseEvent)
        assert received[3].action_id == "act-42"
        assert received[3].approved is True

    assert client.is_running is False
    assert await client.next_event(timeout=0.2) is None

    # Verify every command sent over stdin decodes via frozen protocol adapter
    logged_lines = [
        line for line in cmd_log.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    decoded = [decode_overlay_command(line) for line in logged_lines]
    assert isinstance(decoded[0], SetStateCommand)
    assert decoded[0].state == AssistantState.ACTING
    assert decoded[0].glow_color == STATE_GLOW_COLORS[AssistantState.ACTING]
    assert isinstance(decoded[1], SetTranscriptCommand)
    assert isinstance(decoded[2], AddAnnotationCommand)
    assert decoded[2].id == "box-1"
    assert isinstance(decoded[3], AddAnnotationCommand)
    assert decoded[3].kind == AnnotationKind.TEXT_CALLOUT
    assert isinstance(decoded[4], ClearAnnotationsCommand)
    assert decoded[4].ids == ["box-1"]
    assert isinstance(decoded[5], ShowConfirmCommand)
    assert decoded[5].action_id == "act-42"
    assert isinstance(decoded[6], HideConfirmCommand)
    assert isinstance(decoded[7], QuitCommand)


async def test_overlay_client_events_async_iterator(tmp_path: Path) -> None:
    fake_script = tmp_path / "fake_iter_overlay.py"
    fake_script.write_text(FAKE_OVERLAY_SOURCE, encoding="utf-8")
    cmd_log = tmp_path / "iter_commands.jsonl"

    client = OverlayClient(
        config=JarvisConfig(overlay_enabled=True),
        python_executable=sys.executable,
        script_path=fake_script,
        extra_args=(str(cmd_log),),
    )
    await client.start()

    collected = []

    async def consume() -> None:
        async for ev in client.events():
            collected.append(ev)

    consumer = asyncio.create_task(consume())
    await client.wait_ready(timeout=3.0)
    await client.set_transcript("trigger-events", is_final=True)
    await asyncio.sleep(0.15)
    await client.stop()
    await asyncio.wait_for(consumer, timeout=3.0)

    types = [ev.type for ev in collected]
    assert types == [
        "overlay_ready",
        "prompt_submitted",
        "pause_toggled",
        "stop_clicked",
    ]


# ---------------------------------------------------------------------------
# NoopOverlayClient & factory fallback tests
# ---------------------------------------------------------------------------


async def test_noop_overlay_client_commands_and_events() -> None:
    noop = NoopOverlayClient()
    assert noop.is_running is False

    async with noop:
        assert noop.is_running is True
        await noop.set_state("listening", status_text="Listening")
        await noop.set_transcript("hello", is_final=False)
        ann_id = await noop.add_annotation(
            kind="arrow", x=100, y=100, x2=400, y2=400, label="Here"
        )
        await noop.clear_annotations([ann_id])
        await noop.show_confirm("c1", "Send email", risk_reason="External message")
        await noop.hide_confirm("c1")

        noop.push_event(PromptSubmittedEvent(text="silent query", timestamp=1.0))
        ev = await noop.next_event(timeout=1.0)
        assert isinstance(ev, PromptSubmittedEvent)
        assert ev.text == "silent query"

        assert await noop.next_event(timeout=0.05) is None

    assert noop.is_running is False
    assert len(noop.sent_commands) == 6
    assert isinstance(noop.sent_commands[0], SetStateCommand)
    assert noop.sent_commands[0].glow_color == STATE_GLOW_COLORS[AssistantState.LISTENING]
    assert isinstance(noop.sent_commands[2], AddAnnotationCommand)


def test_create_overlay_client_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    # Disabled in config -> NoopOverlayClient even if WAYLAND_DISPLAY is set
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    disabled_cfg = JarvisConfig(overlay_enabled=False)
    assert isinstance(create_overlay_client(disabled_cfg), NoopOverlayClient)

    # No WAYLAND_DISPLAY -> NoopOverlayClient
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    enabled_cfg = JarvisConfig(overlay_enabled=True, overlay_python=sys.executable)
    assert isinstance(create_overlay_client(enabled_cfg), NoopOverlayClient)

    # Missing python executable -> NoopOverlayClient
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    missing_py_cfg = JarvisConfig(
        overlay_enabled=True, overlay_python="/nonexistent/python-bin"
    )
    assert isinstance(create_overlay_client(missing_py_cfg), NoopOverlayClient)

    # Valid Wayland + valid python -> OverlayClient
    real_client = create_overlay_client(enabled_cfg)
    assert isinstance(real_client, OverlayClient)

    # force_real bypasses WAYLAND_DISPLAY check
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    forced_client = create_overlay_client(enabled_cfg, force_real=True)
    assert isinstance(forced_client, OverlayClient)


# ---------------------------------------------------------------------------
# Jarvis invisible standby, glowing orb UI, click controls, and naming tests
# ---------------------------------------------------------------------------


def test_gtk_overlay_invisible_standby_and_glowing_orb_controls() -> None:
    cfg = JarvisConfig()
    # Verify --name and --wake-word flags are accepted alongside --check
    res = subprocess.run(
        [
            cfg.overlay_python,
            str(GTK_OVERLAY_SCRIPT),
            "--name",
            "Jarvis",
            "--wake-word",
            "hey jarvis",
            "--check",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert res.returncode == 0, res.stderr

    spec = importlib.util.spec_from_file_location("gtk_overlay_orb_mod", GTK_OVERLAY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gtk_overlay_orb_mod"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("gtk_overlay_orb_mod", None)

    assert mod.format_wake_phrase("hey jarvis") == "Hey Jarvis"
    assert mod.format_wake_phrase("OK Jarvis") == "OK Jarvis"

    class _DummyBounds:
        def __init__(self, x: float, y: float, w: float, h: float) -> None:
            self._x, self._y, self._w, self._h = x, y, w, h

        def get_x(self) -> float:
            return self._x

        def get_y(self) -> float:
            return self._y

        def get_width(self) -> float:
            return self._w

        def get_height(self) -> float:
            return self._h

    class _DummyWidget:
        def __init__(self, bounds: tuple[float, float, float, float] = (0, 0, 100, 40)) -> None:
            self.label = ""
            self.visible = True
            self.classes: set[str] = set()
            self._bounds = _DummyBounds(*bounds)
            self._text = ""

        def set_label(self, text: str) -> None:
            self.label = text

        def set_visible(self, visible: bool) -> None:
            self.visible = visible

        def get_visible(self) -> bool:
            return self.visible

        def add_css_class(self, cls: str) -> None:
            self.classes.add(cls)

        def remove_css_class(self, cls: str) -> None:
            self.classes.discard(cls)

        def compute_bounds(self, _relative_to: object) -> tuple[bool, _DummyBounds]:
            return True, self._bounds

        def get_text(self) -> str:
            return self._text

        def set_text(self, text: str) -> None:
            self._text = text

        def grab_focus(self) -> None:
            pass

        def queue_draw(self) -> None:
            pass

    class _DummyRegion:
        def __init__(self) -> None:
            self.rects: list[tuple[int, int, int, int]] = []

        def union(self, rect: tuple[int, int, int, int]) -> None:
            self.rects.append(rect)

    class _DummyCairo:
        Region = _DummyRegion

        @staticmethod
        def RectangleInt(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
            return (x, y, w, h)

    class _DummySurface:
        def __init__(self) -> None:
            self.regions: list[_DummyRegion] = []

        def set_input_region(self, region: _DummyRegion) -> None:
            self.regions.append(region)

    class _DummyWindow:
        def __init__(self) -> None:
            self._surface = _DummySurface()

        def get_surface(self) -> _DummySurface:
            return self._surface

    class _DummyKeyboardMode:
        NONE = 0
        ON_DEMAND = 1

    class _DummyLayerShell:
        KeyboardMode = _DummyKeyboardMode
        mode = _DummyKeyboardMode.NONE

        @classmethod
        def get_keyboard_mode(cls, _win: object) -> int:
            return cls.mode

        @classmethod
        def set_keyboard_mode(cls, _win: object, mode: int) -> None:
            cls.mode = mode

    class _DummyApp:
        def connect(self, *_args: object) -> None:
            pass

    class _DummyGtk:
        @staticmethod
        def Application(**_kwargs: object) -> _DummyApp:
            return _DummyApp()

    class _DummyGLib:
        @staticmethod
        def idle_add(_fn: object, *_args: object) -> int:
            return 1

    fake_mods = {
        "cairo": _DummyCairo,
        "Gtk": _DummyGtk,
        "Gdk": None,
        "GLib": _DummyGLib,
        "Pango": None,
        "PangoCairo": None,
        "Gtk4LayerShell": _DummyLayerShell,
    }
    app = mod.JarvisOverlayApp(
        fake_mods, assistant_name="Jarvis", wake_word="hey jarvis"
    )
    assert app.prompt_placeholder_text == "Ask Jarvis silently..."

    emitted: list[dict[str, object]] = []
    app.emit_event = emitted.append  # type: ignore[method-assign]

    app._window = _DummyWindow()
    app._hud_container = _DummyWidget((900, 1200, 300, 220))
    app._orb_area = _DummyWidget((1220, 1300, 120, 120))
    app._caption_box = _DummyWidget((1080, 1250, 400, 40))
    app._controls_box = _DummyWidget((1130, 1255, 300, 38))
    app._prompt_box = _DummyWidget((1130, 1255, 300, 32))
    app._prompt_entry = _DummyWidget()
    app._state_label = _DummyWidget()
    app._status_label = _DummyWidget()
    app._transcript_label = _DummyWidget()
    app._type_btn = _DummyWidget()
    app._pause_btn = _DummyWidget()
    app._stop_btn = _DummyWidget()

    # 1. Standby -> 100% invisible (all HUD widgets hidden) & empty input region
    app.handle_command(
        mod.parse_command_dict(
            {
                "type": "set_state",
                "state": "standby",
                "glow_color": "#475569",
                "glow_intensity": 0.9,
                "status_text": "Sleeping",
            }
        )
    )
    assert app._state == "standby"
    assert app._glow_intensity == 0.0
    assert app._hud_container.visible is False
    assert app._orb_area.visible is False
    assert app._caption_box.visible is False
    assert app._controls_box.visible is False
    assert app._status_label.visible is False
    assert app._transcript_label.visible is False

    app._update_input_region(force=True)
    assert app._window._surface.regions[-1].rects == []

    # Clicking orb while in standby is ignored
    app._on_orb_clicked()
    assert app._controls_open is False
    assert app._controls_box.visible is False

    # 2. Wake to listening (no text yet) -> pure glowing orb, zero caption/controls chrome
    app.handle_command(
        mod.parse_command_dict(
            {
                "type": "set_state",
                "state": "listening",
                "glow_color": "#38BDF8",
                "glow_intensity": 0.75,
                "status_text": "",
            }
        )
    )
    assert app._state == "listening"
    assert app._glow_intensity == pytest.approx(0.75)
    assert app._hud_container.visible is True
    assert app._orb_area.visible is True
    assert app._caption_box.visible is False
    assert app._controls_box.visible is False
    assert app._state_label.label == "LISTENING"

    # Input region covers ONLY the tight orb hitbox (inset from 120x120 halo -> 80x80)
    app._update_input_region(force=True)
    assert app._window._surface.regions[-1].rects == [(1240, 1320, 80, 80)]

    # 3. Live transcript shows minimal floating caption above the orb, auto-hides when cleared
    app.handle_command(
        mod.parse_command_dict(
            {"type": "set_transcript", "text": "open youtube", "is_final": True}
        )
    )
    assert app._caption_box.visible is True
    assert app._transcript_label.visible is True
    assert app._transcript_label.label == "open youtube"

    app._update_input_region(force=True)
    assert len(app._window._surface.regions[-1].rects) == 2  # orb + caption

    app.handle_command(
        mod.parse_command_dict(
            {"type": "set_transcript", "text": "", "assistant_status": ""}
        )
    )
    assert app._caption_box.visible is False

    # 4. Clicking the orb toggles compact on-demand controls (Type, Pause, Stop)
    app._on_orb_clicked()
    assert app._controls_open is True
    assert app._controls_box.visible is True
    app._update_input_region(force=True)
    assert len(app._window._surface.regions[-1].rects) == 2  # orb + controls

    # Clicking Type reveals silent entry & enables ON_DEMAND keyboard mode
    app._on_type_clicked()
    assert app._prompt_open is True
    assert app._prompt_box.visible is True
    assert _DummyLayerShell.mode == _DummyKeyboardMode.ON_DEMAND

    # Submitting prompt emits event and collapses back to pure glowing orb
    app._prompt_entry.set_text("switch to workspace 3")
    app._on_prompt_activate(app._prompt_entry)
    assert emitted[-1]["type"] == "prompt_submitted"
    assert emitted[-1]["text"] == "switch to workspace 3"
    assert app._controls_open is False
    assert app._controls_box.visible is False
    assert app._prompt_open is False
    assert app._prompt_box.visible is False
    assert _DummyLayerShell.mode == _DummyKeyboardMode.NONE

    # 5. Returning to standby makes everything invisible + 0 input rects again
    app.handle_command(
        mod.parse_command_dict({"type": "set_state", "state": "standby"})
    )
    app._update_input_region(force=True)
    assert app._hud_container.visible is False
    assert app._window._surface.regions[-1].rects == []

    # Custom assistant naming
    custom = mod.JarvisOverlayApp(
        fake_mods, assistant_name="Friday", wake_word="hey friday"
    )
    assert custom.prompt_placeholder_text == "Ask Friday silently..."


async def test_overlay_client_standby_state_and_name_wake_word_argv() -> None:
    assert "standby" in STATE_GLOW_COLORS
    assert STATE_GLOW_COLORS[OverlayState.STANDBY] == STATE_GLOW_COLORS["standby"]

    # Default config passes --name Jarvis --wake-word "hey jarvis"
    default_client = OverlayClient(config=JarvisConfig())
    default_argv = default_client._build_argv()
    assert "--name" in default_argv
    assert default_argv[default_argv.index("--name") + 1] == "Jarvis"
    assert "--wake-word" in default_argv
    assert default_argv[default_argv.index("--wake-word") + 1] == "hey jarvis"

    # Custom config overrides propagate to gtk_overlay.py argv
    custom_cfg = JarvisConfig(assistant_name="Friday", wake_word="ok friday")
    custom_client = OverlayClient(config=custom_cfg)
    custom_argv = custom_client._build_argv()
    assert custom_argv[custom_argv.index("--name") + 1] == "Friday"
    assert custom_argv[custom_argv.index("--wake-word") + 1] == "ok friday"

    # Both OverlayState.STANDBY enum and "standby" string emit zero-glow SetStateCommand
    noop = NoopOverlayClient(config=custom_cfg)
    async with noop:
        await noop.set_state(OverlayState.STANDBY)
        await noop.set_state("standby", status_text="Sleeping")
        await noop.set_state(OverlayState.LISTENING, status_text="Awake")

    assert len(noop.sent_commands) == 3
    cmd0, cmd1, cmd2 = noop.sent_commands
    assert isinstance(cmd0, SetStateCommand)
    assert cmd0.state == OverlayState.STANDBY
    assert cmd0.glow_intensity == 0.0
    assert cmd0.glow_color == STATE_GLOW_COLORS[OverlayState.STANDBY]
    assert isinstance(cmd1, SetStateCommand)
    assert cmd1.state == OverlayState.STANDBY
    assert cmd1.glow_intensity == 0.0
    assert isinstance(cmd2, SetStateCommand)
    assert cmd2.state == OverlayState.LISTENING
    assert cmd2.glow_intensity == pytest.approx(0.7)


async def test_orb_voice_reactivity_and_emerald_reflex_pulse() -> None:
    spec = importlib.util.spec_from_file_location("gtk_overlay_voice_mod", GTK_OVERLAY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gtk_overlay_voice_mod"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("gtk_overlay_voice_mod", None)

    class _DummyApp:
        def connect(self, *_args: object) -> None:
            pass

    class _DummyGtk:
        @staticmethod
        def Application(**_kwargs: object) -> _DummyApp:
            return _DummyApp()

    class _DummyGLib:
        @staticmethod
        def idle_add(_fn: object, *_args: object) -> int:
            return 1

    fake_mods = {
        "cairo": None,
        "Gtk": _DummyGtk,
        "Gdk": None,
        "GLib": _DummyGLib,
        "Pango": None,
        "PangoCairo": None,
        "Gtk4LayerShell": None,
    }
    app = mod.JarvisOverlayApp(fake_mods)

    # 1. Voice reactivity via glow_intensity & optional audio_level smooth interpolation
    app.handle_command(
        mod.parse_command_dict(
            {"type": "set_state", "state": "listening", "glow_intensity": 0.95}
        )
    )
    assert app._target_orb_level == pytest.approx(0.95)
    assert app._smoothed_orb_level == pytest.approx(0.0)
    app._on_tick()
    level_after_1 = app._smoothed_orb_level
    assert 0.0 < level_after_1 < 0.95
    app._on_tick()
    assert app._smoothed_orb_level > level_after_1

    # Optional audio_level overrides orb energy without breaking protocol
    parsed_audio = mod.parse_command_dict(
        {
            "type": "set_state",
            "state": "listening",
            "glow_intensity": 0.6,
            "audio_level": 0.25,
        }
    )
    assert parsed_audio["audio_level"] == pytest.approx(0.25)
    app.handle_command(parsed_audio)
    assert app._target_orb_level == pytest.approx(0.25)

    # 2. Acting / reflex flash triggers crisp emerald ripple pulse
    app.handle_command(
        mod.parse_command_dict(
            {
                "type": "set_state",
                "state": "acting",
                "glow_color": "#22C55E",
                "glow_intensity": 1.0,
                "status_text": "Workspace 3",
            }
        )
    )
    assert app._pulse_started_at > 0.0
    assert app._pulse_rgb == pytest.approx(mod.parse_hex_color("#22C55E"))
    prog = app._current_pulse_progress(app._pulse_started_at + 0.1)
    assert prog is not None and 0.0 < prog < 1.0

    # Returning immediately to listening (<15ms reflex) preserves the emerald pulse
    app.handle_command(
        mod.parse_command_dict(
            {"type": "set_state", "state": "listening", "glow_intensity": 0.7}
        )
    )
    assert app._pulse_rgb == pytest.approx(mod.parse_hex_color("#22C55E"))
    assert app._current_pulse_progress(app._pulse_started_at + 0.2) is not None

    # Pulse expires cleanly after ORB_PULSE_DURATION_S
    assert app._current_pulse_progress(app._pulse_started_at + mod.ORB_PULSE_DURATION_S + 0.01) is None

    # Status update via set_transcript also triggers a subtle pulse
    app.handle_command(
        mod.parse_command_dict(
            {"type": "set_transcript", "text": "", "assistant_status": "Done"}
        )
    )
    assert app._pulse_started_at > 0.0

    # 3. Standby zeroes voice reactivity and clears any active pulse immediately
    app.handle_command(
        mod.parse_command_dict({"type": "set_state", "state": "standby"})
    )
    assert app._target_orb_level == 0.0
    assert app._smoothed_orb_level == 0.0
    assert app._pulse_started_at == 0.0
    assert app._pulse_rgb is None

    # 4. OverlayClient.set_audio_level maps 0..1 smoothly into SetStateCommand.glow_intensity
    noop = NoopOverlayClient()
    async with noop:
        await noop.set_audio_level(0.0)
        await noop.set_audio_level(0.5)
        await noop.set_audio_level(1.5)
        await noop.set_audio_level(0.8, state=OverlayState.STANDBY)

    cmds = [c for c in noop.sent_commands if isinstance(c, SetStateCommand)]
    assert len(cmds) == 4
    assert cmds[0].glow_intensity == pytest.approx(0.35)
    assert cmds[1].glow_intensity == pytest.approx(0.675)
    assert cmds[2].glow_intensity == pytest.approx(1.0)
    assert cmds[3].state == OverlayState.STANDBY
    assert cmds[3].glow_intensity == 0.0


def test_gtk_overlay_immediate_ready_and_glib_unix_signals() -> None:
    spec = importlib.util.spec_from_file_location("gtk_overlay_ready_mod", GTK_OVERLAY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gtk_overlay_ready_mod"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("gtk_overlay_ready_mod", None)

    glib_unix_calls: list[tuple[int, int]] = []
    glib_legacy_calls: list[tuple[int, int]] = []

    class _DummyGLib:
        PRIORITY_DEFAULT = 0

        @staticmethod
        def unix_signal_add(priority: int, signum: int, _cb: object) -> int:
            glib_legacy_calls.append((priority, signum))
            return 1

        @staticmethod
        def idle_add(_fn: object, *_args: object) -> int:
            return 1

    class _DummyGLibUnix:
        @staticmethod
        def signal_add(priority: int, signum: int, _cb: object) -> int:
            glib_unix_calls.append((priority, signum))
            return 1

    class _DummyApp:
        def connect(self, *_args: object) -> None:
            pass

    class _DummyGtk:
        @staticmethod
        def Application(**_kwargs: object) -> _DummyApp:
            return _DummyApp()

    # 1. Prefers GLibUnix.signal_add over deprecated GLib.unix_signal_add
    mods_with_unix = {
        "cairo": None,
        "Gtk": _DummyGtk,
        "Gdk": None,
        "GLib": _DummyGLib,
        "GLibUnix": _DummyGLibUnix,
        "Pango": None,
        "PangoCairo": None,
        "Gtk4LayerShell": None,
    }
    app = mod.JarvisOverlayApp(mods_with_unix)
    app._install_unix_signal_handlers()
    assert len(glib_unix_calls) == 2
    assert glib_legacy_calls == []

    # 2. Falls back to GLib.unix_signal_add when GLibUnix is unavailable
    mods_legacy = dict(mods_with_unix, GLibUnix=None)
    app_legacy = mod.JarvisOverlayApp(mods_legacy)
    app_legacy._install_unix_signal_handlers()
    assert len(glib_legacy_calls) == 2

    # 3. _emit_ready_once emits exactly once (even when _finish_map_setup runs later)
    class _DummyGeom:
        width = 2560
        height = 1440

    class _DummyMonitor:
        def get_geometry(self) -> _DummyGeom:
            return _DummyGeom()

    class _DummyMonitors:
        def get_n_items(self) -> int:
            return 1

        def get_item(self, _idx: int) -> _DummyMonitor:
            return _DummyMonitor()

    class _DummyDisplay:
        def get_monitors(self) -> _DummyMonitors:
            return _DummyMonitors()

    class _DummyGdk:
        class Display:
            @staticmethod
            def get_default() -> _DummyDisplay:
                return _DummyDisplay()

    class _DummyWindow:
        def get_width(self) -> int:
            return 0

        def get_height(self) -> int:
            return 0

        def get_surface(self) -> None:
            return None

    emitted: list[dict[str, object]] = []
    app_ready = mod.JarvisOverlayApp(dict(mods_with_unix, Gdk=_DummyGdk))
    app_ready.emit_event = emitted.append  # type: ignore[method-assign]
    app_ready._window = _DummyWindow()

    # Simulates immediate emit in _on_activate right after present(), followed by map callback
    app_ready._emit_ready_once()
    app_ready._finish_map_setup()
    assert len(emitted) == 1
    assert emitted[0]["type"] == "overlay_ready"
    assert emitted[0]["width"] == 2560
    assert emitted[0]["height"] == 1440
