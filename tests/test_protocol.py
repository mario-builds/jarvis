"""Smoke tests verifying frozen protocol serialization round-trips and config loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from jarvis.config import JarvisConfig, load_config
from jarvis.protocol import (
    INPUT_ACTION_ADAPTER,
    ActionResult,
    ActiveWindowInfo,
    AddAnnotationCommand,
    AnnotationKind,
    AssistantState,
    BrainTurnResult,
    ClearAnnotationsCommand,
    ClickAction,
    CloseAppAction,
    ConfirmResponseEvent,
    DecisionIntent,
    DecisionVerdict,
    DoubleClickAction,
    DragAction,
    HideConfirmCommand,
    HotkeyAction,
    KeyPressAction,
    LaunchAppAction,
    MonitorInfo,
    MoveAction,
    OverlayPlanItem,
    OverlayReadyEvent,
    PauseToggledEvent,
    PromptSubmittedEvent,
    QuitCommand,
    RightClickAction,
    RiskLevel,
    RouteTier,
    ScreenFrame,
    ScrollAction,
    SetStateCommand,
    SetTranscriptCommand,
    ShowConfirmCommand,
    StopClickedEvent,
    TranscriptChunk,
    TypeTextAction,
    VoiceActivityEvent,
    WaitAction,
    decode_overlay_command,
    decode_overlay_event,
    encode_overlay_command,
    encode_overlay_event,
)


def test_overlay_commands_roundtrip() -> None:
    commands = [
        SetStateCommand(
            state=AssistantState.STANDBY,
            glow_color="#64748B",
            glow_intensity=0.0,
            status_text="Standby — say 'Hey Jarvis'",
        ),
        SetStateCommand(
            state=AssistantState.ACTING,
            glow_color="#22C55E",
            glow_intensity=0.85,
            status_text="Clicking Submit",
        ),
        SetTranscriptCommand(
            text="click the submit button",
            is_final=True,
            assistant_status="Found Submit button",
        ),
        AddAnnotationCommand(
            id="ann-1",
            kind=AnnotationKind.BOX,
            x=400,
            y=500,
            width=120,
            height=48,
            label="Submit",
            text="Target button",
            color="#F59E0B",
            ttl_ms=4000,
        ),
        AddAnnotationCommand(
            id="ann-2",
            kind=AnnotationKind.ARROW,
            x=200,
            y=200,
            x2=400,
            y2=500,
            label="Look here",
        ),
        ClearAnnotationsCommand(ids=["ann-1"]),
        ClearAnnotationsCommand(),
        ShowConfirmCommand(
            action_id="act-9",
            summary="Delete 3 files in ~/Downloads",
            risk_reason="Permanent file deletion",
        ),
        HideConfirmCommand(action_id="act-9"),
        QuitCommand(),
    ]

    for cmd in commands:
        wire = encode_overlay_command(cmd)
        assert "\n" not in wire
        decoded = decode_overlay_command(wire)
        assert decoded == cmd


def test_overlay_events_roundtrip() -> None:
    events = [
        StopClickedEvent(timestamp=1700000001.5),
        PauseToggledEvent(paused=True, timestamp=1700000002.0),
        PromptSubmittedEvent(text="highlight the search bar", timestamp=1700000003.0),
        ConfirmResponseEvent(action_id="act-9", approved=False, timestamp=1700000004.0),
        OverlayReadyEvent(width=2560, height=1440, timestamp=1700000005.0),
    ]

    for ev in events:
        wire = encode_overlay_event(ev)
        assert "\n" not in wire
        decoded = decode_overlay_event(wire)
        assert decoded == ev


def test_screen_and_input_models_roundtrip() -> None:
    monitor = MonitorInfo(
        name="HDMI-A-1",
        width=2560,
        height=1440,
        reserved_top=30,
    )
    win = ActiveWindowInfo(
        title="Firefox",
        window_class="firefox",
        pid=4242,
        workspace_id=1,
        width=2560,
        height=1410,
    )
    raw_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\xff\xd9"
    frame = ScreenFrame(
        timestamp=1700000010.25,
        width=1280,
        height=720,
        jpeg_bytes=raw_jpeg,
        active_window=win,
        cursor_x=640,
        cursor_y=360,
        diff_score=0.12,
        monitor=monitor,
    )
    assert frame.jpeg_bytes == raw_jpeg
    restored_frame = ScreenFrame.model_validate_json(frame.model_dump_json())
    assert restored_frame == frame
    assert restored_frame.jpeg_bytes == raw_jpeg

    actions = [
        MoveAction(x=100, y=200),
        ClickAction(x=300, y=400, button="left", reason="Click menu"),
        DoubleClickAction(x=310, y=410),
        RightClickAction(x=320, y=420),
        DragAction(x=100, y=100, end_x=500, end_y=500, duration_ms=300),
        ScrollAction(x=500, y=500, delta_x=0, delta_y=3),
        TypeTextAction(text="hello world", press_enter=True),
        HotkeyAction(keys=["ctrl", "l"]),
        KeyPressAction(key="Escape"),
        WaitAction(duration_ms=250),
        LaunchAppAction(app_name="chrome", new_window=False, reason="Open Chrome"),
        LaunchAppAction(
            app_name="browser",
            new_window=True,
            url="https://www.youtube.com",
            reason="Open YouTube in browser",
        ),
        CloseAppAction(app_name="calculator", reason="Close Calculator"),
    ]
    for act in actions:
        raw = INPUT_ACTION_ADAPTER.dump_json(act)
        assert INPUT_ACTION_ADAPTER.validate_json(raw) == act
        res = ActionResult(action=act, ok=True, dry_run=True, latency_ms=4.2, call_id="c1")
        assert ActionResult.model_validate_json(res.model_dump_json()) == res


def test_audio_and_brain_models_roundtrip() -> None:
    chunk = TranscriptChunk(
        text="open terminal",
        is_final=True,
        timestamp=1700000020.0,
        backend="gemini_live",
        confidence=0.96,
    )
    assert TranscriptChunk.model_validate_json(chunk.model_dump_json()) == chunk

    vad = VoiceActivityEvent(speaking=True, rms=0.042, timestamp=1700000020.1)
    assert VoiceActivityEvent.model_validate_json(vad.model_dump_json()) == vad

    verdict = DecisionVerdict(
        should_act=True,
        intent=DecisionIntent.PC_CONTROL,
        risk_level=RiskLevel.CAUTION,
        needs_confirmation=False,
        route_tier=RouteTier.FAST,
        scores={"should_act": 0.94, "destructive": 0.08},
        latency_ms=145.2,
    )
    assert DecisionVerdict.model_validate_json(verdict.model_dump_json()) == verdict

    plan_item = OverlayPlanItem(
        kind=AnnotationKind.CURSOR_RING,
        x=500,
        y=500,
        radius=24,
        label="Clicking",
    )
    cmd = plan_item.to_command("ring-1")
    assert isinstance(cmd, AddAnnotationCommand)

    turn = BrainTurnResult(
        overlay_commands=[
            SetStateCommand(state=AssistantState.ACTING),
            cmd,
        ],
        input_actions=[ClickAction(x=500, y=500)],
        summary_text="Clicking the center button.",
        requires_confirmation=False,
        done=False,
        interaction_id="int_abc123",
        action_call_ids=["call_1"],
        backend="gemini",
    )
    assert BrainTurnResult.model_validate_json(turn.model_dump_json()) == turn


def test_protocol_models_are_frozen() -> None:
    cmd = SetStateCommand(state=AssistantState.IDLE)
    with pytest.raises(ValidationError):
        cmd.state = AssistantState.ERROR  # type: ignore[misc]


def test_config_defaults_env_and_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for var in [
        "GEMINI_API_KEY",
        "JARVIS_GEMINI_API_KEY",
        "JARVIS_ACTION_MODEL",
        "JARVIS_STT_BACKEND",
        "JARVIS_DRY_RUN",
        "JARVIS_CONFIG_PATH",
    ]:
        monkeypatch.delenv(var, raising=False)

    missing_toml = tmp_path / "does-not-exist.toml"
    cfg = load_config(config_path=missing_toml)
    assert cfg.decision_model == "gemini-decision-2"
    assert cfg.action_model == "gemini-4-hydrogen"
    assert cfg.fast_action_model == ""
    assert cfg.speculative_routing is True
    assert cfg.pipeline == "auto"
    assert cfg.live_multimodal_model == "gemini-live-1"
    assert cfg.local_reflex_enabled is True
    assert cfg.live_video_fps == 1.0
    assert cfg.live_video_max_width == 1280
    assert cfg.live_action_frame_width == 1920
    assert cfg.click_miss_recovery is True
    assert cfg.semantic_grounding_enabled is True
    assert cfg.active_window_crop_enabled is True
    assert cfg.local_grounder_enabled is True
    assert cfg.local_grounder_url == ""
    assert cfg.local_grounder_port == 8089
    assert cfg.local_grounder_model_path == ""
    assert cfg.local_grounder_mmproj_path == ""
    assert cfg.local_grounder_min_free_vram_mb == 8500
    assert cfg.transcribe_model == "gemini-transcribe-live-1"
    assert cfg.thinking_level == "low"
    assert cfg.assistant_name == "Jarvis"
    assert cfg.prompt_injection_detection is False
    assert cfg.wake_word_enabled is True
    assert cfg.wake_word == "hey jarvis"
    assert cfg.wake_engine == "auto"
    assert cfg.wake_sensitivity == 0.5
    assert cfg.wake_active_timeout_s == 30.0
    assert cfg.stt_backend == "auto"
    assert cfg.capture_fps == 2.0
    assert cfg.capture_max_width == 1920
    assert cfg.capture_jpeg_quality == 85
    assert cfg.frame_diff_threshold == 0.015
    assert cfg.safety_confirm_destructive is True
    assert cfg.safety_confirm_terminal_input is True
    assert cfg.human_mouse_yield_px == 25
    assert cfg.double_esc_window_s == 1.0
    assert cfg.dry_run is False
    assert cfg.overlay_enabled is True
    assert cfg.overlay_python == "/usr/bin/python3"
    assert cfg.effective_mode == "mock"

    toml_file = tmp_path / "config.toml"
    toml_file.write_text(
        'action_model = "gemini-3.8-flash"\n'
        'stt_backend = "sherpa"\n'
        'dry_run = true\n'
        'local_vlm_base_url = "http://127.0.0.1:8080/v1"\n'
        'local_vlm_model = "qwen3-vl:8b"\n',
        encoding="utf-8",
    )
    cfg_toml = load_config(config_path=toml_file)
    assert cfg_toml.action_model == "gemini-3.8-flash"
    assert cfg_toml.stt_backend == "sherpa"
    assert cfg_toml.dry_run is True
    assert cfg_toml.effective_mode == "local_vlm"

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    monkeypatch.setenv("JARVIS_STT_BACKEND", "gemini_live")
    cfg_env = load_config(config_path=toml_file)
    assert cfg_env.gemini_api_key == "test-key-123"
    assert cfg_env.stt_backend == "gemini_live"
    assert cfg_env.effective_mode == "gemini"
