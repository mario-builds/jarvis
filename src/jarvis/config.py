"""Configuration management for Jarvis.

Loads settings with precedence:
  1. Explicit constructor / ``load_config`` overrides
  2. Environment variables (``JARVIS_*``, plus ``GEMINI_API_KEY``)
  3. Local ``.env`` file (if present)
  4. Optional TOML file (``~/.config/jarvis/config.toml`` or ``JARVIS_CONFIG_PATH``)
  5. Field defaults
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "jarvis" / "config.toml"
DEFAULT_OVERLAY_SOCKET = "/tmp/jarvis-overlay.sock"

STTBackend = Literal["auto", "gemini_live", "sherpa", "voxtype", "mock"]
EffectiveMode = Literal["gemini", "local_vlm", "mock"]
ThinkingLevel = Literal["minimal", "low", "medium", "high"]
WakeEngine = Literal["auto", "openwakeword", "transcript"]
PipelineMode = Literal["auto", "live", "classic"]


class _OptionalTomlSettingsSource(PydanticBaseSettingsSource):
    """Reads an optional TOML file without failing if absent.

    Supports both top-level keys and keys grouped under a ``[jarvis]`` table.
    """

    def __init__(self, settings_cls: type[BaseSettings], toml_path: Path | None) -> None:
        super().__init__(settings_cls)
        self._toml_path = toml_path
        self._data: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._data is not None:
            return self._data
        path = self._toml_path
        if path is None:
            env_path = os.environ.get("JARVIS_CONFIG_PATH")
            path = Path(env_path).expanduser() if env_path else DEFAULT_CONFIG_PATH
        else:
            path = path.expanduser()

        if not path.is_file():
            self._data = {}
            return self._data

        with path.open("rb") as fh:
            raw = tomllib.load(fh)

        merged: dict[str, Any] = {}
        if isinstance(raw.get("jarvis"), dict):
            merged.update(raw["jarvis"])
        for key, value in raw.items():
            if key != "jarvis" and not isinstance(value, dict):
                merged[key] = value
        self._data = merged
        return self._data

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        data = self._load()
        if field_name in data:
            return data[field_name], field_name, False
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._load())


class JarvisConfig(BaseSettings):
    """Shared runtime configuration across all Jarvis subsystems."""

    model_config = SettingsConfigDict(
        env_prefix="JARVIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # --- Identity & Wake Word ---
    assistant_name: str = Field(
        default="Jarvis",
        description="Display name for the assistant in prompts, system instruction, and HUD.",
    )
    wake_word_enabled: bool = Field(
        default=True,
        description="Start in low-power standby listening for the wake word before activating STT/commands.",
    )
    wake_word: str = Field(
        default="hey jarvis",
        description="Wake phrase that activates the assistant from standby.",
    )
    wake_engine: WakeEngine = Field(
        default="auto",
        description="Wake-word engine: auto (prefer local openwakeword ONNX, else transcript), openwakeword, or transcript.",
    )
    wake_sensitivity: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Detection score threshold (0.0..1.0) for local openWakeWord models.",
    )
    wake_active_timeout_s: float = Field(
        default=30.0,
        gt=0.0,
        description="Seconds of inactivity after waking before returning to standby.",
    )

    # --- API / Models ---
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "GEMINI_API_KEY",
            "JARVIS_GEMINI_API_KEY",
            "gemini_api_key",
        ),
        description="Google AI Studio API key. Optional; enables mock or local VLM mode when unset.",
    )
    decision_model: str = Field(
        default="gemini-decision-2",
        description="Fast multimodal decision/routing model (v1beta Decisions API).",
    )
    action_model: str = Field(
        default="gemini-4-hydrogen",
        description="Primary deep computer-use and overlay brain model (e.g. gemini-4-hydrogen).",
    )
    fast_action_model: str = Field(
        default="",
        description="Optional fast action model override for RouteTier.FAST turns (default: '' uses action_model='gemini-4-hydrogen' for all turns).",
    )
    speculative_routing: bool = Field(
        default=True,
        description="Run DecisionGate and speculative fast ActionAgent concurrently on awake voice commands to hide routing latency.",
    )
    transcribe_model: str = Field(
        default="gemini-transcribe-live-1",
        description="Gemini Live streaming transcription model (classic pipeline).",
    )
    pipeline: PipelineMode = Field(
        default="auto",
        description="Execution pipeline: 'auto' (Jarvis Live Multimodal WebSocket with automatic fallback to classic), 'live', or 'classic'.",
    )
    live_multimodal_model: str = Field(
        default="gemini-live-1",
        description="Persistent Live Multimodal model (auto-falls back to gemini-4-live / gemini-3.8-live if unavailable).",
    )
    local_reflex_enabled: bool = Field(
        default=True,
        description="Intercept deterministic safe OS/WM/browser commands locally in <15ms with $0 cloud tokens.",
    )
    live_video_fps: float = Field(
        default=1.0,
        gt=0.0,
        le=5.0,
        description="Maximum change-gated screen frame push rate (FPS) into the Live Multimodal session.",
    )
    live_video_max_width: int = Field(
        default=1280,
        ge=320,
        le=1920,
        description="Max width in pixels for passive Live Multimodal video frames (default 1280px = crisp 720p).",
    )
    live_action_frame_width: int = Field(
        default=1920,
        ge=640,
        le=2560,
        description="Sharp on-demand keyframe width pushed in Live mode on final speech and after tool execution (default 1920px = 1080p).",
    )
    click_miss_recovery: bool = Field(
        default=True,
        description="Detect missed clicks via fast local ROI diff and perform one 2x zoomed crosshair precision re-click.",
    )
    semantic_grounding_enabled: bool = Field(
        default=True,
        description="Use time-boxed AT-SPI / Chrome CDP element bounds for exact click_element grounding and prompt context.",
    )
    active_window_crop_enabled: bool = Field(
        default=True,
        description="Crop screenshots around the focused tiled/floating window before sending to deep vision models (remaps clicks back to full-screen 0..1000 coords).",
    )
    local_grounder_enabled: bool = Field(
        default=True,
        description="Enable on-demand local GPU GUI click grounder (Qwen3.5-9B via llama-server; 0 MB VRAM in standby/gaming).",
    )
    local_grounder_url: str = Field(
        default="",
        description="Optional external OpenAI-compatible local grounder URL (skips spawning llama-server subprocess when set).",
    )
    local_grounder_port: int = Field(
        default=8089,
        ge=1024,
        le=65535,
        description="Local loopback TCP port for the on-demand llama-server GPU grounder.",
    )
    local_grounder_model_path: str = Field(
        default="",
        description="Optional explicit path to the local grounder GGUF model file (auto-discovered in ~/.local/share/jarvis/models/grounder when empty).",
    )
    local_grounder_mmproj_path: str = Field(
        default="",
        description="Optional explicit path to the local grounder mmproj GGUF file (auto-discovered when empty).",
    )
    local_grounder_min_free_vram_mb: int = Field(
        default=8500,
        ge=0,
        description="Minimum free GPU VRAM in MiB required before spawning the local GPU grounder (protects active games from VRAM pressure).",
    )
    thinking_level: ThinkingLevel = Field(
        default="low",
        description="Thinking budget tier for Gemini action models (minimal|low|medium|high). Defaults to 'low' for gemini-4-hydrogen compatibility.",
    )
    fast_typed_prompts: bool = Field(
        default=True,
        description="Use sub-millisecond local routing/safety gate on explicit typed HUD/CLI prompts instead of a cloud Decisions round-trip.",
    )

    # --- Audio / STT ---
    stt_backend: STTBackend = Field(
        default="auto",
        description="Speech-to-text backend selection.",
    )

    # --- Screen Capture ---
    capture_fps: float = Field(
        default=2.0,
        gt=0.0,
        le=30.0,
        description="Target screen capture polling rate in frames per second.",
    )
    capture_max_width: int = Field(
        default=1920,
        ge=320,
        le=3840,
        description="Maximum width in pixels for captured JPEG frames (default 1920px = 1080p).",
    )
    capture_jpeg_quality: int = Field(
        default=85,
        ge=10,
        le=100,
        description="JPEG compression quality for captured frames.",
    )
    frame_diff_threshold: float = Field(
        default=0.015,
        ge=0.0,
        le=1.0,
        description="Minimum normalized frame difference ratio to treat the screen as changed.",
    )

    # --- Safety & Control ---
    safety_confirm_destructive: bool = Field(
        default=True,
        description="Require explicit user confirmation before destructive actions.",
    )
    safety_confirm_terminal_input: bool = Field(
        default=True,
        description="Require explicit user confirmation before typing or submitting commands into a terminal window.",
    )
    prompt_injection_detection: bool = Field(
        default=False,
        description="Opt-in Gemini Computer Use prompt-injection screenshot filter (off by default to avoid false positives on desktop text).",
    )
    human_mouse_yield_px: int = Field(
        default=25,
        ge=0,
        description="Cursor displacement in pixels that triggers immediate human priority yield (0 disables yield).",
    )
    double_esc_window_s: float = Field(
        default=1.0,
        gt=0.0,
        description="Time window in seconds for double-Esc emergency kill switch.",
    )
    dry_run: bool = Field(
        default=False,
        description="When true, log/overlay planned input actions without injecting hardware events.",
    )

    # --- Overlay ---
    overlay_enabled: bool = Field(
        default=True,
        description="Enable the transparent Wayland GTK4 layer-shell overlay.",
    )
    overlay_python: str = Field(
        default="/usr/bin/python3",
        description="Python interpreter with system GTK4 + Gtk4LayerShell GI bindings.",
    )
    overlay_socket_path: str = Field(
        default=DEFAULT_OVERLAY_SOCKET,
        description="Unix domain socket path for JSON-lines overlay IPC.",
    )

    # --- Optional Local VLM Fallback ---
    local_vlm_base_url: str | None = Field(
        default=None,
        description="Optional OpenAI-compatible VLM endpoint (e.g. http://127.0.0.1:8080/v1).",
    )
    local_vlm_model: str | None = Field(
        default=None,
        description="Optional local VLM model name (e.g. qwen3-vl:8b or gemma4:e4b).",
    )

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def has_local_vlm(self) -> bool:
        return bool(self.local_vlm_base_url and self.local_vlm_model)

    @property
    def effective_mode(self) -> EffectiveMode:
        if self.has_gemini_key:
            return "gemini"
        if self.has_local_vlm:
            return "local_vlm"
        return "mock"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _OptionalTomlSettingsSource(settings_cls, toml_path=None),
            file_secret_settings,
        )


def load_config(
    config_path: str | Path | None = None,
    **overrides: Any,
) -> JarvisConfig:
    """Load ``JarvisConfig`` optionally pointing at a specific TOML file."""
    if config_path is None:
        return JarvisConfig(**overrides)

    toml_path = Path(config_path).expanduser()

    class _BoundJarvisConfig(JarvisConfig):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            return (
                init_settings,
                env_settings,
                dotenv_settings,
                _OptionalTomlSettingsSource(settings_cls, toml_path=toml_path),
                file_secret_settings,
            )

    bound = _BoundJarvisConfig(**overrides)
    return JarvisConfig.model_validate(bound.model_dump())
