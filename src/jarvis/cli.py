"""Command-line interface for Jarvis."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import errno
import fcntl
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from google import genai

from jarvis.audio import (
    DEFAULT_OPENWAKEWORD_MODELS_DIR,
    ensure_openwakeword_models,
    find_sherpa_model,
    is_openwakeword_available,
    is_openwakeword_model_downloaded,
    is_sherpa_available,
    supports_phrase,
)
from jarvis.brain import (
    DEFAULT_GROUNDER_DIR,
    ActionAgent,
    DecisionGate,
    GeminiActionAgent,
    GeminiDecisionGate,
    HeuristicDecisionGate,
    LocalVLMActionAgent,
    MockActionAgent,
    create_action_agent,
    create_decision_gate,
    download_qwen35_grounder_models,
    get_grounder_setup_info,
)
from jarvis.config import JarvisConfig, load_config
from jarvis.desktop import HyprlandIPC
from jarvis.overlay import GTK_OVERLAY_SCRIPT, create_overlay_client
from jarvis.protocol import (
    AddAnnotationCommand,
    AnnotationKind,
    AssistantState,
)
from jarvis.runtime import JarvisOrchestrator


@dataclass(frozen=True)
class DoctorCheck:
    name: str
    status: str  # "ok" | "warn" | "missing"
    detail: str
    hint: str = ""


def _build_config_from_args(args: argparse.Namespace) -> JarvisConfig:
    overrides: dict[str, Any] = {}
    if getattr(args, "dry_run", False):
        overrides["dry_run"] = True
    if getattr(args, "no_overlay", False):
        overrides["overlay_enabled"] = False
    if getattr(args, "fps", None) is not None:
        overrides["capture_fps"] = args.fps
    if getattr(args, "stt", None) is not None:
        overrides["stt_backend"] = args.stt
    if getattr(args, "decision_model", None) is not None:
        overrides["decision_model"] = args.decision_model
    if getattr(args, "action_model", None) is not None:
        overrides["action_model"] = args.action_model
    if getattr(args, "fast_model", None) is not None:
        overrides["fast_action_model"] = args.fast_model
    if getattr(args, "no_speculative_routing", False):
        overrides["speculative_routing"] = False
    if getattr(args, "pipeline", None) is not None:
        overrides["pipeline"] = args.pipeline
    if getattr(args, "live_model", None) is not None:
        overrides["live_multimodal_model"] = args.live_model
    if getattr(args, "no_reflex", False):
        overrides["local_reflex_enabled"] = False
    if getattr(args, "no_click_recovery", False):
        overrides["click_miss_recovery"] = False
    if getattr(args, "no_semantic_grounding", False):
        overrides["semantic_grounding_enabled"] = False
    if getattr(args, "no_local_grounder", False):
        overrides["local_grounder_enabled"] = False
    if getattr(args, "grounder_url", None) is not None:
        overrides["local_grounder_url"] = args.grounder_url
    if getattr(args, "thinking_level", None) is not None:
        overrides["thinking_level"] = args.thinking_level
    if getattr(args, "mouse_yield_px", None) is not None:
        overrides["human_mouse_yield_px"] = args.mouse_yield_px
    if getattr(args, "name", None) is not None:
        overrides["assistant_name"] = args.name
    if getattr(args, "wake_word", None) is not None:
        overrides["wake_word"] = args.wake_word
    if getattr(args, "no_wake_word", False):
        overrides["wake_word_enabled"] = False
    if getattr(args, "wake_engine", None) is not None:
        overrides["wake_engine"] = args.wake_engine
    if getattr(args, "wake_timeout", None) is not None:
        overrides["wake_active_timeout_s"] = args.wake_timeout
    if getattr(args, "prompt_injection_detection", False):
        overrides["prompt_injection_detection"] = True

    config_path = getattr(args, "config", None)
    return load_config(config_path=config_path, **overrides)


def _select_brain(
    config: JarvisConfig,
    mode: str,
) -> tuple[DecisionGate, ActionAgent, str]:
    if mode == "mock":
        return HeuristicDecisionGate(config), MockActionAgent(config), "mock"
    if mode == "gemini":
        if not config.has_gemini_key:
            raise SystemExit(
                "Error: --mode gemini requires GEMINI_API_KEY to be set "
                "(export GEMINI_API_KEY=... or add it to ~/.config/jarvis/config.toml)."
            )
        shared_client = genai.Client(
            api_key=config.gemini_api_key,
            http_options={"api_version": "v1beta"},
        )
        return (
            GeminiDecisionGate(config, client=shared_client),
            GeminiActionAgent(config, client=shared_client),
            "gemini",
        )
    if mode == "local":
        if not config.has_local_vlm:
            raise SystemExit(
                "Error: --mode local requires JARVIS_LOCAL_VLM_BASE_URL and "
                "JARVIS_LOCAL_VLM_MODEL (e.g. Ollama or llama-server)."
            )
        return HeuristicDecisionGate(config), LocalVLMActionAgent(config), "local_vlm"

    # auto
    shared_client = (
        genai.Client(
            api_key=config.gemini_api_key,
            http_options={"api_version": "v1beta"},
        )
        if config.effective_mode == "gemini" and config.has_gemini_key
        else None
    )
    return (
        create_decision_gate(config, client=shared_client),
        create_action_agent(config, client=shared_client),
        config.effective_mode,
    )


def run_doctor_checks(config: JarvisConfig | None = None) -> list[DoctorCheck]:
    """Run read-only environment diagnostics for Jarvis."""
    cfg = config or load_config()
    checks: list[DoctorCheck] = []

    # 1. Wayland / Hyprland
    wayland = os.environ.get("WAYLAND_DISPLAY", "").strip()
    hyprctl = shutil.which("hyprctl")
    if wayland and hyprctl:
        try:
            proc = subprocess.run(
                [hyprctl, "monitors", "-j"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0:
                monitors = json.loads(proc.stdout or "[]")
                mon_desc = ", ".join(
                    f"{m.get('name')} {m.get('width')}x{m.get('height')}"
                    for m in monitors
                ) or "reachable"
                checks.append(
                    DoctorCheck("Wayland/Hyprland", "ok", f"{wayland} ({mon_desc})")
                )
            else:
                checks.append(
                    DoctorCheck(
                        "Wayland/Hyprland",
                        "warn",
                        f"{wayland}, hyprctl returned exit {proc.returncode}",
                        "Ensure Hyprland is running in this session.",
                    )
                )
        except Exception as exc:
            checks.append(
                DoctorCheck("Wayland/Hyprland", "warn", f"hyprctl probe failed: {exc}")
            )
    elif wayland:
        checks.append(
            DoctorCheck(
                "Wayland/Hyprland",
                "warn",
                f"WAYLAND_DISPLAY={wayland}, hyprctl not found",
                "Hyprland metadata (active window / cursor yield) requires hyprctl.",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                "Wayland/Hyprland",
                "missing",
                "WAYLAND_DISPLAY not set",
                "Run inside a Wayland/Hyprland desktop session, or use --no-overlay for headless tests.",
            )
        )

    # 2. grim screen capture
    grim = shutil.which("grim")
    checks.append(
        DoctorCheck(
            "Screen Capture (grim)",
            "ok" if grim else "missing",
            grim or "grim not found on PATH",
            "" if grim else "Install grim (`sudo pacman -S grim`).",
        )
    )

    # 3. /dev/uinput RW
    uinput_path = Path("/dev/uinput")
    if uinput_path.exists() and os.access(uinput_path, os.R_OK | os.W_OK):
        checks.append(DoctorCheck("PC Control (/dev/uinput)", "ok", "read/write accessible"))
    elif uinput_path.exists():
        checks.append(
            DoctorCheck(
                "PC Control (/dev/uinput)",
                "warn",
                "exists but not RW by current user",
                "Grant uinput access via udev rule/ACL or run with --dry-run.",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                "PC Control (/dev/uinput)",
                "missing",
                "/dev/uinput device not found",
                "Load the uinput kernel module (`sudo modprobe uinput`) or use --dry-run.",
            )
        )

    # 4. wtype / wl-copy
    wtype = shutil.which("wtype")
    wl_copy = shutil.which("wl-copy")
    if wtype and wl_copy:
        checks.append(DoctorCheck("Wayland Typing", "ok", f"wtype + wl-copy available"))
    elif wtype or wl_copy:
        found = "wtype" if wtype else "wl-copy"
        missing = "wl-copy" if wtype else "wtype"
        checks.append(
            DoctorCheck(
                "Wayland Typing",
                "warn",
                f"{found} available ({missing} missing)",
                f"Install {missing} for complete Unicode/multiline typing support.",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                "Wayland Typing",
                "warn",
                "neither wtype nor wl-copy found (ASCII uinput fallback only)",
                "Install wtype and wl-clipboard (`sudo pacman -S wtype wl-clipboard`).",
            )
        )

    # 5. GTK4 + LayerShell overlay check
    overlay_py = cfg.overlay_python
    if Path(overlay_py).is_file() and GTK_OVERLAY_SCRIPT.is_file():
        try:
            proc = subprocess.run(
                [overlay_py, str(GTK_OVERLAY_SCRIPT), "--check"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0:
                payload = json.loads(proc.stdout.strip() or "{}")
                checks.append(
                    DoctorCheck(
                        "GTK4 Layer-Shell Overlay",
                        "ok",
                        f"{overlay_py} GTK {payload.get('gtk', '?')} "
                        f"layer_shell={payload.get('layer_shell')} "
                        f"cairo_region={payload.get('cairo_region')}",
                    )
                )
            else:
                checks.append(
                    DoctorCheck(
                        "GTK4 Layer-Shell Overlay",
                        "missing",
                        (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}",
                        "Ensure system gtk4, gtk4-layer-shell, and python-gobject are installed.",
                    )
                )
        except Exception as exc:
            checks.append(
                DoctorCheck("GTK4 Layer-Shell Overlay", "missing", str(exc))
            )
    else:
        checks.append(
            DoctorCheck(
                "GTK4 Layer-Shell Overlay",
                "missing",
                f"overlay python {overlay_py!r} not found",
                "Set JARVIS_OVERLAY_PYTHON to a Python with system GI GTK4 bindings.",
            )
        )

    # 6. PipeWire audio capture
    pw_record = shutil.which("pw-record")
    parec = shutil.which("parec")
    if pw_record:
        checks.append(DoctorCheck("Audio Capture (PipeWire)", "ok", pw_record))
    elif parec:
        checks.append(DoctorCheck("Audio Capture (PipeWire)", "ok", f"fallback {parec}"))
    else:
        checks.append(
            DoctorCheck(
                "Audio Capture (PipeWire)",
                "warn",
                "neither pw-record nor parec found",
                "Install pipewire-utils or run with --no-mic (silent HUD prompt mode).",
            )
        )

    # 7. Gemini API key & active brain mode
    if cfg.has_gemini_key:
        checks.append(
            DoctorCheck(
                "Gemini API Key",
                "ok",
                f"GEMINI_API_KEY configured (mode={cfg.effective_mode}, "
                f"decision={cfg.decision_model}, action={cfg.action_model})",
            )
        )
    elif cfg.has_local_vlm:
        checks.append(
            DoctorCheck(
                "Gemini API Key",
                "warn",
                f"unset; using local VLM fallback ({cfg.local_vlm_model} @ {cfg.local_vlm_base_url})",
                "Set GEMINI_API_KEY for Gemini Decisions 2 + native Computer Use.",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                "Gemini API Key",
                "warn",
                "unset (defaulting to offline mock/demo mode)",
                "Export GEMINI_API_KEY from Google AI Studio (or claim monthly Ultra credits) for live AI.",
            )
        )

    # 8. Wake-word engine readiness
    oww_ok = is_openwakeword_available()
    oww_supported = supports_phrase(cfg.wake_word) if oww_ok else False
    oww_downloaded = (
        is_openwakeword_model_downloaded(cfg.wake_word) if oww_supported else False
    )
    if not cfg.wake_word_enabled:
        checks.append(
            DoctorCheck(
                "Wake-Word Engine",
                "ok",
                "disabled (always-listening mode)",
            )
        )
    elif oww_ok and oww_downloaded:
        checks.append(
            DoctorCheck(
                "Wake-Word Engine",
                "ok",
                f"openwakeword ONNX ready for {cfg.wake_word!r} ($0 local standby)",
            )
        )
    elif oww_ok and oww_supported:
        checks.append(
            DoctorCheck(
                "Wake-Word Engine",
                "warn",
                f"openwakeword installed, {cfg.wake_word!r} model not downloaded yet (using transcript fallback)",
                "Run `uv run jarvis wake-setup` to download the local ONNX model for $0 standby.",
            )
        )
    elif oww_ok:
        checks.append(
            DoctorCheck(
                "Wake-Word Engine",
                "ok",
                f"transcript wake matcher for custom phrase {cfg.wake_word!r}",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                "Wake-Word Engine",
                "warn",
                f"openwakeword not installed (using transcript wake matcher for {cfg.wake_word!r})",
                "Install via `uv sync --extra wake` then run `uv run jarvis wake-setup` for $0 local standby.",
            )
        )

    # 9. Hyprland Unix Sockets, Local Reflex & Live Pipeline readiness
    hypr_ipc = HyprlandIPC()
    if hypr_ipc.available:
        checks.append(
            DoctorCheck(
                "Hyprland Unix Sockets",
                "ok",
                f".socket.sock + .socket2.sock reachable ({hypr_ipc.socket_path})",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                "Hyprland Unix Sockets",
                "warn",
                "socket not reachable in this env (falling back to hyprctl subprocess)",
                "Runs at <2ms automatically inside a live Hyprland desktop session.",
            )
        )

    checks.append(
        DoctorCheck(
            "Local Reflex Router",
            "ok",
            "enabled (<15ms, $0 local OS/WM/browser fast-path)"
            if cfg.local_reflex_enabled
            else "disabled via config/CLI",
        )
    )

    checks.append(
        DoctorCheck(
            "Execution Pipeline",
            "ok" if cfg.has_gemini_key else "warn",
            f"pipeline={cfg.pipeline} (live={cfg.live_multimodal_model} "
            f"@ <= {cfg.live_video_max_width}px/{cfg.live_video_fps:.1f}fps, "
            f"classic={cfg.action_model})",
            ""
            if cfg.has_gemini_key
            else "Set GEMINI_API_KEY to activate Live Multimodal / classic Gemini pipeline.",
        )
    )

    # 10. On-demand Local GPU Grounder (Qwen3.5-9B / llama-server)
    grounder_info = get_grounder_setup_info(cfg)
    vram_mb = grounder_info.get("free_vram_mb")
    min_vram_mb = int(grounder_info.get("min_free_vram_mb") or 8500)
    vram_tag = (
        f"free VRAM {vram_mb} MiB (min {min_vram_mb} MiB)"
        if vram_mb is not None
        else "nvidia-smi unavailable"
    )
    if not cfg.local_grounder_enabled:
        checks.append(
            DoctorCheck(
                "Local GPU Grounder (Qwen3.5-9B / llama-server)",
                "ok",
                f"disabled via config/CLI ({vram_tag})",
            )
        )
    elif grounder_info.get("external_url"):
        checks.append(
            DoctorCheck(
                "Local GPU Grounder (Qwen3.5-9B / llama-server)",
                "ok",
                f"external endpoint {grounder_info['external_url']} ({vram_tag})",
            )
        )
    elif grounder_info.get("ready_to_launch"):
        vram_ok = bool(grounder_info.get("vram_sufficient", True))
        checks.append(
            DoctorCheck(
                "Local GPU Grounder (Qwen3.5-9B / llama-server)",
                "ok" if vram_ok else "warn",
                f"ready on-demand (0 MB VRAM in standby; {vram_tag}; {grounder_info['llama_server_bin']})",
                ""
                if vram_ok
                else f"Free VRAM ({vram_mb} MiB) is below {min_vram_mb} MiB (game/GPU app active); will defer to cloud fallback.",
            )
        )
    else:
        missing_parts: list[str] = []
        if not grounder_info.get("llama_server_bin"):
            missing_parts.append("llama-server")
        if not grounder_info.get("model_path"):
            missing_parts.append(str(grounder_info.get("model_filename") or "model GGUF"))
        if not grounder_info.get("mmproj_path"):
            missing_parts.append(str(grounder_info.get("mmproj_filename") or "mmproj GGUF"))
        checks.append(
            DoctorCheck(
                "Local GPU Grounder (Qwen3.5-9B / llama-server)",
                "warn",
                f"optional, missing {', '.join(missing_parts)} ({vram_tag})",
                "Run `uv run jarvis grounder-setup` for install & Qwen3.5-9B download instructions.",
            )
        )

    # 11. Optional local STT & AT-SPI tools
    sherpa_ok = is_sherpa_available()
    sherpa_model = find_sherpa_model()
    if sherpa_ok and sherpa_model is not None:
        checks.append(
            DoctorCheck(
                "Optional Local STT (sherpa-onnx)",
                "ok",
                f"installed + {sherpa_model.kind} model at {sherpa_model.model_dir}",
            )
        )
    elif sherpa_ok:
        checks.append(
            DoctorCheck(
                "Optional Local STT (sherpa-onnx)",
                "warn",
                "installed, no local model found in ~/.local/share/jarvis/models/",
                "Download sherpa-onnx-moonshine-tiny-en-int8 or use gemini_live STT.",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                "Optional Local STT (sherpa-onnx)",
                "warn",
                "not installed (optional)",
                "Install via `uv sync --extra local-stt` for offline CPU streaming STT.",
            )
        )

    cua = shutil.which("cua-driver")
    if not cua:
        local_cua = Path.home() / ".local" / "bin" / "cua-driver"
        if local_cua.is_file():
            cua = str(local_cua)
    checks.append(
        DoctorCheck(
            "Optional AT-SPI (cua-driver)",
            "ok" if cua else "warn",
            cua or "not installed (optional; vision-first loop works without it)",
        )
    )

    return checks


def render_systemd_service_unit(
    *,
    project_dir: Path | None = None,
    uv_bin: str | None = None,
    exec_bin: str | None = None,
    mode: str = "auto",
    action_model: str | None = None,
    thinking_level: str | None = None,
    assistant_name: str = "Jarvis",
    wake_word: str = "hey jarvis",
    wake_word_enabled: bool = True,
    config_path: str | None = None,
) -> str:
    """Render a ready-to-use systemd --user unit for background Jarvis on login."""
    proj = (project_dir or Path(__file__).resolve().parents[2]).resolve()
    if exec_bin:
        exec_parts = [exec_bin, "run"]
    elif uv_bin:
        exec_parts = [uv_bin, "run", "jarvis", "run"]
    else:
        venv_bin = proj / ".venv" / "bin" / "jarvis"
        exec_parts = [str(venv_bin), "run"]

    if mode and mode != "auto":
        exec_parts.extend(["--mode", mode])
    if action_model:
        exec_parts.extend(["--action-model", action_model])
    if thinking_level:
        exec_parts.extend(["--thinking-level", thinking_level])
    if assistant_name and assistant_name != "Jarvis":
        exec_parts.extend(["--name", assistant_name])
    if not wake_word_enabled:
        exec_parts.append("--no-wake-word")
    elif wake_word and wake_word != "hey jarvis":
        exec_parts.extend(["--wake-word", f'"{wake_word}"'])
    if config_path:
        exec_parts.extend(["--config", config_path])

    exec_cmd = " ".join(exec_parts)
    user_path = f"{Path.home()}/.local/bin:/usr/local/bin:/usr/bin:/bin"
    return (
        f"# Save to: ~/.config/systemd/user/jarvis.service\n"
        f"# Put GEMINI_API_KEY=... in {proj}/.env or ~/.config/jarvis/env (chmod 600)\n"
        f"# Enable:  systemctl --user daemon-reload && systemctl --user enable --now jarvis.service\n"
        f"# Logs:    journalctl --user -u jarvis.service -f\n"
        f"[Unit]\n"
        f"Description={assistant_name} (Wayland Desktop Assistant)\n"
        f"PartOf=graphical-session.target\n"
        f"After=graphical-session.target pipewire.service pipewire-pulse.service\n"
        f"\n"
        f"[Service]\n"
        f"Type=simple\n"
        f"WorkingDirectory={proj}\n"
        f"EnvironmentFile=-{proj}/.env\n"
        f"EnvironmentFile=-%h/.config/jarvis/env\n"
        f"Environment=PATH={user_path}\n"
        f"ExecStart={exec_cmd}\n"
        f"Restart=on-failure\n"
        f"RestartSec=3\n"
        f"\n"
        f"[Install]\n"
        f"WantedBy=graphical-session.target\n"
    )


def _cmd_wake_setup(args: argparse.Namespace) -> int:
    cfg = _build_config_from_args(args)
    phrase = getattr(args, "phrase", None) or cfg.wake_word
    model_dir = (
        Path(args.model_dir).expanduser()
        if getattr(args, "model_dir", None)
        else DEFAULT_OPENWAKEWORD_MODELS_DIR
    )
    if not is_openwakeword_available():
        print(
            "openwakeword is not installed in this environment.\n"
            "Install it first with:\n"
            "  uv sync --extra wake\n"
            "Then re-run:\n"
            "  uv run jarvis wake-setup",
            file=sys.stderr,
        )
        return 1

    norm = phrase.strip().lower().replace(" ", "_")
    model_name = "hey_jarvis" if "jarvis" in norm else norm
    print(f"Downloading/verifying openWakeWord ONNX model {model_name!r} into {model_dir}...")
    try:
        paths = ensure_openwakeword_models((model_name,), model_dir=model_dir)
    except Exception as exc:
        print(f"Failed to download openWakeWord models: {exc}", file=sys.stderr)
        return 1

    print(f"Ready! Verified {len(paths)} ONNX file(s) in {model_dir}:")
    for p in paths:
        print(f"  - {p}")
    print(
        "\nStart Jarvis in $0 local standby mode with:\n"
        "  uv run jarvis run"
    )
    return 0


def _cmd_grounder_setup(args: argparse.Namespace) -> int:
    cfg = _build_config_from_args(args)
    target_dir = (
        Path(args.model_dir).expanduser()
        if getattr(args, "model_dir", None)
        else DEFAULT_GROUNDER_DIR
    )
    info = get_grounder_setup_info(cfg, models_dir=target_dir)

    if getattr(args, "download", False):
        print(
            f"Downloading Qwen3.5-9B GGUF + mmproj ({info['hf_repo']}) into {target_dir}..."
        )
        last_pct: dict[str, int] = {}

        def _on_progress(filename: str, downloaded: int, total: int | None) -> None:
            if total and total > 0:
                pct = int((downloaded * 100) / total)
                if pct >= last_pct.get(filename, -10) + 10 or pct == 100:
                    last_pct[filename] = pct
                    mb_done = downloaded / (1024 * 1024)
                    mb_total = total / (1024 * 1024)
                    print(f"  {filename}: {pct}% ({mb_done:.1f}/{mb_total:.1f} MiB)")

        try:
            model_path, mmproj_path = asyncio.run(
                download_qwen35_grounder_models(
                    target_dir=target_dir,
                    progress_callback=_on_progress,
                    overwrite=bool(getattr(args, "overwrite", False)),
                )
            )
        except Exception as exc:
            print(f"Failed to download Qwen3.5-9B grounder models: {exc}", file=sys.stderr)
            return 1

        print(f"Ready! Verified Qwen3.5-9B grounder files in {target_dir}:")
        print(f"  - model:  {model_path}")
        print(f"  - mmproj: {mmproj_path}")
        if not info.get("llama_server_bin"):
            print(f"\nNext step: {info['install_hint']}")
        return 0

    free_vram = info.get("free_vram_mb")
    vram_str = (
        f"{free_vram} MiB free (guard threshold: {info['min_free_vram_mb']} MiB)"
        if free_vram is not None
        else f"nvidia-smi unavailable (guard threshold: {info['min_free_vram_mb']} MiB)"
    )
    print("Local GPU Click Grounder Setup (Qwen3.5-9B / llama-server)")
    print("=" * 58)
    print(f"Models directory : {info['models_dir']}")
    print(f"llama-server     : {info['llama_server_bin'] or 'NOT INSTALLED'}")
    print(f"Model GGUF       : {info['model_path'] or 'NOT DOWNLOADED'}")
    print(f"mmproj GGUF      : {info['mmproj_path'] or 'NOT DOWNLOADED'}")
    if info.get("external_url"):
        print(f"External URL     : {info['external_url']}")
    print(f"GPU VRAM         : {vram_str}")
    print(
        f"Status           : {'READY (0 MB VRAM in standby/gaming)' if info['ready_to_launch'] else 'SETUP NEEDED'}"
    )
    print("\nSetup steps (Arch / Omarchy + NVIDIA RTX 3060 12 GB):")
    print(f"  1. {info['install_hint']}")
    print(f"  2. {info['download_hint']}")
    print(
        "  3. Start Jarvis (`uv run jarvis run`) — Qwen3.5-9B loads ONLY on wake "
        "and unloads immediately on standby (0 MB VRAM while asleep or gaming)."
    )
    return 0


def _cmd_service_unit(args: argparse.Namespace) -> int:
    cfg = _build_config_from_args(args)
    unit = render_systemd_service_unit(
        mode=getattr(args, "mode", "auto"),
        action_model=getattr(args, "action_model", None),
        thinking_level=getattr(args, "thinking_level", None),
        assistant_name=cfg.assistant_name,
        wake_word=cfg.wake_word,
        wake_word_enabled=cfg.wake_word_enabled,
        config_path=getattr(args, "config", None),
    )
    if getattr(args, "install", False):
        target = Path.home() / ".config" / "systemd" / "user" / "jarvis.service"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(unit, encoding="utf-8")
        print(f"Installed systemd user unit to {target}")
        print(
            "Next steps:\n"
            "  1. Add GEMINI_API_KEY=... to ~/.config/jarvis/env (chmod 600)\n"
            "  2. systemctl --user daemon-reload && systemctl --user enable --now jarvis.service"
        )
        return 0
    print(unit, end="")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = _build_config_from_args(args)
    checks = run_doctor_checks(cfg)
    if getattr(args, "json_output", False):
        print(json.dumps([asdict(c) for c in checks], indent=2))
        return 0

    tag_map = {"ok": "[  OK   ]", "warn": "[ WARN  ]", "missing": "[MISSING]"}
    print("Jarvis Environment Doctor\n" + "=" * 25)
    for item in checks:
        print(f"{tag_map.get(item.status, '[ ???? ]')} {item.name}: {item.detail}")
        if item.hint:
            print(f"          Hint: {item.hint}")
    return 0


async def _run_demo_async(args: argparse.Namespace) -> int:
    cfg = _build_config_from_args(args)
    cfg = cfg.model_copy(update={"dry_run": True})
    duration = max(0.01, float(args.duration))
    step_s = duration / 6.0

    overlay = create_overlay_client(cfg)
    await overlay.start()
    await overlay.wait_ready(timeout=2.0)

    print(
        f"Running Jarvis visual demo (dry-run, overlay={'on' if cfg.overlay_enabled else 'off'}, "
        f"duration={duration:.2f}s)..."
    )
    try:
        # Step 1: Listening border glow + live partial transcript
        await overlay.set_state(AssistantState.LISTENING, status_text="Demo: Listening")
        await overlay.set_transcript(
            "highlight the main panel and point to the controls...",
            is_final=False,
            assistant_status="Visual-first mode (zero audio output)",
        )
        await asyncio.sleep(step_s)

        # Step 2: Thinking border glow + final transcript
        await overlay.set_state(AssistantState.THINKING, status_text="Demo: Thinking")
        await overlay.set_transcript(
            "highlight the main panel and point to the controls",
            is_final=True,
            assistant_status="Gemini Decision 2 -> coach_annotate (142ms)",
        )
        await asyncio.sleep(step_s)

        # Step 3: Spatial text callout + box + arrow + circle
        await overlay.set_state(AssistantState.ACTING, status_text="Demo: Annotating")
        await overlay.send(
            AddAnnotationCommand(
                id="demo-callout",
                kind=AnnotationKind.TEXT_CALLOUT,
                x=500,
                y=140,
                label="Jarvis Demo",
                text="Silent on-screen guidance — transparent click-through GTK4 overlay.",
                color="#38BDF8",
                ttl_ms=max(1500, int(duration * 1000)),
            )
        )
        await overlay.send(
            AddAnnotationCommand(
                id="demo-box",
                kind=AnnotationKind.BOX,
                x=260,
                y=280,
                width=480,
                height=340,
                label="Active Workspace",
                color="#A855F7",
                ttl_ms=max(1500, int(duration * 1000)),
            )
        )
        await overlay.send(
            AddAnnotationCommand(
                id="demo-arrow",
                kind=AnnotationKind.ARROW,
                x=180,
                y=210,
                x2=340,
                y2=340,
                label="Target",
                color="#22C55E",
                ttl_ms=max(1500, int(duration * 1000)),
            )
        )
        await overlay.send(
            AddAnnotationCommand(
                id="demo-circle",
                kind=AnnotationKind.CIRCLE,
                x=680,
                y=460,
                radius=48,
                label="Focus",
                color="#F59E0B",
                ttl_ms=max(1500, int(duration * 1000)),
            )
        )
        await asyncio.sleep(step_s)

        # Step 4: Cursor target ring (dry-run — no real mouse movement!)
        await overlay.send(
            AddAnnotationCommand(
                id="demo-ring",
                kind=AnnotationKind.CURSOR_RING,
                x=500,
                y=450,
                radius=28,
                label="Dry-run click target",
                color="#22C55E",
                ttl_ms=max(1200, int(step_s * 1500)),
            )
        )
        await overlay.set_transcript(
            assistant_status="[dry-run] Target ring preview (no input injected)"
        )
        await asyncio.sleep(step_s)

        # Step 5: Destructive confirmation banner preview
        await overlay.set_state(
            AssistantState.CONFIRMING, status_text="Demo: Confirmation Gate"
        )
        await overlay.show_confirm(
            action_id="demo-confirm",
            summary="Delete 3 temporary files in ~/Downloads (DEMO ONLY)",
            risk_reason="Gemini Decision 2 flagged risk=destructive; awaiting approval",
        )
        await asyncio.sleep(step_s)

        # Step 6: Clean up & return to idle
        await overlay.hide_confirm(action_id="demo-confirm")
        await overlay.clear_annotations()
        await overlay.set_state(AssistantState.IDLE, status_text="Demo complete")
        await overlay.set_transcript(assistant_status="Demo complete")
        await asyncio.sleep(step_s)
    finally:
        await overlay.stop()

    print("Demo finished cleanly.")
    return 0


async def _run_prompt_async(args: argparse.Namespace) -> int:
    cfg = _build_config_from_args(args)
    gate, agent, active_mode = _select_brain(cfg, args.mode)

    orch = JarvisOrchestrator(
        cfg,
        decision_gate=gate,
        action_agent=agent,
        enable_mic=False,
        enable_screen_loop=False,
    )
    await orch.start()
    try:
        auto_confirm: bool | None = True if args.yes else (False if args.no_overlay else None)
        result = await orch.handle_prompt(
            args.text,
            is_final=True,
            auto_confirm=auto_confirm,
        )
        if result is None:
            print(f"[{active_mode}] No action taken.")
        else:
            summary = result.summary_text or "(no summary text)"
            print(f"[{active_mode}] {summary}")
            if result.input_actions:
                print(
                    f"  actions: {len(result.input_actions)} "
                    f"(dry_run={cfg.dry_run})"
                )
        keep_s = (
            args.keep_overlay
            if args.keep_overlay is not None
            else (4.0 if cfg.overlay_enabled else 0.0)
        )
        if keep_s > 0:
            await asyncio.sleep(keep_s)
    finally:
        await orch.stop()
    return 0


class InstanceAlreadyRunningError(RuntimeError):
    """Raised when another Jarvis daemon holds the single-instance lock."""

    def __init__(self, lock_path: Path, active_pid: int | None = None) -> None:
        self.lock_path = lock_path
        self.active_pid = active_pid
        pid_desc = f"PID {active_pid}" if active_pid is not None else "unknown PID"
        super().__init__(
            f"Another Jarvis instance is already running ({pid_desc}, lock: {lock_path})."
        )


def _default_lock_path() -> Path:
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    base = Path(runtime_dir) if runtime_dir else Path("/tmp")
    return base / "jarvis.lock"


@contextlib.contextmanager
def _acquire_single_instance_lock(lock_path: Path | None = None) -> Iterator[Path]:
    """Acquire an exclusive non-blocking ``fcntl.flock`` lockfile recording PID."""
    path = (lock_path or _default_lock_path()).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                active_pid: int | None = None
                with contextlib.suppress(OSError, ValueError):
                    os.lseek(fd, 0, os.SEEK_SET)
                    raw = os.read(fd, 64).decode("utf-8", errors="ignore").strip()
                    if raw:
                        active_pid = int(raw.splitlines()[0].strip())
                raise InstanceAlreadyRunningError(path, active_pid) from exc
            raise
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
        yield path
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(fd)


async def _run_daemon_async(args: argparse.Namespace) -> int:
    lock_cm: contextlib.AbstractContextManager[Any]
    if getattr(args, "allow_multiple", False):
        lock_cm = contextlib.nullcontext()
    else:
        lock_cm = _acquire_single_instance_lock()

    try:
        with lock_cm:
            cfg = _build_config_from_args(args)
            gate, agent, active_mode = _select_brain(cfg, args.mode)
            enable_mic = not bool(args.no_mic)

            orch = JarvisOrchestrator(
                cfg,
                decision_gate=gate,
                action_agent=agent,
                enable_mic=enable_mic,
            )

            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(sig, orch.request_stop)
                except NotImplementedError:
                    pass

            wake_desc = (
                f"on ({cfg.wake_word!r}, engine={cfg.wake_engine}, timeout={cfg.wake_active_timeout_s:.0f}s)"
                if (cfg.wake_word_enabled and enable_mic)
                else "off"
            )
            print(
                f"{cfg.assistant_name} running (mode={active_mode}, "
                f"pipeline={cfg.pipeline}, live_model={cfg.live_multimodal_model}, "
                f"action_model={cfg.action_model}, fast_model={cfg.fast_action_model or 'none'}, "
                f"reflex={'on' if cfg.local_reflex_enabled else 'off'}, "
                f"thinking={cfg.thinking_level}, speculative={cfg.speculative_routing}, "
                f"stt={cfg.stt_backend}, wake={wake_desc}, dry_run={cfg.dry_run}, "
                f"mic={'on' if enable_mic else 'off'}, overlay={'on' if cfg.overlay_enabled else 'off'}). "
                "Press Ctrl+C or click Stop in the HUD to exit."
            )
            await orch.run_forever()
            return 0
    except InstanceAlreadyRunningError as exc:
        pid_str = str(exc.active_pid) if exc.active_pid is not None else "unknown"
        print(
            f"Error: Another Jarvis instance is already running (PID {pid_str}, lock: {exc.lock_path}).\n"
            "Hint: stop the background service first with: systemctl --user stop jarvis.service",
            file=sys.stderr,
        )
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jarvis",
        description="Local Linux Wayland real-time screen-reading, visual overlay, and voice-steered PC control assistant.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    common_sub = argparse.ArgumentParser(add_help=False)
    common_sub.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Enable debug logging.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser(
        "run",
        parents=[common_sub],
        help="Run the continuous real-time Jarvis assistant.",
    )
    p_run.add_argument(
        "--mode",
        choices=["auto", "gemini", "local", "mock"],
        default="auto",
        help="Brain backend mode (default: auto).",
    )
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned actions on overlay without injecting mouse/keyboard input.",
    )
    p_run.add_argument(
        "--no-mic",
        action="store_true",
        help="Silent mode: disable microphone capture and use overlay text prompts only.",
    )
    p_run.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable the GTK4 layer-shell overlay (headless no-op mode).",
    )
    p_run.add_argument("--fps", type=float, default=None, help="Screen capture FPS.")
    p_run.add_argument(
        "--stt",
        choices=["auto", "gemini_live", "sherpa", "voxtype", "mock"],
        default=None,
        help="STT backend override.",
    )
    p_run.add_argument("--decision-model", default=None, help="Decision gate model ID.")
    p_run.add_argument("--action-model", default=None, help="Deep action/overlay model ID.")
    p_run.add_argument(
        "--fast-model",
        default=None,
        help="Optional fast action model ID for RouteTier.FAST (default: '' uses --action-model gemini-4-hydrogen).",
    )
    p_run.add_argument(
        "--pipeline",
        choices=["auto", "live", "classic"],
        default=None,
        help="Execution pipeline: auto (Live Multimodal with classic fallback), live, or classic.",
    )
    p_run.add_argument(
        "--live-model",
        default=None,
        help="Persistent Live Multimodal model ID (default: gemini-live-1; auto-falls back to gemini-4-live, gemini-3.8-live).",
    )
    p_run.add_argument(
        "--no-reflex",
        action="store_true",
        help="Disable the <15ms $0 Local Reflex fast-path router.",
    )
    p_run.add_argument(
        "--no-click-recovery",
        action="store_true",
        help="Disable automatic click-miss detection and 2x zoomed crosshair re-click.",
    )
    p_run.add_argument(
        "--no-semantic-grounding",
        action="store_true",
        help="Disable AT-SPI / Chrome CDP semantic UI element grounding.",
    )
    p_run.add_argument(
        "--no-local-grounder",
        action="store_true",
        help="Disable the on-demand local GPU click grounder (Qwen3.5-9B via llama-server).",
    )
    p_run.add_argument(
        "--grounder-url",
        default=None,
        help="Optional external OpenAI-compatible local grounder base URL (e.g. http://127.0.0.1:8089).",
    )
    p_run.add_argument(
        "--no-speculative-routing",
        action="store_true",
        help="Disable speculative parallel gate + action planning.",
    )
    p_run.add_argument(
        "--thinking-level",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help="Gemini thinking budget level (default: low; 'minimal' works on models like gemini-3.8-flash).",
    )
    p_run.add_argument(
        "--mouse-yield-px",
        type=int,
        default=None,
        help="Cursor displacement in px triggering human-priority pause (default: 25; 0 to disable).",
    )
    p_run.add_argument(
        "--name",
        default=None,
        help="Assistant name shown in HUD and prompts (default: Jarvis).",
    )
    p_run.add_argument(
        "--wake-word",
        default=None,
        help="Wake phrase that activates from standby (default: 'hey jarvis').",
    )
    p_run.add_argument(
        "--no-wake-word",
        action="store_true",
        help="Disable wake-word standby and start in always-listening mode.",
    )
    p_run.add_argument(
        "--wake-engine",
        choices=["auto", "openwakeword", "transcript"],
        default=None,
        help="Wake-word engine (default: auto).",
    )
    p_run.add_argument(
        "--wake-timeout",
        type=float,
        default=None,
        help="Seconds of inactivity before returning to standby (default: 30).",
    )
    p_run.add_argument(
        "--prompt-injection-detection",
        action="store_true",
        help="Opt-in Gemini Computer Use prompt-injection screenshot filter (off by default).",
    )
    p_run.add_argument(
        "--allow-multiple",
        action="store_true",
        help="Bypass the single-instance lockfile and allow multiple concurrent daemons.",
    )
    p_run.add_argument("--config", default=None, help="Path to config.toml.")

    # doctor
    p_doc = sub.add_parser(
        "doctor",
        parents=[common_sub],
        help="Check Wayland, capture, uinput, overlay, audio, and API readiness.",
    )
    p_doc.add_argument("--config", default=None, help="Path to config.toml.")
    p_doc.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Output diagnostics as JSON.",
    )

    # demo
    p_demo = sub.add_parser(
        "demo",
        parents=[common_sub],
        help="Run a safe dry-run visual demo of glow states, HUD, annotations, and confirm banner.",
    )
    p_demo.add_argument(
        "--no-overlay",
        action="store_true",
        help="Run headless without launching the GTK4 overlay window.",
    )
    p_demo.add_argument(
        "--duration",
        type=float,
        default=8.0,
        help="Total demo duration in seconds (default: 8.0).",
    )
    p_demo.add_argument("--config", default=None, help="Path to config.toml.")

    # prompt
    p_prompt = sub.add_parser(
        "prompt",
        parents=[common_sub],
        help="Send a single-shot prompt against the live screen (ideal for Hyprland keybinds).",
    )
    p_prompt.add_argument("text", help="Prompt or command text.")
    p_prompt.add_argument(
        "--mode",
        choices=["auto", "gemini", "local", "mock"],
        default="auto",
        help="Brain backend mode (default: auto).",
    )
    p_prompt.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not inject real mouse/keyboard input.",
    )
    p_prompt.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable the GTK4 overlay.",
    )
    p_prompt.add_argument(
        "--keep-overlay",
        type=float,
        default=None,
        help="Seconds to keep visual annotations visible before exiting.",
    )
    p_prompt.add_argument(
        "--yes",
        action="store_true",
        help="Auto-approve destructive action confirmation in non-interactive mode.",
    )
    p_prompt.add_argument(
        "--fast-model",
        default=None,
        help="Optional fast action model ID for RouteTier.FAST (default: '' uses --action-model gemini-4-hydrogen).",
    )
    p_prompt.add_argument(
        "--thinking-level",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help="Gemini thinking budget level (default: low).",
    )
    p_prompt.add_argument(
        "--mouse-yield-px",
        type=int,
        default=None,
        help="Cursor displacement in px triggering human-priority pause (default: 25; 0 to disable).",
    )
    p_prompt.add_argument(
        "--no-reflex",
        action="store_true",
        help="Disable the <15ms $0 Local Reflex fast-path router.",
    )
    p_prompt.add_argument(
        "--no-click-recovery",
        action="store_true",
        help="Disable automatic click-miss detection and 2x zoomed crosshair re-click.",
    )
    p_prompt.add_argument(
        "--no-semantic-grounding",
        action="store_true",
        help="Disable AT-SPI / Chrome CDP semantic UI element grounding.",
    )
    p_prompt.add_argument(
        "--no-local-grounder",
        action="store_true",
        help="Disable the on-demand local GPU click grounder (Qwen3.5-9B via llama-server).",
    )
    p_prompt.add_argument(
        "--grounder-url",
        default=None,
        help="Optional external OpenAI-compatible local grounder base URL.",
    )
    p_prompt.add_argument(
        "--prompt-injection-detection",
        action="store_true",
        help="Opt-in Gemini Computer Use prompt-injection screenshot filter (off by default).",
    )
    p_prompt.add_argument("--config", default=None, help="Path to config.toml.")

    # wake-setup
    p_wake = sub.add_parser(
        "wake-setup",
        parents=[common_sub],
        help="Download/verify local openWakeWord ONNX model for $0 standby wake-word detection.",
    )
    p_wake.add_argument(
        "--phrase",
        default=None,
        help="Wake phrase / model name to set up (default: 'hey jarvis').",
    )
    p_wake.add_argument(
        "--model-dir",
        default=None,
        help="Directory to store ONNX models (default: ~/.local/share/jarvis/models/openwakeword).",
    )
    p_wake.add_argument("--config", default=None, help="Path to config.toml.")

    # grounder-setup
    p_grounder = sub.add_parser(
        "grounder-setup",
        parents=[common_sub],
        help="Inspect or download on-demand Qwen3.5-9B GGUF + mmproj for local GPU click grounding.",
    )
    p_grounder.add_argument(
        "--download",
        action="store_true",
        help="Download verified Qwen3.5-9B Q4_K_M + mmproj GGUF files from Hugging Face.",
    )
    p_grounder.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    p_grounder.add_argument(
        "--model-dir",
        default=None,
        help="Directory to store GGUF files (default: ~/.local/share/jarvis/models/grounder).",
    )
    p_grounder.add_argument("--config", default=None, help="Path to config.toml.")

    # service-unit
    p_svc = sub.add_parser(
        "service-unit",
        parents=[common_sub],
        help="Print (or install) a systemd --user unit file to run Jarvis silently on login.",
    )
    p_svc.add_argument(
        "--install",
        action="store_true",
        help="Write the unit directly to ~/.config/systemd/user/jarvis.service.",
    )
    p_svc.add_argument(
        "--mode",
        choices=["auto", "gemini", "local", "mock"],
        default="auto",
        help="Brain mode for ExecStart (default: auto).",
    )
    p_svc.add_argument("--action-model", default=None, help="Action model override.")
    p_svc.add_argument(
        "--thinking-level",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help="Thinking level override.",
    )
    p_svc.add_argument("--name", default=None, help="Assistant name (default: Jarvis).")
    p_svc.add_argument("--wake-word", default=None, help="Wake phrase (default: 'hey jarvis').")
    p_svc.add_argument(
        "--no-wake-word",
        action="store_true",
        help="Configure ExecStart in always-listening mode.",
    )
    p_svc.add_argument("--config", default=None, help="Path to config.toml.")

    return parser


_NOISY_TRANSPORT_LOGGERS: tuple[str, ...] = (
    "websockets",
    "websockets.client",
    "websockets.protocol",
    "httpcore",
    "httpcore2",
    "httpx",
    "httpx2",
    "PIL",
    "asyncio",
    "google_genai",
    "google.genai",
)


_REDACTED = "[REDACTED]"

_SENSITIVE_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "x-goog-api-key",
        "authorization",
        "api_key",
        "api-key",
        "gemini_api_key",
    }
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Raw Google API key tokens anywhere
    (re.compile(r"AIza[A-Za-z0-9_-]{20,}"), _REDACTED),
    # Python tuple/dict/JSON forms for x-goog-api-key: ('x-goog-api-key', '...'), (b'x-goog-api-key', b'...'), 'x-goog-api-key': '...'
    (
        re.compile(
            r"""((?:b?['"])x-goog-api-key['"]\s*[,:]\s*b?['"])([^'"]*)(['"])""",
            re.IGNORECASE,
        ),
        rf"\1{_REDACTED}\3",
    ),
    # HTTP / websockets header lines: `> x-goog-api-key: <val>` or `x-goog-api-key: <val>`
    (
        re.compile(
            r"""(\bx-goog-api-key\s*[:=]\s*['"]?)(?!\[REDACTED\])[^\s'",;)}\]]+""",
            re.IGNORECASE,
        ),
        rf"\1{_REDACTED}",
    ),
    # Authorization Bearer in tuple/dict/JSON forms
    (
        re.compile(
            r"""((?:b?['"])authorization['"]\s*[,:]\s*b?['"]\s*bearer\s+)([^'"]*)(['"])""",
            re.IGNORECASE,
        ),
        rf"\1{_REDACTED}\3",
    ),
    # Authorization: Bearer <token> header lines
    (
        re.compile(
            r"""(\bauthorization\s*[:=]\s*['"]?bearer\s+)(?!\[REDACTED\])[^\s'",;)}\]]+""",
            re.IGNORECASE,
        ),
        rf"\1{_REDACTED}",
    ),
    # URL query string ?key=... / &key=...
    (
        re.compile(
            r"""([?&]key=)(?!\[REDACTED\])[^&\s'"\)\]},;]+""",
            re.IGNORECASE,
        ),
        rf"\1{_REDACTED}",
    ),
    # api_key=... / gemini_api_key=... / api_key: '...'
    (
        re.compile(
            r"""(\b(?:gemini_)?api[_-]?key\s*[:=]\s*['"]?)(?!\[REDACTED\])[^&\s'",;)}\]]+""",
            re.IGNORECASE,
        ),
        rf"\1{_REDACTED}",
    ),
)


def redact_secrets(text: str) -> str:
    """Redact API keys, auth headers, and sensitive query params from log text."""
    if not text:
        return text
    result = text
    for pattern, repl in _SECRET_PATTERNS:
        result = pattern.sub(repl, result)
    return result


def _is_sensitive_key(key: Any) -> bool:
    if isinstance(key, bytes):
        try:
            key = key.decode("utf-8", errors="ignore")
        except Exception:
            return False
    if isinstance(key, str):
        return key.strip().lower() in _SENSITIVE_HEADER_KEYS
    return False


def _redact_log_value(value: Any) -> Any:
    """Recursively redact secrets in ``LogRecord.args`` without breaking ``%`` formatting."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, bytes):
        decoded = value.decode("utf-8", errors="replace")
        redacted = redact_secrets(decoded)
        return redacted.encode("utf-8") if redacted != decoded else value
    if isinstance(value, dict):
        sanitized_dict: dict[Any, Any] = {}
        for k, v in value.items():
            if _is_sensitive_key(k):
                sanitized_dict[k] = (
                    _REDACTED.encode("ascii") if isinstance(v, bytes) else _REDACTED
                )
            else:
                sanitized_dict[k] = _redact_log_value(v)
        return sanitized_dict
    if isinstance(value, tuple):
        if len(value) == 2 and _is_sensitive_key(value[0]):
            val = _REDACTED.encode("ascii") if isinstance(value[1], bytes) else _REDACTED
            return (value[0], val)
        return tuple(_redact_log_value(item) for item in value)
    if isinstance(value, list):
        if len(value) == 2 and _is_sensitive_key(value[0]):
            val = _REDACTED.encode("ascii") if isinstance(value[1], bytes) else _REDACTED
            return [value[0], val]
        return [_redact_log_value(item) for item in value]
    return value


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips API keys and auth tokens from all log records.

    Attached to every root logger handler so even ``JARVIS_WIRE_DEBUG=1 -v``
    under ``systemd``/``journalctl`` cannot leak ``GEMINI_API_KEY`` or Bearer tokens.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        elif isinstance(record.msg, bytes):
            record.msg = _redact_log_value(record.msg)

        if record.args:
            record.args = _redact_log_value(record.args)
            # Catch secrets split across format message and args
            # (e.g. logger.debug("%s: %s", "x-goog-api-key", secret)).
            try:
                formatted = record.getMessage()
            except Exception:
                return True
            redacted = redact_secrets(formatted)
            if redacted != formatted:
                record.msg = redacted
                record.args = None
        return True


def _configure_logging(verbose: bool) -> None:
    """Configure clean application logging without third-party wire-frame floods.

    Set ``JARVIS_WIRE_DEBUG=1`` alongside ``--verbose`` to unlock raw
    ``websockets`` / ``httpcore2`` / ``httpx`` wire debug logs.
    """
    wire_debug = os.environ.get("JARVIS_WIRE_DEBUG", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    logging.basicConfig(
        level=logging.DEBUG if (verbose and wire_debug) else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    root_logger = logging.getLogger()
    if not any(isinstance(f, SecretRedactingFilter) for f in root_logger.filters):
        root_logger.addFilter(SecretRedactingFilter())
    for handler in root_logger.handlers:
        if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
            handler.addFilter(SecretRedactingFilter())

    logging.getLogger("jarvis").setLevel(
        logging.DEBUG if verbose else logging.INFO
    )
    if not wire_debug:
        for name in _NOISY_TRANSPORT_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)
    elif verbose:
        for name in _NOISY_TRANSPORT_LOGGERS:
            logging.getLogger(name).setLevel(logging.DEBUG)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    _configure_logging(bool(getattr(args, "verbose", False)))

    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "wake-setup":
        return _cmd_wake_setup(args)
    if args.command == "grounder-setup":
        return _cmd_grounder_setup(args)
    if args.command == "service-unit":
        return _cmd_service_unit(args)
    if args.command == "demo":
        return asyncio.run(_run_demo_async(args))
    if args.command == "prompt":
        return asyncio.run(_run_prompt_async(args))
    if args.command == "run":
        return asyncio.run(_run_daemon_async(args))
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
