# Jarvis

**A silent, visual-first Wayland/Hyprland desktop AI assistant.**

Demo in the second part of the video below:
https://youtu.be/kZow2_jch2w?si=NsxXtqUbxe72xPgv

Jarvis watches your screen on demand, listens locally for **"Hey Jarvis"** at `$0` cloud cost, responds strictly through a transparent click-through GTK4 overlay (zero audio output), and controls your Linux desktop through a 3-layer cascade combining sub-15 ms local reflexes, Gemini Live Multimodal WebSockets, and optional gaming-safe local GPU click grounding.

> **Porting to macOS, Windows, or another Linux desktop (GNOME/KDE/X11)?** Hand [`INSTRUCTIONS.md`](INSTRUCTIONS.md) to your AI coding agent — it specifies the exact OS-agnostic contracts, the 5 platform adapter boundaries, and every production-tested invariant required to replicate Jarvis natively.

---

## Key Features

- **100% Silent, Visual-First UX (Zero Audio Output):** Never speaks or plays TTS. While awake, a sleek Cairo-rendered glowing orb floats at bottom-center and pulses with your voice (`#38BDF8` cyan listening, `#A855F7` violet thinking, `#22C55E` emerald acting, `#F59E0B` amber paused, `#FB7185` rose confirming, `#EF4444` crimson error/quota alert), paired with spatial on-screen annotations (`text_callout`, `box`, `circle`, `arrow`, `cursor_ring`). Click the orb anytime to expand `Type` / `Pause` / `Stop` controls.
- **100% Invisible `$0` Local Standby:** When asleep, Jarvis renders zero desktop widgets (empty click-through input region), stops `grim` screen capture completely, keeps `0 MB` GPU VRAM allocated, and holds zero cloud WebSockets open—only local `openwakeword` ONNX (~1% CPU) listens for `"Hey Jarvis"`.
- **3-Layer Execution Cascade:**
  1. **Layer 1 — Local Reflex (`<15 ms`, `$0`):** App-aware deterministic router + direct Hyprland Unix sockets (`.socket.sock` / `.socket2.sock`) handle workspace switches, window management, calculator math, browser tabs/search, scrolling, and safe typing instantaneously.
  2. **Layer 2 — Persistent Live Multimodal (`gemini-live-1`):** Full-duplex multimodal WebSocket streaming 16 kHz mic audio + change-gated `1280px` (`720p`) screen frames and sharp `1920px` (`1080p`) action keyframes with sequential FIFO tool chaining and automatic fallback (`gemini-4-live` → `gemini-3.8-live`).
  3. **Layer 3 — Deep Vision & Precision Grounding (`gemini-decision-2` + `gemini-helium`):** Multimodal routing/safety gate, native Computer Use, active-window cropping, AT-SPI/Chrome CDP semantic grounding (`~30 ms`, `$0`), on-demand local GPU click grounding (`~500–850 ms`, `$0`), and `<2 ms` ROI-diff click-miss recovery with a 2× zoomed crosshair re-click.
- **Gaming-Safe On-Demand GPU Grounding:** Optional local `Qwen3.5-9B` (`llama-server`) loads asynchronously *only* while Jarvis is awake, checks `nvidia-smi` free VRAM first (automatically skipping if free VRAM `< 8500 MiB` so active games are untouched), and terminates immediately on standby (`0 MB` VRAM).
- **Strict Privacy & Safety Guardrails:** Human mouse-move yield (`25 px`), double-`Esc` emergency kill switch, destructive-action Approve/Cancel banner, `--dry-run` visual preview, single-instance lockfile, crimson orb billing/quota alerts, and strictly in-memory media (frames and audio are never written to disk).

---

## High-Level Architecture

```mermaid
flowchart TD
    MIC["PipeWire Mic - 16 kHz PCM"] --> WAKE["audio/wake.py - Local openWakeWord ONNX"]
    WAKE -->|"Standby: 0 grim, 0 VRAM, 0 cloud"| WAKE
    WAKE -->|"Hey Jarvis detected"| ORCH["runtime/orchestrator.py - State Machine and FIFO Tool Queue"]

    SCR["desktop/screen.py - grim 1080p JPEG and L1 Diff"] --> ORCH
    IPC["desktop/hypr_ipc.py - Hyprland .socket.sock and .socket2.sock"] --> CTX["desktop/app_context.py - Focused App Classifier"]
    CTX --> ORCH

    ORCH --> L1["Layer 1: desktop/reflex.py - Sub-15ms Local Reflexes"]
    ORCH --> L2["Layer 2: brain/live_session.py - Gemini Live Multimodal WebSocket"]
    ORCH --> L3["Layer 3: brain/decision_gate.py and brain/action_agent.py - Decisions 2 and Computer Use"]

    L2 -->|"click_element"| GND["Precision Grounding Cascade"]
    L3 -->|"desktop actions"| GND

    GND --> SEM["1. desktop/semantic.py - AT-SPI and Chrome CDP ~30ms"]
    SEM -->|"miss"| LG["2. brain/local_grounder.py - On-Demand Qwen3.5-9B GPU ~600ms"]
    LG -->|"miss or busy"| CLOUD["3. Gemini Helium 1080p / Window Crop"]

    L1 --> INP["desktop/input_driver.py - hyprctl cursor, uinput, wtype, wl-copy"]
    SEM -->|"hit"| INP
    LG -->|"hit"| INP
    CLOUD --> INP
    INP --> VER["desktop/grounding.py - Sub-2ms ROI Diff and 2x Zoom Retry"]

    ORCH -->|"JSON-lines Unix IPC"| OVL["overlay/gtk_overlay.py - GTK4 Layer-Shell Click-Through Orb and Annotations"]
```

### Subsystem Breakdown

| Package / Module | Responsibility |
|---|---|
| `audio/wake.py` | Local `openwakeword` ONNX detector (`"hey jarvis"`) + transcript wake-phrase matcher and standby timeout hygiene. |
| `audio/capture.py` | `pw-record` (with `parec` fallback) 16 kHz mono PCM stream + adaptive voice activity detection (VAD) and speech-onset signaling. |
| `audio/stt.py` | Streaming STT backends (`gemini-transcribe-live-1`, offline `sherpa-onnx`, `voxtype`, `mock`) for the classic pipeline. |
| `desktop/hypr_ipc.py` | Sub-2 ms direct Hyprland Unix socket IPC (`.socket.sock` commands + `.socket2.sock` live events), supporting Hyprland `0.57+` Lua syntax with legacy fallback. |
| `desktop/screen.py` | Change-gated `grim` JPEG capture (`≤1920px`, quality `85`), L1 frame diffing, active window/monitor metadata, and strict zero-capture standby gating. |
| `desktop/input_driver.py` | Separate virtual `/dev/uinput` mouse & keyboard devices, `hyprctl` cursor movement, `wtype`/`wl-copy` Unicode typing, human mouse-yield check, and `--dry-run` no-op execution. |
| `desktop/apps.py` | XDG `.desktop` scanner and fuzzy app launcher/closer (`open_app` / `close_app` with workspace focus). |
| `desktop/app_context.py` | Sub-0.1 ms active-window classifier (`calculator`, `browser`, `terminal`, `editor`, `chat`, `files`, `media`, `general`) injecting keyboard-first hints into Live sessions. |
| `desktop/reflex.py` | `<15 ms`, `$0` deterministic local reflex router for safe WM, browser, calculator, media, scrolling, and typing commands (rejecting destructive or visually grounded requests). |
| `desktop/safety.py` | Shared security policy (`validate_safe_http_url`, `is_dangerous_text`, `is_dangerous_hotkey`) blocking browser CLI flag injection, destructive shell/EN+DE UI terms, and risky shortcuts. |
| `desktop/semantic.py` | Time-boxed (`≤250 ms`), cached AT-SPI (`cua-driver`) + Chrome CDP (`:9222`) element introspection and Hyprland client lookup. |
| `desktop/grounding.py` | `<2 ms` NumPy L1 ROI click-miss detection, 2× zoomed red-crosshair crop generation, active-window cropping, and normalized `0..1000` coordinate remapping. |
| `brain/live_session.py` | Full-duplex `v1beta` Gemini Live Multimodal WebSocket (`gemini-live-1` with fallback to `gemini-4-live` / `gemini-3.8-live`), sliding-window context compression, silent audio discard, and typed tool events. |
| `brain/local_grounder.py` | On-demand `llama-server` lifecycle manager for `Qwen3.5-9B` GGUF + `mmproj`, with `nvidia-smi` VRAM guard (`≥8500 MiB` free), GPU 0 pinning, non-blocking startup, and instant teardown on standby. |
| `brain/decision_gate.py` | Stage 1 Gemini Decisions 2 (`gemini-decision-2`) parallel intent/risk/routing gate + sub-ms local heuristic fallback. |
| `brain/action_agent.py` | Stage 2 Gemini Interactions API (`gemini-helium`) native `computer_use` + overlay tool agent, plus OpenAI-compatible local VLM and deterministic mock agents. |
| `overlay/gtk_overlay.py` & `overlay/client.py` | Standalone system-Python (`/usr/bin/python3`) GTK4 + `gtk4-layer-shell` transparent click-through overlay driven over JSON-lines IPC. |
| `runtime/orchestrator.py` | Central async event loop uniting standby/awake lifecycle, FIFO Live tool execution, multi-step focus/navigation settle, duplicate action/typing guards, safety gates, and error alerts. |

---

## Requirements

### Required (Core Experience)

1. **OS & Wayland Compositor:**
   - Linux running **Wayland + Hyprland** (tested on Arch Linux / Omarchy with Hyprland `0.57+` Lua IPC; automatic legacy Hyprland syntax fallback is built in).
   - *Other desktops / OSes:* `grim`, GTK4 layer-shell overlays, and `/dev/uinput` work on other wlroots compositors, while sub-2 ms window/cursor metadata, human mouse-yield cursor tracking, app-context focus events, and WM reflexes require Hyprland. For **macOS**, **Windows**, or **GNOME/KDE/X11**, see [`INSTRUCTIONS.md`](INSTRUCTIONS.md).

2. **Python & Package Manager:**
   - **Python `3.11+`** and [**`uv`**](https://docs.astral.sh/uv/).

3. **System Packages:**
   - **Screen capture:** `grim`
   - **Wayland typing (Unicode / multiline):** `wtype`, `wl-clipboard` (`wl-copy`)
   - **Microphone audio capture:** `pipewire` (`pw-record`, or `parec` fallback; not needed if running with `--no-mic`)
   - **GTK4 transparent overlay (installed in system Python `/usr/bin/python3`):** `gtk4`, `gtk4-layer-shell`, `python-gobject`, `python-cairo`

   ```bash
   # Arch Linux / Omarchy
   sudo pacman -S --needed grim wtype wl-clipboard pipewire gtk4 gtk4-layer-shell python-gobject python-cairo

   # Debian / Ubuntu (24.04+)
   sudo apt install grim wtype wl-clipboard pipewire-bin libgtk-4-1 gir1.2-gtk-4.0 \
       libgtk4-layer-shell0 gir1.2-gtk4layershell-1.0 python3-gi python3-gi-cairo
   ```

4. **`/dev/uinput` Read/Write Permission** *(required for live mouse/keyboard control; not needed in `--dry-run`)*:

   Use a **least-privilege** `uaccess` udev rule so only your active local login session gets `/dev/uinput` write access — **never** add your user to the `input` group (the `input` group grants read access to every `/dev/input/event*` keyboard device on the machine!):

   ```bash
   # 1. Load uinput now and on boot
   sudo modprobe uinput
   echo "uinput" | sudo tee /etc/modules-load.d/uinput.conf

   # 2. Least-privilege udev rule via systemd-logind uaccess (recommended)
   echo 'KERNEL=="uinput", MODE="0660", TAG+="uaccess", OPTIONS+="static_node=uinput"' \
       | sudo tee /etc/udev/rules.d/99-uinput.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger /dev/uinput
   ```
   *(If your distro does not use `systemd-logind` `uaccess`, create a dedicated `uinput` group instead: `sudo groupadd -f uinput && sudo usermod -aG uinput "$USER"` and use `GROUP="uinput", MODE="0660"` — never `GROUP="input"`.)*

5. **Google AI Studio API Key (or Offline Mode):**
   - `GEMINI_API_KEY` from [aistudio.google.com](https://aistudio.google.com) (see [Gemini API Setup](#gemini-api-setup) below for free tier, Pro/Ultra monthly credits, and spend caps).
   - `demo`, `--mode mock`, and `--mode local` work without an API key.

### Recommended / Optional Enhancements

| Enhancement | Requirements | Benefit |
|---|---|---|
| **`$0` Local Wake-Word Standby** *(strongly recommended)* | `uv sync --extra wake` (`openwakeword` + `onnxruntime`, ~1% CPU) | Keeps Jarvis 100% local and `$0` while waiting for `"Hey Jarvis"`. |
| **Local GPU Click Grounder** *(recommended for fast `$0` clicks)* | NVIDIA GPU with **≥10–12 GB VRAM** (tested on RTX 3060 12 GB), ~6.5 GB disk for `Qwen3.5-9B-Q4_K_M.gguf` + `mmproj-F16.gguf`, and `llama-server` (`llama.cpp-cuda-bin`, `llama.cpp-vulkan`, or `scripts/build_llama_rtx3060.sh`) | Sub-second (`~500–850 ms`) `$0` visual clicks & 2× zoom click recovery; **0 MB VRAM** in standby/gaming (auto-skips if free VRAM `< 8500 MiB`). |
| **Semantic UI Grounding (`~30 ms`, `$0`)** | `cua-driver` (AT-SPI) and/or Chromium/Chrome started with `--remote-debugging-port=9222` | Exact accessibility / DOM bounding-box clicks before any vision model runs. |
| **Offline CPU Streaming STT** | `uv sync --extra local-stt` (`sherpa-onnx`) + Moonshine/Zipformer model in `~/.local/share/jarvis/models/` | 100% offline CPU speech transcription for `--pipeline classic --stt sherpa`. |
| **Local VLM Fallback** | Ollama or `llama-server` serving a vision model (e.g. `qwen3-vl:8b` or `gemma4:e4b`) | Fully offline desktop control via `--mode local`. |

---

## Quickstart

Copy-paste straight through from clone to running Jarvis live (or as an always-on login service):

### 1. Clone, Install & Configure

```bash
git clone https://github.com/mario-builds/jarvis.git
cd jarvis

# Install pinned lockfile dependencies + local $0 "Hey Jarvis" wake-word engine
uv sync --frozen --extra wake

# Configure your Google AI Studio API key (see "Gemini API Setup" below)
cp .env.example .env
chmod 600 .env
# Edit .env and set GEMINI_API_KEY="your-google-ai-studio-key"
```

### 2. Verify Host Readiness & Test the Overlay

```bash
# Check Wayland/Hyprland, grim, /dev/uinput, GTK4 overlay, PipeWire, API key, wake-word & VRAM
uv run jarvis doctor

# Safe dry-run visual showcase (orb glow states, callouts, boxes, arrows, target ring, confirm banner)
uv run jarvis demo
```

### 3. Download Local Wake-Word & Optional GPU Grounder Models

```bash
# Download the local "Hey Jarvis" ONNX wake-word model ($0 standby)
uv run jarvis wake-setup

# (Optional — NVIDIA >=10-12 GB VRAM) Install llama-server + download Qwen3.5-9B GGUF (~6.5 GB)
yay -S llama.cpp-cuda-bin          # or build natively for RTX 3060: ./scripts/build_llama_rtx3060.sh
uv run jarvis grounder-setup --download
uv run jarvis grounder-setup
```

### 4. Run Jarvis

```bash
# 1. Safe dry-run preview first (visual overlays & target rings only — never injects mouse/keyboard)
uv run jarvis run --dry-run

# 2. Full hands-free live mode (invisible $0 standby; say "Hey Jarvis" to wake)
uv run jarvis run

# 3. Full live mode with verbose diagnostic logs
uv run jarvis run --verbose

# 4. Run using the classic Decisions 2 + Interactions pipeline instead of Live Multimodal
uv run jarvis run --pipeline classic

# 5. Single-shot command against the current screen
uv run jarvis prompt "explain this screen"

# 6. Key-free offline mock test (works without GEMINI_API_KEY)
uv run jarvis run --mode mock --dry-run
uv run jarvis prompt "explain this screen" --mode mock --dry-run
```

### 5. Run Always-On in the Background (`systemd --user`)

```bash
# Install ~/.config/systemd/user/jarvis.service (reads <repo>/.env and ~/.config/jarvis/env)
uv run jarvis service-unit --install

# Enable and start now
systemctl --user daemon-reload
systemctl --user enable --now jarvis.service

# Day-to-day management & live logs
systemctl --user status jarvis.service
systemctl --user restart jarvis.service
journalctl --user -u jarvis.service -f
```

### 6. Optional Hyprland Keybinds

Add to `~/.config/hypr/bindings.conf` (replace `$HOME/Projects/jarvis` with your clone path):

```conf
# Toggle silent typed-prompt session (no mic)
bind = CTRL, Space, exec, pkill -f "jarvis run" || (cd "$HOME/Projects/jarvis" && uv run jarvis run --no-mic)

# Single-shot screen explanation overlay
bind = SUPER SHIFT, S, exec, cd "$HOME/Projects/jarvis" && uv run jarvis prompt "explain this screen"

# Emergency kill switch
bind = SUPER, Escape, exec, pkill -INT -f "jarvis"
```

---

## Gemini API Setup

All Gemini requests use `google-genai >= 3.2` (tested with `3.10.0`) on `http_options={"api_version": "v1beta"}`:

| Role | Default Model | Override Env |
|---|---|---|
| Layer 2: Persistent Live Multimodal | `gemini-live-1` *(auto-fallback: `gemini-4-live`, `gemini-3.8-live`)* | `JARVIS_LIVE_MULTIMODAL_MODEL` |
| Layer 3: Multimodal Router & Safety Gate | `gemini-decision-2` | `JARVIS_DECISION_MODEL` |
| Layer 3: Deep Computer Use & Overlay Agent | `gemini-helium` (`thinking_level="low"`) | `JARVIS_ACTION_MODEL` |
| Classic Streaming STT | `gemini-transcribe-live-1` | `JARVIS_TRANSCRIBE_MODEL` |

### Getting Your Key & Managing Spend

1. **Create an API key** in [Google AI Studio](https://aistudio.google.com).
   - A **`$0` free prototyping tier** is available for quick testing (rate-limited).
   - **Data privacy note (Free vs. Paid tier):** Under Google AI Studio's terms, prompts and screenshots sent on the **Free tier** may be logged and used to improve Google products — avoid using Free tier on sensitive screens. Upgrading to the **Paid tier** (including via claimed Google AI Pro/Ultra monthly credits) keeps API prompts and screenshots out of model training.
2. **Claim Google AI Pro / Ultra Monthly Credits (optional):**
   - Consumer subscriptions do not replace API key auth directly, **but** they include monthly Google AI Studio / Cloud API credits (**Pro:** `$10/mo`, **Ultra 5x:** `$40/mo`, **Ultra 20x:** `$100/mo`; unused grants roll over for 12 months).
   - Open [aistudio.google.com](https://aistudio.google.com) → click **"Claim monthly credits"** in the sidebar → complete the one-time `$5` Cloud Billing prepay deposit to activate Paid tier (your monthly credits are spent **first**, unlock paid rate limits, and enforce Paid-tier data privacy).
3. **Set a Monthly Spend Cap:**
   - Configure or raise your cap anytime at [aistudio.google.com/spend](https://aistudio.google.com/spend). If a spend cap or quota limit is reached while running, Jarvis displays a pulsing **crimson orb (`#EF4444`)** alert and auto-recovers on your next wake once raised.
4. **Store Your Key Securely** (never commit keys to git):
   - Project `.env` (git-ignored, `chmod 600 .env`): `GEMINI_API_KEY="your-google-ai-studio-key"`
   - Systemd env file (`chmod 600 ~/.config/jarvis/env`): `GEMINI_API_KEY=your-google-ai-studio-key`
   - Or `~/.config/jarvis/config.toml`:
     ```toml
     gemini_api_key = "your-google-ai-studio-key"
     pipeline = "auto"
     live_multimodal_model = "gemini-live-1"
     action_model = "gemini-helium"
     decision_model = "gemini-decision-2"
     thinking_level = "low"
     safety_confirm_destructive = true
     ```

### Key-Free & Local Modes

- **Mock / Dry-Run:** Pass `--mode mock --dry-run` (or run `jarvis demo`) with no API key configured.
- **Offline CPU STT (`sherpa-onnx`):** Install `uv sync --extra local-stt`, place a Moonshine/Zipformer model (e.g. `sherpa-onnx-moonshine-tiny-en-int8`) in `~/.local/share/jarvis/models/`, and pass `--pipeline classic --stt sherpa`.
- **Local OpenAI-Compatible VLM (Ollama / `llama-server`):** Export `JARVIS_LOCAL_VLM_BASE_URL="http://127.0.0.1:8080/v1"` and `JARVIS_LOCAL_VLM_MODEL="qwen3-vl:8b"` (or `gemma4:e4b`) and pass `--mode local`.

---

## Configuration Reference

Settings are resolved in strict precedence order:
1. CLI flags / explicit overrides
2. Environment variables (`JARVIS_*`, plus `GEMINI_API_KEY`)
3. Local `.env` file in the working directory
4. Optional TOML file (`~/.config/jarvis/config.toml` or `JARVIS_CONFIG_PATH`)
5. Field defaults (see [`.env.example`](.env.example))

### Core & Model Settings

| Config Key (`config.toml`) | Env Variable | Default | Notes |
|---|---|---|---|
| `assistant_name` | `JARVIS_ASSISTANT_NAME` | `"Jarvis"` | Name displayed in prompts and HUD. |
| `wake_word_enabled` | `JARVIS_WAKE_WORD_ENABLED` | `true` | Start in `$0` standby waiting for wake word. |
| `wake_word` | `JARVIS_WAKE_WORD` | `"hey jarvis"` | Wake phrase that activates from standby. |
| `wake_engine` | `JARVIS_WAKE_ENGINE` | `"auto"` | `auto` \| `openwakeword` \| `transcript`. |
| `wake_sensitivity` | `JARVIS_WAKE_SENSITIVITY` | `0.5` | Local `openwakeword` score threshold (`0.0..1.0`). |
| `wake_active_timeout_s` | `JARVIS_WAKE_ACTIVE_TIMEOUT_S` | `30.0` | Inactivity seconds before returning to standby. |
| `gemini_api_key` | `GEMINI_API_KEY` | `None` | Google AI Studio key (`JARVIS_GEMINI_API_KEY` also accepted). |
| `pipeline` | `JARVIS_PIPELINE` | `"auto"` | `auto` (Live with classic fallback) \| `live` \| `classic`. |
| `live_multimodal_model` | `JARVIS_LIVE_MULTIMODAL_MODEL` | `"gemini-live-1"` | Auto-falls back to `gemini-4-live`, `gemini-3.8-live`. |
| `local_reflex_enabled` | `JARVIS_LOCAL_REFLEX_ENABLED` | `true` | `<15 ms`, `$0` local deterministic OS/WM/browser router. |
| `decision_model` | `JARVIS_DECISION_MODEL` | `"gemini-decision-2"` | Classic Stage 1 multimodal router & safety gate. |
| `action_model` | `JARVIS_ACTION_MODEL` | `"gemini-helium"` | Deep Computer Use & overlay model. |
| `fast_action_model` | `JARVIS_FAST_ACTION_MODEL` | `""` | Optional fast-tier override (empty uses `action_model`). |
| `transcribe_model` | `JARVIS_TRANSCRIBE_MODEL` | `"gemini-transcribe-live-1"` | Classic streaming STT model. |
| `thinking_level` | `JARVIS_THINKING_LEVEL` | `"low"` | `minimal` \| `low` \| `medium` \| `high`. |
| `speculative_routing` | `JARVIS_SPECULATIVE_ROUTING` | `true` | Overlap classic Decision Gate + fast action planning. |
| `fast_typed_prompts` | `JARVIS_FAST_TYPED_PROMPTS` | `true` | Sub-ms local gate on explicit typed HUD/CLI prompts. |
| `stt_backend` | `JARVIS_STT_BACKEND` | `"auto"` | `auto` \| `gemini_live` \| `sherpa` \| `voxtype` \| `mock`. |

### Vision, Grounding, Safety & Overlay Settings

| Config Key (`config.toml`) | Env Variable | Default | Notes |
|---|---|---|---|
| `capture_fps` | `JARVIS_CAPTURE_FPS` | `2.0` | Screen polling rate while awake (0 in standby). |
| `capture_max_width` | `JARVIS_CAPTURE_MAX_WIDTH` | `1920` | Max captured frame width in px (`1080p`). |
| `capture_jpeg_quality` | `JARVIS_CAPTURE_JPEG_QUALITY` | `85` | JPEG quality (`10..100`). |
| `frame_diff_threshold` | `JARVIS_FRAME_DIFF_THRESHOLD` | `0.015` | Minimum L1 diff ratio to treat screen as changed. |
| `live_video_fps` | `JARVIS_LIVE_VIDEO_FPS` | `1.0` | Max change-gated passive frame push rate to Live. |
| `live_video_max_width` | `JARVIS_LIVE_VIDEO_MAX_WIDTH` | `1280` | Passive Live stream width in px (`720p`). |
| `live_action_frame_width` | `JARVIS_LIVE_ACTION_FRAME_WIDTH` | `1920` | Sharp action keyframe width pushed on speech/post-tool (`1080p`). |
| `click_miss_recovery` | `JARVIS_CLICK_MISS_RECOVERY` | `true` | `<2 ms` ROI diff + single 2× zoomed crosshair re-click. |
| `semantic_grounding_enabled` | `JARVIS_SEMANTIC_GROUNDING_ENABLED` | `true` | Time-boxed AT-SPI / Chrome CDP element bounds. |
| `active_window_crop_enabled` | `JARVIS_ACTIVE_WINDOW_CROP_ENABLED` | `true` | Crop focused window before deep vision calls (remaps `0..1000`). |
| `local_grounder_enabled` | `JARVIS_LOCAL_GROUNDER_ENABLED` | `true` | On-demand `Qwen3.5-9B` GPU grounder (0 MB VRAM in standby). |
| `local_grounder_port` | `JARVIS_LOCAL_GROUNDER_PORT` | `8089` | Localhost port for managed `llama-server`. |
| `local_grounder_min_free_vram_mb` | `JARVIS_LOCAL_GROUNDER_MIN_FREE_VRAM_MB` | `8500` | Minimum free GPU VRAM (MiB) required to spawn grounder. |
| `local_grounder_url` | `JARVIS_LOCAL_GROUNDER_URL` | `""` | Optional external OpenAI-compatible grounder base URL. |
| `safety_confirm_destructive` | `JARVIS_SAFETY_CONFIRM_DESTRUCTIVE` | `true` | Require Approve/Cancel banner before destructive actions, shell commands, or risky hotkeys. |
| `safety_confirm_terminal_input` | `JARVIS_SAFETY_CONFIRM_TERMINAL_INPUT` | `true` | Require Approve/Cancel banner before typing or pressing Enter in a focused terminal window. |
| `prompt_injection_detection` | `JARVIS_PROMPT_INJECTION_DETECTION` | `false` | Opt-in (`--prompt-injection-detection`) Gemini Computer Use screenshot injection filter. |
| `human_mouse_yield_px` | `JARVIS_HUMAN_MOUSE_YIELD_PX` | `25` | Manual pointer motion (px) that pauses automation (`0` disables). |
| `double_esc_window_s` | `JARVIS_DOUBLE_ESC_WINDOW_S` | `1.0` | Double-`Esc` emergency abort window in seconds. |
| `dry_run` | `JARVIS_DRY_RUN` | `false` | Preview actions visually without injecting input. |
| `overlay_enabled` | `JARVIS_OVERLAY_ENABLED` | `true` | Launch transparent GTK4 layer-shell overlay. |
| `overlay_python` | `JARVIS_OVERLAY_PYTHON` | `"/usr/bin/python3"` | System Python with GTK4 + `Gtk4LayerShell` GI bindings. |
| `overlay_socket_path` | `JARVIS_OVERLAY_SOCKET_PATH` | `"/tmp/jarvis-overlay.sock"` | Unix domain socket path for overlay IPC. |
| `local_vlm_base_url` / `local_vlm_model` | `JARVIS_LOCAL_VLM_BASE_URL` / `_MODEL` | `None` | Optional local OpenAI-compatible VLM fallback (`--mode local`). |

---

## CLI Reference

All subcommands accept `-v` / `--verbose` for debug logs (`JARVIS_WIRE_DEBUG=1` with `-v` also unlocks raw `websockets`/`httpx` wire logs) and `--config <path>` for a custom `config.toml`.

| Subcommand | Purpose | Key Flags |
|---|---|---|
| `jarvis run` | Run the continuous desktop assistant daemon. | `--mode {auto,gemini,local,mock}`, `--pipeline {auto,live,classic}`, `--live-model`, `--decision-model`, `--action-model`, `--fast-model`, `--thinking-level`, `--stt`, `--fps`, `--dry-run`, `--no-mic`, `--no-overlay`, `--name`, `--wake-word`, `--no-wake-word`, `--wake-engine`, `--wake-timeout`, `--no-reflex`, `--no-click-recovery`, `--no-semantic-grounding`, `--no-local-grounder`, `--grounder-url`, `--no-speculative-routing`, `--mouse-yield-px`, `--prompt-injection-detection`, `--allow-multiple` |
| `jarvis doctor` | Run read-only host environment diagnostics. | `--json`, `--config` |
| `jarvis demo` | Safe dry-run showcase of overlay states, annotations, and confirm banner. | `--duration <sec>` (default `8.0`), `--no-overlay` |
| `jarvis prompt "<text>"` | Single-shot command against the current screen (great for keybinds). | `--mode`, `--dry-run`, `--no-overlay`, `--keep-overlay <sec>`, `--yes`, `--fast-model`, `--thinking-level`, `--mouse-yield-px`, `--no-reflex`, `--no-click-recovery`, `--no-semantic-grounding`, `--no-local-grounder`, `--grounder-url`, `--prompt-injection-detection` |
| `jarvis wake-setup` | Download & verify local `openwakeword` ONNX model. | `--phrase`, `--model-dir` |
| `jarvis grounder-setup` | Check VRAM/files or download `Qwen3.5-9B` GGUF + `mmproj`. | `--download`, `--overwrite`, `--model-dir` |
| `jarvis service-unit` | Print or install `~/.config/systemd/user/jarvis.service`. | `--install`, `--mode`, `--action-model`, `--thinking-level`, `--name`, `--wake-word`, `--no-wake-word` |

---

## Privacy & Safety Model

- **Zero Standby Footprint (No Silent Cloud Fallback):** While sleeping in standby, `ScreenReader` performs **zero `grim` captures**, `LocalGUIGrounder` keeps **`0 MB` GPU VRAM**, no cloud Live WebSockets stay open, and the overlay input region is empty (100% click-through and invisible). When `wake_engine = "auto"` and the local `openwakeword` model is missing, Jarvis **refuses** to silently stream your microphone to cloud STT during standby (cloud transcript standby is strictly opt-in via `--wake-engine transcript`).
- **Zero Audio Output & In-Memory Media:** Incoming Gemini Live audio PCM bytes are discarded immediately—Jarvis communicates purely visually. Captured screenshots and microphone audio remain strictly in RAM and are never saved to disk.
- **Automatic Log Secret Redaction:** `SecretRedactingFilter` is attached to every root logger handler, stripping `x-goog-api-key` headers, `Authorization: Bearer` tokens, `?key=`/`api_key=` parameters, and raw `AIza...` keys even when running `--verbose` with `JARVIS_WIRE_DEBUG=1` under `journalctl`.
- **Execution-Time Safety & Terminal Confirmation Gate:** Before executing any AI-emitted action, Jarvis validates URLs strictly (`http`/`https` only, blocking `--flag` browser CLI injection, `file://`, and `javascript:` outright without prompting), checks `TypeTextAction` and `HotkeyAction` against destructive shell & multilingual (EN/DE) patterns (`safety_confirm_destructive = true`), and requires explicit **Approve / Cancel** confirmation before typing or submitting (`Enter`) into any focused terminal window (`safety_confirm_terminal_input = true`). For untrusted web content, enable `--prompt-injection-detection` (`JARVIS_PROMPT_INJECTION_DETECTION=true`).
- **Human Mouse Priority Yield:** Before pointer actions, Jarvis reads the current cursor position via Hyprland IPC. Moving the mouse more than `human_mouse_yield_px` (`25 px`) immediately pauses automation and hands control back to you.
- **Instant Emergency Abort:** Press `Esc` twice within `1.0 s`, click **Stop** on the expanded orb HUD, or say `"stop"` / `"cancel"` to abort active actions and clear annotations.
- **Dry-Run Preview (`--dry-run`):** Preview planned target rings and annotations visually without opening `/dev/uinput` or injecting input.
- **Single-Instance Lockfile:** `jarvis run` acquires an exclusive non-blocking `fcntl.flock` lock at `$XDG_RUNTIME_DIR/jarvis.lock` to prevent duplicate daemons from fighting over input or microphones (override with `--allow-multiple`).
- **Clear Billing & Quota Alerts:** If Gemini Live hits a quota limit, spend cap, or auth error, the orb switches to a pulsing **crimson alert** (`#EF4444`) with an actionable status message (e.g. checking `aistudio.google.com/spend`), and Live recovers cleanly on the next wake once resolved.

---

## Development & Tests

```bash
uv run pytest -v
```

Interested in bringing Jarvis to **macOS**, **Windows**, or **GNOME/KDE/X11**? Read [`INSTRUCTIONS.md`](INSTRUCTIONS.md) for the complete cross-platform porting blueprint.
