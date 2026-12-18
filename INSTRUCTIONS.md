# INSTRUCTIONS.md — Cross-Platform Porting Guide for AI Coding Agents

> **Audience:** AI coding agents (and human systems engineers) porting **Jarvis** from its reference **Linux Wayland / Hyprland** implementation to **macOS**, **Windows**, or **other Linux desktops (GNOME / KDE / X11)**.
>
> **Goal:** Preserve 100% of the speed (`<15 ms` local reflexes, `~600 ms` `$0` local GPU clicks), visual-first silence (zero audio output), invisible `$0` standby (zero screen capture, `0 MB` VRAM, zero cloud WebSockets), multi-step accuracy, and safety invariants while swapping **only** the 5 OS-specific adapter boundaries.

---

## 1. Architecture Contract & What NOT to Rewrite

Jarvis is intentionally layered so that **~80% of the codebase is strictly OS-agnostic**. Do **not** fork, rewrite, or duplicate the core brain, protocol, wake-word, or orchestration state machine.

### OS-Agnostic Core (Keep Untouched)

| File | Responsibility | Why It Must Stay Frozen |
|---|---|---|
| `src/jarvis/protocol.py` | Frozen Pydantic v2 models (`OverlayCommand`, `OverlayEvent`, `MonitorInfo`, `ActiveWindowInfo`, `ScreenFrame`, `InputAction`, `ActionResult`, `TranscriptChunk`, `VoiceActivityEvent`, `DecisionVerdict`, `BrainTurnResult`) | Every subsystem communicates strictly through these schemas and normalized `0..1000` monitor-relative coordinates. |
| `src/jarvis/config.py` | `JarvisConfig` (`JARVIS_*` env vars, `.env`, TOML) | Shared defaults and settings precedence across all platforms. |
| `src/jarvis/brain/live_session.py` | `GeminiLiveSession` (`gemini-live-1` with `gemini-4-live` / `gemini-3.8-live` fallback) | `v1beta` WebSocket, sliding-window compression, silent audio discard, typed `LiveSessionEvent`s. |
| `src/jarvis/brain/decision_gate.py` | `GeminiDecisionGate` (`gemini-decision-2`) & `HeuristicDecisionGate` | Multimodal intent/risk/route classification. |
| `src/jarvis/brain/action_agent.py` | `GeminiActionAgent` (`gemini-4-hydrogen`), `LocalVLMActionAgent`, `MockActionAgent` | Native `computer_use` + overlay tools + multi-step continuation. |
| `src/jarvis/audio/stt.py` | `GeminiLiveSTT`, `SherpaOnnxSTT`, `MockSTT` | Consumes raw 16 kHz mono `s16le` PCM bytes regardless of OS mic backend. |
| `src/jarvis/audio/wake.py` | `OpenWakeWordDetector`, `TranscriptWakeMatcher` | Pure ONNX/NumPy wake detection with battle-tested memory/thread hygiene. |
| `src/jarvis/desktop/grounding.py` | `detect_click_miss`, `make_zoomed_crosshair_crop`, `remap_crop_coords`, `UIElement`, `match_ui_element`, active-window crop math | Pure NumPy/PIL visual verification and coordinate remapping. |
| `src/jarvis/desktop/app_context.py` | `classify_active_window` | Sub-0.1 ms app-category classification (`calculator`, `browser`, `terminal`, `editor`, `chat`, `files`, `media`, `general`). Extend class/bundle/exe tables for macOS/Windows without changing its contract. |
| `src/jarvis/desktop/safety.py` | `validate_safe_http_url`, `is_dangerous_text`, `is_dangerous_hotkey` | Shared URL flag-injection guard, destructive shell + EN/DE UI detector, and risky hotkey policy enforced across `desktop/`, `brain/`, and `runtime/`. |
| `src/jarvis/runtime/orchestrator.py` | `JarvisOrchestrator` | Standby/awake lifecycle, FIFO Live tool queue, dedup races, click-miss recovery, human yield, destructive confirmation, crimson orb quota alerts. |

### The 3-Layer Execution Cascade (Must Be Preserved End-to-End)

1. **Layer 1 — Local Reflex (`<15 ms`, `$0`):** `LocalReflexRouter.match()` intercepts deterministic, visually unambiguous, 100% safe OS/WM/browser/calculator/media/typing commands before any cloud call.
2. **Layer 2 — Persistent Silent Live (`gemini-live-1`):** Streams 16 kHz mic PCM + change-gated `1280px` (`720p`) passive frames + sharp `1920px` (`1080p`) action keyframes. Audio responses are **discarded silently**; visual captions and `NON_BLOCKING` tool calls execute sequentially on a strict FIFO queue.
3. **Layer 3 — Precision Grounding & Deep Vision (`gemini-4-hydrogen`):**
   - `click_element` cascade: **1. Semantic UI (`~30 ms`, `$0` via Accessibility / Chrome CDP)** → **2. On-Demand Local GPU Grounder (`~500–850 ms`, `$0` via `Qwen3.5-9B` `llama-server`)** → **3. Sharp `1920px` / active-window-cropped `gemini-4-hydrogen`**.
   - Post-click `<2 ms` ROI-diff check triggers at most one 2× zoomed crosshair re-click if the click had zero visual effect.

### Coordinate System Convention

- **Normalized space (`0..1000`):** All `AddAnnotationCommand`, `MoveAction`, `ClickAction`, `DoubleClickAction`, `RightClickAction`, `DragAction`, `ScrollAction`, and grounding outputs use integer `0..1000` coordinates relative to the **focused monitor** (`0` = left/top edge, `1000` = right/bottom edge).
- **Pixel space:** `MonitorInfo` (`x, y, width, height, scale, reserved_*`), `ActiveWindowInfo` (`x, y, width, height`), and `ScreenFrame.cursor_x / cursor_y` use consistent logical (or physical — **pick one per OS and use it identically across capture, window rects, cursor, and input synthesis!**) monitor coordinates.

---

## 2. The 5 OS-Specific Adapter Boundaries

Implement platform backends behind clean factory selection (`sys.platform == "darwin"`, `sys.platform == "win32"`, or Linux compositor detection) while preserving the **exact** class names, method signatures, and Pydantic return types below.

---

### Adapter 1 — Screen Capture & Window/Workspace IPC

**Reference files:** `src/jarvis/desktop/screen.py`, `src/jarvis/desktop/hypr_ipc.py`

**Contract (`ScreenReader`):**
- Properties: `config`, `latest_frame`, `latest_frame_age_s`, `recent_frames`, `monitors`, `primary_monitor`, `is_running`.
- Async query methods:
  - `query_monitors() -> list[MonitorInfo]`
  - `query_primary_monitor() -> MonitorInfo | None`
  - `query_active_window() -> ActiveWindowInfo | None`
  - `query_cursor_pos() -> tuple[int, int]`
  - `capture_now(*, max_width: int | None = None, jpeg_quality: int | None = None) -> ScreenFrame | None`
  - `get_fresh_frame(...)`, `get_or_capture_frame(...)`, `start()`, `stop()`, `subscribe()`, `unsubscribe()`, `frames()`
- **Push window-focus events:** Provide an async event callback (equivalent to Hyprland `.socket2.sock` `activewindow` / `workspace` events) so `JarvisOrchestrator` immediately pushes app-context hints into the Live session on focus change without polling.
- **Standby zero-capture rule:** `ScreenReader` MUST perform **zero** screen captures when stopped/in standby (`start()` is called on wake, `stop()` on sleep).

| Platform | Implementation Blueprint |
|---|---|
| **macOS** | **Capture:** `ScreenCaptureKit` (`SCStream` / `SCScreenshotManager`, macOS 12.3+) or `CGWindowListCreateImage` for single-monitor capture; resize to `≤ capture_max_width` (`1920px`) JPEG q`85`. Exclude the Jarvis overlay window ID (`SCContentFilter(excludingWindows:)` / `kCGWindowListOptionOnScreenBelowWindow`) so the orb/annotations never pollute screenshots. **Metadata:** `NSScreen.screens` (watch Retina `backingScaleFactor` and flipped Y-origin — flip to top-left origin!), `NSWorkspace.shared.frontmostApplication` + `CGWindowListCopyWindowInfo` / `AXUIElement` for active window rect, `NSEvent.mouseLocation` (flipped Y) for cursor. **Push events:** `NSWorkspace.didActivateApplicationNotification` + `NSWorkspace.activeSpaceDidChangeNotification` bridged to asyncio. **Permission:** Check Screen Recording permission (`CGPreflightScreenCaptureAccess`) in `doctor`. |
| **Windows** | **DPI prerequisite:** Call `SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)` at process startup so capture, window rects, cursor, and `SendInput` all share exact physical pixels. **Capture:** Desktop Duplication API (`DXGI` via `dxcam` or `windows-capture`, fallback `mss` GDI) capturing the focused monitor; exclude overlay HWND via `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` (Windows 10 2004+). **Metadata:** `EnumDisplayMonitors` + `GetMonitorInfoW` (`rcMonitor` & `rcWork` for `reserved_*`), `GetForegroundWindow()` + `DwmGetWindowAttribute(DWMWA_EXTENDED_FRAME_BOUNDS)` (avoids invisible drop-shadow padding!) + `GetWindowThreadProcessId` + process exe name for `window_class`, `GetCursorPos()` for cursor, `IVirtualDesktopManager` for desktop ID. **Push events:** `SetWinEventHook(EVENT_SYSTEM_FOREGROUND, ...)` on a lightweight Win32 message thread pushing to asyncio. |
| **Other Linux (GNOME / KDE / X11)** | **X11:** `mss` / `XShmGetImage` capture, `python-xlib` (`_NET_ACTIVE_WINDOW`, `_NET_WM_NAME`, `WM_CLASS`, `_NET_CURRENT_DESKTOP`, `XQueryPointer`) + `PropertyNotify` on root window for zero-poll focus events. **GNOME / KDE Wayland:** `xdg-desktop-portal` ScreenCast (PipeWire stream cached in memory, paused in standby) or `spectacle`/`gnome-screenshot` fallback; KDE KWin D-Bus scripting or GNOME Shell window-calls extension for active window/cursor metadata. |

---

### Adapter 2 — Input Synthesis & Safety Yield

**Reference file:** `src/jarvis/desktop/input_driver.py`

**Contract (`DesktopInputDriver`, `HumanYieldInfo`, `KillSwitchTracker`):**
- Must execute all **12 `InputAction` variants** from `protocol.py`:
  - Pointer: `MoveAction`, `ClickAction` (`left`/`right`/`middle`), `DoubleClickAction`, `RightClickAction`, `DragAction` (smooth interpolated steps over `duration_ms`), `ScrollAction` (positive `delta_y` scrolls **down**, negative scrolls **up**).
  - Keyboard: `TypeTextAction` (full Unicode + multiline + optional `clear_before` and `press_enter`), `HotkeyAction` (chord keys like `["ctrl", "t"]`), `KeyPressAction`.
  - Control: `WaitAction`, `LaunchAppAction`, `CloseAppAction`.
- Methods: `set_monitor(monitor)`, `reset_human_yield()`, `warmup()`, `close()`, `execute(action) -> ActionResult`, `execute_many(actions) -> list[ActionResult]`.
- **Human mouse yield:** Before every pointer action, compare live cursor position against `last_agent_cursor`. If Euclidean distance `> config.human_mouse_yield_px` (`25 px`), immediately abort and return `ActionResult(ok=False, yielded_to_human=True)`.
- **Double-`Esc` emergency kill switch:** Wire OS global key monitoring into `KillSwitchTracker.record_escape()` (`window_s = config.double_esc_window_s`, default `1.0 s`).
- **`--dry-run` invariant:** When `config.dry_run` is `True`, never open OS input handles or inject any hardware events; return `ActionResult(ok=True, dry_run=True)`.

| Platform | Implementation Blueprint |
|---|---|
| **macOS** | **Synthesis:** Quartz `CGEventCreateMouseEvent` / `CGEventCreateScrollWheelEvent` / `CGEventCreateKeyboardEvent` posted via `CGEventPost(kCGHIDEventTap, ...)`. **Critical macOS shortcut translation:** Translate canonical cross-platform hotkeys (`ctrl+t`, `ctrl+l`, `ctrl+w`, `ctrl+a`, `ctrl+c`, `ctrl+v`, `ctrl+z`, `ctrl+f`) to `Command` (`kCGEventFlagMaskCommand`) for GUI apps while keeping real `Control` in terminals (`Terminal`, `iTerm2`, `Ghostty`, `Alacritty`, `Kitty`, `WezTerm`)! **Unicode typing:** Use `CGEventKeyboardSetUnicodeString` for short text or save/restore clipboard via `NSPasteboard` (`pbcopy`) + `Cmd+V` for long/multiline text. **Double-`Esc`:** Passive `CGEventTapCreate(..., kCGEventTapOptionListenOnly, ...)` listening for `kVK_Escape`. **Permission:** Check `AXIsProcessTrusted()` in `doctor`. |
| **Windows** | **Synthesis:** Win32 `SendInput` with `INPUT_MOUSE` (`MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK` scaled to `0..65535` over `SM_XVIRTUALSCREEN..SM_CXVIRTUALSCREEN` so multi-monitor coordinates never drift!) and `INPUT_KEYBOARD`. **Unicode typing:** `KEYEVENTF_UNICODE` scan codes for arbitrary UTF-16 characters, or clipboard paste (`CF_UNICODETEXT` + `Ctrl+V`) for multiline blocks. **Scroll direction:** Win32 `WHEEL_DELTA` (`120`) is positive for scroll **up** — invert `Protocol.ScrollAction.delta_y` (`-delta_y * 120`)! **Double-`Esc`:** Low-level `WH_KEYBOARD_LL` hook on a dedicated message-pump thread calling `KillSwitchTracker.record_escape()`. **Elevation note:** Warn in `doctor` about UIPI (cannot inject into elevated Administrator windows unless Jarvis runs elevated). |
| **Other Linux (X11 / Wayland)** | **Wayland:** Reuse existing `/dev/uinput` (`evdev`) + `wtype`/`wl-copy` driver; replace `hyprctl movecursor` with `uinput` absolute pointer (`ABS_X`/`ABS_Y`) or `ydotool`/`dotool` when Hyprland is absent. **X11:** `XTest` (`python-xlib` `fake_input`) + `xdotool` / `xclip`. |

---

### Adapter 3 — App Discovery, Direct URL Fusion & Targeted Close

**Reference files:** `src/jarvis/desktop/apps.py`, `src/jarvis/desktop/reflex.py`

**Contract (`AppLauncher`, `LocalReflexRouter`):**
- `AppLauncher`: `refresh()`, `list_apps() -> list[AppEntry]`, `find_app(query) -> AppEntry | None`, `launch_app(query, *, new_window=False, url="")`, `close_app(query)`.
- **Browser + URL launch fusion (with strict URL validation & `--` separator):** Always validate `url` through `validate_safe_http_url(url)` (refusing `None` outright — blocks `--renderer-cmd-prefix=...`, `file://`, `javascript:`, `data:`) and insert `"--"` right before `safe_url` in browser argv (e.g., `["--new-window", "--", safe_url]`) so Chromium/Firefox can never parse a URL as a CLI flag! When `LaunchAppAction(app_name="chrome", url="https://mail.google.com", new_window=True)` is issued, launch the browser **directly with the validated URL** instead of opening a blank window and typing into the address bar.
- **Targeted close (never collateral kill):** `close_app("calculator")` must close **only** matching windows/PIDs for that app, never `killall` unrelated processes or close the currently focused wrong app.
- **`LocalReflexRouter.match(text, active_window)`:** Preserve the strict safety rejector (never fire a reflex on destructive words or visually grounded targets like `"click the blue button"`) and adapt OS-specific hotkeys (macOS `Cmd`, Windows `Ctrl`/`Win+Ctrl+Left/Right` virtual desktops).

| Platform | Implementation Blueprint |
|---|---|
| **macOS** | **Discovery:** Scan `/Applications`, `/System/Applications`, `~/Applications` for `.app` bundles (`Info.plist`: `CFBundleDisplayName`, `CFBundleName`, `CFBundleIdentifier`). **Launch & URL fusion:** `open -a <App>` (or `open -na <Browser> --args --new-window -- <url>` when `new_window=True` or `url` is set; for Safari use `open -a Safari <url>`). **Targeted close:** Match `NSRunningApplication.runningApplications(withBundleIdentifier:)` and call `.terminate()` (graceful `Cmd+Q`, never `SIGKILL` unless forced). **Reflex shortcuts:** Map tab/address/close/copy/paste/undo to `Cmd`, workspace switch to `Ctrl+Left/Right` (Mission Control Spaces). |
| **Windows** | **Discovery:** Scan Start Menu `.lnk` shortcuts (`%ProgramData%\Microsoft\Windows\Start Menu`, `%APPDATA%\Microsoft\Windows\Start Menu`), Registry `App Paths`, and UWP `shell:AppsFolder` (`Get-StartApps`). **Launch & URL fusion:** `subprocess.Popen(..., creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP)` — for Chromium/Firefox/Edge pass `--new-window -- <url>` directly. If already running and `new_window=False`, restore & bring HWND to foreground (`ShowWindow(SW_RESTORE)` + `SetForegroundWindow`). **Targeted close:** Enumerate matching top-level HWNDs by process exe/title and post `WM_CLOSE` (graceful). **Reflex shortcuts:** Map virtual desktop switching to `Win+Ctrl+Left` / `Win+Ctrl+Right`, close window to `Alt+F4`, browser shortcuts to `Ctrl+T/L/W`. |
| **Other Linux** | Reuse `AppLauncher`'s XDG `.desktop` scanner (`~/.local/share/applications`, `/usr/share/applications`) as-is! Replace Hyprland focus/close dispatchers with `wmctrl`/`xdotool` (X11) or `gtk-launch` + PID/WM-specific window focus. |

---

### Adapter 4 — Transparent Click-Through Glowing Orb Overlay

**Reference files:** `src/jarvis/overlay/client.py`, `src/jarvis/overlay/gtk_overlay.py`, `src/jarvis/protocol.py`

**Contract (`BaseOverlayClient` / `OverlayClient` JSON-lines IPC):**
- Any native overlay process speaks newline-delimited JSON over `stdin`/`stdout` (or Unix socket / Named Pipe) matching `protocol.py` verbatim:
  - **Host → Overlay (`OverlayCommand`):**
    1. `set_state` (`state`: `standby|idle|listening|thinking|acting|paused|confirming|error`, `glow_color`, `glow_intensity` `0.0..1.0`, `status_text`) — note: real-time voice reactivity is driven via `BaseOverlayClient.set_audio_level()` mapping mic RMS `0.0..1.0` into `glow_intensity` `0.35..1.0` with **zero** extra message types!
    2. `set_transcript` (`text`, `is_final`, `assistant_status`)
    3. `add_annotation` (`id`, `kind`: `text_callout|box|circle|arrow|cursor_ring`, normalized `0..1000` `x/y/width/height/x2/y2/radius`, `label`, `text`, `color`, `ttl_ms`)
    4. `clear_annotations` (`ids` list or `None` for all)
    5. `show_confirm` (`action_id`, `summary`, `risk_reason`)
    6. `hide_confirm` (`action_id`)
    7. `quit`
  - **Overlay → Host (`OverlayEvent`):**
    1. `overlay_ready` (`width`, `height`) — **MUST be emitted immediately at startup even when starting hidden in `standby`!**
    2. `stop_clicked`
    3. `pause_toggled` (`paused: bool`)
    4. `prompt_submitted` (`text: str`)
    5. `confirm_response` (`action_id`, `approved: bool`)
- **Visual & interaction invariants (mandatory on every OS):**
  - **100% invisible & 100% click-through in `standby`:** Zero visible pixels, zero hit-test area, never steals keyboard focus.
  - **Awake:** Bottom-center animated voice-reactive glowing orb matching `STATE_GLOW_COLORS` (`#38BDF8` listening, `#A855F7` thinking, `#22C55E` acting, `#F59E0B` paused, `#FB7185` confirming, `#EF4444` crimson error/quota alert), auto-hiding floating caption, on-demand `Type` / `Pause` / `Stop` controls when the orb is clicked, full-screen click-through spatial annotations, and top-center interactive `Approve` / `Cancel` confirmation banner.
  - **Keyboard focus rule:** Accept keyboard focus **only** when the user explicitly clicks `Type` to open the prompt input box; release focus immediately on Enter/Escape/blur.
  - **Zero audio output:** Never emit beeps, chimes, or TTS.

| Platform | Implementation Blueprint |
|---|---|
| **macOS** | Native Swift/AppKit helper binary (or PyObjC `AppKit` + `Quartz`/`CoreAnimation`) using a borderless transparent `NSPanel` (`styleMask: [.borderless, .nonactivatingPanel]`, `level: .screenSaver`, `collectionBehavior: [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]`, `isOpaque = false`, `backgroundColor = .clear`). Toggle `panel.ignoresMouseEvents = true` everywhere except when the cursor hovers over the awake orb / expanded HUD / confirm banner (or split into two panels: a permanent click-through full-screen annotation canvas + a compact interactive orb/confirm `NSPanel` that hides completely in `standby`). |
| **Windows** | Native Win32 + Direct2D/Skia (or PySide6/Qt6 / C# WinUI/WPF) layered borderless window with `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE` and `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`. Handle `WM_NCHITTEST` dynamically: return `HTTRANSPARENT` everywhere in `standby` and everywhere outside the awake orb, expanded `Type/Pause/Stop` controls, or active confirm banner (`HTCLIENT` only on interactive widgets). Activate focus only when the `Type` text entry is clicked. |
| **Other Linux** | **wlroots Wayland (Sway, River, Niri, Wayfire):** Existing `src/jarvis/overlay/gtk_overlay.py` (`gtk4-layer-shell` + Cairo empty input region) works out of the box! **X11 / GNOME / KDE:** Use GTK4 / Qt6 transparent frameless `override-redirect` / `Dock` window with XShape (`XShapeCombineRegion`) input mask set to empty in `standby` and restricted strictly to orb/HUD/confirm rects when awake. |

---

### Adapter 5 — Audio Capture, Accessibility/CDP Grounding, Local GPU Grounder & Background Service

#### 5A. Microphone PCM Capture (`audio/capture.py`)
- **Contract (`PCMStream` / `MicStream`):** Yield contiguous raw **16 kHz, 1-channel (mono), signed 16-bit little-endian (`s16le`)** PCM chunks of **20 ms (320 samples = 640 bytes)** via `start()`, `read_chunk() -> bytes | None`, `chunks()`, `stop()`. `AdaptiveVAD`, `OpenWakeWordDetector`, `GeminiLiveSTT`, and `GeminiLiveSession` all consume this exact format unchanged.
- **macOS:** `sounddevice` (`PortAudio` / CoreAudio) `RawInputStream(samplerate=16000, channels=1, dtype="int16", blocksize=320)` pushing chunks into an `asyncio.Queue` via `loop.call_soon_threadsafe`. Check Microphone TCC permission in `doctor`.
- **Windows:** `sounddevice` (WASAPI backend) with the exact same `RawInputStream` parameters — zero subprocess overhead, works with Bluetooth headsets and USB mics, and supports default-device hot-switching.

#### 5B. Semantic UI Grounding (`desktop/semantic.py`)
- **Contract (`DesktopSemanticHelper`):** `get_open_apps()`, `focus_app()`, `get_cdp_targets()`, `try_cdp_navigate(url)`, `find_clickable_elements(active_window, monitor) -> list[UIElement]`. Strictly **time-boxed (`≤250 ms`)**, **cached (`1.0 s`)**, and **never raises** when accessibility/CDP is unavailable.
- **Chrome/Edge/Brave CDP (`http://127.0.0.1:9222`):** Already cross-platform! **Critical projection math:** CDP DOM `getBoundingClientRect()` returns CSS pixels relative to the **page viewport**, NOT the monitor. Project to monitor-relative `0..1000` using:
  ```text
  phys_x = window_content_left + css_x * device_pixel_ratio
  phys_y = window_content_top  + browser_chrome_height_px + css_y * device_pixel_ratio
  norm_x = round((phys_x - monitor.x) / monitor.width  * 1000)
  norm_y = round((phys_y - monitor.y) / monitor.height * 1000)
  ```
  Always account for display DPI scale AND the browser tab/address/bookmark bar height (`window_height - viewport_height * dpr`).
- **macOS native accessibility:** Walk the frontmost app's `AXUIElementCreateApplication(pid)` tree (depth-limited, time-boxed `≤200 ms`) for interactive roles (`AXButton`, `AXLink`, `AXTextField`, `AXMenuItem`, `AXCheckBox`, `AXTab`) and read `AXPosition` + `AXSize`.
- **Windows native accessibility:** Query `IUIAutomation` (`comtypes` / `uiautomation` on a STA worker thread, time-boxed `≤200 ms`) on `GetForegroundWindow()` using `TreeScope_Subtree` filtered by `IsControlElement && !IsOffscreen` to extract `Name`, `ControlType`, and `BoundingRectangle`.

#### 5C. On-Demand Local GPU Click Grounder (`brain/local_grounder.py`)
- **Contract (`LocalGUIGrounder`):** `start()` (non-blocking background spawn + `/health` polling), `stop()` (terminate server cleanly to release 100% VRAM), `is_ready`, `ground_click(frame, description, ...)`, `refine_missed_click(...)`.
- **macOS (Apple Silicon Metal):** Use Homebrew `llama-server` (`brew install llama.cpp`, Metal enabled by default). Replace `nvidia-smi` free-VRAM check with unified memory pressure check via `vm_stat` / `sysctl hw.memsize` (require `≥ 9–10 GB` available free+inactive RAM on 16 GB+ Apple Silicon Macs before loading `Qwen3.5-9B-Q4_K_M.gguf` + `mmproj-F16.gguf`). Drop `--main-gpu 0 --split-mode none` and `CUDA_VISIBLE_DEVICES` when running Metal.
- **Windows (CUDA / Vulkan):** Discover `llama-server.exe` on `PATH` or `%LOCALAPPDATA%\jarvis\bin\`. Keep `nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits` (works identically on Windows with NVIDIA drivers!) + `CUDA_VISIBLE_DEVICES=0` + `8500 MiB` gaming VRAM guard. On AMD/Intel GPUs, support `llama-server.exe` Vulkan builds with an optional configurable VRAM guard.
- **Standby invariant:** `stop()` MUST terminate `llama-server` immediately on standby so GPU memory returns to **`0 MB`** for gaming or video editing.

#### 5D. Background Service & Single-Instance Lock (`cli.py`)
- **Single-instance lock:**
  - **macOS / Linux:** `fcntl.flock` on `$XDG_RUNTIME_DIR/jarvis.lock` (or `~/Library/Caches/jarvis/jarvis.lock` on macOS).
  - **Windows:** Win32 named mutex (`CreateMutexW(None, False, "Local\\JarvisSingleton")`, check `GetLastError() == ERROR_ALREADY_EXISTS`) or `msvcrt.locking` on `%LOCALAPPDATA%\jarvis\jarvis.lock`.
- **Always-on login service (`jarvis service-unit --install`):**
  - **macOS:** Generate `~/Library/LaunchAgents/com.jarvis.assistant.plist` (`KeepAlive`, `RunAtLoad`, `ProcessType=Interactive`, `EnvironmentVariables` or `.env` wrapper) and load via `launchctl bootstrap gui/$(id -u) ...`.
  - **Windows:** Register a logon Scheduled Task (`schtasks` / Task Scheduler XML with `HighestAvailable` or interactive logon trigger, hidden window via `pythonw.exe`) or Startup shortcut in `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\`.

---

## 3. Hard-Won Pitfalls & Production Invariants

Every item below came from a real production failure on Linux/Hyprland. **Preserve all of them in your port** so you do not rediscover them the hard way:

1. **Emit `overlay_ready` immediately even while hidden in `standby`:**
   - Do **not** wait for the overlay window to become visible (`map` / `show`) before emitting `OverlayReadyEvent`. When starting in invisible standby, `orchestrator.start()` awaits `overlay.wait_ready()` — blocking it on window visibility causes a 5-second startup hang.
2. **Zero Standby Footprint (`0` captures, `0 MB` VRAM, `0` cloud WebSockets):**
   - While in `AssistantState.STANDBY`: stop the screen capture loop completely, terminate `llama-server`, close any Gemini Live WebSocket, and keep the overlay input region empty. Verify with OS tools (Activity Monitor / Task Manager / `nvidia-smi`) that standby uses ~1% CPU and `0 MB` VRAM.
3. **`openwakeword` 8-Hour Standby Memory Leak & Thread-Safety Hygiene:**
   - Unmodified `openwakeword` grows `raw_data_buffer` and thread-pool allocations over multi-hour standby sessions (we observed a 4.6 GB leak over 8 hours!).
   - Keep `audio/wake.py`'s exact fixes intact: cap `raw_data_buffer` maxlen to `4096` samples (`DEFAULT_RAW_BUFFER_MAXLEN = 4096`), run all ONNX inference on a **dedicated single-thread `ThreadPoolExecutor(max_workers=1)`** (never unbounded default threads), and trigger periodic quiet-standby `reset()` + `gc.collect()` every `300 s` (`DEFAULT_RESET_INTERVAL_S`) when wake score `< 0.1` (`malloc_trim(0)` is Linux-glibc-only — guard it with `sys.platform == "linux"`).
4. **Gemini Live `v1beta` Silent-Discard + Sequential FIFO Tool Queue:**
   - Gemini Live multimodal models (`gemini-live-1`, `gemini-4-live`, `gemini-3.8-live`) require `response_modalities=["AUDIO"]` on `v1beta` — always enable `output_audio_transcription` + `input_audio_transcription` and **silently discard all incoming PCM audio bytes** so Jarvis stays 100% silent.
   - Never run concurrent Live `ToolCallEvent`s in parallel! Execute them strictly sequentially via a FIFO worker queue (`_live_tool_worker`) so step 2 never clicks before step 1's window finishes painting.
   - While more tool calls remain in `_live_tool_queue`, reply `scheduling="SILENT"` on earlier calls and pause passive video + WM-event frame pushes until the last queued tool finishes, then push one settled sharp frame and reply `scheduling="WHEN_IDLE"`.
5. **Cross-Tool Action-Level Dedup & Multi-Step `WHEN_IDLE` Chaining:**
   - Gemini Live frequently emits a `ToolCallEvent` *before* `InputTranscriptEvent(is_final=True)` arrives, and may emit standalone `close_app`/`open_app` followed by a redundant `desktop_action_sequence` wrapping the same actions.
   - Track action-level same-utterance keys (`CloseAppAction`, `LaunchAppAction` with normalized browser alias + URL, `ctrl+t`/`ctrl+n`, URL submits) for `15 s` (cleared immediately on VAD speech onset, new transcript, typed prompt, interrupt, standby, or Live stop); strip already-executed steps on partial overlap and treat `WaitAction`-only remainders as duplicates.
   - **Critical multi-step invariant:** On the **1st** dedup of `open_app`, `close_app`, or an unfinished (`done=False`) sequence (when queue is empty), push a fresh sharp `1920px` frame and reply `already_executed=True` with **`scheduling="WHEN_IDLE"`** so Live advances to the next step; return `scheduling="SILENT"` on the **2nd+** dedup or repeated completed sequences (prevents infinite loops without stalling chains).
6. **Focus Settle, URL Page-Load Settle & Same-Field Duplicate Typing Guard:**
   - Insert a **`120 ms` focus settle** between focus-switching browser hotkeys (`Ctrl+T`/`Ctrl+L`/`Cmd+T`/`Cmd+L`/`Alt+D`/`Ctrl+Shift+T`) and an immediate `TypeTextAction`, otherwise the first 2–3 characters drop while the omnibox gains focus.
   - Wait for window focus after launching an app (using full category/browser WM tokens, skipping the new-address wait when opening a tab in an already-focused browser) and run smart L1-diff page-load settle (up to `2.5 s`) for `LaunchAppAction(url=...)` and URL submits before pushing the post-tool sharp frame.
   - Keep the **5-second same-field `TypeTextAction` dedup** (blocks identical consecutive standalone strings of length `≥ 2` into the same field, and clears immediately on any click, hotkey, app launch/close, or new speech).
7. **Click-Miss Recovery Invariants (Zero False-Positive Double-Clicks):**
   - **Always clear `cursor-*` target ring annotations BEFORE capturing `after_frame`** — otherwise the ring disappearing looks like a UI change and masks missed clicks, or the ring appearing fools the diff!
   - Wait **`0.35 s` (`click_verify_settle_s`)** before checking ROI diff so modals/popups have time to paint.
   - Require refined coordinates to move by at least **`10.0` normalized units (`_MIN_REFINED_CLICK_DISPLACEMENT`)** so jitter on the same button (e.g., `(48, 230)` → `(50, 225)`) never double-clicks a slow button like Gmail `Compose`.
   - Capture a **`pre_retry_frame` immediately before firing the retry click** and abort if `before_frame` vs `pre_retry_frame` already changed while the refine model was running!
8. **Local `Qwen3.5-9B` Grounder (`llama-server`) Exact Flags:**
   - Always pass `"chat_template_kwargs": {"enable_thinking": False}`, `"temperature": 0.0`, `"max_tokens": 40`, and strict JSON Schema `response_format` (`{"found", "x", "y"}`) so `Qwen3.5-9B` never wastes 15 seconds thinking.
   - Launch `llama-server` with `-c 4096 -b 4096 -ub 4096 -np 1` (supports full `1920px` vision tokens without context overflow) plus `-fa on -ctk q8_0 -ctv q8_0 --cache-reuse 256` (with an automatic safe fallback omitting FlashAttention/KV quant flags if a driver rejects them).
   - On multi-GPU machines, pin exclusively to GPU 0 (`CUDA_VISIBLE_DEVICES=0 --main-gpu 0 --split-mode none`) so a weak secondary GPU never OOMs.
9. **Crimson Orb Quota/Auth Alerts & Per-Session Live Auto-Recovery:**
   - Classify Gemini 429 / spend-cap / quota / auth errors cleanly, surface a pulsing **crimson orb (`#EF4444`)** with an actionable status message (e.g. `aistudio.google.com/spend`), and reset Live fallback state per wake session so transient disconnects or resolved billing limits automatically recover on the next `"Hey Jarvis"` without restarting the daemon.
10. **Security Hardening Invariants (Never Regress on Any OS):**
    - **Least-privilege OS input permissions:** On Linux, use `TAG+="uaccess"` (or a dedicated `uinput` group) for `/dev/uinput` — **never** instruct users to join the `input` group (which exposes all raw `/dev/input/event*` keystrokes).
    - **No silent cloud-STT standby fallback:** When `wake_engine == "auto"` and local `openwakeword` is unavailable, keep cloud `GeminiLiveSTT` stopped in standby and display a privacy hint; only stream cloud STT in standby if the user explicitly opted into `--wake-engine transcript`.
    - **Execution-time safety gate + terminal typing confirmation:** Always run `orchestrator._check_actions_safety()` before executing actions (gating destructive shell/EN+DE text, risky hotkeys, and terminal `TypeTextAction`/`Enter` when `safety_confirm_terminal_input = True`) and block unsafe `LaunchAppAction.url` values outright without prompting.
    - **Log secret redaction:** Keep `SecretRedactingFilter` attached to every root logger handler so `x-goog-api-key`, `Authorization: Bearer`, `?key=`, and `AIza...` tokens are redacted even under `JARVIS_WIRE_DEBUG=1 -v`.
    - **Free vs. Paid API privacy:** Document that Google AI Studio Free-tier prompts/screenshots may be used for product improvement, while Paid tier (including claimed Pro/Ultra monthly credits) keeps data out of training; preserve opt-in `--prompt-injection-detection`.

---

## 4. Porting Verification Checklist

Before declaring a macOS, Windows, or Linux port complete, the AI coding agent **must** verify every item below:

1. **Automated Test Suite:**
   - Run `uv run pytest -v` — **100% passing, 0 warnings** (keep all existing cross-platform tests green and add unit tests for the new OS adapter mocks: coordinate scaling, shortcut remapping, window/monitor parsing, overlay hit-testing, VRAM/RAM guard).
2. **Doctor & Visual Demo:**
   - `uv run jarvis doctor` reports every OS permission and dependency accurately (Screen Recording + Accessibility + Mic on macOS; DPI + `/uinput`-equivalent + Audio on Windows).
   - `uv run jarvis demo` displays smooth orb glow transitions, all 5 annotation kinds (`text_callout`, `box`, `circle`, `arrow`, `cursor_ring`), and the interactive confirm banner without stealing focus or emitting audio.
3. **Standby Privacy & Resource Audit:**
   - Launch `uv run jarvis run` in standby and confirm:
     - Overlay is **100% invisible** and clicks pass directly to desktop apps behind bottom-center.
     - **Zero** screen captures occur while asleep.
     - Local GPU grounder uses **`0 MB` VRAM** (no `llama-server` process running).
     - Zero cloud WebSockets open; CPU stays ~1%.
4. **Live End-to-End Desktop Acceptance Scenarios:**
   - **Wake & Sleep:** Say `"Hey Jarvis"` → cyan orb wakes and pulses with voice → say `"go to sleep"` (or wait `30 s`) → orb vanishes cleanly and GPU grounder unloads.
   - **Layer 1 Reflex (`<15 ms`, `$0`):** Open Calculator and say `"calculate 45 times 12"` → executes locally with zero cloud tokens; open/switch/close browser windows and workspaces cleanly.
   - **Multi-Step Browser + Web App Chain (Gmail 4-Step Test):** Say `"open Gmail and compose an email to <recipient> with subject <subject>"` → opens browser/tab cleanly (1 tab only!), clicks `Compose` **once** (no double-compose), types recipient **once** (no duplicate text), and advances through all steps without stalling.
   - **Safety Guardrails:** Move the physical mouse >25 px mid-action → automation yields immediately; press `Esc` twice within `1.0 s` → aborts immediately; trigger a destructive action → top-center Approve/Cancel banner blocks input until approved.
   - **Single-Instance Lock:** Starting a second `jarvis run` fails cleanly with an actionable PID message and releases the lock on exit.
5. **Open-Source Hygiene:**
   - Zero hardcoded personal paths, usernames, or API keys anywhere in code, docs, or tests; `.env` and `.venv` remain git-ignored.
