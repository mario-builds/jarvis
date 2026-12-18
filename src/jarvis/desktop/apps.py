"""Linux/Omarchy desktop application discovery and detached launching.

Scans freedesktop ``.desktop`` entries once (cached in memory, <10ms), resolves
friendly aliases (including default web browser via ``xdg-settings`` /
``omarchy-launch-browser``), focuses an already-running Hyprland window when
requested, or launches detached via Hyprland IPC / ``subprocess.Popen`` without
ever typing into the user's terminal.
"""

from __future__ import annotations

import json
import logging
import re
import shlex
import shutil
import subprocess
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jarvis.desktop.hypr_ipc import HyprlandIPC, is_hypr_reply_ok
from jarvis.desktop.safety import validate_safe_http_url

logger = logging.getLogger(__name__)

_FIELD_CODE_STANDALONE_RE = re.compile(r"^%[fFuUdDnNickvm]$")
_FIELD_CODE_INLINE_RE = re.compile(r"%[fFuUdDnNickvm]")

_BROWSER_QUERIES: frozenset[str] = frozenset(
    {"browser", "web browser", "internet", "web", "default browser"}
)

_BROWSER_PREFERRED_IDS: tuple[str, ...] = (
    "google-chrome",
    "com.google.chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "brave-browser",
    "brave",
    "firefox",
    "org.mozilla.firefox",
    "zen",
    "vivaldi-stable",
)

_BROWSER_WM_TOKENS: tuple[str, ...] = (
    "chrome",
    "chromium",
    "firefox",
    "brave",
    "zen",
    "vivaldi",
    "librewolf",
    "edge",
)

_CATEGORY_WM_TOKENS: dict[str, tuple[str, ...]] = {
    "calculator": ("omacalc", "calculator", "gnome-calculator", "qalculate", "kcalc", "speedcrunch", "galculator"),
    "calc": ("omacalc", "calculator", "gnome-calculator", "qalculate", "kcalc"),
    "terminal": ("ghostty", "foot", "kitty", "alacritty", "wezterm", "konsole", "xterm"),
    "browser": _BROWSER_WM_TOKENS,
    "web browser": _BROWSER_WM_TOKENS,
    "files": ("nautilus", "thunar", "dolphin", "nemo", "pcmanfm", "files"),
    "file manager": ("nautilus", "thunar", "dolphin", "nemo", "pcmanfm", "files"),
}

APP_ALIASES: dict[str, tuple[str, ...]] = {
    "chrome": ("google-chrome", "com.google.chrome", "google-chrome-stable", "chromium"),
    "google chrome": ("google-chrome", "com.google.chrome", "google-chrome-stable"),
    "chromium": ("chromium", "chromium-browser"),
    "firefox": ("firefox", "org.mozilla.firefox", "firefox-esr"),
    "brave": ("brave-browser", "brave"),
    "vscode": ("com.microsoft.vscode", "code", "visual-studio-code", "codium"),
    "vs code": ("com.microsoft.vscode", "code", "visual-studio-code", "codium"),
    "code": ("com.microsoft.vscode", "code", "visual-studio-code", "codium"),
    "visual studio code": ("com.microsoft.vscode", "code", "visual-studio-code"),
    "files": ("org.gnome.nautilus", "nautilus", "thunar", "org.kde.dolphin", "dolphin", "nemo", "pcmanfm"),
    "file manager": ("org.gnome.nautilus", "nautilus", "thunar", "org.kde.dolphin", "dolphin", "nemo"),
    "explorer": ("org.gnome.nautilus", "nautilus", "thunar", "org.kde.dolphin", "dolphin"),
    "terminal": ("com.mitchellh.ghostty", "ghostty", "alacritty", "kitty", "foot", "wezterm"),
    "spotify": ("spotify", "com.spotify.client"),
    "discord": ("discord", "vesktop", "com.discordapp.discord"),
    "obsidian": ("obsidian", "md.obsidian.obsidian"),
    "slack": ("slack", "com.slack.slack"),
    "steam": ("steam",),
    "vlc": ("vlc",),
    "gimp": ("gimp",),
    "blender": ("blender",),
    "calculator": ("org.gnome.calculator", "omacalc", "qalculate-gtk", "kcalc"),
    "calc": ("org.gnome.calculator", "omacalc", "qalculate-gtk", "kcalc"),
    "settings": ("org.gnome.settings", "omarchy-settings"),
}


@dataclass(frozen=True)
class AppEntry:
    """Parsed freedesktop ``.desktop`` application entry."""

    desktop_id: str
    name: str
    exec_cmd: tuple[str, ...]
    generic_name: str = ""
    startup_wm_class: str = ""
    categories: tuple[str, ...] = ()
    terminal: bool = False
    no_display: bool = False
    path: Path | None = None


def _clean_exec_line(raw_exec: str) -> tuple[str, ...]:
    """Parse ``Exec=`` and strip freedesktop ``%u/%U/%f/%F/%i/%c/%k`` placeholders."""
    try:
        tokens = shlex.split(raw_exec)
    except ValueError:
        tokens = raw_exec.split()

    cleaned: list[str] = []
    for tok in tokens:
        if _FIELD_CODE_STANDALONE_RE.match(tok):
            continue
        # Preserve literal escaped %% while stripping other % placeholders
        sentinel = "\x00PERCENT\x00"
        replaced = tok.replace("%%", sentinel)
        replaced = _FIELD_CODE_INLINE_RE.sub("", replaced)
        replaced = replaced.replace(sentinel, "%")
        if not replaced or replaced.endswith("="):
            continue
        cleaned.append(replaced)
    return tuple(cleaned)


def parse_desktop_file(path: Path) -> AppEntry | None:
    """Parse the ``[Desktop Entry]`` section of a ``.desktop`` file."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    in_entry = False
    fields: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            if in_entry:
                break
            in_entry = line == "[Desktop Entry]"
            continue
        if not in_entry or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        # Keep only unlocalized base keys (ignore Name[fr]=..., etc.)
        if "[" in key:
            continue
        fields[key] = value.strip()

    if not fields:
        return None
    if fields.get("Type", "Application") != "Application":
        return None
    if fields.get("Hidden", "false").lower() == "true":
        return None

    name = fields.get("Name", "").strip()
    raw_exec = fields.get("Exec", "").strip()
    if not name or not raw_exec:
        return None

    exec_cmd = _clean_exec_line(raw_exec)
    if not exec_cmd:
        return None

    raw_cats = fields.get("Categories", "")
    categories = tuple(c.strip() for c in raw_cats.split(";") if c.strip())

    return AppEntry(
        desktop_id=path.stem,
        name=name,
        exec_cmd=exec_cmd,
        generic_name=fields.get("GenericName", "").strip(),
        startup_wm_class=fields.get("StartupWMClass", "").strip(),
        categories=categories,
        terminal=fields.get("Terminal", "false").lower() == "true",
        no_display=fields.get("NoDisplay", "false").lower() == "true",
        path=path,
    )


def _normalize_app_query(query: str) -> str:
    q = " ".join(query.strip().lower().split())
    q = re.sub(r"^(?:the|my|a|an)\s+", "", q)
    q = re.sub(r"\s+(?:app|application|program)$", "", q)
    return q.strip(" \t\r\n.,!?")


def _default_app_dirs() -> tuple[Path, ...]:
    return (
        Path.home() / ".local" / "share" / "applications",
        Path("/usr/share/applications"),
    )


class AppLauncher:
    """Fast cached Linux/Omarchy desktop app resolver and detached launcher."""

    def __init__(
        self,
        *,
        app_dirs: Sequence[Path] | None = None,
        hypr_ipc: HyprlandIPC | None = None,
        default_browser_provider: Callable[[], str | None] | None = None,
        popen_factory: Callable[..., Any] | None = None,
        which: Callable[[str], str | None] = shutil.which,
    ) -> None:
        self._custom_dirs = app_dirs is not None
        self._app_dirs: tuple[Path, ...] = (
            tuple(Path(d) for d in app_dirs) if app_dirs is not None else _default_app_dirs()
        )
        self._hypr_ipc = hypr_ipc
        self._default_browser_provider = default_browser_provider
        self._popen_factory = popen_factory
        self._which = which

        self._apps_cache: list[AppEntry] | None = None
        self._default_browser_checked: bool = False
        self._default_browser_id: str | None = None

    def refresh(self) -> list[AppEntry]:
        """Scan ``.desktop`` directories and refresh the in-memory app cache."""
        seen_ids: set[str] = set()
        entries: list[AppEntry] = []
        for directory in self._app_dirs:
            if not directory.is_dir():
                continue
            try:
                files = sorted(directory.glob("*.desktop"))
            except OSError:
                continue
            for desktop_file in files:
                entry = parse_desktop_file(desktop_file)
                if entry is None:
                    continue
                key = entry.desktop_id.lower()
                if key in seen_ids:
                    continue
                seen_ids.add(key)
                entries.append(entry)

        self._apps_cache = entries
        return list(entries)

    def list_apps(self, *, include_hidden: bool = False) -> list[AppEntry]:
        """Return cached desktop applications (scanning once on first call)."""
        if self._apps_cache is None:
            self.refresh()
        apps = self._apps_cache or []
        if include_hidden:
            return list(apps)
        return [a for a in apps if not a.no_display]

    def _get_default_browser_id(self) -> str | None:
        if self._default_browser_checked:
            return self._default_browser_id
        self._default_browser_checked = True

        if self._default_browser_provider is not None:
            raw = self._default_browser_provider()
            self._default_browser_id = raw.removesuffix(".desktop").strip().lower() if raw else None
            return self._default_browser_id

        if self._custom_dirs:
            return None

        xdg = self._which("xdg-settings")
        if not xdg:
            return None
        try:
            proc = subprocess.run(
                [xdg, "get", "default-web-browser"],
                capture_output=True,
                text=True,
                timeout=0.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                self._default_browser_id = proc.stdout.strip().removesuffix(".desktop").lower()
        except Exception as exc:
            logger.debug("xdg-settings default-web-browser lookup failed: %s", exc)
        return self._default_browser_id

    def _find_browser(self, apps: Sequence[AppEntry]) -> AppEntry | None:
        by_id = {a.desktop_id.lower(): a for a in apps}

        default_id = self._get_default_browser_id()
        if default_id and default_id in by_id:
            return by_id[default_id]

        for candidate in _BROWSER_PREFERRED_IDS:
            if candidate in by_id:
                return by_id[candidate]

        for app in apps:
            if "WebBrowser" in app.categories:
                return app

        if not self._custom_dirs:
            omarchy_browser = self._which("omarchy-launch-browser")
            if omarchy_browser:
                return AppEntry(
                    desktop_id="omarchy-launch-browser",
                    name="Web Browser",
                    exec_cmd=(omarchy_browser,),
                    generic_name="Web Browser",
                    categories=("Network", "WebBrowser"),
                )
        return None

    def find_app(self, query: str) -> AppEntry | None:
        """Resolve a user-spoken app name (e.g. ``'browser'``, ``'chrome'``, ``'spotify'``)."""
        norm = _normalize_app_query(query)
        if not norm:
            return None

        apps = self.list_apps(include_hidden=False)
        if norm in _BROWSER_QUERIES:
            return self._find_browser(apps)

        by_id = {a.desktop_id.lower(): a for a in apps}

        # 1. Known aliases -> exact desktop_id lookup
        if norm in APP_ALIASES:
            for alias_id in APP_ALIASES[norm]:
                if alias_id in by_id:
                    return by_id[alias_id]

        # 2. Exact match on desktop_id or display name first
        for app in apps:
            if norm in (app.desktop_id.lower(), app.name.lower()):
                return app

        # 2b. Exact match on startup_wm_class or executable basename
        for app in apps:
            exe_base = Path(app.exec_cmd[0]).name.lower() if app.exec_cmd else ""
            if norm in (app.startup_wm_class.lower(), exe_base):
                return app

        # 3. Prefix match on display name or desktop_id
        for app in apps:
            if app.name.lower().startswith(norm) or app.desktop_id.lower().startswith(norm):
                return app

        # 4. Substring match for queries >= 3 chars
        if len(norm) >= 3:
            for app in apps:
                if (
                    norm in app.name.lower()
                    or norm in app.desktop_id.lower()
                    or norm in app.generic_name.lower()
                ):
                    return app

        return None

    def _window_matches_app(
        self,
        client: dict[str, Any],
        entry: AppEntry,
        is_browser_query: bool,
    ) -> bool:
        win_class = str(client.get("class") or client.get("window_class") or "").lower()
        title = str(client.get("title") or "").lower()
        if not win_class and not title:
            return False

        tokens: set[str] = set()
        if entry.startup_wm_class:
            tokens.add(entry.startup_wm_class.lower())
        tokens.add(entry.desktop_id.lower())
        tokens.add(entry.name.lower())
        if entry.exec_cmd:
            exe = Path(entry.exec_cmd[0]).name.lower()
            if exe not in ("env", "sh", "bash", "flatpak", "omarchy-launch-browser"):
                tokens.add(exe)

        for tok in tokens:
            if len(tok) >= 3 and (tok == win_class or tok in win_class):
                return True

        if is_browser_query:
            if any(btok in win_class for btok in _BROWSER_WM_TOKENS):
                return True
        return False

    def _is_new_window_browser(self, entry: AppEntry) -> bool:
        if "WebBrowser" in entry.categories:
            return True
        if entry.exec_cmd:
            exe = Path(entry.exec_cmd[0]).name.lower()
            if any(tok in exe for tok in _BROWSER_WM_TOKENS):
                return True
        return any(tok in entry.desktop_id.lower() for tok in _BROWSER_WM_TOKENS)

    @staticmethod
    def _client_workspace_id(client: dict[str, Any]) -> int | None:
        ws = client.get("workspace")
        if isinstance(ws, dict) and ws.get("id") is not None:
            try:
                return int(ws["id"])
            except (TypeError, ValueError):
                return None
        if client.get("workspace_id") is not None:
            try:
                return int(client["workspace_id"])
            except (TypeError, ValueError):
                return None
        return None

    def _collect_match_tokens(
        self,
        entry: AppEntry | None,
        query: str,
    ) -> tuple[str, ...]:
        norm = _normalize_app_query(query)
        tokens: list[str] = []
        if entry is not None:
            if entry.startup_wm_class:
                tokens.append(entry.startup_wm_class.lower())
            tokens.append(entry.desktop_id.lower())
            tokens.append(entry.name.lower())
            if entry.exec_cmd:
                exe = Path(entry.exec_cmd[0]).name.lower()
                if exe not in ("env", "sh", "bash", "flatpak", "omarchy-launch-browser"):
                    tokens.append(exe)
        if norm in _CATEGORY_WM_TOKENS:
            tokens.extend(_CATEGORY_WM_TOKENS[norm])
        if norm in _BROWSER_QUERIES:
            tokens.extend(_BROWSER_WM_TOKENS)
        if norm in APP_ALIASES:
            tokens.extend(APP_ALIASES[norm])
        if len(norm) >= 3:
            tokens.append(norm)
        # Deduplicate preserving order
        seen: set[str] = set()
        out: list[str] = []
        for tok in tokens:
            t = tok.strip().lower()
            if len(t) >= 3 and t not in seen:
                seen.add(t)
                out.append(t)
        return tuple(out)

    def collect_match_tokens(
        self,
        query: str,
        entry: AppEntry | None = None,
    ) -> tuple[str, ...]:
        """Return normalized WM class/title match tokens for ``query`` (including browser/category aliases)."""
        resolved_entry = entry if entry is not None else self.find_app(query)
        return self._collect_match_tokens(resolved_entry, query)

    async def launch_app(
        self,
        query: str,
        *,
        hypr_ipc: HyprlandIPC | None = None,
        focus_existing: bool = True,
        focus_across_workspaces: bool = False,
        new_window: bool = False,
        url: str = "",
        wait_for_focus: bool = False,
        focus_timeout_s: float = 2.0,
        dry_run: bool = False,
    ) -> tuple[bool, str]:
        """Focus an existing window (on current workspace by default) or launch detached.

        - When ``url`` is non-empty for a browser, passes ``url`` directly on the browser
          command line (opening a tab on the current-workspace browser or ``--new-window <url>``
          if ``new_window=True`` or the browser is only open on another workspace), avoiding
          ``Ctrl+L`` focus races completely.
        - When ``wait_for_focus=True``, polls ``hypr_ipc.wait_for_window_focus()`` so
          subsequent keyboard actions land inside the newly opened window.
        """
        raw_url = url.strip()
        target_url = ""
        if raw_url:
            safe_url = validate_safe_http_url(raw_url)
            if safe_url is None:
                logger.warning("Blocked unsafe launch URL: %r", url)
                return False, f"Blocked unsafe URL: {url!r}"
            target_url = safe_url

        entry = self.find_app(query)
        if entry is None:
            return False, f"Application not found: {query!r}"

        if dry_run:
            suffix = f" to {target_url}" if target_url else ""
            return True, f"Dry-run: would launch {entry.name}{suffix}"

        effective_focus_existing = False if new_window else focus_existing
        ipc = hypr_ipc if hypr_ipc is not None else self._hypr_ipc
        is_browser_query = _normalize_app_query(query) in _BROWSER_QUERIES
        is_browser = is_browser_query or self._is_new_window_browser(entry)
        running_on_other_workspace = False
        has_window_on_current_ws = False
        prev_addr = ""

        if wait_for_focus and ipc is not None and ipc.available:
            try:
                prev_win = await ipc.get_active_window()
                if prev_win is not None:
                    prev_addr = prev_win.address
            except Exception:
                pass

        # 1. Inspect existing Hyprland windows
        if ipc is not None and ipc.available and (effective_focus_existing or (target_url and is_browser)):
            try:
                clients = await ipc.get_clients()
                matched_clients = [
                    c
                    for c in clients
                    if str(c.get("address") or "")
                    and self._window_matches_app(c, entry, is_browser_query)
                ]
                matched_clients.sort(key=lambda c: int(c.get("focusHistoryID", 9999)))

                if matched_clients:
                    target_client: dict[str, Any] | None = None
                    if focus_across_workspaces:
                        target_client = matched_clients[0]
                    else:
                        current_ws = await ipc.get_active_workspace()
                        if current_ws is None:
                            for c in matched_clients:
                                if self._client_workspace_id(c) is None:
                                    target_client = c
                                    break
                        else:
                            for c in matched_clients:
                                if self._client_workspace_id(c) == current_ws:
                                    target_client = c
                                    break
                        if target_client is not None:
                            has_window_on_current_ws = True
                        else:
                            running_on_other_workspace = True
                            logger.info(
                                "%s is open on another workspace (current=%s); launching a new window on current workspace",
                                entry.name,
                                current_ws,
                            )

                    # Only focus-only early-return when NOT opening a specific URL
                    if effective_focus_existing and target_client is not None and not target_url:
                        addr = str(target_client["address"])
                        reply = await ipc.focus_window(addr)
                        if is_hypr_reply_ok(reply):
                            logger.info("Focused %s (address=%s)", entry.name, addr)
                            if wait_for_focus:
                                tokens = self._collect_match_tokens(entry, query)
                                await ipc.wait_for_window_focus(
                                    tokens,
                                    previous_address="",
                                    timeout_s=focus_timeout_s,
                                )
                            return True, f"Focused {entry.name}"
                        logger.warning(
                            "Hyprland focus_window(%s) for %s failed (%r); falling back to launch",
                            addr,
                            entry.name,
                            reply.strip(),
                        )
            except Exception as exc:
                logger.debug("Hyprland existing-window lookup failed for %s: %s", entry.name, exc)

        # 2. Build launch command (with optional --new-window and direct URL for browsers)
        launch_cmd = list(entry.exec_cmd)
        wants_new_window = (not effective_focus_existing) or running_on_other_workspace
        if (
            wants_new_window
            and not (target_url and has_window_on_current_ws and not new_window)
            and is_browser
            and "--new-window" not in launch_cmd
        ):
            launch_cmd.append("--new-window")
        if target_url and is_browser:
            launch_cmd.extend(["--", target_url])

        # 3. Launch detached via Hyprland IPC (prefers Hyprland 0.57+ Lua exec_cmd)
        cmd_str = shlex.join(launch_cmd)
        launched = False
        if ipc is not None and ipc.available:
            for expr in (f"hl.dsp.exec_cmd({json.dumps(cmd_str)})", f"exec {cmd_str}"):
                try:
                    reply = await ipc.dispatch(expr)
                    if is_hypr_reply_ok(reply):
                        logger.info("Launched %s via Hyprland IPC: %s", entry.name, cmd_str)
                        launched = True
                        break
                    logger.debug(
                        "Hyprland exec dispatch (%s) returned non-ok: %r",
                        expr,
                        reply.strip(),
                    )
                except Exception as exc:
                    logger.debug("Hyprland exec dispatch (%s) failed: %s", expr, exc)

        # 4. Detached subprocess fallback (never uses the user's terminal!)
        if not launched:
            popen = self._popen_factory or subprocess.Popen
            try:
                popen(
                    launch_cmd,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                logger.info("Launched %s via detached subprocess: %s", entry.name, cmd_str)
                launched = True
            except Exception as exc:
                return False, f"Failed to launch {entry.name}: {exc}"

        if wait_for_focus and ipc is not None and ipc.available:
            tokens = self._collect_match_tokens(entry, query)
            await ipc.wait_for_window_focus(
                tokens,
                previous_address=prev_addr if (new_window or running_on_other_workspace) else "",
                timeout_s=focus_timeout_s,
            )

        suffix = f" ({target_url})" if target_url else ""
        return True, f"Launched {entry.name}{suffix}"

    async def close_app(
        self,
        query: str,
        *,
        hypr_ipc: HyprlandIPC | None = None,
        dry_run: bool = False,
    ) -> tuple[bool, str]:
        """Close the running Hyprland window matching ``query`` by exact window address.

        Prefers windows on the current workspace and most recently focused (lowest
        ``focusHistoryID``). Never closes an unrelated window.
        """
        norm = _normalize_app_query(query)
        if not norm:
            return False, "Empty application name"

        entry = self.find_app(query)
        label = entry.name if entry is not None else query.strip()

        if dry_run:
            return True, f"Dry-run: would close {label}"

        ipc = hypr_ipc if hypr_ipc is not None else self._hypr_ipc
        if ipc is None or not ipc.available:
            return False, f"Hyprland IPC unavailable to close {label}"

        try:
            clients = await ipc.get_clients()
        except Exception as exc:
            return False, f"Failed to query open windows for {label}: {exc}"

        is_browser_query = norm in _BROWSER_QUERIES
        tokens = self._collect_match_tokens(entry, query)

        def _client_matches(client: dict[str, Any]) -> bool:
            if entry is not None and self._window_matches_app(client, entry, is_browser_query):
                return True
            win_class = str(client.get("class") or client.get("window_class") or "").lower()
            title = str(client.get("title") or "").lower()
            return any(tok in win_class or tok in title for tok in tokens)

        matched = [c for c in clients if str(c.get("address") or "") and _client_matches(c)]
        if not matched:
            return False, f"No running window found for {label}"

        current_ws = await ipc.get_active_workspace()

        def _sort_key(c: dict[str, Any]) -> tuple[int, int]:
            ws_id = self._client_workspace_id(c)
            same_ws = 0 if (current_ws is not None and ws_id == current_ws) else 1
            return (same_ws, int(c.get("focusHistoryID", 9999)))

        matched.sort(key=_sort_key)
        target = matched[0]
        addr = str(target["address"])

        reply = await ipc.close_window(addr)
        if reply is not None and is_hypr_reply_ok(reply):
            logger.info("Closed %s (address=%s)", label, addr)
            return True, f"Closed {label}"
        return False, f"Failed to close {label}: {(reply or 'no response').strip()}"
