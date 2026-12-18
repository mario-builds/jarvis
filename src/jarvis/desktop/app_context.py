"""Fast (<0.1ms) active-window classifier providing keyboard-first hints for Jarvis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from jarvis.protocol import ActiveWindowInfo

AppCategory = Literal[
    "calculator",
    "browser",
    "terminal",
    "editor",
    "chat",
    "files",
    "media",
    "general",
]

_CALCULATOR_CLASSES: tuple[str, ...] = (
    "omacalc",
    "gnome-calculator",
    "org.gnome.calculator",
    "qalculate",
    "kcalc",
    "speedcrunch",
    "galculator",
    "mate-calc",
    "xcalc",
    "calculator",
)

_TERMINAL_CLASSES: tuple[str, ...] = (
    "foot",
    "kitty",
    "alacritty",
    "ghostty",
    "com.mitchellh.ghostty",
    "wezterm",
    "konsole",
    "gnome-terminal",
    "xterm",
    "tilix",
    "terminator",
    "urxvt",
)

_EDITOR_CLASSES: tuple[str, ...] = (
    "code",
    "cursor",
    "zed",
    "nvim",
    "neovide",
    "obsidian",
    "omawrite",
    "libreoffice",
    "soffice",
    "sublime_text",
    "jetbrains",
    "emacs",
    "kate",
    "gedit",
    "gnome-text-editor",
)

_CHAT_CLASSES: tuple[str, ...] = (
    "discord",
    "vesktop",
    "slack",
    "telegram",
    "signal",
    "thunderbird",
    "whatsapp",
    "element",
    "beeper",
)

_BROWSER_CLASSES: tuple[str, ...] = (
    "chrome",
    "chromium",
    "firefox",
    "brave",
    "vivaldi",
    "zen",
    "librewolf",
    "edge",
    "opera",
)

_FILES_CLASSES: tuple[str, ...] = (
    "nautilus",
    "org.gnome.nautilus",
    "thunar",
    "dolphin",
    "org.kde.dolphin",
    "nemo",
    "pcmanfm",
    "caja",
    "yazi",
    "ranger",
)

_MEDIA_CLASSES: tuple[str, ...] = (
    "spotify",
    "vlc",
    "mpv",
    "rhythmbox",
    "elisa",
    "audacious",
    "celluloid",
    "totem",
)

_CHAT_TITLE_RE = re.compile(
    r"\b(?:gmail|whatsapp|slack|discord|telegram|signal|outlook|proton\s*mail|mail)\b",
    re.IGNORECASE,
)
_CALC_TITLE_RE = re.compile(r"\b(?:calculator|omacalc|qalculate|kcalc)\b", re.IGNORECASE)
_FILES_TITLE_RE = re.compile(r"\b(?:files|file\s+manager)\b", re.IGNORECASE)

_CATEGORY_HINTS: dict[AppCategory, str] = {
    "calculator": (
        "Calculator is focused. Type math expressions directly with "
        "type_text('expr', press_enter=True) — NEVER click calculator buttons "
        "or delegate to deep task."
    ),
    "browser": (
        "Web browser is focused. Prefer keyboard shortcuts: ctrl+l for address bar/search, "
        "ctrl+t for new tab, ctrl+w to close tab, alt+left/right for back/forward, "
        "and Escape to dismiss popups."
    ),
    "terminal": (
        "Terminal is focused. Type safe commands directly with type_text; "
        "NEVER use a terminal to launch GUI apps (use open_app instead) and "
        "require confirmation before destructive commands."
    ),
    "editor": (
        "Text/code editor is focused. Type text directly with type_text and use "
        "standard keyboard shortcuts (ctrl+s save, ctrl+f find, ctrl+z undo)."
    ),
    "chat": (
        "Chat or email app is focused. Type messages directly with type_text "
        "(press_enter=False unless user explicitly confirms sending)."
    ),
    "files": (
        "File manager is focused. Use keyboard navigation (arrows, Enter, Backspace, "
        "ctrl+l for path, ctrl+f for search); require confirmation before deleting files."
    ),
    "media": (
        "Media player is focused. Prefer media keys (XF86AudioPlay, XF86AudioNext, "
        "XF86AudioPrev, Space) over clicking tiny transport buttons."
    ),
    "general": (
        "Prefer keyboard shortcuts and direct typing whenever possible; use "
        "click_element for small UI controls."
    ),
}


@dataclass(frozen=True)
class AppContextHint:
    """Classified active application category and keyboard-first hint for Jarvis."""

    category: AppCategory
    window_class: str
    window_title: str
    hint_text: str


def _matches_any(value: str, tokens: tuple[str, ...]) -> bool:
    return any(tok in value for tok in tokens)


def classify_active_window(
    active_window: ActiveWindowInfo | None = None,
    *,
    window_class: str = "",
    window_title: str = "",
) -> AppContextHint:
    """Classify the focused desktop window into an ``AppCategory`` in <0.1ms."""
    raw_class = (
        active_window.window_class if active_window is not None and not window_class else window_class
    )
    raw_title = (
        active_window.title if active_window is not None and not window_title else window_title
    )
    cls = raw_class.strip().lower()
    title = raw_title.strip()
    title_low = title.lower()

    category: AppCategory = "general"
    if _matches_any(cls, _CALCULATOR_CLASSES) or _CALC_TITLE_RE.search(title_low):
        category = "calculator"
    elif _matches_any(cls, _TERMINAL_CLASSES):
        category = "terminal"
    elif _matches_any(cls, _EDITOR_CLASSES):
        category = "editor"
    elif _matches_any(cls, _CHAT_CLASSES):
        category = "chat"
    elif _matches_any(cls, _FILES_CLASSES):
        category = "files"
    elif _matches_any(cls, _MEDIA_CLASSES):
        category = "media"
    elif _matches_any(cls, _BROWSER_CLASSES):
        # Webmail / webchat tabs (e.g. Gmail, WhatsApp Web) get chat hint
        category = "chat" if _CHAT_TITLE_RE.search(title_low) else "browser"
    elif _CHAT_TITLE_RE.search(title_low):
        category = "chat"
    elif _FILES_TITLE_RE.search(title_low):
        category = "files"

    return AppContextHint(
        category=category,
        window_class=raw_class,
        window_title=raw_title,
        hint_text=_CATEGORY_HINTS[category],
    )
