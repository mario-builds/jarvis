"""Shared desktop safety validators for URLs, destructive commands, and risky hotkeys.

Used across ``desktop/``, ``brain/``, and ``runtime/`` so all subsystems enforce
one consistent security policy with zero regex drift:
- ``validate_safe_http_url``: blocks browser CLI flag injection (``--renderer-cmd-prefix=...``)
  and non-HTTP schemes (``file://``, ``javascript:``, ``data:``, ``chrome://``, ``about:``).
- ``is_dangerous_text``: catches destructive shell commands (``sudo``, ``rm``, ``curl | sh``,
  ``mv``, ``docker run``, ``git push --force``, etc.) and English/German irreversible UI terms.
- ``is_dangerous_hotkey``: flags risky system/quit/send shortcuts while allowing everyday combos.
"""

from __future__ import annotations

import ipaddress
import re
import urllib.parse
from collections.abc import Sequence

# ---------------------------------------------------------------------------
# Strict HTTP(S) URL validation (blocks flag injection & non-HTTP schemes)
# ---------------------------------------------------------------------------

_SCHEME_PREFIX_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):")
_LOCALHOST_HOST_RE = re.compile(r"^localhost(?::\d{1,5})?(?:/.*)?$", re.IGNORECASE)
_DOMAIN_LABEL_RE = re.compile(r"^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$")
_BARE_DOMAIN_PREFIX_RE = re.compile(
    r"^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}(?::\d{1,5})?(?:/.*)?$"
)


def _is_valid_hostname(hostname: str | None) -> bool:
    if not hostname or len(hostname) > 253:
        return False
    if hostname.startswith("-") or hostname.startswith(".") or hostname.endswith("."):
        return False
    low = hostname.lower()
    if low == "localhost":
        return True
    try:
        ipaddress.ip_address(low)
        return True
    except ValueError:
        pass
    if "." not in low:
        return False
    labels = low.split(".")
    if len(labels[-1]) < 2 or not labels[-1].isalpha():
        return False
    return all(bool(_DOMAIN_LABEL_RE.match(lbl)) for lbl in labels)


def validate_safe_http_url(url: str) -> str | None:
    """Validate and normalize an HTTP(S) URL, returning ``None`` for unsafe inputs.

    Rejects:
    - Empty strings, leading ``'-'`` (Chromium/Firefox flag injection), whitespace,
      or ASCII control characters.
    - Any scheme other than ``http`` / ``https`` (blocks ``file://``, ``javascript:``,
      ``data:``, ``chrome://``, ``about:``, etc.).
    - Missing or malformed hostnames.
    """
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return None
    if cleaned.startswith("-"):
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in cleaned):
        return None

    candidate = cleaned
    scheme_match = _SCHEME_PREFIX_RE.match(cleaned)
    if scheme_match and not _LOCALHOST_HOST_RE.match(cleaned):
        scheme = scheme_match.group(1).lower()
        if scheme not in ("http", "https"):
            return None
        if not cleaned.lower().startswith((f"{scheme}://",)):
            return None
    elif _LOCALHOST_HOST_RE.match(cleaned):
        candidate = f"http://{cleaned}"
    elif _BARE_DOMAIN_PREFIX_RE.match(cleaned):
        candidate = f"https://{cleaned}"
    else:
        return None

    try:
        parsed = urllib.parse.urlsplit(candidate)
        port = parsed.port
    except ValueError:
        return None

    if parsed.scheme.lower() not in ("http", "https"):
        return None
    if not parsed.netloc or not _is_valid_hostname(parsed.hostname):
        return None
    if port is not None and not (1 <= port <= 65535):
        return None

    normalized = urllib.parse.urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc,
            parsed.path,
            parsed.query,
            parsed.fragment,
        )
    )
    if not normalized or normalized.startswith("-"):
        return None
    return normalized


# ---------------------------------------------------------------------------
# Unified destructive shell & multilingual (EN + DE) UI action detection
# ---------------------------------------------------------------------------

_DANGEROUS_SHELL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsudo\b", re.IGNORECASE), "Privileged shell command (sudo)"),
    (re.compile(r"\brm\b", re.IGNORECASE), "File deletion shell command (rm)"),
    (re.compile(r"\bdd\s+(?:if=|of=|-)", re.IGNORECASE), "Raw disk write command (dd)"),
    (re.compile(r"\bmkfs(?:\.\w+)?\b", re.IGNORECASE), "Filesystem format command (mkfs)"),
    (re.compile(r"\b(?:fdisk|parted)\b", re.IGNORECASE), "Disk partitioning command"),
    (re.compile(r"\bmv\s+", re.IGNORECASE), "File move/overwrite shell command (mv)"),
    (re.compile(r"\b(?:chmod|chown)\b", re.IGNORECASE), "Permission/ownership change command"),
    (
        re.compile(
            r"\b(?:curl|wget)\b[^|\n]*\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash|python3?)\b",
            re.IGNORECASE,
        ),
        "Remote script pipe execution (curl/wget | sh)",
    ),
    (
        re.compile(
            r"\bdocker\s+(?:run|exec|rm|rmi|kill|stop|system\s+prune)\b",
            re.IGNORECASE,
        ),
        "Container execution/removal command (docker)",
    ),
    (re.compile(r"\bsystemctl\b", re.IGNORECASE), "System service control command (systemctl)"),
    (
        re.compile(r"\bgit\s+push\b[^\n]*(?:--force(?:-with-lease)?|\s-f\b)", re.IGNORECASE),
        "Destructive git force-push",
    ),
    (re.compile(r"\bgit\s+reset\s+--hard\b", re.IGNORECASE), "Destructive git reset --hard"),
    (
        re.compile(r"\bgit\s+clean\b[^\n]*(?:--force|\s-[a-z]*f[a-z]*\b)", re.IGNORECASE),
        "Destructive git clean -f",
    ),
    (
        re.compile(r"\b(?:shutdown|shut\s+down|reboot|poweroff|power\s+off|halt)\b", re.IGNORECASE),
        "System power/reboot command",
    ),
    (re.compile(r"\b(?:kill|pkill|killall)\b", re.IGNORECASE), "Process termination command"),
    (re.compile(r">\s*/dev/", re.IGNORECASE), "Direct device write redirection"),
    (re.compile(r":\(\)\s*\{"), "Shell fork bomb pattern"),
    (re.compile(r"\b(?:drop|truncate)\s+table\b", re.IGNORECASE), "Destructive SQL command"),
)

_DANGEROUS_UI_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:delete|remove|erase|wipe|destroy|purge|format|uninstall)\b",
            re.IGNORECASE,
        ),
        "Destructive file/data operation",
    ),
    (
        re.compile(
            r"\b(?:send|submit|purchase|buy|pay|checkout|transfer)\b",
            re.IGNORECASE,
        ),
        "Irreversible send/payment/submission action",
    ),
    (
        re.compile(
            r"\b(?:löschen|loeschen|entfernen|formatieren|deinstallieren|herunterfahren|neustarten)\b",
            re.IGNORECASE,
        ),
        "Destructive action (DE)",
    ),
    (
        re.compile(
            r"\b(?:senden|abschicken|bezahlen|kaufen|überweisen|ueberweisen)\b",
            re.IGNORECASE,
        ),
        "Irreversible send/payment action (DE)",
    ),
)


def is_dangerous_text(text: str) -> tuple[bool, str]:
    """Detect destructive shell commands and irreversible EN/DE UI terms.

    Returns ``(True, reason)`` when risky, or ``(False, "")`` when benign.
    """
    if not isinstance(text, str) or not text.strip():
        return False, ""
    for pattern, reason in _DANGEROUS_SHELL_PATTERNS:
        if pattern.search(text):
            return True, reason
    for pattern, reason in _DANGEROUS_UI_PATTERNS:
        if pattern.search(text):
            return True, reason
    return False, ""


# ---------------------------------------------------------------------------
# Risky hotkey detection
# ---------------------------------------------------------------------------

_HOTKEY_CANONICAL: dict[str, str] = {
    "control": "ctrl",
    "lctrl": "ctrl",
    "rctrl": "ctrl",
    "leftctrl": "ctrl",
    "rightctrl": "ctrl",
    "control_l": "ctrl",
    "control_r": "ctrl",
    "key_leftctrl": "ctrl",
    "key_rightctrl": "ctrl",
    "lalt": "alt",
    "ralt": "alt",
    "leftalt": "alt",
    "rightalt": "alt",
    "alt_l": "alt",
    "alt_r": "alt",
    "option": "alt",
    "key_leftalt": "alt",
    "key_rightalt": "alt",
    "lshift": "shift",
    "rshift": "shift",
    "leftshift": "shift",
    "rightshift": "shift",
    "shift_l": "shift",
    "shift_r": "shift",
    "key_leftshift": "shift",
    "key_rightshift": "shift",
    "meta": "super",
    "cmd": "super",
    "command": "super",
    "win": "super",
    "windows": "super",
    "mod4": "super",
    "super_l": "super",
    "super_r": "super",
    "key_leftmeta": "super",
    "key_rightmeta": "super",
    "del": "delete",
    "key_delete": "delete",
    "bksp": "backspace",
    "bs": "backspace",
    "key_backspace": "backspace",
    "return": "enter",
    "ret": "enter",
    "key_enter": "enter",
    "key_f4": "f4",
    "key_q": "q",
}

_ALWAYS_DANGEROUS_HOTKEYS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"ctrl", "alt", "delete"}), "System interrupt shortcut (ctrl+alt+delete)"),
    (frozenset({"ctrl", "alt", "backspace"}), "Session termination shortcut (ctrl+alt+backspace)"),
    (frozenset({"alt", "f4"}), "Force close window shortcut (alt+f4)"),
    (frozenset({"super", "shift", "q"}), "Force kill window shortcut (super+shift+q)"),
    (frozenset({"ctrl", "shift", "delete"}), "Clear browsing/permanent delete shortcut (ctrl+shift+delete)"),
)

_CHAT_SEND_HOTKEYS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"ctrl", "enter"}), "Send message/email shortcut (ctrl+enter) in chat app"),
    (frozenset({"super", "enter"}), "Send message/email shortcut (super+enter) in chat app"),
)


def _normalize_hotkey_set(keys: Sequence[str]) -> frozenset[str]:
    tokens: set[str] = set()
    for raw in keys:
        if not isinstance(raw, str):
            continue
        parts = [p.strip() for p in raw.split("+") if p.strip()] if ("+" in raw and raw.strip() != "+") else [raw.strip()]
        for part in parts:
            low = part.lower().replace("-", "_")
            if not low:
                continue
            tokens.add(_HOTKEY_CANONICAL.get(low, low))
    return frozenset(tokens)


def is_dangerous_hotkey(
    keys: Sequence[str],
    *,
    active_category: str = "general",
) -> tuple[bool, str]:
    """Flag genuinely risky keyboard shortcuts while allowing everyday safe hotkeys."""
    combo = _normalize_hotkey_set(keys)
    if not combo:
        return False, ""
    for risky_combo, reason in _ALWAYS_DANGEROUS_HOTKEYS:
        if combo == risky_combo:
            return True, reason
    if active_category.strip().lower() == "chat":
        for send_combo, reason in _CHAT_SEND_HOTKEYS:
            if combo == send_combo:
                return True, reason
    return False, ""
