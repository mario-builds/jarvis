"""Zero-cost (<15ms) local reflex router for deterministic OS/WM/browser/media commands.

Intercepts 100% safe, visually unambiguous desktop commands (and safe compound
``and``/``then`` chains) before any cloud API call, while strictly rejecting
destructive actions and any command requiring visual grounding.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from jarvis.desktop.app_context import classify_active_window
from jarvis.desktop.apps import APP_ALIASES, AppLauncher
from jarvis.desktop.safety import is_dangerous_text, validate_safe_http_url
from jarvis.protocol import (
    ActiveWindowInfo,
    CloseAppAction,
    HotkeyAction,
    InputAction,
    KeyPressAction,
    LaunchAppAction,
    ScrollAction,
    TypeTextAction,
    WaitAction,
)

# ---------------------------------------------------------------------------
# Strict safety & visual-grounding rejection patterns
# ---------------------------------------------------------------------------

# Extra reflex-only guards (generic window/app close/quit commands must not bypass AI/confirmation;
# named app closes like "close the calculator" remain allowed via CloseAppAction).
_REFLEX_EXTRA_DESTRUCTIVE_RE = re.compile(
    r"\b(?:"
    r"order|restart|terminate|"
    r"close\s+(?:the\s+|this\s+)?window|close\s+(?:the\s+|this\s+)?app|"
    r"quit|exit\s+(?:app|window|browser|terminal)"
    r")\b",
    re.IGNORECASE,
)


def _is_destructive_reflex(text: str) -> bool:
    dangerous, _ = is_dangerous_text(text)
    return dangerous or bool(_REFLEX_EXTRA_DESTRUCTIVE_RE.search(text))

_VISUAL_OR_COMPLEX_RE = re.compile(
    r"\b(?:"
    r"click|tap|double\s*click|right\s*click|middle\s*click|drag|hover|"
    r"first|second|third|fourth|fifth|that|this|those|these\s+(?:button|link|video|item|file|icon|tab)|"
    r"first\s+video|second\s+video|that\s+button|this\s+button|the\s+button|"
    r"explain|what\s+is|what's|whats|who\s+is|why\s+is|how\s+do|how\s+to|"
    r"read|summarize|describe|tell\s+me|answer|"
    r"highlight|circle|point\s+to|annotate|draw|show\s+me|"
    r"find|look\s+at|look\s+for|look\s+up|see\s+if|"
    r"write|compose|draft|reply|email|message|start\s+a\s+new\s+email|"
    r"search\s+for|search\b|google\s+for|type\b|fill\s+in|sign\s+in|log\s*in"
    r")\b",
    re.IGNORECASE,
)

# Notice: "first/second/third/..." IS valid strictly when referring to a workspace
# ("move to the third workspace"), so we check visual ordinals carefully!
_VISUAL_ORDINAL_NOUN_RE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\s+"
    r"(?!workspace\b)[a-z]+\b",
    re.IGNORECASE,
)

_STRICT_VISUAL_RE = re.compile(
    r"\b(?:"
    r"click|tap|double\s*click|right\s*click|middle\s*click|drag|hover|"
    r"that\s+button|this\s+button|the\s+button|that\s+link|this\s+link|"
    r"explain|what\s+is|what's|whats|who\s+is|why\s+is|how\s+do|how\s+to|"
    r"read|summarize|describe|tell\s+me|answer|"
    r"highlight|circle|point\s+to|annotate|draw|show\s+me|"
    r"find|look\s+at|look\s+for|look\s+up|see\s+if|"
    r"write|compose|draft|reply|email|message|start\s+a\s+new\s+email|"
    r"search\s+for|search\b|google\s+for|type\b|fill\s+in|sign\s+in|log\s*in"
    r")\b",
    re.IGNORECASE,
)

# Polite conversational fillers stripped from the start/end of a command
_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:hey\s+)?jarvis|ok(?:ay)?|alright|perfect|great|nice|thanks|thank\s+you|"
    r"please|can\s+you|could\s+you|would\s+you|will\s+you|now|just|go\s+ahead\s+and)\b[\s,.:!-]*",
    re.IGNORECASE,
)
_TRAILING_FILLER_RE = re.compile(
    r"[\s,.:!-]*(?:please|for\s+me|right\s+now|now|thanks|thank\s+you|in\s+my\s+pc|on\s+my\s+pc|on\s+my\s+computer)$",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(r"\s+(?:and\s+then|then|and)\s+|,\s*(?:and\s+|then\s+)?", re.IGNORECASE)

_NUMBER_WORDS: dict[str, int] = {
    "1": 1,
    "one": 1,
    "first": 1,
    "1st": 1,
    "2": 2,
    "two": 2,
    "second": 2,
    "2nd": 2,
    "3": 3,
    "three": 3,
    "third": 3,
    "3rd": 3,
    "4": 4,
    "four": 4,
    "fourth": 4,
    "4th": 4,
    "5": 5,
    "five": 5,
    "fifth": 5,
    "5th": 5,
    "6": 6,
    "six": 6,
    "sixth": 6,
    "6th": 6,
    "7": 7,
    "seven": 7,
    "seventh": 7,
    "7th": 7,
    "8": 8,
    "eight": 8,
    "eighth": 8,
    "8th": 8,
    "9": 9,
    "nine": 9,
    "ninth": 9,
    "9th": 9,
}

KNOWN_SITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "you tube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "git hub": "https://github.com",
    "google": "https://www.google.com",
    "reddit": "https://www.reddit.com",
    "x": "https://x.com",
    "twitter": "https://x.com",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "wikipedia": "https://www.wikipedia.org",
    "amazon": "https://www.amazon.com",
    "netflix": "https://www.netflix.com",
    "spotify": "https://open.spotify.com",
    "discord": "https://discord.com/app",
    "linkedin": "https://www.linkedin.com",
    "notion": "https://www.notion.so",
    "calendar": "https://calendar.google.com",
    "google calendar": "https://calendar.google.com",
    "drive": "https://drive.google.com",
    "google drive": "https://drive.google.com",
    "docs": "https://docs.google.com",
    "google docs": "https://docs.google.com",
    "sheets": "https://sheets.google.com",
    "maps": "https://maps.google.com",
    "google maps": "https://maps.google.com",
    "twitch": "https://www.twitch.tv",
    "hacker news": "https://news.ycombinator.com",
    "hackernews": "https://news.ycombinator.com",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
}

# Clause patterns
_NUM_TOKEN = "|".join(sorted(_NUMBER_WORDS.keys(), key=len, reverse=True))
_WS_BEFORE_RE = re.compile(
    rf"^(?:(?:switch|move|go|jump)\s+to\s+)?(?:the\s+)?(?P<num>{_NUM_TOKEN})\s+workspace$",
    re.IGNORECASE,
)
_WS_AFTER_RE = re.compile(
    rf"^(?:(?:switch|move|go|jump)\s+to\s+)?workspace\s+(?:number\s+)?(?P<num>{_NUM_TOKEN})$",
    re.IGNORECASE,
)
_OPEN_TERMINAL_RE = re.compile(
    r"^(?:open|launch|start|new)\s+(?:a\s+|new\s+)?(?:terminal|shell|console)$",
    re.IGNORECASE,
)
_OPEN_APP_RE = re.compile(
    r"^(?:open|launch|start)\s+(?:(?P<new_prefix>a\s+new|new)\s+)?(?:the\s+|my\s+|a\s+)?(?P<app>[a-z0-9][a-z0-9 ._-]{1,36}?)(?:\s+(?P<new_suffix>window))?$",
    re.IGNORECASE,
)
_CLOSE_APP_RE = re.compile(
    r"^close\s+(?:the\s+|my\s+|this\s+)?(?P<app>[a-z0-9][a-z0-9 ._-]{1,36})$",
    re.IGNORECASE,
)
_GENERIC_CLOSE_TARGETS: frozenset[str] = frozenset(
    {"window", "app", "application", "program", "everything", "all", "all windows", "it", "this", "that"}
)
_KNOWN_BROWSER_NAMES: frozenset[str] = frozenset(
    {"browser", "web browser", "internet", "chrome", "google chrome", "chromium", "firefox", "brave", "vivaldi", "edge", "zen"}
)
_FOCUS_APP_RE = re.compile(
    r"^(?:focus|switch\s+to|bring\s+up)\s+(?:the\s+)?(?P<app>[a-z0-9][a-z0-9 ._-]{1,30})$",
    re.IGNORECASE,
)
_NAVIGATE_RE = re.compile(
    r"^(?:open|go\s+to|navigate\s+to|visit|browse\s+to|load)\s+(?P<target>.+?)"
    r"(?:\s+(?:in\s+(?:a\s+|the\s+)?(?P<in_new_tab>new\s+tab)|in\s+(?:the\s+|my\s+)?browser))?$",
    re.IGNORECASE,
)
_SCROLL_RE = re.compile(
    r"^scroll\s+(?P<dir>down|up)(?:\s+(?P<amt>a\s+lot|much\s+more|more|further|a\s+bit|a\s+little|slightly))?$",
    re.IGNORECASE,
)

_POPUP_DISMISS_RE = re.compile(
    r"^(?:"
    r"(?:close|dismiss|hide|clear|shut|get\s+rid\s+of)\s+(?:the\s+|this\s+|that\s+|my\s+)?"
    r"(?:pop[\s-]?up|dialog|dialogue|modal|banner|overlay|prompt|cookie\s+(?:banner|popup|pop-up|notice)|alert|notification|box)"
    r"(?:\s+(?:box|window|message|notice))?"
    r"|"
    r"dismiss\s+(?:that|this|it)"
    r")$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Spoken math parser for Calculator reflex
# ---------------------------------------------------------------------------

_MATH_LEAD_RE = re.compile(
    r"^(?:calculate|compute|evaluate|solve|what\s+is|what's|whats|how\s+much\s+is)\s+",
    re.IGNORECASE,
)

_SAFE_MATH_EXPR_RE = re.compile(r"^[0-9.+\-*/()%^ ]+$")
_HAS_MATH_OPERATOR_RE = re.compile(r"[+\-*/%^]")
_HAS_DIGIT_RE = re.compile(r"\d")

_MATH_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_MATH_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_MATH_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1000,
}

_MATH_MULTIWORD_OPS: tuple[tuple[str, str], ...] = (
    ("multiplied by", " * "),
    ("divided by", " / "),
    ("to the power of", " ^ "),
    ("open parenthesis", " ( "),
    ("close parenthesis", " ) "),
    ("open paren", " ( "),
    ("close paren", " ) "),
    ("percent of", " % * "),
)

_MATH_SINGLE_OPS: dict[str, str] = {
    "plus": "+",
    "add": "+",
    "minus": "-",
    "subtract": "-",
    "times": "*",
    "multiply": "*",
    "x": "*",
    "×": "*",
    "over": "/",
    "divide": "/",
    "÷": "/",
    "percent": "%",
    "squared": "^2",
    "cubed": "^3",
    "mod": "%",
    "modulo": "%",
}

_BROWSER_SEARCH_RE = re.compile(
    r"^(?:search(?:\s+for)?|google(?:\s+for)?)\s+(?P<query>.+)$",
    re.IGNORECASE,
)

_CONTEXT_VISUAL_BLOCK_RE = re.compile(
    r"\b(?:click|tap|double\s*click|right\s*click|drag|hover|first\s+video|"
    r"that\s+button|this\s+button|highlight|explain|circle|point\s+to)\b",
    re.IGNORECASE,
)

_TYPE_TEXT_PREFIX_RE = re.compile(r"^type\s+(?P<payload>.+)$", re.IGNORECASE)


def _consume_number_words(tokens: list[str], start: int) -> tuple[str, int] | None:
    """Parse consecutive English number words (including 'point') starting at ``start``."""
    idx = start
    n = len(tokens)
    total = 0
    current = 0
    consumed_int = False

    while idx < n:
        w = tokens[idx]
        if w in _MATH_UNITS:
            current += _MATH_UNITS[w]
            consumed_int = True
            idx += 1
        elif w in _MATH_TENS:
            current += _MATH_TENS[w]
            consumed_int = True
            idx += 1
        elif w == "hundred" and consumed_int:
            current = (current or 1) * 100
            idx += 1
        elif w == "thousand" and consumed_int:
            total += (current or 1) * 1000
            current = 0
            idx += 1
        elif w == "and" and consumed_int and idx + 1 < n and (
            tokens[idx + 1] in _MATH_UNITS or tokens[idx + 1] in _MATH_TENS
        ):
            idx += 1
        else:
            break

    if not consumed_int:
        return None

    number_str = str(total + current)
    if idx < n and tokens[idx] == "point":
        dec_idx = idx + 1
        dec_digits: list[str] = []
        while dec_idx < n:
            dw = tokens[dec_idx]
            if dw in _MATH_UNITS and _MATH_UNITS[dw] <= 9:
                dec_digits.append(str(_MATH_UNITS[dw]))
                dec_idx += 1
            elif dw.isdigit():
                dec_digits.append(dw)
                dec_idx += 1
            else:
                break
        if dec_digits:
            number_str = f"{number_str}.{''.join(dec_digits)}"
            idx = dec_idx

    return number_str, idx


def spoken_math_to_expression(text: str) -> tuple[str, bool] | None:
    """Convert spoken math into ``(expression, is_continuation)`` for Calculator entry.

    Strictly returns clean math expressions matching ``^[0-9.+-*/()%^ ]+$`` or ``None``
    if the input contains non-math words, destructive terms, or lacks an operator.
    """
    raw = " ".join(text.strip().split())
    if not raw or _is_destructive_reflex(raw):
        return None

    cleaned = _strip_fillers(raw)
    if not cleaned:
        return None
    cleaned = _MATH_LEAD_RE.sub("", cleaned).strip(" \t\r\n.,!?")
    cleaned = re.sub(r"\s+equals$", "", cleaned, flags=re.IGNORECASE).strip(" \t\r\n.,!?")
    if not cleaned:
        return None

    # Normalize hyphens between tens and units ("twenty-five" -> "twenty five")
    work = re.sub(
        r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-(one|two|three|four|five|six|seven|eight|nine)\b",
        r"\1 \2",
        cleaned.lower(),
    )

    for phrase, repl in _MATH_MULTIWORD_OPS:
        work = re.sub(rf"\b{re.escape(phrase)}\b", repl, work)

    # Space around symbolic operators so mixed inputs like "45*12" or "+50" tokenize cleanly
    work = re.sub(r"([+\-*/()%^×÷])", r" \1 ", work)
    tokens = [t for t in work.split() if t]
    if not tokens:
        return None

    out_tokens: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("+", "-", "*", "/", "(", ")", "%", "^"):
            out_tokens.append(tok)
            idx += 1
            continue
        if tok in _MATH_SINGLE_OPS:
            out_tokens.append(_MATH_SINGLE_OPS[tok])
            idx += 1
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            # Handle "12 point 5"
            if idx + 2 < len(tokens) and tokens[idx + 1] == "point" and "." not in tok:
                dec_parts: list[str] = []
                dec_idx = idx + 2
                while dec_idx < len(tokens):
                    dw = tokens[dec_idx]
                    if dw in _MATH_UNITS and _MATH_UNITS[dw] <= 9:
                        dec_parts.append(str(_MATH_UNITS[dw]))
                        dec_idx += 1
                    elif dw.isdigit():
                        dec_parts.append(dw)
                        dec_idx += 1
                    else:
                        break
                if dec_parts:
                    out_tokens.append(f"{tok}.{''.join(dec_parts)}")
                    idx = dec_idx
                    continue
            out_tokens.append(tok)
            idx += 1
            continue
        parsed_num = _consume_number_words(tokens, idx)
        if parsed_num is not None:
            num_str, next_idx = parsed_num
            out_tokens.append(num_str)
            idx = next_idx
            continue
        # Any unrecognized English word -> NOT pure math!
        return None

    if not out_tokens:
        return None

    is_continuation = out_tokens[0] in ("+", "-", "*", "/", "%", "^", "^2", "^3")
    expr = "".join(out_tokens)

    if not _SAFE_MATH_EXPR_RE.fullmatch(expr):
        return None
    if not _HAS_DIGIT_RE.search(expr) or not _HAS_MATH_OPERATOR_RE.search(expr):
        return None
    return expr, is_continuation


def is_popup_dismiss_request(text: str) -> bool:
    """Return True when ``text`` asks to close/dismiss a popup, modal, dialog, or banner.

    Explicitly ignores destructive requests and non-popup close commands like
    ``"close tab"`` or ``"close window"``.
    """
    raw = " ".join(text.strip().split())
    if not raw or _is_destructive_reflex(raw):
        return False
    cleaned = _strip_fillers(raw)
    if not cleaned:
        return False
    return bool(_POPUP_DISMISS_RE.match(cleaned))


@dataclass(frozen=True)
class ReflexMatch:
    """Result of a local reflex fast-path match (ready for direct execution)."""

    actions: list[InputAction]
    summary: str
    matched_rules: list[str]
    focus_address: str | None = None
    navigate_url: str | None = None
    navigate_new_tab: bool = False
    app_launches: list[str] = field(default_factory=list)


def _strip_fillers(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    cleaned = cleaned.strip(" \t\r\n.,!?")
    for _ in range(5):
        updated = _LEADING_FILLER_RE.sub("", cleaned).strip(" \t\r\n.,!?")
        updated = _TRAILING_FILLER_RE.sub("", updated).strip(" \t\r\n.,!?")
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def _resolve_url_target(raw_target: str) -> str | None:
    cleaned = raw_target.strip().strip("\"'")
    cleaned = re.sub(r"^(?:the\s+)?(?:website|site)\s+", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in KNOWN_SITES:
        return validate_safe_http_url(KNOWN_SITES[low])
    return validate_safe_http_url(cleaned)


def _match_open_app(
    app_query: str,
    open_apps: Sequence[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    if not open_apps:
        return None
    q = app_query.strip().lower()
    if not q:
        return None
    # Prefer exact window_class match, then substring match on class/title
    for app in open_apps:
        cls = str(app.get("window_class") or app.get("class") or "").lower()
        if cls == q:
            return app
    for app in open_apps:
        cls = str(app.get("window_class") or app.get("class") or "").lower()
        title = str(app.get("title") or "").lower()
        if q in cls or q in title:
            return app
    return None


class LocalReflexRouter:
    """Fast (<15ms, $0) deterministic command matcher for safe OS/browser/media reflexes."""

    def __init__(
        self,
        *,
        max_clauses: int = 4,
        app_launcher: AppLauncher | None = None,
    ) -> None:
        self._max_clauses = max(1, int(max_clauses))
        self._app_launcher: AppLauncher | None = app_launcher

    def _get_app_launcher(self, override: AppLauncher | None) -> AppLauncher:
        if override is not None:
            return override
        if self._app_launcher is None:
            self._app_launcher = AppLauncher()
        return self._app_launcher

    def _is_unsafe_or_visual(self, text: str) -> bool:
        if _is_destructive_reflex(text):
            return True
        if _STRICT_VISUAL_RE.search(text):
            return True
        if _VISUAL_ORDINAL_NOUN_RE.search(text):
            return True
        return False

    def _match_context_reflex(
        self,
        raw: str,
        active_window: ActiveWindowInfo,
    ) -> ReflexMatch | None:
        """Match single-clause app-specific reflexes based on the focused window."""
        ctx = classify_active_window(active_window)
        cleaned = _strip_fillers(raw)
        if not cleaned:
            return None
        low = cleaned.lower()

        # 1. Calculator active: clear or spoken math expression
        if ctx.category == "calculator":
            if low in ("clear", "clear calculator", "clear it", "clear all", "reset", "ac"):
                return ReflexMatch(
                    actions=[
                        KeyPressAction(key="escape", reason="Clear calculator"),
                        HotkeyAction(keys=["ctrl", "a"], reason="Select calculator input"),
                        KeyPressAction(key="backspace", reason="Delete calculator input"),
                    ],
                    summary="Cleared calculator",
                    matched_rules=["calculator_clear"],
                )
            if not _CONTEXT_VISUAL_BLOCK_RE.search(raw):
                math_res = spoken_math_to_expression(raw)
                if math_res is not None:
                    expr, is_continuation = math_res
                    return ReflexMatch(
                        actions=[
                            TypeTextAction(
                                text=expr,
                                press_enter=True,
                                clear_before=not is_continuation,
                                reason=f"Calculate {expr}",
                            )
                        ],
                        summary=f"Calculated {expr}",
                        matched_rules=["calculator_math"],
                    )

        # 2. Browser active: pure single-clause "search [for] <query>" / "google <query>"
        if ctx.category == "browser":
            if (
                not _CONTEXT_VISUAL_BLOCK_RE.search(raw)
                and not _CLAUSE_SPLIT_RE.search(cleaned)
            ):
                m_search = _BROWSER_SEARCH_RE.match(cleaned)
                if m_search:
                    query = m_search.group("query").strip(" \t\r\n.,!?")
                    if query:
                        return ReflexMatch(
                            actions=[
                                HotkeyAction(keys=["ctrl", "l"], reason="Focus browser address bar"),
                                WaitAction(duration_ms=80, reason="Wait for address bar focus"),
                                TypeTextAction(
                                    text=query,
                                    clear_before=True,
                                    press_enter=True,
                                    reason=f"Search {query}",
                                ),
                            ],
                            summary=f"Searched for {query}",
                            matched_rules=["browser_search"],
                        )

        # 3. Editor / Terminal / Chat active: explicit "type <text>" (strictly non-destructive)
        if ctx.category in ("editor", "terminal", "chat"):
            lead_stripped = raw
            for _ in range(5):
                nxt = _LEADING_FILLER_RE.sub("", lead_stripped).strip()
                if nxt == lead_stripped:
                    break
                lead_stripped = nxt
            m_type = _TYPE_TEXT_PREFIX_RE.match(lead_stripped)
            if m_type and not _CONTEXT_VISUAL_BLOCK_RE.search(raw):
                payload = m_type.group("payload").strip()
                if payload and not is_dangerous_text(payload)[0]:
                    return ReflexMatch(
                        actions=[
                            TypeTextAction(
                                text=payload,
                                press_enter=False,
                                reason=f"Type text in {ctx.category}",
                            )
                        ],
                        summary=f"Typed in {ctx.category}",
                        matched_rules=[f"{ctx.category}_type_text"],
                    )

        return None

    def match(
        self,
        text: str,
        *,
        open_apps: Sequence[dict[str, Any]] | None = None,
        app_launcher: AppLauncher | None = None,
        active_window: ActiveWindowInfo | None = None,
    ) -> ReflexMatch | None:
        """Return a ``ReflexMatch`` if EVERY clause is a 100% safe local reflex, else ``None``."""
        raw = " ".join(text.strip().split())
        if not raw:
            return None

        # Always reject destructive commands globally before any reflex (including app-specific).
        if _is_destructive_reflex(raw):
            return None

        # Check fast context-aware reflexes when focused window info is supplied.
        if active_window is not None:
            ctx_match = self._match_context_reflex(raw, active_window)
            if ctx_match is not None:
                return ctx_match

        # Reject immediately if ANY visual-grounding cue appears anywhere for general reflexes.
        if self._is_unsafe_or_visual(raw):
            return None

        cleaned = _strip_fillers(raw)
        if not cleaned:
            return None

        # Split safe compound chains ("and", "then", "and then", comma)
        clauses = [_strip_fillers(part) for part in _CLAUSE_SPLIT_RE.split(cleaned)]
        clauses = [c for c in clauses if c]
        if not clauses or len(clauses) > self._max_clauses:
            return None

        actions: list[InputAction] = []
        rules: list[str] = []
        summaries: list[str] = []
        app_launches: list[str] = []
        focus_address: str | None = None
        navigate_url: str | None = None
        navigate_new_tab: bool = False
        just_opened_new_tab: bool = False

        for idx, clause in enumerate(clauses):
            clause_result = self._match_clause(
                clause,
                just_opened_new_tab=just_opened_new_tab,
                open_apps=open_apps,
                app_launcher=app_launcher,
            )
            if clause_result is None:
                # All-or-nothing: if ANY clause needs AI reasoning/vision, hand whole task to AI.
                return None

            c_actions, c_rule, c_summary, c_meta = clause_result

            # Fuse compound "open [the] browser" + "navigate to / go to <url>" into a single
            # direct LaunchAppAction(browser, url=...) with zero Ctrl+L timing race!
            if (
                c_rule == "browser_navigate"
                and c_meta.get("navigate_url")
                and actions
                and isinstance(actions[-1], LaunchAppAction)
                and not actions[-1].url
                and actions[-1].app_name.strip().lower() in _KNOWN_BROWSER_NAMES
            ):
                prev_launch = actions[-1]
                fused_url = str(c_meta["navigate_url"])
                actions[-1] = LaunchAppAction(
                    app_name=prev_launch.app_name,
                    new_window=prev_launch.new_window,
                    url=fused_url,
                    reason=f"Open {prev_launch.app_name} to {fused_url}",
                )
                rules.append(c_rule)
                summaries.append(c_summary)
                navigate_url = fused_url
                navigate_new_tab = bool(c_meta.get("navigate_new_tab"))
                just_opened_new_tab = False
                continue

            if idx > 0 and actions and c_actions:
                # Independent IPC actions (CloseAppAction -> LaunchAppAction) need no wait;
                # keep a brief settle wait between chained keyboard/hotkey actions.
                is_ipc_pair = isinstance(actions[-1], CloseAppAction) and isinstance(
                    c_actions[0], LaunchAppAction
                )
                if (
                    not is_ipc_pair
                    and not isinstance(actions[-1], WaitAction)
                    and not isinstance(c_actions[0], WaitAction)
                ):
                    actions.append(WaitAction(duration_ms=120, reason="Wait between chained reflex actions"))

            actions.extend(c_actions)
            rules.append(c_rule)
            summaries.append(c_summary)

            if c_meta.get("focus_address"):
                focus_address = str(c_meta["focus_address"])
            if c_meta.get("navigate_url"):
                navigate_url = str(c_meta["navigate_url"])
                navigate_new_tab = bool(c_meta.get("navigate_new_tab"))
            if c_meta.get("app_launch"):
                app_launches.append(str(c_meta["app_launch"]))
            just_opened_new_tab = c_rule == "browser_new_tab"

        if not actions and focus_address is None:
            return None

        return ReflexMatch(
            actions=actions,
            summary="; ".join(summaries),
            matched_rules=rules,
            focus_address=focus_address,
            navigate_url=navigate_url,
            navigate_new_tab=navigate_new_tab,
            app_launches=app_launches,
        )

    def _match_clause(
        self,
        clause: str,
        *,
        just_opened_new_tab: bool,
        open_apps: Sequence[dict[str, Any]] | None,
        app_launcher: AppLauncher | None = None,
    ) -> tuple[list[InputAction], str, str, dict[str, Any]] | None:
        low = clause.lower().strip()
        meta: dict[str, Any] = {}

        # 1. Workspaces (1..9)
        m = _WS_BEFORE_RE.match(low) or _WS_AFTER_RE.match(low)
        if m:
            num = _NUMBER_WORDS[m.group("num").lower()]
            return (
                [HotkeyAction(keys=["super", str(num)], reason=f"Switch to workspace {num}")],
                f"workspace_{num}",
                f"Switched to workspace {num}",
                meta,
            )

        # 2. Terminal launch
        if _OPEN_TERMINAL_RE.match(low):
            return (
                [HotkeyAction(keys=["super", "return"], reason="Open terminal")],
                "open_terminal",
                "Opened terminal",
                meta,
            )

        # 3. Browser tabs & history
        if low in ("new tab", "open new tab", "open a new tab"):
            return (
                [HotkeyAction(keys=["ctrl", "t"], reason="Open new browser tab")],
                "browser_new_tab",
                "Opened new tab",
                meta,
            )
        if low in ("close tab", "close this tab", "close the tab", "close current tab"):
            return (
                [HotkeyAction(keys=["ctrl", "w"], reason="Close current tab")],
                "browser_close_tab",
                "Closed tab",
                meta,
            )
        if low in (
            "reopen tab",
            "reopen last tab",
            "reopen closed tab",
            "reopen the last tab",
            "reopen the closed tab",
            "undo close tab",
        ):
            return (
                [HotkeyAction(keys=["ctrl", "shift", "t"], reason="Reopen closed tab")],
                "browser_reopen_tab",
                "Reopened closed tab",
                meta,
            )
        if low in ("next tab", "switch to next tab", "go to next tab"):
            return (
                [HotkeyAction(keys=["ctrl", "tab"], reason="Switch to next tab")],
                "browser_next_tab",
                "Switched to next tab",
                meta,
            )
        if low in (
            "previous tab",
            "prev tab",
            "last tab",
            "switch to previous tab",
            "go to previous tab",
        ):
            return (
                [HotkeyAction(keys=["ctrl", "shift", "tab"], reason="Switch to previous tab")],
                "browser_prev_tab",
                "Switched to previous tab",
                meta,
            )
        if low in ("go back", "navigate back", "browser back", "back a page"):
            return (
                [HotkeyAction(keys=["alt", "left"], reason="Navigate back")],
                "browser_back",
                "Navigated back",
                meta,
            )
        if low in ("go forward", "navigate forward", "browser forward", "forward a page"):
            return (
                [HotkeyAction(keys=["alt", "right"], reason="Navigate forward")],
                "browser_forward",
                "Navigated forward",
                meta,
            )
        if low in ("refresh", "reload", "refresh page", "reload page", "refresh the page", "reload the page"):
            return (
                [HotkeyAction(keys=["ctrl", "r"], reason="Reload page")],
                "browser_reload",
                "Reloaded page",
                meta,
            )

        # 4. Browser URL / known site navigation
        m_nav = _NAVIGATE_RE.match(clause)
        if m_nav:
            url = _resolve_url_target(m_nav.group("target"))
            if url is not None:
                in_new_tab = bool(m_nav.group("in_new_tab"))
                meta["navigate_url"] = url
                meta["navigate_new_tab"] = in_new_tab or just_opened_new_tab
                nav_actions: list[InputAction] = []
                if in_new_tab:
                    nav_actions.append(HotkeyAction(keys=["ctrl", "t"], reason="Open new browser tab"))
                    nav_actions.append(WaitAction(duration_ms=120, reason="Wait for new tab address bar"))
                    nav_actions.append(
                        TypeTextAction(text=url, press_enter=True, reason=f"Navigate to {url}")
                    )
                elif just_opened_new_tab:
                    nav_actions.append(
                        TypeTextAction(text=url, press_enter=True, reason=f"Navigate to {url}")
                    )
                else:
                    nav_actions.append(HotkeyAction(keys=["ctrl", "l"], reason="Focus browser address bar"))
                    nav_actions.append(WaitAction(duration_ms=80, reason="Wait for address bar focus"))
                    nav_actions.append(
                        TypeTextAction(
                            text=url,
                            clear_before=True,
                            press_enter=True,
                            reason=f"Navigate to {url}",
                        )
                    )
                return (nav_actions, "browser_navigate", f"Navigated to {url}", meta)

        # 5. Scrolling & paging
        m_scroll = _SCROLL_RE.match(low)
        if m_scroll:
            direction = m_scroll.group("dir").lower()
            amt_raw = (m_scroll.group("amt") or "").lower()
            if amt_raw in ("a lot", "much more", "more", "further"):
                mag = 10
            elif amt_raw in ("a bit", "a little", "slightly"):
                mag = 2
            else:
                mag = 5
            delta_y = mag if direction == "down" else -mag
            return (
                [ScrollAction(x=500, y=500, delta_y=delta_y, reason=f"Scroll {direction}")],
                f"scroll_{direction}",
                f"Scrolled {direction}",
                meta,
            )
        if low in ("page down", "pagedown"):
            return (
                [KeyPressAction(key="pagedown", reason="Page down")],
                "page_down",
                "Paged down",
                meta,
            )
        if low in ("page up", "pageup"):
            return (
                [KeyPressAction(key="pageup", reason="Page up")],
                "page_up",
                "Paged up",
                meta,
            )

        # 6. Clipboard & editing shortcuts
        if low in ("copy", "copy that", "copy this", "copy selection"):
            return ([HotkeyAction(keys=["ctrl", "c"], reason="Copy")], "edit_copy", "Copied", meta)
        if low in ("paste", "paste that", "paste this", "paste it"):
            return ([HotkeyAction(keys=["ctrl", "v"], reason="Paste")], "edit_paste", "Pasted", meta)
        if low in ("undo", "undo that"):
            return ([HotkeyAction(keys=["ctrl", "z"], reason="Undo")], "edit_undo", "Undid action", meta)
        if low in ("redo", "redo that"):
            return (
                [HotkeyAction(keys=["ctrl", "shift", "z"], reason="Redo")],
                "edit_redo",
                "Redid action",
                meta,
            )
        if low in ("select all", "select everything"):
            return (
                [HotkeyAction(keys=["ctrl", "a"], reason="Select all")],
                "edit_select_all",
                "Selected all",
                meta,
            )
        if low in ("press enter", "hit enter", "enter"):
            return (
                [KeyPressAction(key="enter", reason="Press Enter")],
                "key_enter",
                "Pressed Enter",
                meta,
            )
        if low in ("press escape", "hit escape", "press esc", "hit esc"):
            return (
                [KeyPressAction(key="escape", reason="Press Escape")],
                "key_escape",
                "Pressed Escape",
                meta,
            )

        # 7. Media & volume keys (XF86Audio*)
        if low in ("volume up", "turn volume up", "turn the volume up", "louder", "increase volume"):
            return (
                [KeyPressAction(key="XF86AudioRaiseVolume", reason="Volume up")],
                "media_volume_up",
                "Increased volume",
                meta,
            )
        if low in ("volume down", "turn volume down", "turn the volume down", "quieter", "decrease volume", "lower volume"):
            return (
                [KeyPressAction(key="XF86AudioLowerVolume", reason="Volume down")],
                "media_volume_down",
                "Decreased volume",
                meta,
            )
        if low in ("mute", "unmute", "toggle mute", "mute audio", "mute volume"):
            return (
                [KeyPressAction(key="XF86AudioMute", reason="Toggle mute")],
                "media_mute",
                "Toggled mute",
                meta,
            )
        if low in (
            "play",
            "pause",
            "play pause",
            "play/pause",
            "play or pause",
            "pause music",
            "play music",
            "pause video",
            "play video",
            "resume music",
            "resume video",
        ):
            return (
                [KeyPressAction(key="XF86AudioPlay", reason="Play/Pause media")],
                "media_play_pause",
                "Toggled play/pause",
                meta,
            )
        if low in ("next track", "next song", "skip track", "skip song"):
            return (
                [KeyPressAction(key="XF86AudioNext", reason="Next track")],
                "media_next",
                "Skipped to next track",
                meta,
            )
        if low in ("previous track", "prev track", "previous song", "prev song"):
            return (
                [KeyPressAction(key="XF86AudioPrev", reason="Previous track")],
                "media_prev",
                "Went to previous track",
                meta,
            )

        # 8. Window management
        if low in ("fullscreen", "full screen", "toggle fullscreen", "toggle full screen", "exit fullscreen"):
            return (
                [KeyPressAction(key="f11", reason="Toggle fullscreen")],
                "window_fullscreen",
                "Toggled fullscreen",
                meta,
            )
        if low in ("toggle floating", "float window", "float this window", "make window float", "toggle float"):
            return (
                [HotkeyAction(keys=["super", "v"], reason="Toggle floating window")],
                "window_toggle_floating",
                "Toggled floating",
                meta,
            )

        # 9. Desktop application launch ("open [the] browser", "open chrome", "open spotify", ...)
        m_open_app = _OPEN_APP_RE.match(low)
        if m_open_app:
            app_query = m_open_app.group("app").strip()
            new_win = bool(m_open_app.group("new_prefix") or m_open_app.group("new_suffix"))
            launcher = self._get_app_launcher(app_launcher)
            entry = launcher.find_app(app_query)
            if entry is not None:
                meta["app_launch"] = app_query
                return (
                    [
                        LaunchAppAction(
                            app_name=app_query,
                            new_window=new_win,
                            reason=f"Open {entry.name}",
                        )
                    ],
                    f"open_app_{entry.desktop_id.lower()}",
                    f"Opened {entry.name}",
                    meta,
                )

        # 9b. Safe named-app close ("close [the] calculator", "close chrome", "close terminal", ...)
        m_close_app = _CLOSE_APP_RE.match(low)
        if m_close_app:
            app_query = m_close_app.group("app").strip()
            if app_query and app_query not in _GENERIC_CLOSE_TARGETS:
                launcher = self._get_app_launcher(app_launcher)
                entry = launcher.find_app(app_query)
                if entry is not None or app_query in APP_ALIASES or app_query in _KNOWN_BROWSER_NAMES:
                    label = entry.name if entry is not None else app_query
                    slug = (entry.desktop_id if entry is not None else app_query).lower().replace(" ", "_")
                    return (
                        [CloseAppAction(app_name=app_query, reason=f"Close {label}")],
                        f"close_app_{slug}",
                        f"Closed {label}",
                        meta,
                    )

        # 10. Focus running app (only when live open_apps matches an active client)
        m_focus = _FOCUS_APP_RE.match(low)
        if m_focus:
            matched_app = _match_open_app(m_focus.group("app"), open_apps)
            if matched_app is not None and matched_app.get("address"):
                addr = str(matched_app["address"])
                label = str(matched_app.get("window_class") or matched_app.get("title") or m_focus.group("app"))
                meta["focus_address"] = addr
                return ([], "focus_app", f"Focused {label}", meta)

        return None
