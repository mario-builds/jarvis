#!/usr/bin/env python3
"""Standalone GTK4 + gtk4-layer-shell transparent click-through overlay.

Executed under system Python (e.g. ``/usr/bin/python3``) so it uses system GI
bindings (GTK 4, GDK 4, GLib, Pango, PangoCairo, cairo, Gtk4LayerShell) without
depending on any virtualenv packages.

IPC protocol (newline-delimited JSON):
- Host -> Overlay on ``stdin`` (``OverlayCommand`` wire schema)
- Overlay -> Host on ``stdout`` (``OverlayEvent`` wire schema, flushed per line)

Use ``--check`` to validate GI/Gtk4LayerShell imports and the command parser
headlessly without opening a Wayland display.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import math
import signal
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Pure-stdlib constants, state styling, and protocol validation
# ---------------------------------------------------------------------------

VALID_STATES = frozenset(
    {
        "idle",
        "standby",
        "listening",
        "thinking",
        "acting",
        "paused",
        "confirming",
        "error",
    }
)

VALID_ANNOTATION_KINDS = frozenset(
    {"text_callout", "box", "circle", "arrow", "cursor_ring"}
)

VALID_COMMAND_TYPES = frozenset(
    {
        "set_state",
        "set_transcript",
        "add_annotation",
        "clear_annotations",
        "show_confirm",
        "hide_confirm",
        "quit",
    }
)

STATE_DEFAULT_COLORS: dict[str, str] = {
    "idle": "#64748B",
    "standby": "#475569",
    "listening": "#38BDF8",
    "thinking": "#A855F7",
    "acting": "#22C55E",
    "paused": "#F59E0B",
    "confirming": "#FB7185",
    "error": "#EF4444",
}

STATE_LABELS: dict[str, str] = {
    "idle": "IDLE",
    "standby": "STANDBY",
    "listening": "LISTENING",
    "thinking": "THINKING",
    "acting": "ACTING",
    "paused": "PAUSED",
    "confirming": "CONFIRM",
    "error": "ERROR",
}

STATE_PULSE_SPEED: dict[str, float] = {
    "idle": 1.0,
    "standby": 0.0,
    "listening": 2.4,
    "thinking": 3.8,
    "acting": 4.6,
    "paused": 1.3,
    "confirming": 5.4,
    "error": 6.0,
}

# (primary_hex, secondary_hex, highlight_hex, halo_hex, spin_speed, ring_alpha)
ORB_STATE_STYLES: dict[str, tuple[str, str, str, str, float, float]] = {
    "idle": ("#64748B", "#475569", "#CBD5E1", "#64748B", 0.4, 0.0),
    "standby": ("#475569", "#334155", "#94A3B8", "#475569", 0.0, 0.0),
    "listening": ("#38BDF8", "#0284C7", "#E0F2FE", "#38BDF8", 1.35, 0.28),
    "thinking": ("#A855F7", "#6366F1", "#F3E8FF", "#8B5CF6", 3.4, 0.68),
    "acting": ("#22C55E", "#14B8A6", "#DCFCE7", "#10B981", 2.6, 0.48),
    "paused": ("#F59E0B", "#D97706", "#FEF3C7", "#F59E0B", 0.55, 0.16),
    "confirming": ("#FB7185", "#EF4444", "#FFE4E6", "#FB7185", 2.3, 0.56),
    "error": ("#EF4444", "#B91C1C", "#FEE2E2", "#EF4444", 2.8, 0.52),
}

ORB_CANVAS_SIZE = 120
ORB_CORE_RADIUS = 29.0  # ~58px core diameter
ORB_HALO_RADIUS = 58.0  # ~116px luminous outer halo
ORB_HIT_INSET = 20      # tight ~80x80 clickable zone over the orb core
ORB_PULSE_DURATION_S = 0.55

NO_GLOW_STATES = frozenset({"idle", "standby"})


def format_wake_phrase(phrase: str) -> str:
    """Format a wake phrase for display (e.g. ``'hey jarvis'`` -> ``'Hey Jarvis'``)."""
    cleaned = " ".join(str(phrase or "").strip().split())
    if not cleaned:
        return "Hey Jarvis"
    if cleaned == cleaned.lower():
        return cleaned.title()
    return cleaned


def parse_hex_color(
    color: str,
    fallback: tuple[float, float, float] = (0.22, 0.74, 0.97),
) -> tuple[float, float, float]:
    """Parse ``#RGB``, ``#RRGGBB``, or ``#RRGGBBAA`` into normalized RGB floats."""
    if not isinstance(color, str):
        return fallback
    raw = color.strip().lstrip("#")
    try:
        if len(raw) == 3:
            r = int(raw[0] * 2, 16) / 255.0
            g = int(raw[1] * 2, 16) / 255.0
            b = int(raw[2] * 2, 16) / 255.0
            return (r, g, b)
        if len(raw) in (6, 8):
            r = int(raw[0:2], 16) / 255.0
            g = int(raw[2:4], 16) / 255.0
            b = int(raw[4:6], 16) / 255.0
            return (r, g, b)
    except ValueError:
        return fallback
    return fallback


def norm_to_px(coord: float, dimension: float) -> float:
    """Map normalized ``0..1000`` coordinate onto monitor pixels."""
    clamped = max(0.0, min(1000.0, float(coord)))
    return (clamped / 1000.0) * float(dimension)


def _clamp_int(value: Any, lo: int, hi: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Field '{field_name}' must be an integer")
    iv = int(value)
    if iv < lo or iv > hi:
        raise ValueError(f"Field '{field_name}' out of range [{lo}, {hi}]: {iv}")
    return iv


def _optional_clamp_int(
    value: Any, lo: int, hi: int, field_name: str
) -> int | None:
    if value is None:
        return None
    return _clamp_int(value, lo, hi, field_name)


def parse_command_dict(data: Any) -> dict[str, Any]:
    """Validate and normalize a decoded JSON ``OverlayCommand`` dict."""
    if not isinstance(data, dict):
        raise ValueError("Command payload must be a JSON object")
    cmd_type = data.get("type")
    if cmd_type not in VALID_COMMAND_TYPES:
        raise ValueError(f"Unknown overlay command type: {cmd_type!r}")

    if cmd_type == "set_state":
        state = str(data.get("state", "idle"))
        if state not in VALID_STATES:
            raise ValueError(f"Invalid assistant state: {state!r}")
        glow_color = str(
            data.get("glow_color") or STATE_DEFAULT_COLORS.get(state, "#38BDF8")
        )
        raw_intensity = data.get("glow_intensity", 0.7)
        if isinstance(raw_intensity, bool) or not isinstance(
            raw_intensity, (int, float)
        ):
            raise ValueError("Field 'glow_intensity' must be a number")
        intensity = max(0.0, min(1.0, float(raw_intensity)))
        raw_audio = data.get("audio_level")
        audio_level: float | None = None
        if raw_audio is not None:
            if isinstance(raw_audio, bool) or not isinstance(
                raw_audio, (int, float)
            ):
                raise ValueError("Field 'audio_level' must be a number")
            audio_level = max(0.0, min(1.0, float(raw_audio)))
        status_text = str(data.get("status_text", "") or "")
        return {
            "type": "set_state",
            "state": state,
            "glow_color": glow_color,
            "glow_intensity": intensity,
            "audio_level": audio_level,
            "status_text": status_text,
        }

    if cmd_type == "set_transcript":
        return {
            "type": "set_transcript",
            "text": str(data.get("text", "") or ""),
            "is_final": bool(data.get("is_final", False)),
            "assistant_status": str(data.get("assistant_status", "") or ""),
        }

    if cmd_type == "add_annotation":
        ann_id = data.get("id")
        if not isinstance(ann_id, str) or not ann_id:
            raise ValueError("Field 'id' must be a non-empty string")
        kind = str(data.get("kind", ""))
        if kind not in VALID_ANNOTATION_KINDS:
            raise ValueError(f"Invalid annotation kind: {kind!r}")
        x = _clamp_int(data.get("x"), 0, 1000, "x")
        y = _clamp_int(data.get("y"), 0, 1000, "y")
        width = _optional_clamp_int(data.get("width"), 0, 1000, "width")
        height = _optional_clamp_int(data.get("height"), 0, 1000, "height")
        x2 = _optional_clamp_int(data.get("x2"), 0, 1000, "x2")
        y2 = _optional_clamp_int(data.get("y2"), 0, 1000, "y2")
        radius = _optional_clamp_int(data.get("radius"), 0, 1000, "radius")
        raw_ttl = data.get("ttl_ms", 5000)
        if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, (int, float)):
            raise ValueError("Field 'ttl_ms' must be an integer")
        ttl_ms = max(0, int(raw_ttl))
        return {
            "type": "add_annotation",
            "id": ann_id,
            "kind": kind,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "x2": x2,
            "y2": y2,
            "radius": radius,
            "label": str(data.get("label", "") or ""),
            "text": str(data.get("text", "") or ""),
            "color": str(data.get("color") or "#38BDF8"),
            "ttl_ms": ttl_ms,
        }

    if cmd_type == "clear_annotations":
        ids = data.get("ids")
        if ids is not None:
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                raise ValueError("Field 'ids' must be a list of strings or null")
        return {"type": "clear_annotations", "ids": ids}

    if cmd_type == "show_confirm":
        action_id = data.get("action_id")
        summary = data.get("summary")
        if not isinstance(action_id, str) or not action_id:
            raise ValueError("Field 'action_id' must be a non-empty string")
        if not isinstance(summary, str):
            raise ValueError("Field 'summary' must be a string")
        return {
            "type": "show_confirm",
            "action_id": action_id,
            "summary": summary,
            "risk_reason": str(data.get("risk_reason", "") or ""),
        }

    if cmd_type == "hide_confirm":
        action_id = data.get("action_id")
        if action_id is not None and not isinstance(action_id, str):
            raise ValueError("Field 'action_id' must be a string or null")
        return {"type": "hide_confirm", "action_id": action_id}

    return {"type": "quit"}


def parse_command_line(line: str) -> dict[str, Any]:
    """Decode and validate a single JSON-line command string."""
    raw = json.loads(line)
    return parse_command_dict(raw)


# ---------------------------------------------------------------------------
# Lazy GI + Gtk4LayerShell loader (must preload libgtk4-layer-shell first)
# ---------------------------------------------------------------------------


def _load_gtk_modules() -> dict[str, Any]:
    """Preload libgtk4-layer-shell and import GTK4 / GI / Cairo bindings."""
    lib_name = ctypes.util.find_library("gtk4-layer-shell") or "libgtk4-layer-shell.so"
    last_err: Exception | None = None
    for candidate in (lib_name, "libgtk4-layer-shell.so.0", "libgtk4-layer-shell.so"):
        try:
            ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
            last_err = None
            break
        except OSError as exc:
            last_err = exc
    if last_err is not None:
        raise RuntimeError(
            f"Failed to preload libgtk4-layer-shell: {last_err}"
        ) from last_err

    import cairo  # type: ignore[import-not-found]
    import gi  # type: ignore[import-not-found]

    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Pango", "1.0")
    gi.require_version("PangoCairo", "1.0")
    gi.require_version("Gtk4LayerShell", "1.0")

    from gi.repository import (  # type: ignore[import-not-found]
        Gdk,
        GLib,
        Gtk,
        Gtk4LayerShell,
        Pango,
        PangoCairo,
    )

    GLibUnix: Any = None
    try:
        gi.require_version("GLibUnix", "2.0")
        from gi.repository import (  # type: ignore[import-not-found]
            GLibUnix as _GLibUnix,
        )

        GLibUnix = _GLibUnix
    except (ValueError, ImportError):
        GLibUnix = None

    return {
        "cairo": cairo,
        "Gtk": Gtk,
        "Gdk": Gdk,
        "GLib": GLib,
        "GLibUnix": GLibUnix,
        "Pango": Pango,
        "PangoCairo": PangoCairo,
        "Gtk4LayerShell": Gtk4LayerShell,
    }


# ---------------------------------------------------------------------------
# Annotation state model
# ---------------------------------------------------------------------------


@dataclass
class AnnotationItem:
    id: str
    kind: str
    x: int
    y: int
    width: int | None
    height: int | None
    x2: int | None
    y2: int | None
    radius: int | None
    label: str
    text: str
    color: str
    color_rgb: tuple[float, float, float]
    ttl_ms: int
    created_at: float

    def alpha_at(self, now: float) -> float:
        """Compute smooth fade-in / fade-out opacity at monotonic time ``now``."""
        elapsed_ms = max(0.0, (now - self.created_at) * 1000.0)
        fade_in = min(1.0, elapsed_ms / 120.0)
        if self.ttl_ms <= 0:
            return fade_in
        if elapsed_ms >= self.ttl_ms:
            return 0.0
        fade_out_ms = min(500.0, self.ttl_ms * 0.35)
        remaining = self.ttl_ms - elapsed_ms
        fade_out = 1.0 if fade_out_ms <= 0 else min(1.0, remaining / fade_out_ms)
        return fade_in * fade_out

    def is_expired(self, now: float) -> bool:
        if self.ttl_ms <= 0:
            return False
        return (now - self.created_at) * 1000.0 >= self.ttl_ms


# ---------------------------------------------------------------------------
# Cairo rendering helpers
# ---------------------------------------------------------------------------


def _rounded_rect(
    cr: Any, x: float, y: float, w: float, h: float, radius: float
) -> None:
    r = max(0.0, min(radius, w / 2.0, h / 2.0))
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2.0, 0.0)
    cr.arc(x + w - r, y + h - r, r, 0.0, math.pi / 2.0)
    cr.arc(x + r, y + h - r, r, math.pi / 2.0, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    cr.close_path()


def _create_text_layout(
    cr: Any,
    pango: Any,
    pango_cairo: Any,
    text: str,
    font_desc: str,
    max_width_px: float | None = None,
) -> tuple[Any, float, float]:
    layout = pango_cairo.create_layout(cr)
    layout.set_font_description(pango.FontDescription.from_string(font_desc))
    layout.set_text(text, -1)
    if max_width_px is not None and max_width_px > 0:
        layout.set_width(int(max_width_px * pango.SCALE))
        layout.set_wrap(pango.WrapMode.WORD_CHAR)
    ink, logical = layout.get_pixel_extents()
    _ = ink
    return layout, float(logical.width), float(logical.height)


def _draw_label_pill(
    cr: Any,
    pango: Any,
    pango_cairo: Any,
    anchor_x: float,
    anchor_y: float,
    text: str,
    color_rgb: tuple[float, float, float],
    alpha: float,
    canvas_w: float,
    canvas_h: float,
    *,
    above: bool = True,
) -> None:
    if not text.strip():
        return
    layout, tw, th = _create_text_layout(
        cr, pango, pango_cairo, text, "Sans Bold 10", max_width_px=280.0
    )
    pad_x = 10.0
    pad_y = 5.0
    pw = tw + pad_x * 2.0
    ph = th + pad_y * 2.0
    px = max(8.0, min(canvas_w - pw - 8.0, anchor_x))
    py = anchor_y - ph - 6.0 if above else anchor_y + 6.0
    if py < 8.0:
        py = anchor_y + 8.0
    py = max(8.0, min(canvas_h - ph - 8.0, py))

    r, g, b = color_rgb
    cr.save()
    _rounded_rect(cr, px, py, pw, ph, 8.0)
    cr.set_source_rgba(0.06, 0.09, 0.16, 0.90 * alpha)
    cr.fill_preserve()
    cr.set_source_rgba(r, g, b, 0.85 * alpha)
    cr.set_line_width(1.25)
    cr.stroke()

    cr.move_to(px + pad_x, py + pad_y)
    cr.set_source_rgba(0.96, 0.98, 1.0, 0.98 * alpha)
    pango_cairo.show_layout(cr, layout)
    cr.restore()


def draw_glowing_orb(
    cr: Any,
    cairo: Any,
    width: float,
    height: float,
    state: str,
    elapsed: float,
    *,
    override_rgb: tuple[float, float, float] | None = None,
    energy: float = 0.7,
    pulse_progress: float | None = None,
    pulse_rgb: tuple[float, float, float] | None = None,
) -> None:
    """Render the animated voice-reactive luminous Orb in Cairo (draws nothing in ``standby``)."""
    cr.save()
    cr.set_operator(cairo.OPERATOR_CLEAR)
    cr.paint()
    cr.restore()
    cr.set_operator(cairo.OPERATOR_OVER)

    if state == "standby" or width <= 0 or height <= 0:
        return

    prim_hex, sec_hex, hi_hex, halo_hex, spin_speed, ring_alpha = (
        ORB_STATE_STYLES.get(state, ORB_STATE_STYLES["listening"])
    )
    pr, pg, pb = override_rgb if override_rgb is not None else parse_hex_color(prim_hex)
    sr, sg, sb = parse_hex_color(sec_hex)
    hr, hg, hb = parse_hex_color(hi_hex)
    ar, ag, ab = override_rgb if override_rgb is not None else parse_hex_color(halo_hex)

    cx = width * 0.5
    cy = height * 0.5
    scale = min(width, height) / float(ORB_CANVAS_SIZE)
    pulse_speed = STATE_PULSE_SPEED.get(state, 2.0)
    breathe = math.sin(elapsed * pulse_speed)
    dim_factor = 0.58 if state == "idle" else 1.0
    clamped_energy = max(0.0, min(1.0, float(energy)))
    voice_boost = (clamped_energy - 0.5) * 6.5  # gentle expansion/contraction with voice volume
    lumen_boost = 0.78 + 0.34 * clamped_energy

    # Brief reflex/transition flash bloom
    flash_t = (
        max(0.0, min(1.0, float(pulse_progress)))
        if pulse_progress is not None
        else None
    )
    flash_boost = (1.0 - flash_t) * 2.8 if flash_t is not None else 0.0

    core_r = max(
        18.0 * scale,
        min(
            (ORB_CORE_RADIUS + 6.5) * scale,
            (ORB_CORE_RADIUS + 2.0 * breathe + voice_boost + flash_boost) * scale,
        ),
    )
    halo_r = min(
        cx,
        cy,
        (ORB_HALO_RADIUS + 2.5 * breathe + clamped_energy * 4.0) * scale,
    )

    # 1. Soft multi-stop luminous outer halo (fades smoothly to 0 at canvas edge)
    cr.save()
    halo_pat = cairo.RadialGradient(cx, cy, core_r * 0.35, cx, cy, halo_r)
    halo_pat.add_color_stop_rgba(
        0.0, ar, ag, ab, min(0.82, 0.52 * lumen_boost * dim_factor)
    )
    halo_pat.add_color_stop_rgba(
        0.45, ar, ag, ab, min(0.42, 0.24 * lumen_boost * dim_factor)
    )
    halo_pat.add_color_stop_rgba(0.78, sr, sg, sb, 0.08 * dim_factor)
    halo_pat.add_color_stop_rgba(1.0, sr, sg, sb, 0.0)
    cr.set_source(halo_pat)
    cr.arc(cx, cy, halo_r, 0.0, 2.0 * math.pi)
    cr.fill()
    cr.restore()

    # 2. Brief luminous ripple pulse (instant reflex/acting/status flash)
    if flash_t is not None:
        fr, fg, fb = pulse_rgb if pulse_rgb is not None else (pr, pg, pb)
        eased = 1.0 - (1.0 - flash_t) ** 2
        flash_r = core_r + (halo_r - core_r) * eased
        flash_alpha = (1.0 - flash_t) * 0.85 * dim_factor
        cr.save()
        cr.arc(cx, cy, flash_r, 0.0, 2.0 * math.pi)
        cr.set_source_rgba(fr, fg, fb, flash_alpha)
        cr.set_line_width((2.8 - 1.4 * eased) * scale)
        cr.stroke()

        # Soft halo flash bloom right around the core
        bloom_pat = cairo.RadialGradient(cx, cy, core_r * 0.4, cx, cy, flash_r)
        bloom_pat.add_color_stop_rgba(0.0, fr, fg, fb, (1.0 - flash_t) * 0.38 * dim_factor)
        bloom_pat.add_color_stop_rgba(1.0, fr, fg, fb, 0.0)
        cr.set_source(bloom_pat)
        cr.arc(cx, cy, flash_r, 0.0, 2.0 * math.pi)
        cr.fill()
        cr.restore()

    # 3. Energetic expanding sonar ripple in acting / confirming / error states
    if state in ("acting", "confirming", "error"):
        ripple_t = (elapsed * (1.25 if state == "acting" else 1.5)) % 1.0
        ripple_r = core_r + (halo_r - core_r) * ripple_t
        ripple_a = (1.0 - ripple_t) * 0.48 * dim_factor
        cr.save()
        cr.arc(cx, cy, ripple_r, 0.0, 2.0 * math.pi)
        cr.set_source_rgba(pr, pg, pb, ripple_a)
        cr.set_line_width(1.8 * scale)
        cr.stroke()
        cr.restore()

    # 4. Animated counter-rotating orbital energy arcs (especially vivid in thinking)
    if ring_alpha > 0.0:
        cr.save()
        cr.set_line_cap(cairo.LINE_CAP_ROUND)
        ring_r1 = core_r + 5.0 * scale
        a1 = elapsed * spin_speed
        cr.arc(cx, cy, ring_r1, a1, a1 + math.pi * 0.82)
        cr.set_source_rgba(hr, hg, hb, min(1.0, ring_alpha * 0.85 * lumen_boost * dim_factor))
        cr.set_line_width(2.0 * scale)
        cr.stroke()

        ring_r2 = core_r + 8.5 * scale
        a2 = -elapsed * (spin_speed * 0.72) + 1.4
        cr.arc(cx, cy, ring_r2, a2, a2 + math.pi * 0.65)
        cr.set_source_rgba(pr, pg, pb, min(1.0, ring_alpha * 0.65 * lumen_boost * dim_factor))
        cr.set_line_width(1.5 * scale)
        cr.stroke()
        cr.restore()

    # 5. Core luminous sphere + swirling internal plasma lobes (clipped to circle)
    cr.save()
    cr.arc(cx, cy, core_r, 0.0, 2.0 * math.pi)
    cr.clip()

    # Base spherical gradient (slight upper-left light source -> rich body -> deep rim)
    base_pat = cairo.RadialGradient(
        cx - core_r * 0.28,
        cy - core_r * 0.30,
        core_r * 0.08,
        cx,
        cy,
        core_r * 1.05,
    )
    base_pat.add_color_stop_rgba(0.0, hr, hg, hb, 0.96 * dim_factor)
    base_pat.add_color_stop_rgba(0.42, pr, pg, pb, 0.92 * dim_factor)
    base_pat.add_color_stop_rgba(0.85, sr, sg, sb, 0.94 * dim_factor)
    base_pat.add_color_stop_rgba(1.0, sr * 0.55, sg * 0.55, sb * 0.65, 0.96 * dim_factor)
    cr.set_source(base_pat)
    cr.paint()

    # Swirling organic plasma blobs inside the orb (shimmer intensifies with voice energy)
    cr.set_operator(cairo.OPERATOR_ADD)
    t_spin = elapsed * max(0.35, spin_speed * (0.85 + 0.4 * clamped_energy))
    lobes = (
        (
            cx + math.cos(t_spin * 1.05) * core_r * 0.38,
            cy + math.sin(t_spin * 1.35) * core_r * 0.34,
            core_r * 0.72,
            (hr, hg, hb),
            min(0.68, 0.42 * lumen_boost * dim_factor),
        ),
        (
            cx + math.cos(-t_spin * 0.85 + 2.1) * core_r * 0.42,
            cy + math.sin(-t_spin * 1.15 + 0.9) * core_r * 0.40,
            core_r * 0.78,
            (pr, pg, pb),
            min(0.62, 0.38 * lumen_boost * dim_factor),
        ),
        (
            cx + math.sin(t_spin * 0.68 + 4.2) * core_r * 0.32,
            cy + math.cos(t_spin * 0.92 + 3.1) * core_r * 0.36,
            core_r * 0.66,
            (sr, sg, sb),
            min(0.54, 0.34 * lumen_boost * dim_factor),
        ),
    )
    for lx, ly, lr, (cr_, cg_, cb_), la in lobes:
        lobe_pat = cairo.RadialGradient(lx, ly, 0.0, lx, ly, lr)
        lobe_pat.add_color_stop_rgba(0.0, cr_, cg_, cb_, la)
        lobe_pat.add_color_stop_rgba(1.0, cr_, cg_, cb_, 0.0)
        cr.set_source(lobe_pat)
        cr.arc(lx, ly, lr, 0.0, 2.0 * math.pi)
        cr.fill()

    # Subtle glossy upper crescent reflection
    cr.set_operator(cairo.OPERATOR_OVER)
    spec_pat = cairo.RadialGradient(
        cx - core_r * 0.24,
        cy - core_r * 0.38,
        core_r * 0.04,
        cx - core_r * 0.14,
        cy - core_r * 0.28,
        core_r * 0.62,
    )
    spec_pat.add_color_stop_rgba(0.0, 1.0, 1.0, 1.0, 0.38 * dim_factor)
    spec_pat.add_color_stop_rgba(0.55, 1.0, 1.0, 1.0, 0.10 * dim_factor)
    spec_pat.add_color_stop_rgba(1.0, 1.0, 1.0, 1.0, 0.0)
    cr.set_source(spec_pat)
    cr.arc(cx, cy, core_r, 0.0, 2.0 * math.pi)
    cr.fill()
    cr.restore()

    # 6. Crisp translucent specular rim
    cr.save()
    cr.arc(cx, cy, core_r, 0.0, 2.0 * math.pi)
    rim_alpha = min(0.75, (0.36 + 0.16 * clamped_energy) * dim_factor)
    cr.set_source_rgba(1.0, 1.0, 1.0, rim_alpha)
    cr.set_line_width(1.25 * scale)
    cr.stroke()
    cr.restore()


# ---------------------------------------------------------------------------
# Overlay CSS
# ---------------------------------------------------------------------------

OVERLAY_CSS = """
window.jarvis-overlay {
    background-color: transparent;
    background-image: none;
    box-shadow: none;
}

.jarvis-hud-root {
    background-color: transparent;
    background-image: none;
    border: none;
    box-shadow: none;
    padding: 0;
}

.jarvis-caption-pill {
    background-color: rgba(11, 15, 25, 0.80);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 16px;
    padding: 7px 14px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.36);
}

.jarvis-controls-pill {
    background-color: rgba(11, 15, 25, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.30);
    border-radius: 18px;
    padding: 8px 12px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
}

.jarvis-state-label {
    color: #F8FAFC;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.08em;
}

.jarvis-status-sub {
    color: rgba(203, 213, 225, 0.90);
    font-size: 12px;
}

.jarvis-transcript {
    color: #F1F5F9;
    font-size: 13px;
    padding-top: 2px;
    padding-bottom: 1px;
}

.jarvis-transcript-interim {
    color: rgba(203, 213, 225, 0.82);
    font-style: italic;
}

.jarvis-btn {
    background-color: rgba(30, 41, 59, 0.85);
    background-image: none;
    color: #E2E8F0;
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 10px;
    padding: 4px 10px;
    min-height: 24px;
    font-size: 12px;
    font-weight: 600;
}

.jarvis-btn:hover {
    background-color: rgba(51, 65, 85, 0.95);
    border-color: rgba(226, 232, 240, 0.45);
}

.jarvis-btn-stop {
    background-color: rgba(220, 38, 38, 0.86);
    border-color: rgba(248, 113, 113, 0.55);
    color: #FFFFFF;
}

.jarvis-btn-stop:hover {
    background-color: rgba(239, 68, 68, 0.96);
}

.jarvis-btn-active {
    background-color: rgba(56, 189, 248, 0.24);
    border-color: rgba(56, 189, 248, 0.72);
    color: #E0F2FE;
}

.jarvis-entry {
    background-color: rgba(15, 23, 42, 0.92);
    color: #F8FAFC;
    border: 1px solid rgba(148, 163, 184, 0.30);
    border-radius: 10px;
    padding: 4px 10px;
    min-height: 28px;
    font-size: 13px;
    caret-color: #38BDF8;
}

.jarvis-entry:focus-within {
    border-color: rgba(56, 189, 248, 0.85);
}

.jarvis-confirm-card {
    background-color: rgba(20, 14, 22, 0.94);
    border: 1.5px solid rgba(251, 113, 133, 0.78);
    border-radius: 16px;
    padding: 14px 18px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.55);
}

.jarvis-confirm-title {
    color: #FDA4AF;
    font-weight: 700;
    font-size: 12px;
    letter-spacing: 0.08em;
}

.jarvis-confirm-summary {
    color: #F8FAFC;
    font-weight: 600;
    font-size: 14px;
}

.jarvis-confirm-reason {
    color: rgba(254, 205, 211, 0.88);
    font-size: 12px;
}

.jarvis-btn-approve {
    background-color: rgba(22, 163, 74, 0.92);
    border-color: rgba(74, 222, 128, 0.55);
    color: #FFFFFF;
}

.jarvis-btn-approve:hover {
    background-color: rgba(34, 197, 94, 0.98);
}

.jarvis-btn-cancel {
    background-color: rgba(51, 65, 85, 0.90);
    border-color: rgba(148, 163, 184, 0.45);
    color: #F8FAFC;
}

.jarvis-btn-cancel:hover {
    background-color: rgba(71, 85, 105, 0.96);
}
"""


# ---------------------------------------------------------------------------
# Main GTK4 Layer-Shell Overlay Application
# ---------------------------------------------------------------------------


class JarvisOverlayApp:
    """Transparent click-through Wayland overlay controlled via stdin/stdout JSONL."""

    def __init__(
        self,
        mods: dict[str, Any],
        double_esc_window_s: float = 1.0,
        *,
        assistant_name: str = "Jarvis",
        wake_word: str = "hey jarvis",
    ) -> None:
        self._cairo = mods["cairo"]
        self._Gtk = mods["Gtk"]
        self._Gdk = mods["Gdk"]
        self._GLib = mods["GLib"]
        self._GLibUnix = mods.get("GLibUnix")
        self._Pango = mods["Pango"]
        self._PangoCairo = mods["PangoCairo"]
        self._LayerShell = mods["Gtk4LayerShell"]

        self._double_esc_window_s = max(0.15, float(double_esc_window_s))
        self._assistant_name = str(assistant_name or "Jarvis").strip() or "Jarvis"
        self._wake_word = str(wake_word or "hey jarvis").strip() or "hey jarvis"
        self._wake_phrase_display = format_wake_phrase(self._wake_word)
        self._stdout_lock = threading.Lock()
        self._ready_emitted = False
        self._quitting = False

        # Visual state (starts in invisible standby until woken / set_state)
        self._state: str = "standby"
        self._glow_color_hex: str = STATE_DEFAULT_COLORS["standby"]
        self._glow_color_rgb: tuple[float, float, float] = parse_hex_color(
            self._glow_color_hex
        )
        self._glow_intensity: float = 0.0
        self._target_orb_level: float = 0.0
        self._smoothed_orb_level: float = 0.0
        self._pulse_started_at: float = 0.0
        self._pulse_rgb: tuple[float, float, float] | None = None
        self._status_text: str = ""
        self._transcript_text: str = ""
        self._transcript_is_final: bool = True
        self._assistant_status: str = ""
        self._last_status_source: str = "state"
        self._paused: bool = False
        self._controls_open: bool = False
        self._prompt_open: bool = False
        self._confirm_action_id: str | None = None

        self._annotations: dict[str, AnnotationItem] = {}
        self._start_time: float = time.monotonic()
        self._last_esc_time: float = 0.0
        self._esc_release_source_id: int | None = None
        self._last_input_rects: tuple[tuple[int, int, int, int], ...] = ()
        self._region_update_scheduled = False

        self._app = self._Gtk.Application(application_id=None)
        self._app.connect("activate", self._on_activate)

        # Populated on activate
        self._window: Any = None
        self._drawing_area: Any = None
        self._orb_area: Any = None
        self._hud_container: Any = None
        self._caption_box: Any = None
        self._controls_box: Any = None
        self._confirm_container: Any = None
        self._state_label: Any = None
        self._status_label: Any = None
        self._transcript_label: Any = None
        self._prompt_box: Any = None
        self._prompt_entry: Any = None
        self._type_btn: Any = None
        self._pause_btn: Any = None
        self._stop_btn: Any = None
        self._confirm_summary_label: Any = None
        self._confirm_reason_label: Any = None

    @property
    def standby_chip_text(self) -> str:
        return f'{self._assistant_name} · say "{self._wake_phrase_display}"'

    @property
    def prompt_placeholder_text(self) -> str:
        return f"Ask {self._assistant_name} silently..."

    # -- IPC output ---------------------------------------------------------

    def emit_event(self, payload: dict[str, Any]) -> None:
        """Write a single JSON line event to stdout and flush immediately."""
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        with self._stdout_lock:
            try:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
            except BrokenPipeError:
                pass

    def _emit_ready_once(self) -> None:
        if self._ready_emitted or self._window is None:
            return
        w = int(self._window.get_width() or 0)
        h = int(self._window.get_height() or 0)
        if w <= 0 or h <= 0:
            surface = self._window.get_surface()
            if surface is not None:
                w = int(surface.get_width() or 0)
                h = int(surface.get_height() or 0)
        if (w <= 0 or h <= 0) and self._Gdk is not None:
            try:
                display = self._Gdk.Display.get_default()
                monitors = display.get_monitors() if display is not None else None
                if monitors is not None and monitors.get_n_items() > 0:
                    mon = monitors.get_item(0)
                    geom = mon.get_geometry() if mon is not None else None
                    if geom is not None:
                        w = int(geom.width or 0)
                        h = int(geom.height or 0)
            except Exception:
                pass
        self._ready_emitted = True
        self.emit_event(
            {
                "type": "overlay_ready",
                "width": max(0, w),
                "height": max(0, h),
                "timestamp": time.time(),
            }
        )

    # -- GTK lifecycle ------------------------------------------------------

    def _install_unix_signal_handlers(self) -> None:
        """Install SIGINT/SIGTERM handlers using GLibUnix (avoiding deprecation warning)."""
        signal_add = (
            self._GLibUnix.signal_add
            if self._GLibUnix is not None and hasattr(self._GLibUnix, "signal_add")
            else getattr(self._GLib, "unix_signal_add", None)
        )
        if signal_add is None:
            return
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal_add(self._GLib.PRIORITY_DEFAULT, sig, self._on_unix_signal)
            except Exception:
                pass

    def run(self) -> int:
        # Handle SIGINT/SIGTERM gracefully via GLib main loop
        self._install_unix_signal_handlers()

        reader = threading.Thread(
            target=self._stdin_reader_loop, name="overlay-stdin", daemon=True
        )
        reader.start()
        return int(self._app.run([]))

    def _on_unix_signal(self) -> bool:
        self.handle_quit()
        return False

    def _on_activate(self, app: Any) -> None:
        Gtk = self._Gtk
        Gdk = self._Gdk
        LayerShell = self._LayerShell

        provider = Gtk.CssProvider()
        provider.load_from_string(OVERLAY_CSS)
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display,
                provider,
                Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
            )

        win = Gtk.ApplicationWindow(application=app)
        win.set_title(f"{self._assistant_name} Overlay")
        win.set_decorated(False)
        win.add_css_class("jarvis-overlay")
        self._window = win

        # Configure full-screen Wayland OVERLAY layer
        LayerShell.init_for_window(win)
        LayerShell.set_namespace(win, "jarvis-overlay")
        LayerShell.set_layer(win, LayerShell.Layer.OVERLAY)
        LayerShell.set_exclusive_zone(win, -1)
        LayerShell.set_keyboard_mode(win, LayerShell.KeyboardMode.NONE)
        for edge in (
            LayerShell.Edge.TOP,
            LayerShell.Edge.BOTTOM,
            LayerShell.Edge.LEFT,
            LayerShell.Edge.RIGHT,
        ):
            LayerShell.set_anchor(win, edge, True)

        # Root Gtk.Overlay: Cairo canvas beneath interactive HUD & Confirm cards
        root = Gtk.Overlay()
        win.set_child(root)

        drawing_area = Gtk.DrawingArea()
        drawing_area.set_hexpand(True)
        drawing_area.set_vexpand(True)
        drawing_area.set_can_target(False)
        drawing_area.set_draw_func(self._on_draw_canvas)
        root.set_child(drawing_area)
        self._drawing_area = drawing_area

        # Interactive floating orb + on-demand caption/controls (bottom-center)
        self._hud_container = self._build_orb_hud()
        root.add_overlay(self._hud_container)

        # Destructive-action confirmation banner (top-center, hidden initially)
        self._confirm_container = self._build_confirm_banner()
        self._confirm_container.set_visible(False)
        root.add_overlay(self._confirm_container)

        # Sync initial layout (invisible in standby)
        self._apply_state_layout()

        # Window-level key controller for double-Esc kill switch when focused
        key_ctrl = Gtk.EventControllerKey()
        key_ctrl.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        key_ctrl.connect("key-pressed", self._on_key_pressed)
        win.add_controller(key_ctrl)

        win.connect("map", self._on_window_mapped)
        win.connect("notify::default-width", lambda *_: self._schedule_region_update())
        win.connect("notify::default-height", lambda *_: self._schedule_region_update())

        # Animation & housekeeping timer (~30 FPS)
        self._GLib.timeout_add(33, self._on_tick)

        win.present()
        # Apply initial empty input region (standby) and emit overlay_ready
        # immediately so OverlayClient.wait_ready() never stalls on startup.
        self._update_input_region(force=True)
        self._emit_ready_once()

    def _build_orb_hud(self) -> Any:
        Gtk = self._Gtk

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        outer.add_css_class("jarvis-hud-root")
        outer.set_halign(Gtk.Align.CENTER)
        outer.set_valign(Gtk.Align.END)
        outer.set_margin_bottom(12)
        outer.set_margin_start(24)
        outer.set_margin_end(24)

        # 1. Minimal floating caption pill (auto-hides completely when empty)
        caption_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        caption_box.add_css_class("jarvis-caption-pill")
        caption_box.set_halign(Gtk.Align.CENTER)
        caption_box.set_visible(False)

        status_lbl = Gtk.Label(label="")
        status_lbl.add_css_class("jarvis-status-sub")
        status_lbl.set_ellipsize(self._Pango.EllipsizeMode.END)
        status_lbl.set_max_width_chars(56)
        status_lbl.set_xalign(0.5)
        status_lbl.set_visible(False)
        self._status_label = status_lbl
        caption_box.append(status_lbl)

        transcript_lbl = Gtk.Label(label="")
        transcript_lbl.add_css_class("jarvis-transcript")
        transcript_lbl.set_wrap(True)
        transcript_lbl.set_wrap_mode(self._Pango.WrapMode.WORD_CHAR)
        transcript_lbl.set_max_width_chars(64)
        transcript_lbl.set_xalign(0.5)
        transcript_lbl.set_visible(False)
        self._transcript_label = transcript_lbl
        caption_box.append(transcript_lbl)

        self._caption_box = caption_box
        outer.append(caption_box)

        # 2. On-demand floating controls strip (toggled by clicking the orb)
        controls_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        controls_box.add_css_class("jarvis-controls-pill")
        controls_box.set_halign(Gtk.Align.CENTER)
        controls_box.set_visible(False)

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        btn_row.set_valign(Gtk.Align.CENTER)

        state_lbl = Gtk.Label(label=STATE_LABELS["idle"])
        state_lbl.add_css_class("jarvis-state-label")
        self._state_label = state_lbl
        btn_row.append(state_lbl)

        type_btn = Gtk.Button(label="Type")
        type_btn.add_css_class("jarvis-btn")
        type_btn.set_tooltip_text(f"Type silently to {self._assistant_name}")
        type_btn.connect("clicked", self._on_type_clicked)
        self._type_btn = type_btn
        btn_row.append(type_btn)

        pause_btn = Gtk.Button(label="Pause")
        pause_btn.add_css_class("jarvis-btn")
        pause_btn.connect("clicked", self._on_pause_clicked)
        self._pause_btn = pause_btn
        btn_row.append(pause_btn)

        stop_btn = Gtk.Button(label="Stop")
        stop_btn.add_css_class("jarvis-btn")
        stop_btn.add_css_class("jarvis-btn-stop")
        stop_btn.connect("clicked", self._on_stop_clicked)
        self._stop_btn = stop_btn
        btn_row.append(stop_btn)

        controls_box.append(btn_row)

        # Silent text prompt entry (revealed when Type is clicked)
        prompt_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        prompt_box.set_visible(False)

        entry = Gtk.Entry()
        entry.add_css_class("jarvis-entry")
        entry.set_hexpand(True)
        entry.set_width_chars(38)
        entry.set_placeholder_text(self.prompt_placeholder_text)
        entry.connect("activate", self._on_prompt_activate)

        click_ctrl = Gtk.GestureClick()
        click_ctrl.connect("pressed", lambda *_: self._focus_prompt_entry())
        entry.add_controller(click_ctrl)

        focus_ctrl = Gtk.EventControllerFocus()
        focus_ctrl.connect("enter", lambda *_: self._set_keyboard_on_demand(True))
        focus_ctrl.connect("leave", self._on_prompt_focus_leave)
        entry.add_controller(focus_ctrl)

        send_btn = Gtk.Button(label="Send")
        send_btn.add_css_class("jarvis-btn")
        send_btn.add_css_class("jarvis-btn-active")
        send_btn.connect("clicked", lambda *_: self._on_prompt_activate(entry))

        prompt_box.append(entry)
        prompt_box.append(send_btn)
        self._prompt_entry = entry
        self._prompt_box = prompt_box
        controls_box.append(prompt_box)

        self._controls_box = controls_box
        outer.append(controls_box)

        # 3. Sleek animated glowing Cairo orb (clickable to toggle controls)
        orb = Gtk.DrawingArea()
        orb.set_content_width(ORB_CANVAS_SIZE)
        orb.set_content_height(ORB_CANVAS_SIZE)
        orb.set_halign(Gtk.Align.CENTER)
        orb.set_valign(Gtk.Align.CENTER)
        orb.set_tooltip_text(f"{self._assistant_name} (click for controls)")
        orb.set_draw_func(self._on_draw_orb)

        orb_click = Gtk.GestureClick()
        orb_click.connect("released", self._on_orb_clicked)
        orb.add_controller(orb_click)

        self._orb_area = orb
        outer.append(orb)

        return outer

    def _build_confirm_banner(self) -> Any:
        Gtk = self._Gtk

        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        card.add_css_class("jarvis-confirm-card")
        card.set_halign(Gtk.Align.CENTER)
        card.set_valign(Gtk.Align.START)
        card.set_margin_top(44)
        card.set_margin_start(24)
        card.set_margin_end(24)

        title = Gtk.Label(label="CONFIRM ACTION")
        title.add_css_class("jarvis-confirm-title")
        title.set_xalign(0.0)
        card.append(title)

        summary_lbl = Gtk.Label(label="")
        summary_lbl.add_css_class("jarvis-confirm-summary")
        summary_lbl.set_wrap(True)
        summary_lbl.set_wrap_mode(self._Pango.WrapMode.WORD_CHAR)
        summary_lbl.set_max_width_chars(62)
        summary_lbl.set_xalign(0.0)
        self._confirm_summary_label = summary_lbl
        card.append(summary_lbl)

        reason_lbl = Gtk.Label(label="")
        reason_lbl.add_css_class("jarvis-confirm-reason")
        reason_lbl.set_wrap(True)
        reason_lbl.set_wrap_mode(self._Pango.WrapMode.WORD_CHAR)
        reason_lbl.set_max_width_chars(62)
        reason_lbl.set_xalign(0.0)
        reason_lbl.set_visible(False)
        self._confirm_reason_label = reason_lbl
        card.append(reason_lbl)

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        btn_row.set_halign(Gtk.Align.END)

        cancel_btn = Gtk.Button(label="Cancel")
        cancel_btn.add_css_class("jarvis-btn")
        cancel_btn.add_css_class("jarvis-btn-cancel")
        cancel_btn.connect("clicked", lambda *_: self._respond_confirm(False))

        approve_btn = Gtk.Button(label="Approve")
        approve_btn.add_css_class("jarvis-btn")
        approve_btn.add_css_class("jarvis-btn-approve")
        approve_btn.connect("clicked", lambda *_: self._respond_confirm(True))

        btn_row.append(cancel_btn)
        btn_row.append(approve_btn)
        card.append(btn_row)

        return card

    # -- Selective click-through & keyboard focus ---------------------------

    def _set_keyboard_on_demand(self, enabled: bool) -> None:
        if self._window is None:
            return
        mode = (
            self._LayerShell.KeyboardMode.ON_DEMAND
            if enabled
            else self._LayerShell.KeyboardMode.NONE
        )
        if self._LayerShell.get_keyboard_mode(self._window) != mode:
            self._LayerShell.set_keyboard_mode(self._window, mode)

    def _on_window_mapped(self, *_args: Any) -> None:
        self._schedule_region_update()
        # Allow one layout pass so window dimensions settle before emitting ready
        self._GLib.timeout_add(60, self._finish_map_setup)

    def _finish_map_setup(self) -> bool:
        self._update_input_region(force=True)
        self._emit_ready_once()
        return False

    def _schedule_region_update(self) -> None:
        if self._region_update_scheduled:
            return
        self._region_update_scheduled = True
        self._GLib.idle_add(self._run_scheduled_region_update)

    def _run_scheduled_region_update(self) -> bool:
        self._region_update_scheduled = False
        self._update_input_region(force=False)
        return False

    def _compute_interactive_rects(self) -> tuple[tuple[int, int, int, int], ...]:
        if self._window is None:
            return ()
        rects: list[tuple[int, int, int, int]] = []

        # Standby hides the entire HUD; only add orb/caption/controls when awake
        if (
            self._state != "standby"
            and self._hud_container is not None
            and self._hud_container.get_visible()
        ):
            # Tight clickable rect covering just the orb core (outer halo stays click-through)
            if self._orb_area is not None and self._orb_area.get_visible():
                ok, bounds = self._orb_area.compute_bounds(self._window)
                if ok:
                    bw = int(math.ceil(bounds.get_width()))
                    bh = int(math.ceil(bounds.get_height()))
                    inset = min(ORB_HIT_INSET, max(0, (min(bw, bh) - 24) // 2))
                    hit_w = bw - inset * 2
                    hit_h = bh - inset * 2
                    if hit_w > 0 and hit_h > 0:
                        bx = max(0, int(math.floor(bounds.get_x())) + inset)
                        by = max(0, int(math.floor(bounds.get_y())) + inset)
                        rects.append((bx, by, hit_w, hit_h))

            for widget in (self._caption_box, self._controls_box):
                if widget is None or not widget.get_visible():
                    continue
                ok, bounds = widget.compute_bounds(self._window)
                if not ok:
                    continue
                bw = int(math.ceil(bounds.get_width()))
                bh = int(math.ceil(bounds.get_height()))
                if bw <= 0 or bh <= 0:
                    continue
                bx = max(0, int(math.floor(bounds.get_x())) - 2)
                by = max(0, int(math.floor(bounds.get_y())) - 2)
                rects.append((bx, by, bw + 4, bh + 4))

        if (
            self._confirm_container is not None
            and self._confirm_container.get_visible()
        ):
            ok, bounds = self._confirm_container.compute_bounds(self._window)
            if ok:
                bw = int(math.ceil(bounds.get_width()))
                bh = int(math.ceil(bounds.get_height()))
                if bw > 0 and bh > 0:
                    bx = max(0, int(math.floor(bounds.get_x())) - 2)
                    by = max(0, int(math.floor(bounds.get_y())) - 2)
                    rects.append((bx, by, bw + 4, bh + 4))

        return tuple(rects)

    def _update_input_region(self, *, force: bool = False) -> None:
        if self._window is None:
            return
        surface = self._window.get_surface()
        if surface is None:
            return
        rects = self._compute_interactive_rects()
        if not force and rects == self._last_input_rects:
            return
        self._last_input_rects = rects
        region = self._cairo.Region()
        for bx, by, bw, bh in rects:
            region.union(self._cairo.RectangleInt(bx, by, bw, bh))
        surface.set_input_region(region)

    # -- UI interactions ----------------------------------------------------

    def _on_orb_clicked(self, *_args: Any) -> None:
        if self._state == "standby":
            return
        self._toggle_controls()

    def _toggle_controls(self) -> None:
        if self._controls_open:
            self._close_controls()
        else:
            self._open_controls()

    def _open_controls(self) -> None:
        if self._state == "standby":
            return
        self._controls_open = True
        if self._controls_box is not None:
            self._controls_box.set_visible(True)
        self._schedule_region_update()

    def _close_controls(self) -> None:
        self._controls_open = False
        self._prompt_open = False
        if self._prompt_box is not None:
            self._prompt_box.set_visible(False)
        if self._type_btn is not None:
            self._type_btn.remove_css_class("jarvis-btn-active")
        if self._controls_box is not None:
            self._controls_box.set_visible(False)
        self._set_keyboard_on_demand(False)
        self._schedule_region_update()

    def _focus_prompt_entry(self) -> None:
        self._controls_open = True
        self._prompt_open = True
        if self._controls_box is not None:
            self._controls_box.set_visible(True)
        if self._prompt_box is not None:
            self._prompt_box.set_visible(True)
        if self._type_btn is not None:
            self._type_btn.add_css_class("jarvis-btn-active")
        self._set_keyboard_on_demand(True)
        self._schedule_region_update()
        self._GLib.idle_add(self._grab_entry_focus)

    def _grab_entry_focus(self) -> bool:
        if self._prompt_entry is not None and self._prompt_box.get_visible():
            self._prompt_entry.grab_focus()
        self._update_input_region(force=False)
        return False

    def _close_prompt_entry(self) -> None:
        self._prompt_open = False
        if self._prompt_box is not None:
            self._prompt_box.set_visible(False)
        if self._type_btn is not None:
            self._type_btn.remove_css_class("jarvis-btn-active")
        self._set_keyboard_on_demand(False)
        self._schedule_region_update()

    def _on_type_clicked(self, *_args: Any) -> None:
        if self._prompt_open:
            self._close_prompt_entry()
        else:
            self._focus_prompt_entry()

    def _on_prompt_focus_leave(self, *_args: Any) -> None:
        # Release keyboard grab when the user clicks back to an underlying app
        self._set_keyboard_on_demand(False)

    def _on_prompt_activate(self, entry: Any) -> None:
        text = entry.get_text().strip()
        if not text:
            self._close_controls()
            return
        entry.set_text("")
        self.emit_event(
            {
                "type": "prompt_submitted",
                "text": text,
                "timestamp": time.time(),
            }
        )
        self._close_controls()

    def _on_pause_clicked(self, *_args: Any) -> None:
        self._paused = not self._paused
        self._sync_pause_button()
        self.emit_event(
            {
                "type": "pause_toggled",
                "paused": self._paused,
                "timestamp": time.time(),
            }
        )

    def _sync_pause_button(self) -> None:
        if self._pause_btn is None:
            return
        if self._paused:
            self._pause_btn.set_label("Resume")
            self._pause_btn.add_css_class("jarvis-btn-active")
        else:
            self._pause_btn.set_label("Pause")
            self._pause_btn.remove_css_class("jarvis-btn-active")

    def _on_stop_clicked(self, *_args: Any) -> None:
        self._last_esc_time = 0.0
        self._close_controls()
        self.emit_event({"type": "stop_clicked", "timestamp": time.time()})

    def _respond_confirm(self, approved: bool) -> None:
        action_id = self._confirm_action_id
        if not action_id:
            return
        self._confirm_action_id = None
        self._confirm_container.set_visible(False)
        self._schedule_region_update()
        self.emit_event(
            {
                "type": "confirm_response",
                "action_id": action_id,
                "approved": bool(approved),
                "timestamp": time.time(),
            }
        )

    def _on_key_pressed(
        self, _ctrl: Any, keyval: int, _keycode: int, _state: Any
    ) -> bool:
        if keyval != self._Gdk.KEY_Escape:
            return False

        now = time.monotonic()
        if self._esc_release_source_id is not None:
            self._GLib.source_remove(self._esc_release_source_id)
            self._esc_release_source_id = None

        if self._last_esc_time > 0.0 and (
            now - self._last_esc_time <= self._double_esc_window_s
        ):
            self._last_esc_time = 0.0
            self._close_controls()
            self.emit_event({"type": "stop_clicked", "timestamp": time.time()})
            return True

        # First Esc: keep ON_DEMAND briefly so a quick second Esc still reaches us
        self._last_esc_time = now
        delay_ms = int((self._double_esc_window_s + 0.05) * 1000)
        self._esc_release_source_id = self._GLib.timeout_add(
            delay_ms, self._on_single_esc_timeout
        )
        return True

    def _on_single_esc_timeout(self) -> bool:
        self._esc_release_source_id = None
        self._last_esc_time = 0.0
        if self._prompt_open or self._controls_open:
            self._close_controls()
        return False

    # -- Incoming IPC command handling --------------------------------------

    def _stdin_reader_loop(self) -> None:
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    cmd = parse_command_line(line)
                except Exception as exc:
                    sys.stderr.write(
                        f"[jarvis-overlay] ignoring invalid command: {exc}\n"
                    )
                    sys.stderr.flush()
                    continue
                self._GLib.idle_add(self.handle_command, cmd)
                if cmd["type"] == "quit":
                    return
        except Exception as exc:
            sys.stderr.write(f"[jarvis-overlay] stdin reader error: {exc}\n")
            sys.stderr.flush()
        finally:
            self._GLib.idle_add(self.handle_quit)

    def handle_command(self, cmd: dict[str, Any]) -> bool:
        """Apply a validated command on the GTK main thread."""
        cmd_type = cmd["type"]

        if cmd_type == "set_state":
            prev_status = self._status_text
            self._state = cmd["state"]
            self._glow_color_hex = cmd["glow_color"]
            self._glow_color_rgb = parse_hex_color(
                self._glow_color_hex,
                fallback=parse_hex_color(
                    STATE_DEFAULT_COLORS.get(self._state, "#38BDF8")
                ),
            )
            self._glow_intensity = (
                0.0
                if self._state in NO_GLOW_STATES
                else float(cmd["glow_intensity"])
            )
            self._status_text = cmd["status_text"]
            if self._status_text.strip():
                self._last_status_source = "state"

            if self._state == "standby":
                self._target_orb_level = 0.0
                self._smoothed_orb_level = 0.0
                self._pulse_started_at = 0.0
                self._pulse_rgb = None
            else:
                raw_audio = cmd.get("audio_level")
                self._target_orb_level = (
                    float(raw_audio)
                    if raw_audio is not None
                    else float(cmd["glow_intensity"])
                )
                if self._state == "acting":
                    self._trigger_orb_pulse(self._glow_color_rgb)
                elif self._status_text.strip() and self._status_text != prev_status:
                    self._trigger_orb_pulse(self._glow_color_rgb)

            self._paused = self._state == "paused"
            self._sync_pause_button()
            self._apply_state_layout()
            self._queue_redraw()
            self._schedule_region_update()
            return False

        if cmd_type == "set_transcript":
            prev_assistant_status = self._assistant_status
            new_text = cmd["text"]
            new_status = cmd["assistant_status"]
            if new_text:
                self._transcript_text = new_text
                self._transcript_is_final = bool(cmd["is_final"])
                if new_status:
                    self._assistant_status = new_status
                    self._last_status_source = "assistant"
            elif new_status:
                # Status-only update: preserve existing transcript text
                self._assistant_status = new_status
                self._last_status_source = "assistant"
            else:
                # Both text and assistant_status empty: clear both
                self._transcript_text = ""
                self._transcript_is_final = bool(cmd["is_final"])
                self._assistant_status = ""

            if (
                self._state != "standby"
                and new_status.strip()
                and new_status != prev_assistant_status
            ):
                self._trigger_orb_pulse(self._glow_color_rgb)

            if self._transcript_label is not None:
                has_text = bool(self._transcript_text.strip())
                self._transcript_label.set_label(self._transcript_text)
                self._transcript_label.set_visible(
                    has_text and self._state != "standby"
                )
                if self._transcript_is_final:
                    self._transcript_label.remove_css_class(
                        "jarvis-transcript-interim"
                    )
                else:
                    self._transcript_label.add_css_class(
                        "jarvis-transcript-interim"
                    )
            self._refresh_status_label()
            self._schedule_region_update()
            return False

        if cmd_type == "add_annotation":
            now = time.monotonic()
            item = AnnotationItem(
                id=cmd["id"],
                kind=cmd["kind"],
                x=cmd["x"],
                y=cmd["y"],
                width=cmd["width"],
                height=cmd["height"],
                x2=cmd["x2"],
                y2=cmd["y2"],
                radius=cmd["radius"],
                label=cmd["label"],
                text=cmd["text"],
                color=cmd["color"],
                color_rgb=parse_hex_color(cmd["color"]),
                ttl_ms=cmd["ttl_ms"],
                created_at=now,
            )
            self._annotations[item.id] = item
            self._queue_redraw()
            return False

        if cmd_type == "clear_annotations":
            ids = cmd["ids"]
            if ids is None:
                self._annotations.clear()
            else:
                for ann_id in ids:
                    self._annotations.pop(ann_id, None)
            self._queue_redraw()
            return False

        if cmd_type == "show_confirm":
            self._confirm_action_id = cmd["action_id"]
            if self._confirm_summary_label is not None:
                self._confirm_summary_label.set_label(cmd["summary"])
            if self._confirm_reason_label is not None:
                reason = cmd["risk_reason"].strip()
                self._confirm_reason_label.set_label(reason)
                self._confirm_reason_label.set_visible(bool(reason))
            if self._confirm_container is not None:
                self._confirm_container.set_visible(True)
            self._schedule_region_update()
            return False

        if cmd_type == "hide_confirm":
            target_id = cmd["action_id"]
            if target_id is None or target_id == self._confirm_action_id:
                self._confirm_action_id = None
                if self._confirm_container is not None:
                    self._confirm_container.set_visible(False)
                self._schedule_region_update()
            return False

        if cmd_type == "quit":
            self.handle_quit()
            return False

        return False

    def _apply_state_layout(self) -> None:
        is_standby = self._state == "standby"

        if is_standby:
            # 100% invisible, click-through standby: hide all HUD widgets
            self._controls_open = False
            self._prompt_open = False
            if self._prompt_box is not None:
                self._prompt_box.set_visible(False)
            if self._type_btn is not None:
                self._type_btn.remove_css_class("jarvis-btn-active")
            if self._controls_box is not None:
                self._controls_box.set_visible(False)
            if self._caption_box is not None:
                self._caption_box.set_visible(False)
            if self._status_label is not None:
                self._status_label.set_visible(False)
            if self._transcript_label is not None:
                self._transcript_label.set_visible(False)
            if self._orb_area is not None:
                self._orb_area.set_visible(False)
            if self._hud_container is not None:
                self._hud_container.set_visible(False)
            self._set_keyboard_on_demand(False)
            return

        # Awake: show pure glowing orb + minimal floating caption (when text present)
        if self._hud_container is not None:
            self._hud_container.set_visible(True)
        if self._orb_area is not None:
            self._orb_area.set_visible(True)
        if self._controls_box is not None:
            self._controls_box.set_visible(self._controls_open)

        if self._state_label is not None:
            self._state_label.set_label(
                STATE_LABELS.get(self._state, self._state.upper())
            )

        if self._transcript_label is not None:
            has_text = bool(self._transcript_text.strip())
            self._transcript_label.set_visible(has_text)

        self._refresh_status_label()

    def _effective_status_text(self) -> str:
        if self._last_status_source == "assistant":
            return self._assistant_status or self._status_text
        return self._status_text or self._assistant_status

    def _sync_caption_visibility(self) -> None:
        if self._caption_box is None:
            return
        if self._state == "standby":
            self._caption_box.set_visible(False)
            return
        has_status = bool(self._effective_status_text().strip())
        has_transcript = bool(self._transcript_text.strip())
        self._caption_box.set_visible(has_status or has_transcript)

    def _refresh_status_label(self) -> None:
        if self._status_label is not None:
            if self._state == "standby":
                self._status_label.set_visible(False)
            else:
                text = self._effective_status_text()
                self._status_label.set_label(text)
                self._status_label.set_visible(bool(text.strip()))
        self._sync_caption_visibility()

    def handle_quit(self) -> bool:
        if self._quitting:
            return False
        self._quitting = True
        if self._window is not None:
            self._window.close()
        self._app.quit()
        return False

    # -- Animation & Cairo drawing ------------------------------------------

    def _trigger_orb_pulse(self, rgb: tuple[float, float, float]) -> None:
        self._pulse_started_at = time.monotonic()
        self._pulse_rgb = rgb

    def _current_pulse_progress(self, now: float) -> float | None:
        if self._pulse_started_at <= 0.0:
            return None
        elapsed = now - self._pulse_started_at
        if elapsed < 0.0 or elapsed >= ORB_PULSE_DURATION_S:
            self._pulse_started_at = 0.0
            self._pulse_rgb = None
            return None
        return elapsed / ORB_PULSE_DURATION_S

    def _queue_redraw(self) -> None:
        if self._drawing_area is not None:
            self._drawing_area.queue_draw()
        if self._orb_area is not None:
            self._orb_area.queue_draw()

    def _on_tick(self) -> bool:
        if self._quitting:
            return False
        now = time.monotonic()

        # Smooth voice/energy interpolation for organic orb expansion
        if self._state != "standby":
            self._smoothed_orb_level += (
                self._target_orb_level - self._smoothed_orb_level
            ) * 0.35

        # Prune expired annotations
        expired = [
            ann_id
            for ann_id, ann in self._annotations.items()
            if ann.is_expired(now)
        ]
        for ann_id in expired:
            self._annotations.pop(ann_id, None)

        # Keep click-through region synced with dynamic HUD/Confirm bounds
        self._update_input_region(force=False)

        needs_canvas = bool(
            expired
            or self._annotations
            or (self._state not in NO_GLOW_STATES and self._glow_intensity > 0.0)
        )
        if needs_canvas and self._drawing_area is not None:
            self._drawing_area.queue_draw()

        if self._state != "standby" and self._orb_area is not None:
            self._orb_area.queue_draw()

        return True

    def _on_draw_orb(
        self, _area: Any, cr: Any, width: int, height: int
    ) -> None:
        now = time.monotonic()
        elapsed = now - self._start_time
        default_hex = STATE_DEFAULT_COLORS.get(self._state, "#38BDF8")
        override_rgb = (
            self._glow_color_rgb
            if self._glow_color_hex.upper() != default_hex.upper()
            else None
        )
        pulse_progress = self._current_pulse_progress(now)
        draw_glowing_orb(
            cr,
            self._cairo,
            float(width),
            float(height),
            self._state,
            elapsed,
            override_rgb=override_rgb,
            energy=self._smoothed_orb_level,
            pulse_progress=pulse_progress,
            pulse_rgb=self._pulse_rgb,
        )

    def _on_draw_canvas(
        self, _area: Any, cr: Any, width: int, height: int
    ) -> None:
        # Clear to full transparency
        cr.save()
        cr.set_operator(self._cairo.OPERATOR_CLEAR)
        cr.paint()
        cr.restore()
        cr.set_operator(self._cairo.OPERATOR_OVER)

        if width <= 0 or height <= 0:
            return

        now = time.monotonic()
        elapsed = now - self._start_time

        # 1. Animated translucent state border glow (hidden in idle/standby)
        if self._state not in NO_GLOW_STATES and self._glow_intensity > 0.0:
            self._draw_border_glow(cr, float(width), float(height), elapsed)

        # 2. Spatial annotations mapped from 0..1000 -> monitor pixels
        for item in list(self._annotations.values()):
            alpha = item.alpha_at(now)
            if alpha <= 0.01:
                continue
            self._draw_annotation(
                cr, item, float(width), float(height), alpha, elapsed
            )

    def _draw_border_glow(
        self, cr: Any, w: float, h: float, elapsed: float
    ) -> None:
        cairo = self._cairo
        r, g, b = self._glow_color_rgb
        speed = STATE_PULSE_SPEED.get(self._state, 2.4)
        pulse = 0.76 + 0.24 * math.sin(elapsed * speed)
        strength = max(0.0, min(1.0, self._glow_intensity)) * pulse

        thickness = 24.0
        edge_alpha = 0.34 * strength

        # Top edge glow
        pat_top = cairo.LinearGradient(0.0, 0.0, 0.0, thickness)
        pat_top.add_color_stop_rgba(0.0, r, g, b, edge_alpha)
        pat_top.add_color_stop_rgba(1.0, r, g, b, 0.0)
        cr.set_source(pat_top)
        cr.rectangle(0.0, 0.0, w, thickness)
        cr.fill()

        # Bottom edge glow
        pat_bot = cairo.LinearGradient(0.0, h, 0.0, h - thickness)
        pat_bot.add_color_stop_rgba(0.0, r, g, b, edge_alpha)
        pat_bot.add_color_stop_rgba(1.0, r, g, b, 0.0)
        cr.set_source(pat_bot)
        cr.rectangle(0.0, h - thickness, w, thickness)
        cr.fill()

        # Left edge glow
        pat_left = cairo.LinearGradient(0.0, 0.0, thickness, 0.0)
        pat_left.add_color_stop_rgba(0.0, r, g, b, edge_alpha)
        pat_left.add_color_stop_rgba(1.0, r, g, b, 0.0)
        cr.set_source(pat_left)
        cr.rectangle(0.0, 0.0, thickness, h)
        cr.fill()

        # Right edge glow
        pat_right = cairo.LinearGradient(w, 0.0, w - thickness, 0.0)
        pat_right.add_color_stop_rgba(0.0, r, g, b, edge_alpha)
        pat_right.add_color_stop_rgba(1.0, r, g, b, 0.0)
        cr.set_source(pat_right)
        cr.rectangle(w - thickness, 0.0, thickness, h)
        cr.fill()

        # Crisp translucent hairline
        cr.set_source_rgba(r, g, b, 0.56 * strength)
        cr.set_line_width(2.0)
        cr.rectangle(1.0, 1.0, max(0.0, w - 2.0), max(0.0, h - 2.0))
        cr.stroke()

    def _draw_annotation(
        self,
        cr: Any,
        item: AnnotationItem,
        w: float,
        h: float,
        alpha: float,
        elapsed: float,
    ) -> None:
        px = norm_to_px(item.x, w)
        py = norm_to_px(item.y, h)
        r, g, b = item.color_rgb

        if item.kind == "text_callout":
            self._draw_text_callout(cr, item, px, py, w, h, alpha)
            return

        if item.kind == "box":
            bw = norm_to_px(item.width if item.width is not None else 90, w)
            bh = norm_to_px(item.height if item.height is not None else 48, h)
            bw = max(12.0, bw)
            bh = max(12.0, bh)
            cr.save()
            _rounded_rect(cr, px, py, bw, bh, 8.0)
            cr.set_source_rgba(r, g, b, 0.14 * alpha)
            cr.fill_preserve()
            cr.set_source_rgba(0.0, 0.0, 0.0, 0.35 * alpha)
            cr.set_line_width(4.5)
            cr.stroke_preserve()
            cr.set_source_rgba(r, g, b, 0.95 * alpha)
            cr.set_line_width(2.4)
            cr.stroke()
            cr.restore()

            caption = item.label or item.text
            if caption:
                _draw_label_pill(
                    cr,
                    self._Pango,
                    self._PangoCairo,
                    px,
                    py,
                    caption,
                    item.color_rgb,
                    alpha,
                    w,
                    h,
                    above=True,
                )
            return

        if item.kind == "circle":
            base_dim = min(w, h)
            rad = max(
                10.0,
                norm_to_px(item.radius if item.radius is not None else 32, base_dim),
            )
            cr.save()
            cr.arc(px, py, rad, 0.0, 2.0 * math.pi)
            cr.set_source_rgba(r, g, b, 0.14 * alpha)
            cr.fill_preserve()
            cr.set_source_rgba(0.0, 0.0, 0.0, 0.35 * alpha)
            cr.set_line_width(4.5)
            cr.stroke_preserve()
            cr.set_source_rgba(r, g, b, 0.95 * alpha)
            cr.set_line_width(2.5)
            cr.stroke()
            cr.restore()

            caption = item.label or item.text
            if caption:
                _draw_label_pill(
                    cr,
                    self._Pango,
                    self._PangoCairo,
                    px - rad * 0.5,
                    py - rad,
                    caption,
                    item.color_rgb,
                    alpha,
                    w,
                    h,
                    above=True,
                )
            return

        if item.kind == "arrow":
            x2 = norm_to_px(
                item.x2 if item.x2 is not None else min(1000, item.x + 80), w
            )
            y2 = norm_to_px(
                item.y2 if item.y2 is not None else min(1000, item.y + 80), h
            )
            dx = x2 - px
            dy = y2 - py
            length = math.hypot(dx, dy)
            if length < 2.0:
                return
            angle = math.atan2(dy, dx)
            head_len = min(18.0, max(10.0, length * 0.28))
            head_angle = math.radians(27.0)
            shaft_x2 = x2 - (head_len * 0.72) * math.cos(angle)
            shaft_y2 = y2 - (head_len * 0.72) * math.sin(angle)

            cr.save()
            cr.set_line_cap(self._cairo.LINE_CAP_ROUND)
            # Contrast dark casing
            cr.move_to(px, py)
            cr.line_to(shaft_x2, shaft_y2)
            cr.set_source_rgba(0.0, 0.0, 0.0, 0.45 * alpha)
            cr.set_line_width(5.5)
            cr.stroke()

            # Colored arrow shaft
            cr.move_to(px, py)
            cr.line_to(shaft_x2, shaft_y2)
            cr.set_source_rgba(r, g, b, 0.96 * alpha)
            cr.set_line_width(3.0)
            cr.stroke()

            # Arrowhead triangle
            lx = x2 - head_len * math.cos(angle - head_angle)
            ly = y2 - head_len * math.sin(angle - head_angle)
            rx = x2 - head_len * math.cos(angle + head_angle)
            ry = y2 - head_len * math.sin(angle + head_angle)
            cr.move_to(x2, y2)
            cr.line_to(lx, ly)
            cr.line_to(rx, ry)
            cr.close_path()
            cr.set_source_rgba(r, g, b, 0.98 * alpha)
            cr.fill_preserve()
            cr.set_source_rgba(0.0, 0.0, 0.0, 0.35 * alpha)
            cr.set_line_width(1.2)
            cr.stroke()
            cr.restore()

            caption = item.label or item.text
            if caption:
                mid_x = (px + x2) * 0.5
                mid_y = (py + y2) * 0.5
                _draw_label_pill(
                    cr,
                    self._Pango,
                    self._PangoCairo,
                    mid_x,
                    mid_y,
                    caption,
                    item.color_rgb,
                    alpha,
                    w,
                    h,
                    above=True,
                )
            return

        if item.kind == "cursor_ring":
            base_dim = min(w, h)
            base_r = max(
                14.0,
                norm_to_px(item.radius if item.radius is not None else 22, base_dim),
            )
            ripple_t = (elapsed * 1.35) % 1.0
            ripple_r = base_r * (0.65 + 1.15 * ripple_t)
            ripple_alpha = (1.0 - ripple_t) * 0.72 * alpha

            cr.save()
            # Expanding ripple
            cr.arc(px, py, ripple_r, 0.0, 2.0 * math.pi)
            cr.set_source_rgba(r, g, b, ripple_alpha)
            cr.set_line_width(2.0)
            cr.stroke()

            # Primary target ring
            cr.arc(px, py, base_r, 0.0, 2.0 * math.pi)
            cr.set_source_rgba(r, g, b, 0.14 * alpha)
            cr.fill_preserve()
            cr.set_source_rgba(0.0, 0.0, 0.0, 0.40 * alpha)
            cr.set_line_width(4.2)
            cr.stroke_preserve()
            cr.set_source_rgba(r, g, b, 0.96 * alpha)
            cr.set_line_width(2.4)
            cr.stroke()

            # Center dot
            cr.arc(px, py, 3.8, 0.0, 2.0 * math.pi)
            cr.set_source_rgba(r, g, b, 0.98 * alpha)
            cr.fill()
            cr.restore()

            caption = item.label or item.text
            if caption:
                _draw_label_pill(
                    cr,
                    self._Pango,
                    self._PangoCairo,
                    px - 24.0,
                    py - base_r,
                    caption,
                    item.color_rgb,
                    alpha,
                    w,
                    h,
                    above=True,
                )

    def _draw_text_callout(
        self,
        cr: Any,
        item: AnnotationItem,
        px: float,
        py: float,
        w: float,
        h: float,
        alpha: float,
    ) -> None:
        title = item.label.strip()
        body = item.text.strip()
        if not title and not body:
            return

        max_card_w = (
            max(160.0, norm_to_px(item.width, w))
            if item.width is not None and item.width > 0
            else 340.0
        )
        pad_left = 18.0
        pad_right = 14.0
        pad_y = 11.0
        content_max_w = max(100.0, max_card_w - pad_left - pad_right)

        title_layout = None
        title_w = 0.0
        title_h = 0.0
        if title:
            title_layout, title_w, title_h = _create_text_layout(
                cr,
                self._Pango,
                self._PangoCairo,
                title,
                "Sans Bold 11",
                max_width_px=content_max_w,
            )

        body_layout = None
        body_w = 0.0
        body_h = 0.0
        if body:
            body_layout, body_w, body_h = _create_text_layout(
                cr,
                self._Pango,
                self._PangoCairo,
                body,
                "Sans 11",
                max_width_px=content_max_w,
            )

        gap = 4.0 if (title_layout and body_layout) else 0.0
        card_w = max(title_w, body_w) + pad_left + pad_right
        card_h = title_h + gap + body_h + pad_y * 2.0

        cx = max(12.0, min(w - card_w - 12.0, px))
        cy = max(12.0, min(h - card_h - 12.0, py))
        r, g, b = item.color_rgb

        cr.save()
        # Soft shadow
        _rounded_rect(cr, cx + 2.0, cy + 4.0, card_w, card_h, 12.0)
        cr.set_source_rgba(0.0, 0.0, 0.0, 0.32 * alpha)
        cr.fill()

        # Translucent dark card
        _rounded_rect(cr, cx, cy, card_w, card_h, 12.0)
        cr.set_source_rgba(0.06, 0.09, 0.16, 0.90 * alpha)
        cr.fill_preserve()
        cr.set_source_rgba(0.75, 0.82, 0.92, 0.22 * alpha)
        cr.set_line_width(1.1)
        cr.stroke()

        # Colored left accent bar
        _rounded_rect(cr, cx + 5.0, cy + 7.0, 4.0, max(8.0, card_h - 14.0), 2.0)
        cr.set_source_rgba(r, g, b, 0.96 * alpha)
        cr.fill()

        cursor_y = cy + pad_y
        if title_layout is not None:
            cr.move_to(cx + pad_left, cursor_y)
            cr.set_source_rgba(
                min(1.0, r * 0.55 + 0.45),
                min(1.0, g * 0.55 + 0.45),
                min(1.0, b * 0.55 + 0.45),
                0.98 * alpha,
            )
            self._PangoCairo.show_layout(cr, title_layout)
            cursor_y += title_h + gap

        if body_layout is not None:
            cr.move_to(cx + pad_left, cursor_y)
            cr.set_source_rgba(0.95, 0.97, 1.0, 0.96 * alpha)
            self._PangoCairo.show_layout(cr, body_layout)

        cr.restore()


# ---------------------------------------------------------------------------
# Headless --check self-test & CLI entrypoint
# ---------------------------------------------------------------------------


def run_self_check() -> int:
    """Verify GI/Gtk4LayerShell imports and JSON command parser without a display."""
    mods = _load_gtk_modules()
    Gtk = mods["Gtk"]
    cairo = mods["cairo"]
    LayerShell = mods["Gtk4LayerShell"]

    # Verify required cairo Region support for click-through masking
    region = cairo.Region(cairo.RectangleInt(0, 0, 100, 40))
    assert region.num_rectangles() == 1

    # Verify LayerShell enums exist
    _ = (
        LayerShell.Layer.OVERLAY,
        LayerShell.Edge.TOP,
        LayerShell.Edge.BOTTOM,
        LayerShell.Edge.LEFT,
        LayerShell.Edge.RIGHT,
        LayerShell.KeyboardMode.NONE,
        LayerShell.KeyboardMode.ON_DEMAND,
    )

    # Verify JSON command parser handles every command type
    sample_lines = [
        '{"type":"set_state","state":"standby","glow_color":"#475569","glow_intensity":0.0,"status_text":""}',
        '{"type":"set_state","state":"listening","glow_color":"#38BDF8","glow_intensity":0.8,"status_text":"Ready"}',
        '{"type":"set_transcript","text":"highlight search","is_final":true,"assistant_status":"Done"}',
        '{"type":"add_annotation","id":"a1","kind":"text_callout","x":500,"y":300,"label":"Tip","text":"Click here","color":"#22C55E","ttl_ms":4000}',
        '{"type":"add_annotation","id":"a2","kind":"box","x":100,"y":100,"width":200,"height":80}',
        '{"type":"add_annotation","id":"a3","kind":"circle","x":400,"y":400,"radius":35}',
        '{"type":"add_annotation","id":"a4","kind":"arrow","x":100,"y":100,"x2":300,"y2":300,"label":"Go"}',
        '{"type":"add_annotation","id":"a5","kind":"cursor_ring","x":500,"y":500,"radius":20}',
        '{"type":"clear_annotations","ids":["a1"]}',
        '{"type":"show_confirm","action_id":"act-1","summary":"Delete file","risk_reason":"Permanent"}',
        '{"type":"hide_confirm","action_id":"act-1"}',
        '{"type":"quit"}',
    ]
    for line in sample_lines:
        parsed = parse_command_line(line)
        assert parsed["type"] in VALID_COMMAND_TYPES

    assert parse_hex_color("#38BDF8")[2] > 0.9
    assert norm_to_px(500, 2000) == 1000.0

    # Verify Cairo glowing orb renders cleanly across all states & draws nothing in standby
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, ORB_CANVAS_SIZE, ORB_CANVAS_SIZE)
    ctx = cairo.Context(surface)
    draw_glowing_orb(
        ctx,
        cairo,
        float(ORB_CANVAS_SIZE),
        float(ORB_CANVAS_SIZE),
        "standby",
        1.0,
        energy=1.0,
        pulse_progress=0.25,
    )
    assert not any(surface.get_data()), "standby orb must render 100% transparent"
    for st in ("listening", "thinking", "acting", "paused", "confirming", "error", "idle"):
        draw_glowing_orb(
            ctx,
            cairo,
            float(ORB_CANVAS_SIZE),
            float(ORB_CANVAS_SIZE),
            st,
            1.25,
            energy=0.9,
            pulse_progress=0.25 if st == "acting" else None,
            pulse_rgb=parse_hex_color("#22C55E") if st == "acting" else None,
        )
        assert any(surface.get_data()), f"orb must render visible pixels in state {st!r}"

    summary = {
        "ok": True,
        "gtk": f"{Gtk.get_major_version()}.{Gtk.get_minor_version()}",
        "layer_shell": True,
        "cairo_region": True,
        "orb_verified": True,
        "commands_verified": len(sample_lines),
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Jarvis GTK4 layer-shell transparent overlay."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify GI/Gtk4LayerShell imports and JSON parser without opening a display.",
    )
    parser.add_argument(
        "--double-esc-window",
        type=float,
        default=1.0,
        help="Seconds window for double-Esc emergency stop (default: 1.0).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="Jarvis",
        help="Assistant display name shown in standby chip and prompt placeholder (default: Jarvis).",
    )
    parser.add_argument(
        "--wake-word",
        type=str,
        default="hey jarvis",
        help='Wake phrase shown in standby mode (default: "hey jarvis").',
    )
    args = parser.parse_args(argv)

    if args.check:
        return run_self_check()

    mods = _load_gtk_modules()
    overlay = JarvisOverlayApp(
        mods,
        double_esc_window_s=args.double_esc_window,
        assistant_name=args.name,
        wake_word=args.wake_word,
    )
    return overlay.run()


if __name__ == "__main__":
    raise SystemExit(main())
