"""Fast visual click-miss detection, 2x zoomed crosshair cropping, and UI element grounding.

Provides zero-cloud-cost primitives used to make clicking pixel-accurate without
slowing down fast turns:
- ``detect_click_miss``: <2ms numpy L1 diff across both a local ROI around the click
  and the full downscaled screen to tell whether a click had any visual effect.
- ``make_zoomed_crosshair_crop`` + ``remap_crop_coords``: crops a 2x zoomed region
  around a missed click with a crisp red crosshair and remaps refined coordinates back
  into full-screen ``0..1000`` normalized space.
- ``UIElement``, ``match_ui_element``, ``format_elements_context``: structured AT-SPI
  and Chrome CDP element grounding and prompt formatting.
"""

from __future__ import annotations

import io
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

from jarvis.protocol import ActiveWindowInfo, MonitorInfo, ScreenFrame

_GLOBAL_DIFF_SIZE: tuple[int, int] = (160, 90)
_ROI_DIFF_SIZE: tuple[int, int] = (64, 64)
_ROI_FRACTION: float = 0.12

_STOP_WORDS: frozenset[str] = frozenset(
    {"the", "a", "an", "on", "in", "at", "to", "of", "click", "press", "tap", "hit", "select", "this", "that"}
)

_ROLE_HINTS: dict[str, frozenset[str]] = {
    "button": frozenset({"button", "push button", "push-button", "toggle button", "icon"}),
    "btn": frozenset({"button", "push button", "push-button"}),
    "icon": frozenset({"button", "push button", "icon", "image"}),
    "link": frozenset({"link", "hyperlink", "a"}),
    "tab": frozenset({"tab", "page tab", "page-tab"}),
    "input": frozenset({"textbox", "entry", "text", "searchbox", "input", "combobox"}),
    "field": frozenset({"textbox", "entry", "text", "searchbox", "input", "combobox"}),
    "box": frozenset({"textbox", "entry", "searchbox", "checkbox", "combobox", "input"}),
    "checkbox": frozenset({"checkbox", "check box", "check-box"}),
    "menu": frozenset({"menu", "menuitem", "menu item", "menu-item"}),
}

_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"close", "x", "×", "✕", "✖", "dismiss", "cancel", "no thanks", "skip"}),
    frozenset({"sign in", "signin", "log in", "login"}),
    frozenset({"sign up", "signup", "register", "create account"}),
    frozenset({"compose", "new email", "new message", "new mail"}),
    frozenset({"search", "find"}),
    frozenset({"accept", "agree", "allow", "accept all", "got it", "ok", "okay"}),
    frozenset({"reject", "decline", "reject all", "deny"}),
    frozenset({"settings", "preferences", "options", "gear"}),
    frozenset({"submit", "continue", "next"}),
)


@dataclass(frozen=True)
class UIElement:
    """Interactive desktop or web UI element in normalized ``0..1000`` screen coordinates."""

    name: str
    role: str
    norm_x: int
    norm_y: int
    norm_w: int
    norm_h: int
    source: Literal["at_spi", "cdp"]
    confidence: float = 1.0


def _decode_gray_and_roi(
    frame: ScreenFrame,
    norm_x: int,
    norm_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode frame into a downscaled global grayscale array and a local ROI grayscale patch."""
    nx = max(0, min(1000, int(norm_x)))
    ny = max(0, min(1000, int(norm_y)))

    with Image.open(io.BytesIO(frame.jpeg_bytes)) as img:
        w, h = img.size
        half_w = max(4.0, (w * _ROI_FRACTION) / 2.0)
        half_h = max(4.0, (h * _ROI_FRACTION) / 2.0)
        cx = (nx / 1000.0) * max(1, w - 1)
        cy = (ny / 1000.0) * max(1, h - 1)

        rx0 = max(0, min(w - 1, int(round(cx - half_w))))
        ry0 = max(0, min(h - 1, int(round(cy - half_h))))
        rx1 = max(rx0 + 1, min(w, int(round(cx + half_w))))
        ry1 = max(ry0 + 1, min(h, int(round(cy + half_h))))

        gray = img.convert("L")
        roi_patch = gray.crop((rx0, ry0, rx1, ry1)).resize(
            _ROI_DIFF_SIZE,
            Image.Resampling.BILINEAR,
        )
        global_thumb = gray.resize(_GLOBAL_DIFF_SIZE, Image.Resampling.BILINEAR)

    return (
        np.asarray(global_thumb, dtype=np.float32),
        np.asarray(roi_patch, dtype=np.float32),
    )


def detect_click_miss(
    before_frame: ScreenFrame,
    after_frame: ScreenFrame,
    norm_x: int,
    norm_y: int,
    *,
    local_threshold: float = 0.006,
    global_threshold: float = 0.004,
) -> tuple[bool, float]:
    """Detect whether a click at ``(norm_x, norm_y)`` had no visual effect (<2ms).

    Computes normalized L1 differences on both a local ~12% ROI centered on the click
    and the full downscaled screen. Returns ``(missed=True, roi_diff)`` ONLY when BOTH
    ``roi_diff < local_threshold`` AND ``global_diff < global_threshold``.
    """
    before_global, before_roi = _decode_gray_and_roi(before_frame, norm_x, norm_y)
    after_global, after_roi = _decode_gray_and_roi(after_frame, norm_x, norm_y)

    roi_diff = float(np.mean(np.abs(after_roi - before_roi)) / 255.0)
    global_diff = float(np.mean(np.abs(after_global - before_global)) / 255.0)
    roi_diff = max(0.0, min(1.0, roi_diff))
    global_diff = max(0.0, min(1.0, global_diff))

    missed = (roi_diff < local_threshold) and (global_diff < global_threshold)
    return missed, roi_diff


def make_zoomed_crosshair_crop(
    frame: ScreenFrame,
    norm_x: int,
    norm_y: int,
    *,
    zoom: float = 2.0,
    output_size: int = 512,
) -> tuple[bytes, dict[str, float]]:
    """Crop a zoomed region around ``(norm_x, norm_y)`` with a crisp red click crosshair.

    Returns ``(png_bytes, crop_box)`` where ``crop_box`` has ``{"x0", "y0", "x1", "y1"}``
    in ``0..1000`` full-screen normalized coordinates for exact remapping.
    """
    nx = max(0, min(1000, int(norm_x)))
    ny = max(0, min(1000, int(norm_y)))
    effective_zoom = max(1.0, float(zoom))
    span = 1000.0 / effective_zoom
    half = span / 2.0

    x0 = max(0.0, min(1000.0 - span, nx - half))
    y0 = max(0.0, min(1000.0 - span, ny - half))
    x1 = min(1000.0, x0 + span)
    y1 = min(1000.0, y0 + span)

    with Image.open(io.BytesIO(frame.jpeg_bytes)) as opened:
        img = opened.convert("RGB")
        w, h = img.size

        px0 = max(0, min(w - 1, int(round((x0 / 1000.0) * w))))
        py0 = max(0, min(h - 1, int(round((y0 / 1000.0) * h))))
        px1 = max(px0 + 1, min(w, int(round((x1 / 1000.0) * w))))
        py1 = max(py0 + 1, min(h, int(round((y1 / 1000.0) * h))))

        # Store exact normalized bounds corresponding to the cropped pixels
        crop_box: dict[str, float] = {
            "x0": (px0 / float(w)) * 1000.0,
            "y0": (py0 / float(h)) * 1000.0,
            "x1": (px1 / float(w)) * 1000.0,
            "y1": (py1 / float(h)) * 1000.0,
        }

        cropped = img.crop((px0, py0, px1, py1))

    cw, ch = cropped.size
    target_max = max(64, int(output_size))
    if cw >= ch:
        out_w = target_max
        out_h = max(1, int(round(target_max * (ch / float(cw)))))
    else:
        out_h = target_max
        out_w = max(1, int(round(target_max * (cw / float(ch)))))

    zoomed = cropped.resize((out_w, out_h), Image.Resampling.BICUBIC)

    # Compute exact click location inside the zoomed crop
    box_w = max(1e-6, crop_box["x1"] - crop_box["x0"])
    box_h = max(1e-6, crop_box["y1"] - crop_box["y0"])
    cx = int(round(((nx - crop_box["x0"]) / box_w) * max(1, out_w - 1)))
    cy = int(round(((ny - crop_box["y0"]) / box_h) * max(1, out_h - 1)))

    # Draw crisp red crosshair + circle around where click #1 landed
    draw = ImageDraw.Draw(zoomed)
    red = (239, 68, 68)
    white = (255, 255, 255)
    ring_r = max(10, min(18, out_w // 32))
    arm = ring_r + 8
    gap = 4

    # Subtle white halo under red lines so crosshair is visible on dark & light UIs
    draw.ellipse((cx - ring_r - 1, cy - ring_r - 1, cx + ring_r + 1, cy + ring_r + 1), outline=white, width=3)
    draw.ellipse((cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r), outline=red, width=2)
    draw.line((cx - arm, cy, cx - gap, cy), fill=red, width=2)
    draw.line((cx + gap, cy, cx + arm, cy), fill=red, width=2)
    draw.line((cx, cy - arm, cx, cy - gap), fill=red, width=2)
    draw.line((cx, cy + gap, cx, cy + arm), fill=red, width=2)

    buf = io.BytesIO()
    zoomed.save(buf, format="PNG", compress_level=1)
    return buf.getvalue(), crop_box


def remap_crop_coords(
    crop_norm_x: int,
    crop_norm_y: int,
    crop_box: dict[str, float],
) -> tuple[int, int]:
    """Map ``0..1000`` coordinates inside a zoomed crop back to full-screen ``0..1000``."""
    cx = max(0, min(1000, int(crop_norm_x)))
    cy = max(0, min(1000, int(crop_norm_y)))
    x0 = float(crop_box["x0"])
    y0 = float(crop_box["y0"])
    x1 = float(crop_box["x1"])
    y1 = float(crop_box["y1"])

    full_x = int(round(x0 + (cx / 1000.0) * (x1 - x0)))
    full_y = int(round(y0 + (cy / 1000.0) * (y1 - y0)))
    return max(0, min(1000, full_x)), max(0, min(1000, full_y))


def make_active_window_crop(
    frame: ScreenFrame,
    monitor: MonitorInfo,
    active_window: ActiveWindowInfo,
    *,
    padding_ratio: float = 0.02,
    min_area_ratio: float = 0.08,
    max_area_ratio: float = 0.78,
) -> tuple[bytes, dict[str, float]] | None:
    """Crop ``frame`` tightly around a non-fullscreen tiled/floating active window.

    Returns ``(jpeg_bytes, crop_box)`` where ``crop_box`` uses full-screen ``0..1000``
    normalized coordinates (directly compatible with ``remap_crop_coords``), or ``None``
    when the window is invalid, too small (``< min_area_ratio``), or effectively
    fullscreen (``> max_area_ratio``).
    """
    if active_window.width <= 0 or active_window.height <= 0:
        return None

    scale = monitor.scale if monitor.scale > 0.0 else 1.0
    mon_w = max(1.0, monitor.width / scale)
    mon_h = max(1.0, monitor.height / scale)

    wx0 = max(0.0, min(mon_w, float(active_window.x - monitor.x)))
    wy0 = max(0.0, min(mon_h, float(active_window.y - monitor.y)))
    wx1 = max(0.0, min(mon_w, float(active_window.x + active_window.width - monitor.x)))
    wy1 = max(0.0, min(mon_h, float(active_window.y + active_window.height - monitor.y)))

    if wx1 <= wx0 or wy1 <= wy0:
        return None

    area_ratio = ((wx1 - wx0) * (wy1 - wy0)) / (mon_w * mon_h)
    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        return None

    pad = max(0.0, float(padding_ratio))
    pad_x = mon_w * pad
    pad_y = mon_h * pad

    nx0 = max(0.0, ((wx0 - pad_x) / mon_w) * 1000.0)
    ny0 = max(0.0, ((wy0 - pad_y) / mon_h) * 1000.0)
    nx1 = min(1000.0, ((wx1 + pad_x) / mon_w) * 1000.0)
    ny1 = min(1000.0, ((wy1 + pad_y) / mon_h) * 1000.0)

    with Image.open(io.BytesIO(frame.jpeg_bytes)) as opened:
        img = opened.convert("RGB")
        w, h = img.size
        px0 = max(0, min(w - 1, int(round((nx0 / 1000.0) * w))))
        py0 = max(0, min(h - 1, int(round((ny0 / 1000.0) * h))))
        px1 = max(px0 + 1, min(w, int(round((nx1 / 1000.0) * w))))
        py1 = max(py0 + 1, min(h, int(round((ny1 / 1000.0) * h))))

        crop_box: dict[str, float] = {
            "x0": (px0 / float(w)) * 1000.0,
            "y0": (py0 / float(h)) * 1000.0,
            "x1": (px1 / float(w)) * 1000.0,
            "y1": (py1 / float(h)) * 1000.0,
        }
        cropped = img.crop((px0, py0, px1, py1))

    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=80, optimize=False)
    return buf.getvalue(), crop_box


def _tokenize_label(text: str) -> list[str]:
    low = text.strip().lower()
    # Preserve single symbol × / ✕ / ✖
    if low in ("×", "✕", "✖", "x"):
        return [low]
    return re.findall(r"[a-z0-9×✕✖]+", low)


def _synonym_set(label: str) -> frozenset[str]:
    norm = " ".join(_tokenize_label(label))
    for group in _SYNONYM_GROUPS:
        if norm in group or label.strip().lower() in group:
            return group
    return frozenset()


def match_ui_element(
    elements: Sequence[UIElement],
    description: str,
    *,
    min_score: float = 0.68,
) -> UIElement | None:
    """Match a natural-language UI target description against discovered ``UIElement``s.

    Returns the highest-scoring ``UIElement`` when above ``min_score`` and unambiguous,
    or ``None`` if no confident unique match exists.
    """
    if not elements or not description or not description.strip():
        return None

    raw_tokens = _tokenize_label(description)
    if not raw_tokens:
        return None

    desired_roles: set[str] = set()
    content_tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _ROLE_HINTS:
            desired_roles.update(_ROLE_HINTS[tok])
        elif tok not in _STOP_WORDS:
            content_tokens.append(tok)

    if not content_tokens:
        # Query was purely a role (e.g. "button") -> too ambiguous to pick blindly
        return None

    query_phrase = " ".join(content_tokens)
    query_syns = _synonym_set(query_phrase)
    if not query_syns and len(content_tokens) == 1:
        query_syns = _synonym_set(content_tokens[0])

    scored: list[tuple[float, UIElement]] = []
    for elem in elements:
        elem_name_raw = elem.name.strip().lower()
        elem_tokens = [t for t in _tokenize_label(elem.name) if t not in _STOP_WORDS]
        elem_phrase = " ".join(elem_tokens) or elem_name_raw
        if not elem_phrase:
            continue

        score = 0.0
        if elem_phrase == query_phrase or elem_name_raw == query_phrase:
            score = 1.0
        else:
            elem_syns = _synonym_set(elem_phrase)
            if not elem_syns and elem_name_raw:
                elem_syns = _synonym_set(elem_name_raw)

            if query_syns and elem_syns and query_syns == elem_syns:
                score = 0.92
            elif query_syns and any(t in query_syns for t in elem_tokens):
                score = 0.84
            elif query_phrase in elem_phrase or elem_phrase in query_phrase:
                shorter = min(len(query_phrase), len(elem_phrase))
                longer = max(len(query_phrase), len(elem_phrase))
                # Avoid matching single-letter "x" inside "next" or "text"!
                if shorter >= 2 or (shorter == 1 and elem_phrase == query_phrase):
                    score = 0.72 + 0.18 * (shorter / float(max(1, longer)))
            else:
                q_set = set(content_tokens)
                e_set = set(elem_tokens)
                overlap = q_set & e_set
                if overlap:
                    coverage = len(overlap) / float(len(q_set))
                    jaccard = len(overlap) / float(len(q_set | e_set))
                    score = 0.55 * coverage + 0.35 * jaccard

        if score <= 0.0:
            continue

        role_low = elem.role.strip().lower()
        if desired_roles:
            if role_low in desired_roles or any(r in role_low for r in desired_roles):
                score = min(1.0, score + 0.07)
            else:
                score = max(0.0, score - 0.12)

        score *= max(0.0, min(1.0, float(elem.confidence)))
        if score >= min_score:
            scored.append((score, elem))

    if not scored:
        return None

    scored.sort(key=lambda pair: pair[0], reverse=True)
    best_score, best_elem = scored[0]

    # Ambiguity check: if two spatially distinct elements tie closely and aren't exact matches,
    # return None so the vision model disambiguates visually rather than guessing.
    if len(scored) >= 2 and best_score < 0.98:
        second_score, second_elem = scored[1]
        dist = math.hypot(best_elem.norm_x - second_elem.norm_x, best_elem.norm_y - second_elem.norm_y)
        if (best_score - second_score) < 0.04 and dist > 30.0:
            return None

    return best_elem


def format_elements_context(
    elements: Sequence[UIElement],
    *,
    max_items: int = 20,
) -> str:
    """Format discovered ``UIElement``s into compact, token-efficient prompt lines."""
    if not elements or max_items <= 0:
        return ""

    seen: set[tuple[str, str, int, int]] = set()
    lines: list[str] = []
    for elem in elements:
        name = " ".join(elem.name.strip().split())
        if not name:
            continue
        role = elem.role.strip().lower() or "element"
        key = (role, name.lower(), elem.norm_x // 10, elem.norm_y // 10)
        if key in seen:
            continue
        seen.add(key)
        clipped = name[:48] + ("..." if len(name) > 48 else "")
        lines.append(f'- [{role}] "{clipped}" at ({elem.norm_x}, {elem.norm_y})')
        if len(lines) >= max_items:
            break

    return "\n".join(lines)
