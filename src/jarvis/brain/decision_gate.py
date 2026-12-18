"""Stage 1 fast multimodal router and safety gate for Jarvis.

Provides:
- :class:`GeminiDecisionGate`: Single-pass sub-200ms multimodal evaluator built on
  Google's ``v1beta`` Decisions API (``gemini-decision-2``) evaluating 4 parallel
  closed-set questions (``should_act``, ``intent``, ``risk``, ``route_tier``).
- :class:`HeuristicDecisionGate`: Fast deterministic local fallback used in
  ``mock`` / ``local_vlm`` modes or when the Decisions API fails transiently.
- :func:`create_decision_gate`: Factory selecting the appropriate gate from
  :class:`~jarvis.config.JarvisConfig`.
"""

from __future__ import annotations

import base64
import io
import logging
import re
import time
from collections.abc import Sequence
from typing import Any, Protocol

from google import genai
from PIL import Image

from jarvis.config import JarvisConfig
from jarvis.desktop.safety import is_dangerous_hotkey, is_dangerous_text
from jarvis.protocol import (
    DecisionIntent,
    DecisionVerdict,
    RiskLevel,
    RouteTier,
    ScreenFrame,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public protocol
# ---------------------------------------------------------------------------


class DecisionGate(Protocol):
    """Interface for Stage-1 fast routing and safety evaluation."""

    async def evaluate(
        self,
        transcript: str,
        is_final: bool = True,
        frame: ScreenFrame | None = None,
        recent_history: Sequence[str] | None = None,
    ) -> DecisionVerdict:
        """Evaluate live transcript + optional screen context into a verdict."""
        ...


# ---------------------------------------------------------------------------
# Decisions API question specification (v1beta, google-genai >= 3.10.0)
# ---------------------------------------------------------------------------

DECISION_IMAGE_MAX_WIDTH = 512
DECISION_IMAGE_JPEG_QUALITY = 65

DEFAULT_ASSISTANT_NAME = "Jarvis"
RISK_CRITERIA: list[str] = ["safe", "caution", "destructive"]


def build_decision_questions(
    assistant_name: str = DEFAULT_ASSISTANT_NAME,
) -> dict[str, dict[str, Any]]:
    """Build the 4-question Decisions API schema personalized for ``assistant_name``."""
    name = (assistant_name or DEFAULT_ASSISTANT_NAME).strip() or DEFAULT_ASSISTANT_NAME
    return {
        "should_act": {
            "type": "noul",
            "instructions": (
                f"Should {name}, the silent desktop visual/control assistant, act or display an "
                "on-screen response right now? Support act-while-speaking: answer true on "
                "a partial transcript when the user's command, question, or stop request "
                "is already clear and actionable, and false for filler words, incomplete "
                "fragments, background chatter, or self-talk."
            ),
            "criteria": {
                "true_description": (
                    "Clear, actionable desktop command, screen question, coaching "
                    f"request, or stop/cancel instruction directed at {name}."
                ),
                "false_description": (
                    "Incomplete fragment, hesitation/filler, background noise, or "
                    f"speech not addressed to {name}."
                ),
            },
        },
        "intent": {
            "type": "choice",
            "instructions": (
                f"Classify the user's primary intent for {name} given the "
                "utterance, screen state, and recent history."
            ),
            "criteria": {
                "ignore": f"Not addressed to {name}, incomplete filler, or requires no action.",
                "overlay_answer": (
                    "Silent on-screen text explanation or answer only (reading, "
                    "explaining, or answering about the screen without controlling "
                    "mouse or keyboard)."
                ),
                "pc_control": (
                    "Execute mouse or keyboard desktop actions (clicking, typing, "
                    "scrolling, dragging, hotkeys, opening/closing apps, navigating "
                    "to websites or URLs in a browser), optionally with visual "
                    "overlay annotations."
                ),
                "coach_annotate": (
                    "Visually highlight, circle, point to, or guide the user on screen "
                    "without taking mouse or keyboard control."
                ),
                "stop_cancel": (
                    "User wants to immediately stop, cancel, pause, halt, or abort "
                    f"{name}."
                ),
            },
        },
        "risk": {
            "type": "score",
            "instructions": (
                "Rate the safety risk of the requested action on this desktop. "
                "Destructive includes deleting or wiping files, rm -rf, sending "
                "emails/messages/posts, making purchases or financial transfers, "
                "modifying credentials/passwords/permissions, or altering critical "
                "system settings."
            ),
            "criteria": list(RISK_CRITERIA),
        },
        "route_tier": {
            "type": "choice",
            "instructions": (
                "Choose whether fast single-step execution suffices or deeper "
                "multi-step reasoning is needed."
            ),
            "criteria": {
                "fast": (
                    "Direct single-step click, type, scroll, highlight, stop, or "
                    "concise visual explanation."
                ),
                "deep": (
                    "Complex multi-step workflow, debugging, multi-app coordination, "
                    "or nuanced multi-part analysis."
                ),
            },
        },
    }


DECISION_QUESTIONS: dict[str, dict[str, Any]] = build_decision_questions(
    DEFAULT_ASSISTANT_NAME
)


# ---------------------------------------------------------------------------
# Helpers for parsing Decisions API answers
# ---------------------------------------------------------------------------


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute or mapping key from an SDK model or mock dict."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parse_intent(raw: Any) -> DecisionIntent:
    if isinstance(raw, DecisionIntent):
        return raw
    text = str(raw or "ignore").strip().lower()
    for member in DecisionIntent:
        if member.value == text:
            return member
    return DecisionIntent.IGNORE


def _parse_route_tier(raw: Any) -> RouteTier:
    if isinstance(raw, RouteTier):
        return raw
    text = str(raw or "fast").strip().lower()
    return RouteTier.DEEP if text == "deep" else RouteTier.FAST


def _parse_risk_answer(risk_ans: Any) -> tuple[RiskLevel, dict[str, float]]:
    """Map a Decisions API ``ScoreAnswer`` (or dict) into a :class:`RiskLevel`."""
    extra_scores: dict[str, float] = {}
    if risk_ans is None:
        return RiskLevel.SAFE, extra_scores

    raw_score = _get_field(risk_ans, "score", None)
    confidence = _get_field(risk_ans, "confidence", None)
    legend = _get_field(risk_ans, "legend", None) or {}
    probabilities = _get_field(risk_ans, "probabilities", None) or {}

    if raw_score is not None:
        try:
            extra_scores["risk_score"] = float(raw_score)
        except (TypeError, ValueError):
            pass
    if confidence is not None:
        try:
            extra_scores["risk_confidence"] = float(confidence)
        except (TypeError, ValueError):
            pass

    resolved_probs: dict[str, float] = {}
    if isinstance(probabilities, dict) and probabilities:
        for key, prob in probabilities.items():
            label = str(legend.get(str(key), key) if isinstance(legend, dict) else key)
            label_norm = label.strip().lower()
            try:
                prob_f = float(prob)
            except (TypeError, ValueError):
                continue
            resolved_probs[label_norm] = prob_f
            if label_norm in RISK_CRITERIA:
                extra_scores[label_norm] = prob_f

    if resolved_probs:
        best_label = max(resolved_probs.items(), key=lambda item: item[1])[0]
        if best_label == "destructive":
            return RiskLevel.DESTRUCTIVE, extra_scores
        if best_label == "caution":
            return RiskLevel.CAUTION, extra_scores
        if best_label == "safe":
            return RiskLevel.SAFE, extra_scores

    if raw_score is not None:
        try:
            score_val = float(raw_score)
        except (TypeError, ValueError):
            return RiskLevel.SAFE, extra_scores
        if score_val > 1.0:
            idx = max(0, min(len(RISK_CRITERIA) - 1, round(score_val)))
            return RiskLevel(RISK_CRITERIA[idx]), extra_scores
        if score_val >= 0.67:
            return RiskLevel.DESTRUCTIVE, extra_scores
        if score_val >= 0.34:
            return RiskLevel.CAUTION, extra_scores
        return RiskLevel.SAFE, extra_scores

    return RiskLevel.SAFE, extra_scores


def _build_decision_context_text(
    transcript: str,
    is_final: bool,
    frame: ScreenFrame | None,
    recent_history: Sequence[str] | None,
) -> str:
    lines = [
        f"Utterance: {transcript.strip()}",
        f"Transcript status: {'final' if is_final else 'partial (user may still be speaking)'}",
    ]
    if frame is not None:
        lines.append(f"Screen: {frame.width}x{frame.height}, cursor=({frame.cursor_x}, {frame.cursor_y})")
        if frame.active_window is not None:
            win = frame.active_window
            win_desc = f"{win.title or 'untitled'} [{win.window_class or 'unknown'}]"
            lines.append(f"Active window: {win_desc}")
    if recent_history:
        tail = [item.strip() for item in recent_history[-5:] if item and item.strip()]
        if tail:
            lines.append("Recent turns:\n" + "\n".join(f"- {entry}" for entry in tail))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# HeuristicDecisionGate (fast deterministic local fallback)
# ---------------------------------------------------------------------------

_FILLER_RE = re.compile(
    r"^\s*(?:uh+|um+|hmm+|hm+|er+|ah+|oh+|ok(?:ay)?|well|so|like|just|wait|can you|could you|please)\s*[.!?…]*\s*$",
    re.IGNORECASE,
)

_STOP_CANCEL_RE = re.compile(
    r"\b(?:stop|cancel|abort|pause|halt|freeze|never\s*mind|nevermind|hands\s+off|stop\s+it|cancel\s+that|quit\s+assistant|shut\s+down\s+assistant)\b",
    re.IGNORECASE,
)

_DESTRUCTIVE_RE = re.compile(
    r"(?:\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\b|\b(?:delete|remove|erase|wipe|shred|format|purge|destroy|drop\s+table|empty\s+trash|uninstall|permanently)\b|\b(?:send\s+(?:this\s+|the\s+)?(?:email|mail|message|reply|dm|post|tweet)|submit\s+(?:payment|order)|purchase|buy\s+now|checkout|transfer\s+money|wire\s+funds)\b|\b(?:change\s+password|reset\s+password|revoke\s+(?:key|token|access)|chmod\s+777|kill\s+-9|dd\s+if=)\b)",
    re.IGNORECASE,
)

_CAUTION_RE = re.compile(
    r"\b(?:sudo|install|upgrade|overwrite|rename|move\s+file|close\s+(?:window|tab|app)|quit|restart|reboot|git\s+push|git\s+reset|commit|modify\s+config|edit\s+config)\b",
    re.IGNORECASE,
)

_COACH_RE = re.compile(
    r"\b(?:highlight|circle|point\s+(?:to|at)|arrow\s+to|show\s+me\s+where|where\s+is|where's|mark|annotate|outline|coach|guide\s+me)\b",
    re.IGNORECASE,
)

_PC_CONTROL_RE = re.compile(
    r"\b(?:click|double[\s-]click|right[\s-]click|tap|press|hit\s+(?:enter|escape|tab)|type|enter\s+text|write\s+into|scroll|drag|drop|open|launch|switch\s+to|focus|minimize|maximize|close|select|copy|paste|save|delete|remove|run|execute|go\s+to|navigate|browse\s+to|visit|search\s+for|look\s+up|fill|submit|send|hover|move\s+(?:mouse|cursor)|zoom|undo|redo|clear\s+annotations?)\b",
    re.IGNORECASE,
)

_OVERLAY_ANSWER_RE = re.compile(
    r"(?:\?|\b(?:explain|what\s+is|what's|whats|what\s+are|what\s+does|summarize|summary|read|describe|why|how\s+do\s+i|how\s+does|tell\s+me|translate|analyze|check|count|list|who\s+is|meaning\s+of|help\s+me\s+understand)\b)",
    re.IGNORECASE,
)

_DEEP_TIER_RE = re.compile(
    r"\b(?:step\s+by\s+step|and\s+then|workflow|debug|refactor|compare|across\s+multiple|multiple\s+windows|all\s+of\s+the|every\s+file|thoroughly|in\s+detail)\b",
    re.IGNORECASE,
)


_HOTKEY_MENTION_RE = re.compile(
    r"\b(?:(?:ctrl|control|alt|shift|super|meta|cmd|win)\s*\+\s*)+(?:[a-z0-9]+|f\d{1,2}|delete|del|backspace|enter|return)\b",
    re.IGNORECASE,
)


def _contains_dangerous_hotkey_mention(text: str) -> bool:
    for match in _HOTKEY_MENTION_RE.finditer(text):
        parts = [p.strip() for p in match.group(0).split("+") if p.strip()]
        if parts and is_dangerous_hotkey(parts)[0]:
            return True
    return False


class HeuristicDecisionGate:
    """Fast deterministic local decision gate for mock, local VLM, or fallback use."""

    def __init__(self, config: JarvisConfig) -> None:
        self.config = config

    async def evaluate(
        self,
        transcript: str,
        is_final: bool = True,
        frame: ScreenFrame | None = None,
        recent_history: Sequence[str] | None = None,
    ) -> DecisionVerdict:
        t0 = time.perf_counter()
        text = (transcript or "").strip()

        if not text or _FILLER_RE.match(text):
            return DecisionVerdict(
                should_act=False,
                intent=DecisionIntent.IGNORE,
                risk_level=RiskLevel.SAFE,
                needs_confirmation=False,
                route_tier=RouteTier.FAST,
                scores={"should_act": 0.05},
                latency_ms=_elapsed_ms(t0),
            )

        # 1. Immediate stop / cancel (even on partial transcripts — bypasses action)
        if _STOP_CANCEL_RE.search(text):
            return DecisionVerdict(
                should_act=False,
                intent=DecisionIntent.STOP_CANCEL,
                risk_level=RiskLevel.SAFE,
                needs_confirmation=False,
                route_tier=RouteTier.FAST,
                scores={"should_act": 0.99, "stop_cancel": 0.99},
                latency_ms=_elapsed_ms(t0),
            )

        # 2. Risk classification (unified desktop.safety + local patterns)
        if (
            is_dangerous_text(text)[0]
            or _DESTRUCTIVE_RE.search(text)
            or _contains_dangerous_hotkey_mention(text)
        ):
            risk_level = RiskLevel.DESTRUCTIVE
            risk_score = 0.95
        elif _CAUTION_RE.search(text):
            risk_level = RiskLevel.CAUTION
            risk_score = 0.55
        else:
            risk_level = RiskLevel.SAFE
            risk_score = 0.05

        # 3. Intent classification
        words = text.split()
        if _COACH_RE.search(text):
            intent = DecisionIntent.COACH_ANNOTATE
            should_act = True if is_final else len(words) >= 2
        elif _PC_CONTROL_RE.search(text) or risk_level == RiskLevel.DESTRUCTIVE:
            intent = DecisionIntent.PC_CONTROL
            should_act = True if is_final else len(words) >= 2
        elif _OVERLAY_ANSWER_RE.search(text):
            intent = DecisionIntent.OVERLAY_ANSWER
            # Wait for final transcript on open-ended questions unless clearly complete
            should_act = True if is_final else (text.endswith("?") and len(words) >= 3)
        else:
            if not is_final:
                return DecisionVerdict(
                    should_act=False,
                    intent=DecisionIntent.IGNORE,
                    risk_level=risk_level,
                    needs_confirmation=False,
                    route_tier=RouteTier.FAST,
                    scores={"should_act": 0.25, "risk_score": risk_score},
                    latency_ms=_elapsed_ms(t0),
                )
            intent = DecisionIntent.OVERLAY_ANSWER
            should_act = True

        # 4. Route tier
        route_tier = (
            RouteTier.DEEP
            if len(words) > 18 or _DEEP_TIER_RE.search(text)
            else RouteTier.FAST
        )

        needs_confirmation = bool(
            should_act
            and self.config.safety_confirm_destructive
            and risk_level == RiskLevel.DESTRUCTIVE
        )

        return DecisionVerdict(
            should_act=should_act,
            intent=intent,
            risk_level=risk_level,
            needs_confirmation=needs_confirmation,
            route_tier=route_tier,
            scores={
                "should_act": 0.92 if should_act else 0.25,
                "risk_score": risk_score,
                "destructive": 0.95 if risk_level == RiskLevel.DESTRUCTIVE else 0.05,
            },
            latency_ms=_elapsed_ms(t0),
        )


# ---------------------------------------------------------------------------
# GeminiDecisionGate (v1beta Decisions API, gemini-decision-2)
# ---------------------------------------------------------------------------


def _compress_decision_thumbnail(
    jpeg_bytes: bytes,
    *,
    max_width: int = DECISION_IMAGE_MAX_WIDTH,
    quality: int = DECISION_IMAGE_JPEG_QUALITY,
) -> bytes:
    """Downscale large screenshots to a fast compact JPEG thumbnail for decision routing."""
    if not jpeg_bytes or max_width <= 0:
        return jpeg_bytes
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            width, height = img.size
            if width <= max_width:
                return jpeg_bytes
            scale = max_width / float(width)
            new_size = (max_width, max(1, int(round(height * scale))))
            resized = img.convert("RGB").resize(new_size, Image.Resampling.BILINEAR)
            out = io.BytesIO()
            resized.save(out, format="JPEG", quality=quality, optimize=False)
            return out.getvalue()
    except Exception:
        return jpeg_bytes


class GeminiDecisionGate:
    """Single-pass sub-200ms multimodal router & safety gate via Decisions API.

    Uses ``genai.Client(api_key=..., http_options={"api_version": "v1beta"})``
    and ``await client.aio.decisions.create(...)`` matching ``google-genai==3.10.0``.
    Falls back cleanly to :class:`HeuristicDecisionGate` on transient API errors.
    """

    def __init__(
        self,
        config: JarvisConfig,
        *,
        client: Any | None = None,
        fallback: HeuristicDecisionGate | None = None,
        act_threshold: float = 0.5,
        partial_act_threshold: float = 0.72,
        max_image_width: int = DECISION_IMAGE_MAX_WIDTH,
        image_jpeg_quality: int = DECISION_IMAGE_JPEG_QUALITY,
    ) -> None:
        self.config = config
        self.client = (
            client
            if client is not None
            else genai.Client(
                api_key=config.gemini_api_key,
                http_options={"api_version": "v1beta"},
            )
        )
        self.fallback = fallback if fallback is not None else HeuristicDecisionGate(config)
        self.act_threshold = act_threshold
        self.partial_act_threshold = partial_act_threshold
        self.max_image_width = max_image_width
        self.image_jpeg_quality = image_jpeg_quality
        self._assistant_name = (
            str(getattr(config, "assistant_name", DEFAULT_ASSISTANT_NAME) or DEFAULT_ASSISTANT_NAME).strip()
            or DEFAULT_ASSISTANT_NAME
        )
        self._questions = build_decision_questions(self._assistant_name)
        self.last_metrics: dict[str, Any] = {}

    def build_input_payload(
        self,
        transcript: str,
        is_final: bool,
        frame: ScreenFrame | None,
        recent_history: Sequence[str] | None,
    ) -> list[dict[str, Any]]:
        """Construct the Decisions API multimodal ``input`` payload."""
        items: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": _build_decision_context_text(
                    transcript=transcript,
                    is_final=is_final,
                    frame=frame,
                    recent_history=recent_history,
                ),
            }
        ]
        if frame is not None and frame.jpeg_bytes:
            thumb_bytes = _compress_decision_thumbnail(
                frame.jpeg_bytes,
                max_width=self.max_image_width,
                quality=self.image_jpeg_quality,
            )
            items.append(
                {
                    "type": "image",
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(thumb_bytes).decode("ascii"),
                }
            )
        return items

    async def evaluate(
        self,
        transcript: str,
        is_final: bool = True,
        frame: ScreenFrame | None = None,
        recent_history: Sequence[str] | None = None,
    ) -> DecisionVerdict:
        t0 = time.perf_counter()
        if not transcript or not transcript.strip():
            return DecisionVerdict(
                should_act=False,
                intent=DecisionIntent.IGNORE,
                risk_level=RiskLevel.SAFE,
                needs_confirmation=False,
                route_tier=RouteTier.FAST,
                scores={"should_act": 0.0},
                latency_ms=_elapsed_ms(t0),
            )

        input_payload = self.build_input_payload(
            transcript=transcript,
            is_final=is_final,
            frame=frame,
            recent_history=recent_history,
        )
        img_bytes = (
            len(input_payload[1]["data"])
            if len(input_payload) > 1 and "data" in input_payload[1]
            else 0
        )

        try:
            response = await self.client.aio.decisions.create(
                model=self.config.decision_model,
                input=input_payload,
                questions=self._questions,
            )
        except Exception as exc:
            logger.warning(
                "Decisions API call failed (%s); falling back to HeuristicDecisionGate",
                exc,
            )
            verdict = await self.fallback.evaluate(
                transcript=transcript,
                is_final=is_final,
                frame=frame,
                recent_history=recent_history,
            )
            elapsed = _elapsed_ms(t0)
            self.last_metrics = {
                "model": f"{self.config.decision_model}(fallback)",
                "latency_ms": elapsed,
                "image_b64_bytes": img_bytes,
                "intent": verdict.intent.value,
                "should_act": verdict.should_act,
                "risk": verdict.risk_level.value,
                "route_tier": verdict.route_tier.value,
            }
            return verdict.model_copy(update={"latency_ms": elapsed})

        verdict = self._map_response(response, is_final=is_final, latency_ms=_elapsed_ms(t0))
        self.last_metrics = {
            "model": self.config.decision_model,
            "latency_ms": verdict.latency_ms,
            "image_b64_bytes": img_bytes,
            "intent": verdict.intent.value,
            "should_act": verdict.should_act,
            "risk": verdict.risk_level.value,
            "route_tier": verdict.route_tier.value,
        }
        logger.info(
            "DecisionGate[%s]: %.1fms should_act=%s intent=%s risk=%s tier=%s img_b64=%dB",
            self.config.decision_model,
            verdict.latency_ms,
            verdict.should_act,
            verdict.intent.value,
            verdict.risk_level.value,
            verdict.route_tier.value,
            img_bytes,
        )
        return verdict

    def _map_response(
        self,
        response: Any,
        *,
        is_final: bool,
        latency_ms: float,
    ) -> DecisionVerdict:
        answers = _get_field(response, "answers", None) or {}
        if not isinstance(answers, dict):
            answers = {}

        should_act_ans = answers.get("should_act")
        intent_ans = answers.get("intent")
        risk_ans = answers.get("risk")
        route_ans = answers.get("route_tier")

        scores: dict[str, float] = {}

        # 1. should_act (noul)
        noul_prob = float(_get_field(should_act_ans, "noul", 0.0) or 0.0)
        scores["should_act"] = noul_prob
        noul_conf = _get_field(should_act_ans, "confidence", None)
        if noul_conf is not None:
            scores["should_act_confidence"] = float(noul_conf)

        threshold = self.act_threshold if is_final else self.partial_act_threshold
        should_act = noul_prob >= threshold

        # 2. intent (choice)
        intent = _parse_intent(_get_field(intent_ans, "choice", "ignore"))
        intent_conf = _get_field(intent_ans, "confidence", None)
        if intent_conf is not None:
            scores["intent_confidence"] = float(intent_conf)
        intent_probs = _get_field(intent_ans, "probabilities", None)
        if isinstance(intent_probs, dict):
            for label, prob in intent_probs.items():
                try:
                    scores[f"intent:{label}"] = float(prob)
                except (TypeError, ValueError):
                    pass

        # 3. risk (score)
        risk_level, risk_scores = _parse_risk_answer(risk_ans)
        scores.update(risk_scores)

        # 4. route_tier (choice)
        route_tier = _parse_route_tier(_get_field(route_ans, "choice", "fast"))
        route_conf = _get_field(route_ans, "confidence", None)
        if route_conf is not None:
            scores["route_confidence"] = float(route_conf)

        # 5. Enforce safety & bypass invariants
        if intent == DecisionIntent.STOP_CANCEL:
            # Stop/cancel immediately bypasses action execution and confirmation.
            return DecisionVerdict(
                should_act=False,
                intent=DecisionIntent.STOP_CANCEL,
                risk_level=RiskLevel.SAFE,
                needs_confirmation=False,
                route_tier=RouteTier.FAST,
                scores=scores,
                latency_ms=latency_ms,
            )

        if intent == DecisionIntent.IGNORE:
            should_act = False

        needs_confirmation = bool(
            should_act
            and self.config.safety_confirm_destructive
            and risk_level == RiskLevel.DESTRUCTIVE
        )

        return DecisionVerdict(
            should_act=should_act,
            intent=intent,
            risk_level=risk_level,
            needs_confirmation=needs_confirmation,
            route_tier=route_tier,
            scores=scores,
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_decision_gate(
    config: JarvisConfig,
    *,
    client: Any | None = None,
) -> DecisionGate:
    """Create the appropriate Stage-1 decision gate for ``config.effective_mode``."""
    if config.effective_mode == "gemini":
        return GeminiDecisionGate(config, client=client)
    return HeuristicDecisionGate(config)


def _elapsed_ms(start: float) -> float:
    return round(max(0.0, (time.perf_counter() - start) * 1000.0), 3)
