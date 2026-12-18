"""On-demand local GPU click grounder (Qwen3.5-9B via ``llama-server``).

Designed for NVIDIA RTX 3060 (12 GB VRAM) with **strict 0 MB VRAM in standby**:
- Never loads anything in ``__init__``.
- On ``start()`` (called only when Jarvis wakes): checks installed files and
  checks free GPU VRAM via ``nvidia-smi`` (skipping load if a game/GPU app
  leaves less than ``local_grounder_min_free_vram_mb``, default 8500 MB), then
  spawns ``llama-server`` and polls ``GET /health`` in a background task so
  wake-up is NEVER blocked.
- While loading (``is_ready == False``), ``ground_click()`` and
  ``refine_missed_click()`` return ``None`` in 0 ms so the orchestrator falls
  back seamlessly to cloud Gemini.
- On ``stop()`` (called immediately on standby/sleep/exit): terminates
  ``llama-server`` cleanly (``SIGTERM`` -> 3s -> ``SIGKILL``) to release 100%
  of GPU VRAM.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import io
import logging
import os
import re
import shutil
import subprocess
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from jarvis.brain.action_agent import _clamp_int, _extract_json_object
from jarvis.config import JarvisConfig
from jarvis.protocol import ScreenFrame

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Verified Hugging Face GGUF constants & defaults (Qwen3.5-9B)
# ---------------------------------------------------------------------------

DEFAULT_GROUNDER_DIR = (
    Path.home() / ".local" / "share" / "jarvis" / "models" / "grounder"
)
QWEN35_HF_REPO = "unsloth/Qwen3.5-9B-GGUF"
QWEN35_HF_REVISION = os.environ.get("JARVIS_GROUNDER_HF_REVISION", "").strip() or "main"
QWEN35_MODEL_FILENAME = "Qwen3.5-9B-Q4_K_M.gguf"
QWEN35_MMPROJ_FILENAME = "mmproj-F16.gguf"
QWEN35_MODEL_URL = (
    f"https://huggingface.co/{QWEN35_HF_REPO}/resolve/{QWEN35_HF_REVISION}/{QWEN35_MODEL_FILENAME}"
)
QWEN35_MMPROJ_URL = (
    f"https://huggingface.co/{QWEN35_HF_REPO}/resolve/{QWEN35_HF_REVISION}/{QWEN35_MMPROJ_FILENAME}"
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

DEFAULT_GROUNDER_HOST = "127.0.0.1"
DEFAULT_GROUNDER_PORT = 8089
DEFAULT_MIN_FREE_VRAM_MB = 8500
DEFAULT_GROUNDER_GPU_INDEX = 0
DEFAULT_GROUNDER_THREADS = 6
DEFAULT_GROUNDER_MAX_IMAGE_DIM = 1920
BUILD_SCRIPT_REL_PATH = "scripts/build_llama_rtx3060.sh"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

CLICK_COORD_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "click_coord",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "found": {"type": "boolean"},
                "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                "y": {"type": "integer", "minimum": 0, "maximum": 1000},
            },
            "required": ["found", "x", "y"],
            "additionalProperties": False,
        },
    },
}


# ---------------------------------------------------------------------------
# File discovery, VRAM probing, and setup helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GrounderFiles:
    model_path: Path | None
    mmproj_path: Path | None
    llama_server_bin: str | None

    @property
    def is_complete(self) -> bool:
        return bool(self.model_path and self.mmproj_path and self.llama_server_bin)


def _resolve_grounder_dir(models_dir: Path | None = None) -> Path:
    if models_dir is not None:
        return models_dir.expanduser()
    env_dir = os.environ.get("JARVIS_GROUNDER_MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return DEFAULT_GROUNDER_DIR


def _pick_gguf(files: list[Path], *, want_mmproj: bool) -> Path | None:
    if want_mmproj:
        candidates = [p for p in files if "mmproj" in p.name.lower()]
        if not candidates:
            return None
        candidates.sort(
            key=lambda p: (
                0 if p.name.lower() == QWEN35_MMPROJ_FILENAME.lower() else 1,
                0 if "f16" in p.name.lower() else 1,
                p.name.lower(),
            )
        )
        return candidates[0]

    candidates = [p for p in files if "mmproj" not in p.name.lower()]
    if not candidates:
        return None
    candidates.sort(
        key=lambda p: (
            0 if p.name.lower() == QWEN35_MODEL_FILENAME.lower() else 1,
            0 if ("qwen3.5" in p.name.lower() and "q4_k_m" in p.name.lower()) else 1,
            0 if "q4_k_m" in p.name.lower() else 1,
            p.name.lower(),
        )
    )
    return candidates[0]


def find_local_grounder_files(
    config: JarvisConfig | None = None,
    *,
    models_dir: Path | None = None,
) -> GrounderFiles:
    """Locate ``llama-server``, Qwen3.5-9B GGUF weights, and ``mmproj`` GGUF."""
    llama_bin = shutil.which("llama-server")
    if not llama_bin:
        local_bin = Path.home() / ".local" / "bin" / "llama-server"
        if local_bin.is_file() and os.access(local_bin, os.X_OK):
            llama_bin = str(local_bin)

    model_path: Path | None = None
    mmproj_path: Path | None = None

    if config is not None:
        cfg_model = str(getattr(config, "local_grounder_model_path", "") or "").strip()
        cfg_mmproj = str(getattr(config, "local_grounder_mmproj_path", "") or "").strip()
        if cfg_model:
            p = Path(cfg_model).expanduser()
            if p.is_file():
                model_path = p
        if cfg_mmproj:
            p = Path(cfg_mmproj).expanduser()
            if p.is_file():
                mmproj_path = p

    search_dir = _resolve_grounder_dir(models_dir)
    if (model_path is None or mmproj_path is None) and search_dir.is_dir():
        ggufs = [p for p in search_dir.iterdir() if p.is_file() and p.suffix.lower() == ".gguf"]
        if model_path is None:
            model_path = _pick_gguf(ggufs, want_mmproj=False)
        if mmproj_path is None:
            mmproj_path = _pick_gguf(ggufs, want_mmproj=True)

    return GrounderFiles(
        model_path=model_path,
        mmproj_path=mmproj_path,
        llama_server_bin=llama_bin,
    )


def query_free_vram_mb(
    gpu_index: int = DEFAULT_GROUNDER_GPU_INDEX,
    *,
    timeout_s: float = 2.0,
) -> int | None:
    """Return free VRAM in MiB for ``gpu_index`` (default GPU 0 / RTX 3060) via ``nvidia-smi``."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [
                smi,
                "-i",
                str(gpu_index),
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    for line in (proc.stdout or "").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        try:
            return int(round(float(cleaned.split(",")[0].strip())))
        except ValueError:
            continue
    return None


def get_grounder_setup_info(
    config: JarvisConfig | None = None,
    *,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Return diagnostic and setup information for ``doctor`` and ``grounder-setup``."""
    target_dir = _resolve_grounder_dir(models_dir)
    files = find_local_grounder_files(config, models_dir=target_dir)
    free_vram = query_free_vram_mb()
    min_vram = int(
        getattr(config, "local_grounder_min_free_vram_mb", DEFAULT_MIN_FREE_VRAM_MB)
        if config is not None
        else DEFAULT_MIN_FREE_VRAM_MB
    )
    external_url = (
        str(getattr(config, "local_grounder_url", "") or "").strip()
        if config is not None
        else ""
    )

    return {
        "models_dir": str(target_dir),
        "llama_server_bin": files.llama_server_bin,
        "model_path": str(files.model_path) if files.model_path else None,
        "mmproj_path": str(files.mmproj_path) if files.mmproj_path else None,
        "external_url": external_url or None,
        "free_vram_mb": free_vram,
        "min_free_vram_mb": min_vram,
        "vram_sufficient": (free_vram is None or free_vram >= min_vram),
        "ready_to_launch": bool(external_url or files.is_complete),
        "hf_repo": QWEN35_HF_REPO,
        "model_filename": QWEN35_MODEL_FILENAME,
        "mmproj_filename": QWEN35_MMPROJ_FILENAME,
        "model_url": QWEN35_MODEL_URL,
        "mmproj_url": QWEN35_MMPROJ_URL,
        "build_script": BUILD_SCRIPT_REL_PATH,
        "install_hint": (
            f"Build native RTX 3060 (Ampere sm_86) llama-server via `./{BUILD_SCRIPT_REL_PATH}` "
            "(installs to `~/.local/bin/llama-server`), or install via `yay -S llama.cpp-cuda`"
        ),
        "download_hint": (
            "Download Qwen3.5-9B GGUF + mmproj via `uv run jarvis grounder-setup --download` "
            f"or `hf download {QWEN35_HF_REPO} {QWEN35_MODEL_FILENAME} {QWEN35_MMPROJ_FILENAME} "
            f"--local-dir {target_dir}`"
        ),
    }


def _extract_hf_sha256(headers: Any) -> str | None:
    """Extract official 64-hex SHA-256 from Hugging Face's ``X-Linked-Etag`` header."""
    raw = str(headers.get("x-linked-etag") or "").strip()
    if raw.startswith("W/"):
        raw = raw[2:].strip()
    raw = raw.strip('"').strip("'").strip()
    if _SHA256_HEX_RE.match(raw):
        return raw.lower()
    return None


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


async def download_qwen35_grounder_models(
    target_dir: Path | None = None,
    *,
    progress_callback: Callable[[str, int, int | None], None] | None = None,
    http_client: httpx.AsyncClient | None = None,
    overwrite: bool = False,
    revision: str | None = None,
    expected_sha256: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    """Stream-download verified ``Qwen3.5-9B-Q4_K_M.gguf`` + ``mmproj-F16.gguf`` with SHA-256 checks."""
    dest_dir = _resolve_grounder_dir(target_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    rev = (revision or QWEN35_HF_REVISION or "main").strip() or "main"
    targets = [
        (
            QWEN35_MODEL_FILENAME,
            f"https://huggingface.co/{QWEN35_HF_REPO}/resolve/{rev}/{QWEN35_MODEL_FILENAME}",
        ),
        (
            QWEN35_MMPROJ_FILENAME,
            f"https://huggingface.co/{QWEN35_HF_REPO}/resolve/{rev}/{QWEN35_MMPROJ_FILENAME}",
        ),
    ]

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(follow_redirects=True, timeout=None)
    paths: list[Path] = []
    try:
        for filename, url in targets:
            dest_path = dest_dir / filename
            pinned_hash = (
                str((expected_sha256 or {}).get(filename) or "").strip().lower() or None
            )
            if dest_path.is_file() and dest_path.stat().st_size > 0 and not overwrite:
                if pinned_hash is not None:
                    existing_hash = _file_sha256(dest_path)
                    if existing_hash != pinned_hash:
                        raise ValueError(
                            f"SHA-256 mismatch for existing {filename}: "
                            f"expected {pinned_hash}, got {existing_hash}"
                        )
                if progress_callback is not None:
                    size = dest_path.stat().st_size
                    progress_callback(filename, size, size)
                paths.append(dest_path)
                continue

            part_path = dest_dir / f".{filename}.part"
            downloaded = 0
            hasher = hashlib.sha256()
            try:
                async with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    raw_len = resp.headers.get("content-length")
                    total_bytes = int(raw_len) if raw_len and raw_len.isdigit() else None
                    expected = pinned_hash or _extract_hf_sha256(resp.headers)
                    with part_path.open("wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            hasher.update(chunk)
                            downloaded += len(chunk)
                            if progress_callback is not None:
                                progress_callback(filename, downloaded, total_bytes)
                actual = hasher.hexdigest()
                if expected is not None and actual != expected:
                    part_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}"
                    )
                part_path.replace(dest_path)
                logger.info(
                    "Downloaded %s (sha256=%s%s)",
                    filename,
                    actual,
                    " verified" if expected else "",
                )
            except Exception:
                part_path.unlink(missing_ok=True)
                raise
            paths.append(dest_path)
    finally:
        if owns_client:
            await client.aclose()

    return paths[0], paths[1]


# ---------------------------------------------------------------------------
# Coordinate parsing & crop remapping helpers
# ---------------------------------------------------------------------------

_PAIR_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)")


def _parse_grounder_xy(raw_text: str) -> tuple[int, int] | None:
    """Parse ``{"x": int, "y": int, "found": true}`` (or point/bbox fallback) into 0..1000."""
    parsed = _extract_json_object(raw_text)
    if parsed is not None:
        if "found" in parsed and not bool(parsed.get("found")):
            return None
        if parsed.get("x") is not None and parsed.get("y") is not None:
            return (
                _clamp_int(parsed["x"], low=0, high=1000, default=500),
                _clamp_int(parsed["y"], low=0, high=1000, default=500),
            )
        point = parsed.get("point") or parsed.get("coordinates")
        if isinstance(point, list) and len(point) >= 2:
            return (
                _clamp_int(point[0], low=0, high=1000, default=500),
                _clamp_int(point[1], low=0, high=1000, default=500),
            )
        bbox = parsed.get("bbox") or parsed.get("bbox_2d")
        if isinstance(bbox, list) and len(bbox) >= 4:
            cx = (float(bbox[0]) + float(bbox[2])) / 2.0
            cy = (float(bbox[1]) + float(bbox[3])) / 2.0
            return (
                _clamp_int(cx, low=0, high=1000, default=500),
                _clamp_int(cy, low=0, high=1000, default=500),
            )
        return None

    low = (raw_text or "").lower()
    if "not found" in low or '"found": false' in low or "found: false" in low:
        return None
    m = _PAIR_RE.search(raw_text or "")
    if m:
        return (
            _clamp_int(m.group(1), low=0, high=1000, default=500),
            _clamp_int(m.group(2), low=0, high=1000, default=500),
        )
    return None


def _remap_point(
    crop_x: int,
    crop_y: int,
    crop_box: dict[str, float] | None,
) -> tuple[int, int]:
    if not crop_box:
        return crop_x, crop_y
    x0 = float(crop_box.get("x0", 0.0))
    y0 = float(crop_box.get("y0", 0.0))
    x1 = float(crop_box.get("x1", 1000.0))
    y1 = float(crop_box.get("y1", 1000.0))
    return (
        _clamp_int(x0 + (crop_x / 1000.0) * (x1 - x0), low=0, high=1000, default=crop_x),
        _clamp_int(y0 + (crop_y / 1000.0) * (y1 - y0), low=0, high=1000, default=crop_y),
    )


def _image_data_url(raw_bytes: bytes) -> str:
    mime = "image/png" if raw_bytes.startswith(_PNG_MAGIC) else "image/jpeg"
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _prepare_grounder_image_bytes(
    raw_bytes: bytes,
    *,
    max_dim: int = DEFAULT_GROUNDER_MAX_IMAGE_DIM,
    is_crop: bool = False,
) -> bytes:
    """Downscale oversized full-screen frames to ``<= max_dim`` JPEG for fast VLM prefill.

    Tight active-window crops and 2x zoomed crosshair crops (``is_crop=True``)
    and images already ``<= max_dim`` are returned untouched to preserve sharpness.
    """
    if is_crop or not raw_bytes or max_dim <= 0:
        return raw_bytes
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            if max(w, h) <= max_dim:
                return raw_bytes
            scale = max_dim / float(max(w, h))
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            resized = img.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            resized.save(out, format="JPEG", quality=85)
            return out.getvalue()
    except Exception:
        return raw_bytes


# ---------------------------------------------------------------------------
# LocalGUIGrounder (on-demand Qwen3.5-9B llama-server lifecycle)
# ---------------------------------------------------------------------------


class LocalGUIGrounder:
    """On-demand local RTX 3060 GUI click grounder backed by ``llama-server``.

    Uses **0 MB VRAM** while asleep/idle. Starts non-blockingly on wake (guarded
    by free VRAM check for gaming safety) and terminates immediately on standby.
    """

    def __init__(
        self,
        config: JarvisConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        vram_query: Callable[[], int | None] | None = None,
        files_finder: Callable[[], GrounderFiles] | None = None,
        process_spawner: Callable[..., Awaitable[Any]] | None = None,
        health_poll_interval_s: float = 0.25,
        startup_timeout_s: float = 45.0,
        request_timeout_s: float = 4.0,
        gpu_index: int = DEFAULT_GROUNDER_GPU_INDEX,
        threads: int = DEFAULT_GROUNDER_THREADS,
        max_image_dim: int = DEFAULT_GROUNDER_MAX_IMAGE_DIM,
    ) -> None:
        self.config = config
        self._owns_http = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=request_timeout_s)
        self._gpu_index = gpu_index
        self._threads = max(1, int(threads))
        self._max_image_dim = max(128, int(max_image_dim))
        self._vram_query = vram_query or (lambda: query_free_vram_mb(self._gpu_index))
        self._files_finder = files_finder or (lambda: find_local_grounder_files(config))
        self._process_spawner = process_spawner
        self._health_poll_interval_s = health_poll_interval_s
        self._startup_timeout_s = startup_timeout_s
        self._request_timeout_s = request_timeout_s

        self._proc: Any | None = None
        self._health_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._ready = False
        self._active_files: GrounderFiles | None = None
        self._used_safe_fallback = False
        self._logged_missing_hint = False
        self._last_skip_reason: str | None = None
        self.last_metrics: dict[str, Any] = {}

    @property
    def base_url(self) -> str:
        ext = str(getattr(self.config, "local_grounder_url", "") or "").strip()
        if ext:
            return ext.rstrip("/")
        port = int(getattr(self.config, "local_grounder_port", DEFAULT_GROUNDER_PORT) or DEFAULT_GROUNDER_PORT)
        return f"http://{DEFAULT_GROUNDER_HOST}:{port}"

    @property
    def health_url(self) -> str:
        base = self.base_url
        if base.endswith("/v1"):
            base = base[:-3]
        return f"{base}/health"

    @property
    def chat_completions_url(self) -> str:
        base = self.base_url
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    @property
    def is_ready(self) -> bool:
        if not self._ready:
            return False
        if self._proc is not None and getattr(self._proc, "returncode", None) is not None:
            self._ready = False
            return False
        return True

    @property
    def last_skip_reason(self) -> str | None:
        return self._last_skip_reason

    def build_server_env(self) -> dict[str, str]:
        """Build subprocess environment strictly pinned to the RTX 3060 (GPU 0)."""
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self._gpu_index)
        return env

    def build_server_command(
        self,
        files: GrounderFiles,
        *,
        safe_fallback: bool = False,
    ) -> list[str]:
        assert files.llama_server_bin and files.model_path and files.mmproj_path
        port = int(getattr(self.config, "local_grounder_port", DEFAULT_GROUNDER_PORT) or DEFAULT_GROUNDER_PORT)
        cmd = [
            files.llama_server_bin,
            "-m",
            str(files.model_path),
            "--mmproj",
            str(files.mmproj_path),
            "--main-gpu",
            "0",
            "--split-mode",
            "none",
            "-ngl",
            "99",
            "--host",
            DEFAULT_GROUNDER_HOST,
            "--port",
            str(port),
            "-c",
            "4096",
            "-b",
            "4096",
            "-ub",
            "4096",
            "-np",
            "1",
            "--threads",
            str(self._threads),
            "--threads-batch",
            str(self._threads),
        ]
        if not safe_fallback:
            cmd.extend(
                [
                    "-fa",
                    "on",
                    "-ctk",
                    "q8_0",
                    "-ctv",
                    "q8_0",
                    "--cache-reuse",
                    "256",
                    "--jinja",
                    "--chat-template-kwargs",
                    '{"enable_thinking":false}',
                    "--reasoning-budget",
                    "0",
                ]
            )
        return cmd

    async def _spawn_server(self, cmd: list[str], env: dict[str, str]) -> Any:
        if self._process_spawner is not None:
            try:
                sig = inspect.signature(self._process_spawner)
                accepts_env = "env" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_env = False
            if accepts_env:
                return await self._process_spawner(*cmd, env=env)
            return await self._process_spawner(*cmd)
        return await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )

    async def start(self) -> None:
        """Start local ``llama-server`` in the background without blocking wake-up."""
        if not bool(getattr(self.config, "local_grounder_enabled", True)):
            return
        if self._ready or (self._health_task is not None and not self._health_task.done()):
            return

        self._stop_event = asyncio.Event()
        self._last_skip_reason = None
        self._active_files = None
        self._used_safe_fallback = False

        ext_url = str(getattr(self.config, "local_grounder_url", "") or "").strip()
        if ext_url:
            self._health_task = asyncio.create_task(
                self._poll_health_until_ready(),
                name="local-grounder-health",
            )
            return

        files = self._files_finder()
        if not files.is_complete:
            self._last_skip_reason = "missing_files"
            if not self._logged_missing_hint:
                self._logged_missing_hint = True
                logger.info(
                    "Local GPU grounder dormant (llama_server=%s, model=%s, mmproj=%s); "
                    "run `jarvis grounder-setup` to enable local Qwen3.5-9B grounding.",
                    bool(files.llama_server_bin),
                    bool(files.model_path),
                    bool(files.mmproj_path),
                )
            return

        min_vram = int(
            getattr(self.config, "local_grounder_min_free_vram_mb", DEFAULT_MIN_FREE_VRAM_MB)
            or DEFAULT_MIN_FREE_VRAM_MB
        )
        free_vram = await asyncio.to_thread(self._vram_query)
        if free_vram is not None and free_vram < min_vram:
            self._last_skip_reason = f"low_vram:{free_vram}MB<{min_vram}MB"
            logger.info(
                "Skipping local GPU grounder: only %d MB free VRAM (need %d MB; "
                "game/GPU app active); using cloud fallback",
                free_vram,
                min_vram,
            )
            return

        self._active_files = files
        cmd = self.build_server_command(files, safe_fallback=False)
        env = self.build_server_env()
        try:
            self._proc = await self._spawn_server(cmd, env)
        except Exception as exc:
            self._last_skip_reason = f"spawn_failed:{exc}"
            logger.warning("Failed to spawn local llama-server grounder: %s", exc)
            self._proc = None
            return

        logger.info(
            "Started local GPU grounder in background (model=%s, gpu=%d, port=%s, free_vram=%s MB)",
            files.model_path.name if files.model_path else "?",
            self._gpu_index,
            getattr(self.config, "local_grounder_port", DEFAULT_GROUNDER_PORT),
            free_vram if free_vram is not None else "unknown",
        )
        self._health_task = asyncio.create_task(
            self._poll_health_until_ready(),
            name="local-grounder-health",
        )

    async def _poll_health_until_ready(self) -> None:
        deadline = time.monotonic() + self._startup_timeout_s
        try:
            while not self._stop_event.is_set() and time.monotonic() < deadline:
                if self._proc is not None and getattr(self._proc, "returncode", None) is not None:
                    exit_code = self._proc.returncode
                    if (
                        exit_code != 0
                        and not self._used_safe_fallback
                        and self._active_files is not None
                    ):
                        self._used_safe_fallback = True
                        logger.warning(
                            "Local llama-server exited with code %s on optimized Ampere/VLM flags; "
                            "retrying with safe core flags",
                            exit_code,
                        )
                        try:
                            fallback_cmd = self.build_server_command(
                                self._active_files,
                                safe_fallback=True,
                            )
                            self._proc = await self._spawn_server(
                                fallback_cmd,
                                self.build_server_env(),
                            )
                            continue
                        except Exception as exc:
                            logger.warning(
                                "Fallback spawn of local llama-server failed: %s",
                                exc,
                            )
                            self._proc = None
                            return
                    logger.warning(
                        "Local llama-server exited prematurely with code %s",
                        exit_code,
                    )
                    return
                try:
                    resp = await self._http.get(self.health_url, timeout=1.5)
                    if resp.status_code == 200:
                        self._ready = True
                        logger.info("Local GPU grounder ready at %s", self.base_url)
                        return
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=self._health_poll_interval_s,
                    )
                    return
                except TimeoutError:
                    continue
        except asyncio.CancelledError:
            return

    async def stop(self) -> None:
        """Stop background polling and unload ``llama-server`` to release 100% VRAM."""
        self._stop_event.set()
        self._ready = False

        task = self._health_task
        self._health_task = None
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        proc = self._proc
        self._proc = None
        if proc is not None and getattr(proc, "returncode", None) is None:
            try:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except TimeoutError:
                    proc.kill()
                    await asyncio.gather(proc.wait(), return_exceptions=True)
            except ProcessLookupError:
                pass
            except Exception as exc:
                logger.debug("Ignoring error stopping llama-server: %s", exc)
            logger.info("Unloaded local GPU grounder (0 MB VRAM)")

    async def aclose(self) -> None:
        await self.stop()
        if self._owns_http:
            await self._http.aclose()

    async def ground_click(
        self,
        frame: ScreenFrame,
        description: str,
        *,
        active_window: str = "",
        crop_box: dict[str, float] | None = None,
    ) -> tuple[int, int] | None:
        """Return full-screen ``(norm_x, norm_y)`` for ``description``, or ``None`` if not ready/found."""
        if not self.is_ready or not frame.jpeg_bytes or not (description or "").strip():
            return None

        t0 = time.perf_counter()
        prompt_lines = [
            f"Target UI element: {description.strip()}",
            (
                "Locate the exact center of the target UI element in this image using "
                "normalized integer coordinates 0..1000 (0=left/top, 1000=right/bottom)."
            ),
            'Reply ONLY with JSON: {"x": <0..1000>, "y": <0..1000>, "found": true|false}.',
        ]
        if active_window:
            prompt_lines.insert(0, f"Active window: {active_window}")
        if crop_box is not None:
            prompt_lines.append("Coordinates are relative to this cropped window image.")

        img_bytes = _prepare_grounder_image_bytes(
            frame.jpeg_bytes,
            max_dim=self._max_image_dim,
            is_crop=(crop_box is not None),
        )
        xy = await self._query_vision_xy(
            prompt="\n".join(prompt_lines),
            image_bytes=img_bytes,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if xy is None:
            self.last_metrics = {"op": "ground_click", "found": False, "latency_ms": elapsed_ms}
            return None

        full_xy = _remap_point(xy[0], xy[1], crop_box)
        self.last_metrics = {
            "op": "ground_click",
            "found": True,
            "xy": full_xy,
            "latency_ms": elapsed_ms,
        }
        logger.info(
            "LocalGUIGrounder.ground_click('%s') -> %s in %.1fms ($0)",
            description.strip(),
            full_xy,
            elapsed_ms,
        )
        return full_xy

    async def refine_missed_click(
        self,
        *,
        goal: str,
        prev_norm_x: int,
        prev_norm_y: int,
        zoomed_png: bytes,
        crop_box: dict[str, float],
        active_window: str = "",
    ) -> tuple[int, int] | None:
        """Refine a missed click on a 2x zoomed red-crosshair PNG crop."""
        if not self.is_ready or not zoomed_png:
            return None

        t0 = time.perf_counter()
        prompt_lines = [
            f"Target goal: {goal.strip()}",
            f"Previous full-screen click at ({prev_norm_x}, {prev_norm_y}) missed.",
            (
                "This image is a 2x zoomed crop around that missed click. "
                "The red crosshair and circle show where click #1 landed."
            ),
            (
                "Return the exact center of the intended clickable control inside THIS "
                "zoomed image (0..1000 normalized coords)."
            ),
            'Reply ONLY with JSON: {"x": <0..1000>, "y": <0..1000>, "found": true|false}.',
        ]
        if active_window:
            prompt_lines.insert(1, f"Active window: {active_window}")

        xy = await self._query_vision_xy(
            prompt="\n".join(prompt_lines),
            image_bytes=zoomed_png,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if xy is None:
            self.last_metrics = {
                "op": "refine_missed_click",
                "found": False,
                "latency_ms": elapsed_ms,
            }
            return None

        full_xy = _remap_point(xy[0], xy[1], crop_box)
        self.last_metrics = {
            "op": "refine_missed_click",
            "found": True,
            "xy": full_xy,
            "latency_ms": elapsed_ms,
        }
        logger.info(
            "LocalGUIGrounder.refine_missed_click('%s') -> %s in %.1fms ($0)",
            goal.strip(),
            full_xy,
            elapsed_ms,
        )
        return full_xy

    async def _query_vision_xy(
        self,
        *,
        prompt: str,
        image_bytes: bytes,
    ) -> tuple[int, int] | None:
        payload: dict[str, Any] = {
            "model": "qwen3.5-9b",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a fast, precise desktop GUI click grounder. "
                        "Never explain or think out loud. Reply ONLY with compact JSON: "
                        '{"found": true|false, "x": 0..1000, "y": 0..1000}.'
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": _image_data_url(image_bytes)}},
                    ],
                },
            ],
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,
            "temperature": 0.0,
            "max_tokens": 40,
            "response_format": CLICK_COORD_RESPONSE_FORMAT,
        }
        try:
            resp = await self._http.post(
                self.chat_completions_url,
                json=payload,
                timeout=self._request_timeout_s,
            )
            resp.raise_for_status()
            body = resp.json()
        except Exception as exc:
            logger.debug("LocalGUIGrounder request failed: %s", exc)
            return None

        choices = body.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
        return _parse_grounder_xy(content)
