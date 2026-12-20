"""GPU / VRAM detection and local model recommendation.

Detects local GPU VRAM (NVIDIA via nvidia-smi, AMD via rocm-smi, fallback to
torch) and suggests the best Ollama model that fits, from a curated catalog
of current models (default Q4 quantization estimates). llama.cpp GGUF models
of similar parameter count fit the same VRAM budget.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Headroom reserved for context/KV cache and OS when sizing a model.
VRAM_HEADROOM_GB = 1.5


@dataclass
class GpuInfo:
    name: str
    vram_total_gb: float
    vram_free_gb: float | None = None
    source: str = "unknown"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    vram_gb: float  # approximate footprint at default quantization
    quality: int  # 1 (basic) .. 10 (best) for extraction accuracy
    vision: bool  # can OCR images / scanned pages
    note: str = ""


# Curated catalog of current Ollama models (mid-2026), best first per class.
MODEL_CATALOG: list[ModelSpec] = [
    # --- High-accuracy text PII extraction ---
    ModelSpec("qwen3.6:27b", 22.0, 10, False, "Best overall on consumer hardware (24GB)"),
    ModelSpec("gpt-oss:20b", 14.0, 9, False, "Strong reasoning/extraction at 16GB"),
    ModelSpec("qwen3:30b", 19.0, 9, False, "Balanced MoE all-rounder"),
    ModelSpec("mistral-small3.1", 14.0, 8, True, "Near-70B quality, vision capable"),
    ModelSpec("qwen3:14b", 10.0, 8, False, "Strong multilingual extraction"),
    ModelSpec("gemma3:12b", 8.5, 8, True, "Vision + tool calling"),
    ModelSpec("qwen3:8b", 6.0, 7, False, "Best 8GB-class multilingual model"),
    ModelSpec("llama3.1:8b", 5.5, 7, False, "Reliable general extraction"),
    ModelSpec("mistral:7b", 5.0, 6, False, "Fast general-purpose 7B"),
    ModelSpec("qwen3:4b", 3.5, 6, False, "Good quality at 4-6GB VRAM"),
    ModelSpec("llama3.2:3b", 2.5, 5, False, "Lightweight extraction"),
    ModelSpec("gemma2:2b", 1.7, 4, False, "CPU-friendly fallback"),
    # --- Vision / OCR models (for scanned documents and images) ---
    ModelSpec("llama4:scout", 55.0, 10, True, "Frontier multimodal, 10M context"),
    ModelSpec("gemma4:e27b", 22.0, 9, True, "Vision + tool calling, 24GB class"),
    ModelSpec("qwen3-vl:8b", 7.0, 8, True, "Top multilingual OCR accuracy"),
    ModelSpec("llama3.2-vision:11b", 8.5, 8, True, "Best-documented local VLM"),
    ModelSpec("gemma4:e4b", 5.5, 7, True, "Small vision + tool calling"),
    ModelSpec("minicpm-v:8b", 5.5, 7, True, "Excellent document OCR at 6GB"),
    ModelSpec("moondream", 1.8, 4, True, "Only option under 4GB VRAM"),
]


def _detect_nvidia() -> list[GpuInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0:
            return []
        gpus = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                gpus.append(
                    GpuInfo(
                        name=parts[0],
                        vram_total_gb=round(float(parts[1]) / 1024, 1),
                        vram_free_gb=round(float(parts[2]) / 1024, 1),
                        source="nvidia-smi",
                    )
                )
        return gpus
    except Exception as exc:
        logger.debug("nvidia-smi detection failed: %s", exc)
        return []


def _detect_amd() -> list[GpuInfo]:
    if not shutil.which("rocm-smi"):
        return []
    try:
        out = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--csv"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0:
            return []
        gpus = []
        for line in out.stdout.splitlines():
            match = re.search(r"card(\d+).*?(\d+)\s*$", line)
            if match and "Total" not in line:
                gpus.append(
                    GpuInfo(
                        name=f"AMD GPU {match.group(1)}",
                        vram_total_gb=round(int(match.group(2)) / (1024**3), 1),
                        source="rocm-smi",
                    )
                )
        return gpus
    except Exception as exc:
        logger.debug("rocm-smi detection failed: %s", exc)
        return []


def _detect_torch() -> list[GpuInfo]:
    try:
        import torch
    except ImportError:
        return []
    try:
        if not torch.cuda.is_available():
            return []
        gpus = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            gpus.append(
                GpuInfo(
                    name=props.name,
                    vram_total_gb=round(total / (1024**3), 1),
                    vram_free_gb=round(free / (1024**3), 1),
                    source="torch",
                )
            )
        return gpus
    except Exception as exc:
        logger.debug("torch GPU detection failed: %s", exc)
        return []


def detect_gpus() -> list[GpuInfo]:
    """Detect GPUs and their VRAM. Returns an empty list if none found."""
    return _detect_nvidia() or _detect_amd() or _detect_torch()


def usable_vram_gb(gpus: list[GpuInfo]) -> float:
    """VRAM usable for a model (largest GPU total minus headroom; 0 if no GPU)."""
    if not gpus:
        return 0.0
    largest = max(gpus, key=lambda g: g.vram_total_gb)
    return max(0.0, largest.vram_total_gb - VRAM_HEADROOM_GB)


def _normalize_model_name(name: str) -> str:
    """Normalize an installed Ollama model name for catalog matching."""
    name = name.strip().lower()
    return re.sub(r":latest$", "", name)


def suggest_models(
    installed_models: list[str] | None = None,
    gpus: list[GpuInfo] | None = None,
) -> dict[str, ModelSpec | None]:
    """Suggest the best text-extraction and vision/OCR models for this machine.

    Prefers models already installed in Ollama; otherwise recommends one to pull.
    Returns {"text": ModelSpec|None, "vision": ModelSpec|None}.
    """
    if gpus is None:
        gpus = detect_gpus()
    budget = usable_vram_gb(gpus)
    installed = {_normalize_model_name(m) for m in (installed_models or [])}

    def pick(vision: bool) -> ModelSpec | None:
        if budget > 0:
            candidates = [m for m in MODEL_CATALOG if m.vision == vision and m.vram_gb <= budget]
        else:
            # No GPU: only small, CPU-friendly models are realistic.
            candidates = [m for m in MODEL_CATALOG if m.vision == vision and m.vram_gb <= 4.0]
        if not candidates:
            return None
        # Installed models first, then by quality.
        candidates.sort(key=lambda m: (_normalize_model_name(m.name) not in installed, -m.quality))
        return candidates[0]

    text_pick = pick(vision=False) or min(
        (m for m in MODEL_CATALOG if not m.vision), key=lambda m: m.vram_gb, default=None
    )
    vision_pick = pick(vision=True) or min(
        (m for m in MODEL_CATALOG if m.vision), key=lambda m: m.vram_gb, default=None
    )
    return {"text": text_pick, "vision": vision_pick}
