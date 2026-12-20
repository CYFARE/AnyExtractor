"""Tests for GPU detection helpers and model suggestion."""

from anyextrator.core.hardware import GpuInfo, suggest_models, usable_vram_gb


def test_usable_vram_subtracts_headroom():
    gpus = [GpuInfo(name="RTX 4090", vram_total_gb=24.0, vram_free_gb=20.0)]
    assert usable_vram_gb(gpus) == 22.5


def test_usable_vram_no_gpu():
    assert usable_vram_gb([]) == 0.0


def test_suggest_model_fits_24gb_gpu():
    gpus = [GpuInfo(name="RTX 4090", vram_total_gb=24.0)]
    suggestions = suggest_models(installed_models=[], gpus=gpus)
    text = suggestions["text"]
    vision = suggestions["vision"]
    assert text is not None and text.vram_gb <= 22.5
    assert vision is not None and vision.vram_gb <= 22.5
    assert text.quality >= 8  # A high-end GPU deserves a high-quality model.


def test_suggest_model_fits_small_gpu():
    gpus = [GpuInfo(name="GTX 1650", vram_total_gb=4.0)]
    suggestions = suggest_models(installed_models=[], gpus=gpus)
    text = suggestions["text"]
    assert text is not None and text.vram_gb <= 2.5


def test_suggest_model_prefers_installed():
    gpus = [GpuInfo(name="RTX 4090", vram_total_gb=24.0)]
    suggestions = suggest_models(installed_models=["mistral:7b"], gpus=gpus)
    assert suggestions["text"].name == "mistral:7b"


def test_suggest_model_cpu_fallback():
    suggestions = suggest_models(installed_models=[], gpus=[])
    assert suggestions["text"] is not None
    assert suggestions["text"].vram_gb <= 4.0
