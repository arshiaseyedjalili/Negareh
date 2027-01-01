"""Lightweight readiness checks shared by the console and Studio."""

from importlib.util import find_spec
from pathlib import Path
from shutil import which

from .core.lm import ensure_lm_available
from .core.vad import ensure_silero_vad_available


def capabilities(model_dir, checkpoint=None, lm_path=None):
    root = Path(model_dir)
    weights = any((root / name).is_file() for name in (
        "pytorch_model.bin", "model.safetensors",
        "model.safetensors.index.json", "pytorch_model.bin.index.json",
    ))
    # Newer Transformers saves the feature extractor under processor_config.
    config = (root / "config.json").is_file() and any(
        (root / name).is_file() for name in ("processor_config.json", "preprocessor_config.json")
    ) and any((root / name).is_file() for name in ("vocab.json", "tokenizer.json"))
    checks = {
        "model": weights and config and (not checkpoint or Path(checkpoint).is_file()),
        "asr": all(find_spec(name) is not None for name in ("torch", "transformers", "numpy")),
        "ffmpeg": which("ffmpeg") is not None,
        "lm_file": bool(lm_path and Path(lm_path).is_file()),
    }
    for key, check in (("silero", ensure_silero_vad_available), ("kenlm", ensure_lm_available)):
        try:
            check()
        except RuntimeError:
            checks[key] = False
        else:
            checks[key] = True
    return checks
