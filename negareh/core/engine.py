"""Negareh Offline Wav2Vec2-CTC Persian Speech-to-Text Inference & Export Engine."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

from .audio import (
    TARGET_SAMPLE_RATE,
    TranscriptSegment,
    chunks_from_speech_segments,
    extract_wav_16k_mono,
    read_wav_pcm16,
    split_silence_aware,
)
from .lm import build_lm_decoder, decode_with_lm, ensure_lm_available
from .normalizer import load_vocab, normalize_persian_text
from .vad import ensure_silero_vad_available, silero_speech_segments


@dataclass
class TranscriptionResult:
    source_file: str
    duration_s: float
    elapsed_s: float
    rtf: float
    device: str
    segments: List[TranscriptSegment]
    full_text: str


def inspect_architecture_config(config_dir: str | Path | None = None) -> Dict[str, Any]:
    """Read Negareh's Wav2Vec2-XLSR-53 architecture and 40-token Persian CTC vocabulary metadata."""
    root = Path(config_dir) if config_dir else (Path(__file__).resolve().parents[2] / "config")
    cfg_file = root / "config.json"
    pre_file = root / "preprocessor_config.json"
    vocab_file = root / "vocab.json"

    cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
    pre = json.loads(pre_file.read_text(encoding="utf-8")) if pre_file.exists() else {}
    vocab = load_vocab(vocab_file if vocab_file.exists() else None)

    strides = cfg.get("conv_stride", [5, 2, 2, 2, 2, 2, 2])
    downsample = 1
    for s in strides:
        downsample *= int(s)
    sr = int(pre.get("sampling_rate", TARGET_SAMPLE_RATE))

    return {
        "model_type": cfg.get("model_type", "wav2vec2"),
        "backbone": "Wav2Vec2-XLSR-53 (CTC)",
        "num_feat_extract_layers": cfg.get("num_feat_extract_layers", 7),
        "conv_dim": cfg.get("conv_dim", [512] * 7),
        "conv_kernel": cfg.get("conv_kernel", [10, 3, 3, 3, 3, 2, 2]),
        "conv_stride": strides,
        "downsample_factor": downsample,
        "frame_rate_hz": round(sr / max(1, downsample), 2),
        "num_hidden_layers": cfg.get("num_hidden_layers", 24),
        "hidden_size": cfg.get("hidden_size", 1024),
        "num_attention_heads": cfg.get("num_attention_heads", 16),
        "intermediate_size": cfg.get("intermediate_size", 4096),
        "sampling_rate_hz": sr,
        "persian_vocab_size": len(vocab),
        "approx_parameters": "315M",
    }


class NegarehASREngine:
    """100% Local, Offline Persian Speech-to-Text Engine powered by Wav2Vec2-CTC."""

    def __init__(
        self,
        model_dir: str | Path,
        checkpoint_path: Optional[str | Path] = None,
        device: str = "auto",
        fp16: bool = False,
        lm_path: Optional[str | Path] = None,
        beam_width: int = 100,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.requested_device = device
        self.fp16 = fp16
        self.device = "cpu"
        self.model: Any = None
        self.processor: Any = None
        # Optional KenLM beam-search decoding (see negareh.core.lm).
        # ``lm_path=None`` keeps the default greedy CTC decode.
        if beam_width < 1:
            raise ValueError(f"beam_width must be at least 1, got {beam_width}.")
        self.lm_path = Path(lm_path) if lm_path else None
        if self.lm_path is not None:
            # Validate here, not only in the CLI, so API users get a
            # clear error immediately instead of after model/audio load.
            if not self.lm_path.exists():
                raise FileNotFoundError(
                    f"KenLM language model file does not exist: {self.lm_path}"
                )
            if not self.lm_path.is_file():
                raise ValueError(
                    f"KenLM language model path is not a file: {self.lm_path}"
                )
            ensure_lm_available()
        self.beam_width = beam_width
        self._lm_decoder: Any = None

    def _get_lm_decoder(self) -> Any:
        """Build (once) the pyctcdecode decoder for ``self.lm_path``."""
        if self._lm_decoder is None:
            vocab = None
            tokenizer = getattr(self.processor, "tokenizer", None)
            if tokenizer is not None and hasattr(tokenizer, "get_vocab"):
                vocab = tokenizer.get_vocab()
            if not vocab:
                vocab_file = self.model_dir / "vocab.json"
                vocab = load_vocab(vocab_file if vocab_file.exists() else None)
            self._lm_decoder = build_lm_decoder(vocab, self.lm_path)  # type: ignore[arg-type]
        return self._lm_decoder

    def load(self) -> None:
        """Lazily load PyTorch Wav2Vec2ForCTC + Processor (supports .pth fine-tuned weights)."""
        if not self.model_dir.is_dir():
            raise FileNotFoundError("Local model missing. Set --model-dir or run negareh doctor.")
        if self.checkpoint_path and not self.checkpoint_path.is_file():
            raise FileNotFoundError("Local checkpoint missing. Check --checkpoint.")
        try:
            import torch
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch & Transformers are required for neural inference. "
                "Install with: pip install -e '.[asr]'"
            ) from exc

        if self.requested_device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = self.requested_device

        source = str(self.model_dir)
        self.processor = Wav2Vec2Processor.from_pretrained(source, local_files_only=True)
        self.model = Wav2Vec2ForCTC.from_pretrained(source, local_files_only=True)

        if self.checkpoint_path and self.checkpoint_path.exists():
            state = torch.load(str(self.checkpoint_path), map_location="cpu")
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            self.model.load_state_dict(state, strict=False)

        self.model.to(self.device)
        if self.fp16 and self.device == "cuda":
            self.model.half()
        self.model.eval()

    def transcribe_samples(self, samples: Sequence[float], sample_rate: int = TARGET_SAMPLE_RATE) -> tuple[str, float]:
        import numpy as np
        import torch

        if self.model is None or self.processor is None:
            self.load()

        arr = np.asarray(samples, dtype=np.float32)
        inputs = self.processor(arr, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(self.device)
        if self.fp16 and self.device == "cuda":
            input_values = input_values.half()

        with torch.no_grad():
            logits = self.model(input_values).logits
            probs = torch.softmax(logits.float(), dim=-1)
            max_probs, pred_ids = torch.max(probs, dim=-1)
            confidence = float(max_probs.mean().item())
            if self.lm_path is not None:
                # Beam search over log-probabilities for the one utterance.
                log_probs = torch.log_softmax(logits.float(), dim=-1)[0]
                text = decode_with_lm(
                    log_probs.cpu().numpy(),
                    self._get_lm_decoder(),
                    beam_width=self.beam_width,
                )
            else:
                text = self.processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        return normalize_persian_text(text), confidence

    def transcribe_file(
        self,
        media_path: str | Path,
        min_chunk_s: float = 8.0,
        max_chunk_s: float = 20.0,
        silence_dbfs: float = -38.0,
        vad: str = "rms",
    ) -> TranscriptionResult:
        """Transcribe any local audio/video file using silence-aware chunking.

        ``vad="rms"`` (default) uses the built-in RMS silence-aware chunker.
        ``vad="silero"`` uses the optional Silero VAD backend (requires
        ``pip install 'negareh[vad]'``): only detected speech is chunked,
        still capped at ``max_chunk_s`` per chunk. ``min_chunk_s`` and
        ``silence_dbfs`` only apply to the RMS backend.
        """
        if vad not in ("rms", "silero"):
            raise ValueError(f"Unsupported vad backend '{vad}'. Choose 'rms' or 'silero'.")
        if vad == "silero":
            # Fail fast on a missing 'vad' extra, before decoding any audio.
            ensure_silero_vad_available()
        if self.lm_path is not None:
            # Same for the 'lm' extra: no point decoding audio first.
            ensure_lm_available()
        src = Path(media_path)
        t0 = time.perf_counter()

        tmp_wav: Optional[Path] = None
        if src.suffix.lower() == ".wav":
            try:
                samples, sr = read_wav_pcm16(src)
                if sr != TARGET_SAMPLE_RATE:
                    tmp_wav = extract_wav_16k_mono(src)
                    samples, sr = read_wav_pcm16(tmp_wav)
            except Exception:
                tmp_wav = extract_wav_16k_mono(src)
                samples, sr = read_wav_pcm16(tmp_wav)
        else:
            tmp_wav = extract_wav_16k_mono(src)
            samples, sr = read_wav_pcm16(tmp_wav)

        try:
            duration_s = len(samples) / max(1, sr)
            if vad == "silero":
                speech_segments = silero_speech_segments(samples, sr)
                chunks = chunks_from_speech_segments(
                    samples,
                    speech_segments,
                    sample_rate=sr,
                    max_chunk_s=max_chunk_s,
                )
            else:
                chunks = split_silence_aware(
                    samples,
                    sample_rate=sr,
                    min_chunk_s=min_chunk_s,
                    max_chunk_s=max_chunk_s,
                    silence_dbfs=silence_dbfs,
                )
            segments: List[TranscriptSegment] = []
            for ch in chunks:
                txt, conf = self.transcribe_samples(ch.samples, sr)
                segments.append(
                    TranscriptSegment(
                        index=ch.index,
                        start_s=ch.start_s,
                        end_s=ch.end_s,
                        text=txt,
                        confidence=conf,
                    )
                )
        finally:
            if tmp_wav and tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)

        elapsed_s = time.perf_counter() - t0
        full_text = " ".join(s.text for s in segments if s.text).strip()
        return TranscriptionResult(
            source_file=str(src),
            duration_s=round(duration_s, 3),
            elapsed_s=round(elapsed_s, 3),
            rtf=round(elapsed_s / max(0.001, duration_s), 4),
            device=self.device,
            segments=segments,
            full_text=full_text,
        )

    def export_model(self, output_path: str | Path, fmt: str = "onnx") -> Path:
        """Export Negareh to ONNX (dynamic time axis) or Dynamic INT8 Quantized CPU weights."""
        import torch

        if self.model is None:
            self.load()
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

        fmt_l = fmt.lower().strip()
        if fmt_l == "onnx":
            self.model.to("cpu").eval()
            dummy = torch.randn(1, TARGET_SAMPLE_RATE, dtype=torch.float32)
            torch.onnx.export(
                self.model,
                dummy,
                str(dst),
                input_names=["input_values"],
                output_names=["logits"],
                dynamic_axes={"input_values": {0: "batch", 1: "time"}, "logits": {0: "batch", 1: "frames"}},
                opset_version=14,
            )
            return dst

        if fmt_l == "int8":
            self.model.to("cpu").eval()
            q_model = torch.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )
            torch.save(q_model.state_dict(), str(dst))
            return dst

        raise ValueError(f"Unsupported export format '{fmt}'. Choose 'onnx' or 'int8'.")
