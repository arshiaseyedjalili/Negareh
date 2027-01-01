"""Audio Preprocessing, Silence-Aware Segmentation & Subtitle Export (SRT / VTT / JSON / TXT)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
from typing import Dict, List, Sequence, Tuple
import wave


TARGET_SAMPLE_RATE = 16_000


@dataclass
class AudioSegmentChunk:
    index: int
    start_s: float
    end_s: float
    samples: List[float]


@dataclass
class TranscriptSegment:
    index: int
    start_s: float
    end_s: float
    text: str
    confidence: float = 1.0


def extract_wav_16k_mono(input_path: str | Path, out_wav: str | Path | None = None) -> Path:
    """Convert any audio or video file (.mp4, .mkv, .mp3, .ogg, .flac, .wav) to 16 kHz mono PCM WAV via ffmpeg."""
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Media file not found: {src}")
    if out_wav is None:
        tmp = tempfile.NamedTemporaryFile(prefix="negareh_", suffix=".wav", delete=False)
        tmp.close()
        dst = Path(tmp.name)
    else:
        dst = Path(out_wav)
        dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-nostdin", "-y", "-protocol_whitelist", "file,pipe", "-i", str(src),
        "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE),
        "-sample_fmt", "s16", "-vn",
        str(dst),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg conversion failed for {src}: {res.stderr[-400:]}")
    except Exception:
        if out_wav is None:
            dst.unlink(missing_ok=True)
        raise
    return dst


def read_wav_pcm16(wav_path: str | Path) -> Tuple[List[float], int]:
    """Read a 16-bit PCM WAV file into normalized float32-range [-1.0, 1.0] mono samples (stdlib only)."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}. Run extract_wav_16k_mono first.")
    total_samples = n_frames * n_channels
    ints = struct.unpack(f"<{total_samples}h", raw)
    if n_channels == 1:
        samples = [v / 32768.0 for v in ints]
    else:
        samples = [
            sum(ints[i + c] for c in range(n_channels)) / (n_channels * 32768.0)
            for i in range(0, total_samples, n_channels)
        ]
    return samples, sr


def write_wav_pcm16(wav_path: str | Path, samples: Sequence[float], sample_rate: int = TARGET_SAMPLE_RATE) -> Path:
    """Write normalized float samples [-1.0, 1.0] to a 16-bit mono PCM WAV file."""
    dst = Path(wav_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    clamped = [max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples]
    raw = struct.pack(f"<{len(clamped)}h", *clamped)
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return dst


def split_silence_aware(
    samples: Sequence[float],
    sample_rate: int = TARGET_SAMPLE_RATE,
    min_chunk_s: float = 8.0,
    max_chunk_s: float = 20.0,
    silence_dbfs: float = -38.0,
    frame_ms: int = 50,
) -> List[AudioSegmentChunk]:
    """Split long-form speech into 8–20s chunks anchored on natural low-energy silence boundaries."""
    if sample_rate <= 0 or not (1 / sample_rate <= min_chunk_s <= max_chunk_s < math.inf):
        raise ValueError("Chunk limits must span at least one sample and min must not exceed max.")
    n = len(samples)
    if n == 0:
        return []
    total_s = n / sample_rate
    if total_s <= max_chunk_s:
        return [AudioSegmentChunk(index=1, start_s=0.0, end_s=round(total_s, 3), samples=list(samples))]

    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    frame_rms_db: List[float] = []
    for i in range(0, n, frame_len):
        frame = samples[i : i + frame_len]
        rms = math.sqrt(sum(x * x for x in frame) / max(1, len(frame)))
        db = 20.0 * math.log10(max(rms, 1e-9))
        frame_rms_db.append(db)

    chunks: List[AudioSegmentChunk] = []
    start_sample = 0
    idx = 1

    while start_sample < n:
        remaining = n - start_sample
        max_end = min(n, start_sample + int(max_chunk_s * sample_rate))
        if remaining <= int(max_chunk_s * sample_rate):
            end_sample = n
        else:
            min_end = min(n, start_sample + int(min_chunk_s * sample_rate))
            f_lo = min_end // frame_len
            f_hi = min(len(frame_rms_db) - 1, max_end // frame_len)
            # Choose the quietest frame within [min_chunk_s, max_chunk_s]
            best_frame = f_hi
            best_db = 0.0
            for f in range(f_lo, f_hi + 1):
                if frame_rms_db[f] < best_db:
                    best_db = frame_rms_db[f]
                    best_frame = f
                if frame_rms_db[f] <= silence_dbfs:
                    best_frame = f
                    break
            end_sample = min(max_end, (best_frame + 1) * frame_len)
            if end_sample <= start_sample:
                end_sample = max_end

        chunks.append(
            AudioSegmentChunk(
                index=idx,
                start_s=round(start_sample / sample_rate, 3),
                end_s=round(end_sample / sample_rate, 3),
                samples=list(samples[start_sample:end_sample]),
            )
        )
        idx += 1
        start_sample = end_sample

    return chunks


def chunks_from_speech_segments(
    samples: Sequence[float],
    segments: Sequence[Tuple[int, int]],
    sample_rate: int = TARGET_SAMPLE_RATE,
    max_chunk_s: float = 20.0,
) -> List[AudioSegmentChunk]:
    """Turn VAD speech segments ``(start_sample, end_sample)`` into ASR chunks.

    Silence outside the segments is excluded entirely. A segment longer than
    ``max_chunk_s`` is cut into consecutive pieces of at most ``max_chunk_s``
    so the same max-chunk cap as the RMS chunker always holds.
    """
    if max_chunk_s <= 0:
        raise ValueError(f"max_chunk_s must be > 0, got {max_chunk_s}.")
    n = len(samples)
    max_len = max(1, int(max_chunk_s * sample_rate))

    chunks: List[AudioSegmentChunk] = []
    idx = 1
    for seg_start, seg_end in segments:
        start = max(0, min(n, int(seg_start)))
        end = max(0, min(n, int(seg_end)))
        while start < end:
            piece_end = min(end, start + max_len)
            chunks.append(
                AudioSegmentChunk(
                    index=idx,
                    start_s=round(start / sample_rate, 3),
                    end_s=round(piece_end / sample_rate, 3),
                    samples=list(samples[start:piece_end]),
                )
            )
            idx += 1
            start = piece_end
    return chunks


def _fmt_srt_time(seconds: float) -> str:
    ms_total = int(round(max(0.0, seconds) * 1000))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_vtt_time(seconds: float) -> str:
    return _fmt_srt_time(seconds).replace(",", ".")


def format_transcript(segments: Sequence[TranscriptSegment], fmt: str = "txt") -> str:
    """Export transcribed Persian segments as TXT, SRT, VTT, or structured JSON."""
    f = fmt.lower().strip()
    if f == "txt":
        return "\n".join(seg.text for seg in segments if seg.text.strip()) + "\n"
    if f == "srt":
        blocks = [
            f"{seg.index}\n{_fmt_srt_time(seg.start_s)} --> {_fmt_srt_time(seg.end_s)}\n{seg.text}"
            for seg in segments
        ]
        return "\n\n".join(blocks) + "\n"
    if f == "vtt":
        blocks = ["WEBVTT"] + [
            f"{_fmt_vtt_time(seg.start_s)} --> {_fmt_vtt_time(seg.end_s)}\n{seg.text}"
            for seg in segments
        ]
        return "\n\n".join(blocks) + "\n"
    if f == "json":
        payload: Dict[str, object] = {
            "engine": "Negareh Persian ASR v2.0",
            "segments": [
                {
                    "index": seg.index,
                    "start_s": seg.start_s,
                    "end_s": seg.end_s,
                    "text": seg.text,
                    "confidence": round(seg.confidence, 4),
                }
                for seg in segments
            ],
            "full_text": " ".join(seg.text for seg in segments if seg.text.strip()),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    raise ValueError(f"Unsupported output format '{fmt}'. Choose from: txt, srt, vtt, json.")
