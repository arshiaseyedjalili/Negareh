"""Negareh (نگاره) FastAPI Backend — Powers the Next.js Persian ASR & Training Studio."""

from __future__ import annotations

import os
import shutil
from threading import Lock
from typing import Literal
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, File, Query, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import PROVENANCE_EN, PROVENANCE_FA, __version__
from .diagnostics import capabilities
from .core.audio import format_transcript
from .core.engine import NegarehASREngine, inspect_architecture_config
from .core.normalizer import audit_vocab_coverage, compute_wer_cer, load_vocab, normalize_persian_text

load_dotenv()

app = FastAPI(
    title="Negareh (نگاره) Local Persian ASR & Training Studio API",
    version=__version__,
    description=PROVENANCE_EN,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "NEGAREH_ORIGINS", "http://localhost:3020,http://127.0.0.1:3020"
    ).split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.getenv("NEGAREH_MODEL_DIR", "./Model")
CHECKPOINT_PATH = os.getenv("NEGAREH_CHECKPOINT_PATH") or None
LM_PATH = os.getenv("NEGAREH_LM_PATH") or None
_ENGINE_LOCK = Lock()
_ENGINE_KEY = None
_ENGINE: Optional[NegarehASREngine] = None


class NormalizeRequest(BaseModel):
    text: str
    preserve_zwnj: bool = True


class WerRequest(BaseModel):
    references: List[str]
    hypotheses: List[str]


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "Negareh (نگاره) Local Persian ASR",
        "version": __version__,
        "model_dir_present": Path(MODEL_DIR).exists(),
        "offline_guaranteed": True,
        "capabilities": capabilities(MODEL_DIR, CHECKPOINT_PATH, LM_PATH),
    }


@app.get("/api/info")
async def api_info() -> Dict[str, Any]:
    return {
        "name": "Negareh (نگاره)",
        "version": __version__,
        "established_sh": 1399,
        "established_gregorian": "2020–2021",
        "commissioned_by_en": "Supreme Council of Education of Iran",
        "commissioned_by_fa": "شورای عالی آموزش و پرورش ایران",
        "provenance_en": PROVENANCE_EN,
        "provenance_fa": PROVENANCE_FA,
        "architecture": inspect_architecture_config(),
        "vocab": load_vocab(),
    }


@app.post("/api/normalize")
async def api_normalize(req: NormalizeRequest) -> Dict[str, Any]:
    normalized = normalize_persian_text(req.text, preserve_zwnj=req.preserve_zwnj)
    audit = audit_vocab_coverage([normalized])
    return {"original": req.text, "normalized": normalized, "vocab_audit": audit}


@app.post("/api/metrics")
async def api_metrics(req: WerRequest) -> Dict[str, Any]:
    wer, cer = compute_wer_cer(req.references, req.hypotheses)
    return {"wer": wer, "cer": cer, "wer_pct": round(wer * 100, 2), "cer_pct": round(cer * 100, 2)}


@app.post("/api/transcribe")
def api_transcribe(
    file: UploadFile = File(...),
    fmt: Literal["txt", "json", "srt", "vtt"] = "json",
    vad: Literal["rms", "silero"] = "rms",
    decoder: Literal["greedy", "kenlm"] = "greedy",
    beam_width: int = Query(100, ge=1, le=500),
) -> Dict[str, Any]:
    # FastAPI dispatches this blocking operation to its thread pool.
    # Only the operator can select a local model path, never a request.
    global _ENGINE, _ENGINE_KEY
    caps = capabilities(MODEL_DIR, CHECKPOINT_PATH, LM_PATH)
    if vad == "silero" and not caps["silero"]:
        raise HTTPException(503, "Silero requires negareh[vad].")
    if decoder == "kenlm" and not (caps["lm_file"] and caps["kenlm"]):
        raise HTTPException(503, "KenLM requires NEGAREH_LM_PATH and negareh[lm].")
    if not caps["model"] or not caps["asr"]:
        raise HTTPException(503, "Check local model and negareh[asr] with negareh doctor.")
    suffix = Path(file.filename or "audio.wav").suffix.lower() or ".wav"
    if not suffix[1:].isalnum() or len(suffix) > 12:
        raise HTTPException(400, "Invalid file extension.")
    if file.size == 0:
        raise HTTPException(400, "Empty file.")
    lm = LM_PATH if decoder == "kenlm" else None
    key = (lm, beam_width if lm else 100)
    try:
        with tempfile.TemporaryDirectory(prefix="negareh_") as folder:
            tmp_path = Path(folder) / ("input" + suffix)
            with tmp_path.open("wb") as target:
                shutil.copyfileobj(file.file, target)
            # Bound memory to one model and serialize lazy model initialization.
            with _ENGINE_LOCK:
                if _ENGINE is None or _ENGINE_KEY != key:
                    _ENGINE = None
                    _ENGINE = NegarehASREngine(
                        MODEL_DIR, checkpoint_path=CHECKPOINT_PATH,
                        lm_path=lm, beam_width=key[1],
                    )
                    _ENGINE_KEY = key
                res = _ENGINE.transcribe_file(tmp_path, vad=vad)
        return {
            "duration_s": res.duration_s,
            "elapsed_s": res.elapsed_s,
            "rtf": res.rtf,
            "device": res.device,
            "full_text": res.full_text,
            "formatted": format_transcript(res.segments, fmt=fmt),
            "segments": [
                {"index": s.index, "start_s": s.start_s, "end_s": s.end_s, "text": s.text, "confidence": round(s.confidence, 4)}
                for s in res.segments
            ],
        }
    except FileNotFoundError as exc:
        raise HTTPException(503, "Check FFmpeg and local model files.") from exc
    except (RuntimeError, ValueError, OSError) as exc:
        raise HTTPException(422, "Could not process media. Check format and model setup.") from exc
