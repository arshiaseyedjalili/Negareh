# Contributing to Negareh (مشارکت در نگاره)

Welcome to **Negareh (نگاره)** — *Iran's First Indigenous Local Persian Speech-to-Text (ASR) Model* (Est. 1399 SH · Supreme Council of Education of Iran).  
از مشارکت پژوهشگران و توسعه‌دهندگان حوزه پردازش گفتار و زبان فارسی استقبال می‌کنیم.

## High-Impact Ways to Contribute

1. **Persian Acoustic Normalizer & Language Model Decoding (`negareh/core/normalizer.py`)**
   - Improve Persian number-to-word verbalization, ZWNJ (`نیم‌فاصله`) edge cases, or benchmark the optional KenLM decoder.
2. **Audio Pipeline & Edge Deployment (`negareh/core/audio.py`, `negareh/core/engine.py`)**
   - Evaluate Silero VAD on diverse audio, ONNX Runtime accelerated inference, or speaker diarization hooks.
3. **Training & Benchmark Scripts (`negareh/training/`, `negareh/data/`)**
   - Add dataset adapters (Common Voice FA, Mana-TTS, PESTE benchmark) or distributed multi-GPU training helpers.
4. **Next.js 16 Architectural Pro-Audio Studio (`web/`)**
   - Improve waveform navigation and keyboard workflows for long recordings.

## Local Development Setup

```bash
git clone https://github.com/arshiaseyedjalili/Negareh.git
cd Negareh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,web]"
pytest -v
```

For the Next.js 16 Studio:

```bash
cd web && npm ci && npm test && npm run build
```

## Pull Request Checklist

- [ ] All unit tests pass (`pytest -v`).
- [ ] Next.js Studio compiles cleanly (`cd web && npm run build`) if UI files changed.
- [ ] No large binary weights (`.pth`, `.bin`, `.onnx`, `.wav`) are committed to Git history.
