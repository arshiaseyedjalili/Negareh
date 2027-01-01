<div align="center">

<!-- WATCHTOWER_2026_LOGO -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/negareh-logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/negareh-logo-light.svg" />
  <img alt="Negareh (نگاره) — 2026 Semantic Architectural Logotype" src="./assets/negareh-logo-dark.svg" width="540" />
</picture>
<br />


<img src="./assets/negareh-hero-banner.png" width="100%" alt="Negareh (نگاره) — Iran's First Indigenous Local Persian Speech-to-Text Model, Commissioned by the Supreme Council of Education of Iran (1399 SH)" />

<br />

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/LANG-ENGLISH-00FFCC?style=for-the-badge&labelColor=161B22" alt="English Documentation" /></a>
  <a href="README.fa.md"><img src="https://img.shields.io/badge/مستندات_فارسی-PERSIAN_DOCS-FFB84D?style=for-the-badge&labelColor=161B22" alt="مستندات فارسی نگاره" /></a>
  <a href="assets/video/negareh-intro.mp4"><img src="https://img.shields.io/badge/HD_VIDEO-WATCH_MP4-38BDF8?style=for-the-badge&labelColor=161B22" alt="Watch Full HD Intro Video" /></a>
  <a href="#nextjs-16-studio"><img src="https://img.shields.io/badge/WEB_STUDIO-NEXT.JS_16-F59E0B?style=for-the-badge&logo=nextdotjs&logoColor=F59E0B&labelColor=161B22" alt="Next.js 16 Studio" /></a>
</p>

<!-- NATIONAL HERITAGE GOLDEN MILESTONE BANNER -->
<p>
  <img src="assets/diagrams/negareh-heritage-banner.svg" width="100%" alt="National AI Heritage Milestone — Iran's First Indigenous Local Persian Speech-to-Text Model (1399 SH)" />
</p>

<!-- INLINE AUTOPLAYING VIDEO SHOWCASE -->
<a href="assets/video/negareh-intro.mp4" title="Click to Watch Full HD 1280×720 Intro Video with Audio">
  <img src="assets/video/negareh-preview.webp" width="100%" alt="Negareh (نگاره) Platform Animated Video Showcase" />
</a>

<p>
  <sub>▲ <strong>Live Preview Loop</strong> — <a href="assets/video/negareh-intro.mp4"><strong>Watch / Download Full HD 1280×720 MP4 (with Audio) ↗</strong></a> &nbsp;·&nbsp; <a href="README.fa.md"><strong>مطالعه مستندات کامل فارسی ↗</strong></a></sub>
</p>

<p>
  <img src="https://img.shields.io/badge/Heritage-Est._1399_SH_(2020–2021)-F59E0B?style=flat-square&labelColor=161B22" alt="Established 1399 SH" />
  <img src="https://img.shields.io/badge/Commissioned_By-Supreme_Council_of_Education_of_Iran-00FFCC?style=flat-square&labelColor=161B22" alt="Supreme Council of Education of Iran" />
  <img src="https://img.shields.io/badge/Backbone-Wav2Vec2--XLSR--53_CTC_(315M)-38BDF8?style=flat-square&labelColor=161B22" alt="Wav2Vec2-XLSR-53 CTC" />
  <img src="https://img.shields.io/badge/Privacy-100%25_Air--Gapped_Local-34D399?style=flat-square&labelColor=161B22" alt="100% Offline Local" />
  <img src="https://img.shields.io/badge/Tests-6%2F6_Passing-A78BFA?style=flat-square&labelColor=161B22" alt="6/6 Tests Passing" />
</p>

<p>
  <strong><code>DEV BY: ARSHIAAI</code></strong> &nbsp;·&nbsp;
  <a href="https://github.com/arshiaseyedjalili"><strong>Arshia Seyedjalili ↗</strong></a> &nbsp;·&nbsp;
  <a href="https://arshiaseyedjalili.github.io/"><strong>3D AI Portfolio ↗</strong></a> &nbsp;·&nbsp;
  <a href="mailto:seyedjalili.ai@gmail.com"><strong>Contact</strong></a>


---

## Contributing

Contributions are welcome! Start with a [good first issue](https://github.com/arshiaseyedjalili/Negareh/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22), read [CONTRIBUTING.md](CONTRIBUTING.md), and join [Discussions](https://github.com/arshiaseyedjalili/Negareh/discussions). Comment on an issue to claim it before opening a pull request.
</p>

</div>

---

> ### National AI Milestone — First Indigenous Local Persian Speech-to-Text Model (1399 SH)
>
> **Negareh (نگاره)** was commissioned in **1399 SH (2020–2021)** by the **Supreme Council of Education of Iran (شورای عالی آموزش و پرورش ایران)** as **Iran's first indigenous, 100% locally executed Persian Speech-to-Text (ASR) model**.
>
> Engineered to transcribe sensitive governmental, educational, and council sessions (such as budget hearings, technical-vocational policy meetings, and international school councils) **completely offline without any external cloud API**, Negareh v2.0 now pairs its battle-tested **Wav2Vec2-XLSR-53 CTC** acoustic model with a complete **Inference & Fine-Tuning CLI** and an interactive **Next.js 16 Persian ASR Studio**.

---

## Acoustic & Training Architecture

<div align="center">
  <img src="assets/diagrams/negareh-architecture.svg" width="100%" alt="Negareh v2.0 Wav2Vec2-XLSR-53 CTC Acoustic and Training Architecture" />
</div>

### Core Technical Specifications (`config/config.json` & `config/vocab.json`)

| Component | Exact Configuration | Engineering Role |
| :--- | :--- | :--- |
| **Acoustic Front-End** | 7-layer 1D CNN (`conv_dim=512`, kernels `[10,3,3,3,3,2,2]`, strides `[5,2,2,2,2,2,2]`, GELU) | Downsamples `16 kHz` mono PCM audio by **320×** into **50 Hz** latent acoustic frames (`20 ms` temporal resolution). |
| **Contextual Encoder** | 24-layer Transformer (`hidden_size=1024`, `16` heads, `intermediate_size=4096`, Stable Pre-LN, `LayerDrop=0.1`) | Captures long-range Persian phonetic, prosodic & syntactic context (`~315M` parameters, `SpecAugment` time masking). |
| **Persian CTC Vocabulary** | **40 Tailored Tokens** (`config/vocab.json`): `<pad>`, `<s>`, `</s>`, `<unk>`, `\|`, 34 Persian letters `آ`–`ی` + **`ZWNJ` (`\u200c` نیم‌فاصله)** | Preserves genuine Persian orthography including half-space (`نیم‌فاصله`) and eliminates Arabic glyph drift (`ك`/`ي`/`ة`). |
| **Long-Form Chunking** | RMS energy-based **Silence-Aware Chunker** (`8–20s` bounds, `-38 dBFS` threshold, default) or optional **Silero VAD** backend (`--vad silero`) | Splits multi-hour council MP4/MKV/WAV recordings cleanly at natural pauses without severing Persian words mid-syllable; the Silero backend chunks only detected speech, still capped at `--max-chunk`. |
| **Training & Fine-Tuning** | PyTorch AMP (`FP16`/`BF16`), `CTCLoss(zero_infinity=True)`, CNN feature-encoder freezing, Gradient Accumulation & Cosine LR Warmup | Fine-tunes cleanly from base XLSR-53 or resumes from `.pth` checkpoints (e.g. `model_epoch_135.pth`) with live WER/CER & Best-WER checkpointing. |
| **Local Edge Export** | **ONNX** (dynamic batch/time axes) & **Dynamic INT8 Quantization** | Enables ultra-fast, air-gapped CPU deployment on standard institutional workstations without GPUs. |

---

## Next.js 16 Studio

<div align="center">
  <img src="assets/negareh-studio-ui.png" width="100%" alt="Persian transcription workspace in Negareh Studio" />
</div>

Choose a file or record from your microphone, review playback, then select **Transcribe**. You can edit each timestamped segment and download TXT, SRT, WebVTT or JSON. The browser keeps media and edits in memory. Save recordings and transcripts before closing. The screenshot shows a test configuration.

- Studio defaults to RMS segmentation and greedy decoding. Silero needs the **vad** extra. KenLM needs the **lm** extra and a local **NEGAREH_LM_PATH** in the server's environment. Restart the API after changing settings and refresh the status in Studio.
- The API accepts **vad**, **decoder** and **beam_width** (1–500) at POST /api/transcribe. Local paths are server settings. GET /api/health reports file and package checks without loading weights.
- The default API listens at **127.0.0.1:8090**. Set **NEGAREH_ORIGINS** for other browser origins and **NEXT_PUBLIC_NEGAREH_API** before building for another API address. A remote API receives your media. Keep sensitive recordings on a trusted local machine.
- Browser preview depends on codecs. Install FFmpeg for recordings, video and compressed audio. Files of 24 MiB or more use playback without the waveform to limit browser memory. Cancelling a request stops the browser waiting. Server processing may finish independently.

---

## Production CLI — Usage (Inference) & Training

### 1. Installation

```bash
git clone https://github.com/arshiaseyedjalili/Negareh.git
cd Negareh
python3 -m venv .venv && source .venv/bin/activate

# Lightweight CLI + normalizer + dataset splitter
pip install -e ".[dev]"

# Full PyTorch / Transformers / Audio ASR + Training + FastAPI Studio
pip install -e ".[asr,web,parquet]"

# Optional Silero VAD chunking backend (ONNX Runtime; not a mandatory dependency)
pip install -e ".[vad]"

# Optional KenLM / pyctcdecode beam-search decoder (not a mandatory dependency)
pip install -e ".[lm]"
```

> **Silero VAD note:** Negareh loads the Silero model through ONNX Runtime and
> does not import PyTorch itself on that path (Torch is only an explicit
> fallback if ONNX is unavailable). The upstream `silero-vad` package
> currently declares PyTorch as an unconditional dependency, so installing
> `.[vad]` may still pull PyTorch in transitively; a fully Torch-free install
> would require vendoring the Silero model and driving it through ONNX
> Runtime directly.

> **Model Weights Note:** Pretrained / fine-tuned weight binaries (`pytorch_model.bin` / `model_epoch_135.pth`, ~1.2 GB) are excluded from Git history due to GitHub's 100 MB file limit. Place your local weights inside `./Model/` (alongside `config/config.json`, `config/preprocessor_config.json`, `config/vocab.json`) or pass `--model-dir` / `--checkpoint`.

### 2. Inference CLI (Usage / استفاده)

```bash
# Inspect provenance, Wav2Vec2-XLSR-53 specs & the 40-token Persian CTC vocabulary
negareh info --show-vocab

# Transcribe any local audio/video file (.wav, .mp3, .flac, .mp4, .mkv) to TXT, SRT, VTT, or JSON
negareh transcribe session_budget.mp4 \
  --model-dir ./Model \
  --checkpoint "./Fine Tuning File/model_epoch_135.pth" \
  --format srt --out session_budget.srt

# Optional: chunk with Silero VAD instead of the default RMS silence-aware
# chunker (--vad rms). Only detected speech is transcribed; segments are
# still capped at --max-chunk seconds. Requires: pip install 'negareh[vad]'
negareh transcribe session_budget.mp4 --model-dir ./Model --vad silero --format srt

# Optional: decode with a KenLM language model via pyctcdecode beam search
# instead of greedy CTC argmax (the default). Requires: pip install 'negareh[lm]'
# LM weighting (alpha/beta) is not exposed yet, so pyctcdecode's defaults
# apply; no Persian WER numbers have been measured for this path yet.
negareh transcribe session_budget.mp4 --model-dir ./Model --lm-path ./fa-4gram.binary --beam-width 100 --format srt

# Real-time 100% offline Persian microphone dictation (terminal + rolling log file)
negareh live --model-dir ./Model --window 6.0 --log-file live_minutes.txt

# Normalize Persian text & audit 40-token CTC alphabet coverage
negareh normalize "جلسه شورای عالی آموزش و پرورش در سال ۱۳۹۹"
```

### 3. Training & Fine-Tuning CLI (آموزش و بازآموزی)

```bash
# Step 1: Extract & silence-split long meeting videos into 8–20s 16 kHz mono WAV chunks + manifest.csv
negareh prepare --media-dir ./raw_council_videos --out ./dataset/wav_chunks

# Step 2: Normalize Persian transcripts, audit 40-token OOV coverage & create reproducible train/val/test splits
negareh prepare --manifest ./dataset/manifest.csv --out ./dataset/splits --val-ratio 0.1 --test-ratio 0.1

# Step 3: Validate training schedule (dry-run works on CPU with zero GPU needed)
negareh train --train-manifest ./dataset/splits/train.csv --val-manifest ./dataset/splits/val.csv --dry-run

# Step 4: Launch full Wav2Vec2-CTC fine-tuning (AMP FP16 + Cosine Warmup + Best-WER Checkpointing)
negareh train \
  --train-manifest ./dataset/splits/train.csv \
  --val-manifest ./dataset/splits/val.csv \
  --resume "./Fine Tuning File/model_epoch_135.pth" \
  --epochs 30 --batch-size 4 --grad-accum 4 --lr 1e-4 \
  --out ./checkpoints/negareh-v2

# Step 5: Corpus evaluation (WER, CER, Mean RTF) & ONNX / INT8 CPU Export
negareh eval --manifest ./dataset/splits/test.csv --model-dir ./Model --checkpoint ./checkpoints/negareh-v2/best_model.pth
negareh export --model-dir ./Model --checkpoint ./checkpoints/negareh-v2/best_model.pth --format onnx --out ./exports/negareh.onnx
negareh export --model-dir ./Model --checkpoint ./checkpoints/negareh-v2/best_model.pth --format int8 --out ./exports/negareh_int8.pth
```

#### Check the environment and use pipes

~~~bash
negareh doctor
negareh doctor --json
echo "سلام، نگاره" | negareh normalize --plain
negareh transcribe voice.wav --format srt --out - > captions.srt
~~~

Doctor exits with code 1 if local model files or speech dependencies are missing. It checks presence only. Inference requires a complete local model directory and never downloads missing weights. A checkpoint supplements the base model. The training command can still use a remote base model ID. For local training use --base-model ./Model.

### 4. Launch the Next.js 16 Studio + FastAPI Server

```bash
# Terminal 1 — Local Offline FastAPI Backend (port 8090)
negareh serve --port 8090

# Terminal 2 — Next.js 16 Persian ASR Studio (port 3020)
cd web
npm ci
npm run dev
# Open http://localhost:3020
```

---

## Verification & Testing

```bash
pytest -v
# 15 passed — verifying provenance, 315M architecture config, 40-token Persian CTC
# encode/decode + ZWNJ preservation, WER/CER math, silence-aware WAV chunking,
# optional Silero VAD backend (model stubbed, no download), SRT/VTT/JSON & CLI!
```

```bash
cd web && npm run build
# ✓ Compiled successfully · Zero TypeScript or lint errors
```

---

## Author & Heritage

**Commissioned by:** Supreme Council of Education of Iran (شورای عالی آموزش و پرورش ایران) · **1399 SH (2020–2021)**  
**Engineered by:** **[Arshia Seyedjalili (`ArshiaAi`)](https://github.com/arshiaseyedjalili)** — AI Engineer & Researcher · *Iran's AI Boy (پسر هوش مصنوعی ایران)*.  
Licensed under the [MIT License](LICENSE).
