"""Negareh (نگاره) Production CLI — Offline Persian Speech-to-Text Inference & Fine-Tuning Suite.

Commissioned by the Supreme Council of Education of Iran (1399 SH / 2020-2021)
as Iran's First Indigenous Local Persian Speech-to-Text (ASR) Model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import click
from dotenv import load_dotenv
from rich.text import Text
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import PROVENANCE_EN, PROVENANCE_FA, __version__
from .diagnostics import capabilities
from .core.audio import format_transcript
from .core.engine import NegarehASREngine, inspect_architecture_config
from .core.normalizer import audit_vocab_coverage, compute_wer_cer, load_vocab, normalize_persian_text
from .data.prepare import prepare_from_media_dir, read_manifest, split_manifest
from .training.trainer import TrainConfig, build_training_plan, run_training

console = Console()


class Workspace(click.Group):
    """Keep help readable in narrow terminals and plain-text pipes."""

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except (click.exceptions.Exit, click.Abort):
            raise
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            raise click.ClickException(str(exc)) from exc

    def format_commands(self, ctx, formatter):
        for heading, names in (
            ("Speech", ["transcribe", "live", "normalize"]),
            ("Training", ["prepare", "train", "eval", "export"]),
            ("Workspace", ["doctor", "serve", "info"]),
        ):
            with formatter.section(click.style(heading, fg="cyan", bold=True)):
                formatter.write_dl([
                    (name, self.commands[name].get_short_help_str(max(28, formatter.width - 18)))
                    for name in names
                ])


@click.group(cls=Workspace, context_settings={"help_option_names": ["-h", "--help"]},
             epilog="Start with negareh doctor, then try negareh transcribe audio.wav --format srt.")
@click.version_option(__version__, prog_name="negareh")
def cli() -> None:
    """Negareh  /  Persian speech recognition and training  ·  نگاره"""
    load_dotenv()


@cli.command("doctor", short_help="Check local weights, audio tools and optional decoders.")
@click.option("--model-dir", default="./Model", envvar="NEGAREH_MODEL_DIR", show_default=True)
@click.option("--checkpoint", envvar="NEGAREH_CHECKPOINT_PATH")
@click.option("--lm-path", envvar="NEGAREH_LM_PATH")
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable diagnostics.")
def cmd_doctor(model_dir, checkpoint, lm_path, as_json):
    """Inspect files and package availability without loading models or downloading data."""
    checks = capabilities(model_dir, checkpoint, lm_path)
    ready = checks["model"] and checks["asr"]
    if as_json:
        click.echo(json.dumps({"version": __version__, "ready": ready, **checks}))
    else:
        table = Table(title=f"Negareh {__version__}  /  Local setup", border_style="cyan")
        table.add_column("Component")
        table.add_column("Check")
        table.add_column("If missing")
        for key, name, hint in (
            ("model", "Model", "Check --model-dir and checkpoint files"),
            ("asr", "Speech", 'pip install -e ".[asr]"'),
            ("ffmpeg", "FFmpeg", "Add ffmpeg to PATH for compressed media"),
            ("silero", "Silero", 'Optional: pip install -e ".[vad]"'),
            ("kenlm", "KenLM", 'Optional: pip install -e ".[lm]"'),
            ("lm_file", "LM file", "Optional: set NEGAREH_LM_PATH"),
        ):
            ok = checks[key]
            table.add_row(name, "[green]Found" if ok else "[yellow]Missing", Text("—" if ok else hint))
        console.print(table)
        console.print("Run negareh transcribe audio.wav" if ready else "Model and Speech are required for inference.")
    if not ready:
        raise click.exceptions.Exit(1)


@cli.command("info", short_help="Inspect architecture and Persian CTC tokens.")
@click.option("--show-vocab", is_flag=True, help="Display the full 40-token Persian CTC character vocabulary.")
def cmd_info(show_vocab: bool) -> None:
    """Display Negareh provenance, Wav2Vec2-XLSR-53 CTC architecture specs & hardware telemetry."""
    arch = inspect_architecture_config()
    console.print(
        Panel(
            f"[bold cyan]Negareh (نگاره) v{__version__}[/bold cyan]\n"
            f"[yellow]{PROVENANCE_EN}[/yellow]\n"
            f"[dim]{PROVENANCE_FA}[/dim]",
            title="National Indigenous Persian ASR Heritage",
            border_style="bright_cyan",
        )
    )

    tbl = Table(title="Acoustic Model Architecture Telemetry", border_style="cyan")
    tbl.add_column("Parameter", style="bold cyan")
    tbl.add_column("Specification", style="white")
    tbl.add_row("Backbone", f"{arch['backbone']} ({arch['approx_parameters']} params)")
    tbl.add_row("CNN Feature Encoder", f"{arch['num_feat_extract_layers']} layers · dim 512 · downsample {arch['downsample_factor']}×")
    tbl.add_row("Transformer Encoder", f"{arch['num_hidden_layers']} layers · hidden {arch['hidden_size']} · {arch['num_attention_heads']} heads · FFN {arch['intermediate_size']}")
    tbl.add_row("Audio Input Rate", f"{arch['sampling_rate_hz']} Hz Mono PCM -> {arch['frame_rate_hz']} Hz CTC frames")
    tbl.add_row("Persian CTC Alphabet", f"{arch['persian_vocab_size']} tokens (34 Persian letters + ZWNJ نیم‌فاصله + CTC control tokens)")
    tbl.add_row("Privacy & Execution", "100% Local / Air-Gapped Offline (Zero Cloud API Dependency)")
    console.print(tbl)

    if show_vocab:
        vocab = load_vocab()
        vtbl = Table(title="Negareh 40-Token Persian CTC Vocabulary", border_style="yellow")
        vtbl.add_column("ID", justify="right", style="cyan")
        vtbl.add_column("Token", style="bold white")
        vtbl.add_column("Role", style="dim")
        for tok, idx in sorted(vocab.items(), key=lambda kv: kv[1]):
            role = "ZWNJ (نیم‌فاصله)" if tok == "\u200c" else ("Word Delimiter" if tok == "|" else ("Special" if tok.startswith("<") else "Persian Letter"))
            vtbl.add_row(str(idx), repr(tok) if tok == "\u200c" else tok, role)
        console.print(vtbl)


@cli.command("transcribe", short_help="Convert audio or video to TXT, SRT, VTT or JSON.")
@click.argument("input_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--model-dir", default="./Model", envvar="NEGAREH_MODEL_DIR", show_default=True, help="Local directory with config.json, vocab.json & pytorch_model.bin.")
@click.option("--checkpoint", envvar="NEGAREH_CHECKPOINT_PATH", default=None, help="Optional fine-tuned .pth state_dict (e.g. model_epoch_135.pth).")
@click.option("--format", "fmt", default="txt", type=click.Choice(["txt", "srt", "vtt", "json"]), show_default=True)
@click.option("--out", "output_file", default=None, help="Write UTF-8 output to file, or - for raw stdout.")
@click.option("--device", default="auto", type=click.Choice(["auto", "cuda", "mps", "cpu"]), show_default=True)
@click.option("--fp16", is_flag=True, help="Enable FP16 inference on CUDA GPUs.")
@click.option("--min-chunk", default=8.0, show_default=True, help="Minimum silence-aware segment length (seconds, RMS backend).")
@click.option("--max-chunk", default=20.0, show_default=True, help="Maximum segment length (seconds, both backends).")
@click.option("--lm-path", default=None, type=click.Path(exists=True), help="Optional KenLM language model (.arpa/.binary) for pyctcdecode beam-search decoding (requires pip install 'negareh[lm]'); default is greedy CTC.")
@click.option("--beam-width", default=100, show_default=True, type=click.IntRange(min=1), help="Beam width for KenLM beam-search decoding (only used with --lm-path).")
@click.option(
    "--vad",
    default="rms",
    type=click.Choice(["rms", "silero"]),
    show_default=True,
    help="Chunking backend: 'rms' built-in silence-aware chunker, or 'silero' Silero VAD speech segmentation (requires pip install 'negareh[vad]').",
)
def cmd_transcribe(
    input_path: str,
    model_dir: str,
    checkpoint: Optional[str],
    fmt: str,
    output_file: Optional[str],
    device: str,
    fp16: bool,
    min_chunk: float,
    max_chunk: float,
    lm_path: Optional[str],
    beam_width: int,
    vad: str,
) -> None:
    """Transcribe any Persian audio or video file completely offline (TXT / SRT / VTT / JSON)."""
    if not (0 < max_chunk < float("inf")) or (vad == "rms" and not 0 < min_chunk <= max_chunk):
        raise click.UsageError("Use positive chunk lengths and --min-chunk <= --max-chunk for RMS.")
    try:
        engine = NegarehASREngine(model_dir=model_dir, checkpoint_path=checkpoint, device=device, fp16=fp16, lm_path=lm_path, beam_width=beam_width)
        res = engine.transcribe_file(input_path, min_chunk_s=min_chunk, max_chunk_s=max_chunk, vad=vad)
    except (RuntimeError, OSError, ValueError, ImportError) as exc:
        raise click.ClickException(str(exc)) from exc
    formatted = format_transcript(res.segments, fmt=fmt)

    if output_file and output_file != "-":
        try:
            Path(output_file).write_text(formatted, encoding="utf-8")
        except OSError as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"Saved {fmt.upper()} → {output_file}", err=True)
    elif output_file == "-" or fmt != "txt" or not sys.stdout.isatty():
        click.echo(formatted.encode("utf-8"), nl=False)
    else:
        console.print(Panel(Text(formatted.strip()), title=f"Transcript · {res.duration_s}s · RTF {res.rtf} · {res.device}", border_style="cyan"))


@cli.command("live", short_help="Dictate from a microphone.")
@click.option("--model-dir", default="./Model", envvar="NEGAREH_MODEL_DIR", show_default=True)
@click.option("--checkpoint", envvar="NEGAREH_CHECKPOINT_PATH", default=None, help="Optional fine-tuned .pth weights.")
@click.option("--window", "window_s", default=6.0, type=click.FloatRange(min=0.1), show_default=True, help="Capture window in seconds.")
@click.option("--log-file", default="negareh_live_transcript.txt", show_default=True)
def cmd_live(model_dir: str, checkpoint: Optional[str], window_s: float, log_file: str) -> None:
    """Real-time offline Persian microphone dictation into terminal + rolling log file."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise click.ClickException("Install sounddevice (`pip install -e '.[live]'`) for live microphone dictation.") from exc

    engine = NegarehASREngine(model_dir=model_dir, checkpoint_path=checkpoint)
    engine.load()
    console.print(f"[bold cyan]🎙 Negareh Live Offline Dictation started (16 kHz · {window_s}s window). Press Ctrl+C to stop.[/bold cyan]")
    try:
        while True:
            rec = sd.rec(int(window_s * 16_000), samplerate=16_000, channels=1, dtype="float32")
            sd.wait()
            text, conf = engine.transcribe_samples(rec.flatten(), 16_000)
            if text:
                console.print(f"[green][conf={conf:.2f}][/green] {text}")
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(text + "\n")
    except KeyboardInterrupt:
        console.print(f"\n[yellow]Session ended. Transcript saved to {log_file}.[/yellow]")


@cli.command("prepare", short_help="Segment media or split a dataset.")
@click.option("--media-dir", default=None, type=click.Path(exists=True), help="Directory of MP4/MKV/WAV files to silence-split into 8-20s chunks.")
@click.option("--manifest", default=None, type=click.Path(exists=True), help="Existing CSV/JSONL/XLSX manifest to normalize, audit & split.")
@click.option("--out", "output_dir", required=True, help="Output directory for prepared segments or train/val/test CSVs.")
@click.option("--val-ratio", default=0.1, show_default=True)
@click.option("--test-ratio", default=0.1, show_default=True)
def cmd_prepare(media_dir: Optional[str], manifest: Optional[str], output_dir: str, val_ratio: float, test_ratio: float) -> None:
    """Prepare Persian speech training datasets (video silence splitting, Persian normalization & train/val/test splits)."""
    if media_dir and manifest:
        raise click.UsageError("Choose only one of --media-dir and --manifest.")
    if media_dir:
        res = prepare_from_media_dir(media_dir, output_dir)
        console.print(f"[bold green]✔ Extracted {res['segments_created']} WAV segments from {res['files_processed']} media files -> {res['manifest_path']}[/bold green]")
        return
    if manifest:
        if not (0 <= val_ratio < 1 and 0 <= test_ratio < 1 and val_ratio + test_ratio < 1):
            raise click.UsageError("Use non-negative split ratios with a sum below 1.")
        res = split_manifest(manifest, output_dir, val_ratio=val_ratio, test_ratio=test_ratio)
        audit = res["vocab_audit"]
        console.print(
            Panel(
                f"• [bold]Total Samples:[/bold] {res['total']} (Train {res['train']} / Val {res['val']} / Test {res['test']})\n"
                f"• [bold]40-Token Persian Vocab Coverage:[/bold] {audit['coverage_pct']}%\n"
                f"• [bold]OOV Characters:[/bold] {audit['oov_chars'] or 'None (100% clean)'}\n"
                f"• [bold]Outputs:[/bold] {res['paths']['train']}, {res['paths']['val']}, {res['paths']['test']}",
                title="Negareh Dataset Preparation Report",
                border_style="green",
            )
        )
        return
    raise click.UsageError("Provide either --media-dir or --manifest.")


@cli.command("train", short_help="Fine-tune a model or preview the training plan.")
@click.option("--train-manifest", required=True, type=click.Path(exists=True), help="Training CSV/JSONL/XLSX manifest.")
@click.option("--val-manifest", default=None, type=click.Path(exists=True), help="Optional validation manifest for live WER/CER.")
@click.option("--base-model", default="masoudmzb/wav2vec2-xlsr-multilingual-53-fa", show_default=True, help="Local model dir or HuggingFace base ID.")
@click.option("--resume", "resume_checkpoint", default=None, help="Resume fine-tuning from a .pth checkpoint (e.g. model_epoch_135.pth).")
@click.option("--out", "output_dir", default="./checkpoints/negareh-finetuned", show_default=True)
@click.option("--epochs", default=20, show_default=True, type=click.IntRange(min=1))
@click.option("--batch-size", default=4, show_default=True, type=click.IntRange(min=1))
@click.option("--grad-accum", default=4, show_default=True, type=click.IntRange(min=1))
@click.option("--lr", default=1e-4, show_default=True, type=click.FloatRange(min=0, min_open=True))
@click.option("--no-freeze-cnn", is_flag=True, help="Unfreeze the 7-layer CNN feature encoder during fine-tuning.")
@click.option("--dry-run", is_flag=True, help="Validate manifests & print training schedule without launching PyTorch training.")
def cmd_train(
    train_manifest: str,
    val_manifest: Optional[str],
    base_model: str,
    resume_checkpoint: Optional[str],
    output_dir: str,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    no_freeze_cnn: bool,
    dry_run: bool,
) -> None:
    """Fine-tune or train Negareh Wav2Vec2-CTC on custom Persian speech corpora with AMP & Best-WER checkpointing."""
    cfg = TrainConfig(
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        base_model=base_model,
        resume_checkpoint=resume_checkpoint,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        learning_rate=lr,
        freeze_feature_encoder=not no_freeze_cnn,
    )
    plan = build_training_plan(cfg)
    console.print(
        Panel(
            f"• [bold]Train / Val Samples:[/bold] {plan['train_samples']} / {plan['val_samples']}\n"
            f"• [bold]Effective Batch Size:[/bold] {plan['effective_batch_size']} ({cfg.batch_size} × {cfg.grad_accum_steps})\n"
            f"• [bold]Total Steps / Warmup:[/bold] {plan['total_optimizer_steps']} / {plan['warmup_steps']}\n"
            f"• [bold]Loss / Scheduler:[/bold] {plan['loss']} · {plan['scheduler']}\n"
            f"• [bold]CNN Feature Encoder Frozen:[/bold] {cfg.freeze_feature_encoder}",
            title="Negareh Training Plan",
            border_style="yellow",
        )
    )
    if dry_run:
        console.print("[bold green]✔ Dry-run validation complete.[/bold green]")
        return

    res = run_training(cfg)
    console.print(f"[bold green]✔ Training complete! Best WER={res['best_wer']} · Checkpoints saved to {res['output_dir']}[/bold green]")


@cli.command("eval", short_help="Measure word and character error rates.")
@click.option("--manifest", required=True, type=click.Path(exists=True), help="Test CSV/JSONL/XLSX manifest.")
@click.option("--model-dir", default="./Model", envvar="NEGAREH_MODEL_DIR", show_default=True)
@click.option("--checkpoint", envvar="NEGAREH_CHECKPOINT_PATH", default=None)
@click.option("--report", "report_path", default="negareh_eval_report.json", show_default=True)
def cmd_eval(manifest: str, model_dir: str, checkpoint: Optional[str], report_path: str) -> None:
    """Evaluate Negareh corpus-level WER, CER, and Real-Time Factor (RTF) on a test manifest."""
    rows = read_manifest(manifest)
    engine = NegarehASREngine(model_dir=model_dir, checkpoint_path=checkpoint)
    refs, hyps, rtfs = [], [], []
    for r in rows:
        res = engine.transcribe_file(r["wav"])
        refs.append(r["transcript"])
        hyps.append(res.full_text)
        rtfs.append(res.rtf)
    wer, cer = compute_wer_cer(refs, hyps)
    avg_rtf = round(sum(rtfs) / max(1, len(rtfs)), 4)
    summary = {"samples": len(rows), "wer": wer, "cer": cer, "mean_rtf": avg_rtf}
    Path(report_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[bold cyan]Eval Complete:[/bold cyan] WER={wer*100:.2f}% · CER={cer*100:.2f}% · Mean RTF={avg_rtf} -> {report_path}")


@cli.command("export", short_help="Export ONNX or INT8 weights.")
@click.option("--model-dir", default="./Model", envvar="NEGAREH_MODEL_DIR", show_default=True)
@click.option("--checkpoint", envvar="NEGAREH_CHECKPOINT_PATH", default=None)
@click.option("--format", "fmt", default="onnx", type=click.Choice(["onnx", "int8"]), show_default=True)
@click.option("--out", "output_path", required=True)
def cmd_export(model_dir: str, checkpoint: Optional[str], fmt: str, output_path: str) -> None:
    """Export Negareh to ONNX or Dynamic INT8 Quantized weights for ultra-fast local CPU deployment."""
    engine = NegarehASREngine(model_dir=model_dir, checkpoint_path=checkpoint)
    saved = engine.export_model(output_path, fmt=fmt)
    console.print(f"[bold green]✔ Exported Negareh ({fmt.upper()}) -> {saved}[/bold green]")


@cli.command("normalize", short_help="Clean Persian text from an argument or stdin.")
@click.argument("text", required=False)
@click.option("--json", "as_json", is_flag=True, help="Emit normalized text and vocabulary audit.")
@click.option("--plain", is_flag=True, help="Emit only normalized text.")
def cmd_normalize(text: Optional[str], as_json: bool, plain: bool) -> None:
    """Normalize Persian text and audit coverage against Negareh's 40-token CTC alphabet."""
    if plain and as_json:
        raise click.UsageError("Choose either --plain or --json.")
    if text is None:
        if sys.stdin.isatty():
            raise click.UsageError("Provide TEXT or pipe UTF-8 text to stdin.")
        text = sys.stdin.read()
    norm = normalize_persian_text(text)
    audit = audit_vocab_coverage([norm])
    if as_json or plain:
        result = json.dumps({"normalized": norm, "vocab_audit": audit}, ensure_ascii=False) if as_json else norm
        click.echo(result.encode("utf-8"))
        return
    console.print("[bold cyan]Normalized:[/bold cyan]", Text(norm))
    console.print(f"[dim]40-Token Vocab Coverage: {audit['coverage_pct']}% · OOV: {audit['oov_chars'] or 'None'}[/dim]")


@cli.command("serve", short_help="Start the Studio API.")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8090, type=click.IntRange(1,65535), show_default=True)
def cmd_serve(host: str, port: int) -> None:
    """Launch the Negareh FastAPI backend powering the Next.js Studio UI."""
    try:
        import uvicorn
    except ImportError as exc:
        raise click.ClickException("Install negareh[web] to start Studio.") from exc
    console.print(f"[bold cyan]Starting Negareh (نگاره) API on http://{host}:{port}[/bold cyan]")
    uvicorn.run("negareh.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    cli()
