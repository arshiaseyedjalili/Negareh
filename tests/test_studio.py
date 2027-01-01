"""Cross-interface regressions, without network, model downloads or a GPU."""

import json
from unittest.mock import Mock

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from negareh import api
from negareh.cli import cli
from negareh.diagnostics import capabilities
from negareh.core.audio import TranscriptSegment, split_silence_aware
from negareh.core.engine import NegarehASREngine, TranscriptionResult


@pytest.fixture
def result():
    return TranscriptionResult("voice.wav", 61.5, 1, 0.02, "cpu", [
        TranscriptSegment(1, 59.987, 61.5, "سلام", .921),
    ], "سلام")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "_ENGINE", None)
    monkeypatch.setattr(api, "_ENGINE_KEY", None)
    monkeypatch.setattr(api, "LM_PATH", "server.binary")
    monkeypatch.setattr(api, "capabilities", lambda *_: dict(
        model=True, asr=True, lm_file=True, kenlm=True, silero=True, ffmpeg=True,
    ))
    with TestClient(api.app) as session:
        yield session


def test_studio_decoders(client, monkeypatch, result):
    factory = Mock()
    monkeypatch.setattr(api, "NegarehASREngine", factory)
    engine = factory.return_value
    engine.transcribe_file.return_value = result
    files = {"file": ("sample.wav", b"audio")}
    url = "/api/transcribe?fmt=srt&decoder=kenlm&beam_width=32&vad=silero&lm_path=user.binary"
    response = client.post(url, files=files)
    assert response.status_code == 200
    assert "00:00:59,987 --> 00:01:01,500" in response.json()["formatted"]
    assert factory.call_args.kwargs["lm_path"] == "server.binary"
    assert factory.call_args.kwargs["beam_width"] == 32
    assert engine.transcribe_file.call_args.kwargs == {"vad": "silero"}
    assert not engine.transcribe_file.call_args.args[0].exists()
    client.post(url, files=files)
    assert factory.call_count == 1
    client.post("/api/transcribe", files=files)
    assert factory.call_count == 2
    assert factory.call_args.kwargs["lm_path"] is None
    assert engine.transcribe_file.call_args.kwargs == {"vad": "rms"}


@pytest.mark.parametrize("query", ["vad=no", "decoder=no", "beam_width=0", "beam_width=501", "fmt=html"])
def test_invalid_options(client, query):
    assert client.post("/api/transcribe?" + query, files={"file": ("s.wav", b"x")}).status_code == 422


def test_health_and_unavailable(client, monkeypatch):
    monkeypatch.setattr(api, "capabilities", lambda *_: {"kenlm": False, "lm_file": False})
    response = client.get("/api/health")
    assert not response.json()["capabilities"]["kenlm"]
    assert "server.binary" not in response.text
    r = client.post("/api/transcribe?decoder=kenlm", files={"file": ("s.wav", b"x")})
    assert r.status_code == 503
    assert api._ENGINE is None


def test_missing_model_never_downloads(tmp_path):
    with pytest.raises(FileNotFoundError, match="Local model"):
        NegarehASREngine(tmp_path / "missing").load()


@pytest.mark.parametrize("processor", ["preprocessor_config.json", "processor_config.json"])
def test_recognize_local_processor_layouts(tmp_path, processor):
    for name in (processor, "config.json", "vocab.json", "model.safetensors"):
        (tmp_path / name).touch()
    assert capabilities(tmp_path)["model"]
    assert not capabilities(tmp_path, tmp_path / "missing.pth")["model"]


def test_rms_chunks_respect_hard_limit_and_make_progress():
    with pytest.raises(ValueError):
        split_silence_aware([0.1], min_chunk_s=1e-8, max_chunk_s=1e-8)
    chunks = split_silence_aware([0.0] * 1234, sample_rate=1000, min_chunk_s=.2, max_chunk_s=.2)
    assert max(len(chunk.samples) for chunk in chunks) <= 200
    assert sum(len(chunk.samples) for chunk in chunks) == 1234


def test_doctor_and_stdin(tmp_path):
    runner = CliRunner()
    response = runner.invoke(cli, ["doctor", "--model-dir", str(tmp_path), "--json"])
    assert response.exit_code == 1
    assert not json.loads(response.output)["ready"]
    r = runner.invoke(cli, ["normalize", "--json"], input="سلام، كيان!")
    assert json.loads(r.output)["normalized"] == "سلام کیان"
    assert runner.invoke(cli, ["normalize", "--plain", "ي"]).output.strip() == "ی"


def test_doctor_renders_literal_install_extras(monkeypatch):
    monkeypatch.setattr("negareh.cli.capabilities", lambda *_: dict.fromkeys(
        ["model", "asr", "ffmpeg", "kenlm", "lm_file", "silero"], False,
    ))
    result = CliRunner().invoke(cli, ["doctor"])
    for extra in ("asr", "vad", "lm"):
        assert f".[{extra}]" in result.output


def test_pipe_and_validation(tmp_path, monkeypatch, result):
    runner = CliRunner()
    src = tmp_path / "sample.wav"
    src.touch()
    args = ["transcribe", str(src)]
    assert runner.invoke(cli, args + ["--max-chunk", "0"]).exit_code == 2
    monkeypatch.setattr(NegarehASREngine, "transcribe_file", lambda *a, **k: result)
    output = runner.invoke(cli, args + ["--format", "json"])
    assert json.loads(output.output)["full_text"] == "سلام"
    assert runner.invoke(cli, args + ["--out", "-"]).output == "سلام\n"
