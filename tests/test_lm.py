"""Tests for the optional KenLM / pyctcdecode beam-search decoder (#1).

Everything runs offline with stub decoders: no pyctcdecode, no KenLM
model, no network.
"""

from __future__ import annotations

import contextlib
import math
import sys
import types

import pytest

from negareh.core import engine as engine_module
from negareh.core import lm
from negareh.core.engine import NegarehASREngine
from negareh.core.lm import (
    LMDecoderUnavailableError,
    build_lm_decoder,
    decode_with_lm,
    ensure_lm_available,
    greedy_ctc_decode,
    labels_from_vocab,
)
from negareh.core.normalizer import load_vocab


def _logits_for(token_ids, vocab_size=40):
    """Synthetic one-hot logits peaking at each token id in turn."""
    frames = []
    for token_id in token_ids:
        frame = [-10.0] * vocab_size
        frame[token_id] = 0.0
        frames.append(frame)
    return frames


def test_labels_from_vocab_maps_blank_and_word_delimiter():
    vocab = load_vocab()
    labels = labels_from_vocab(vocab)
    assert len(labels) == len(vocab)
    assert labels[vocab["<pad>"]] == ""
    assert labels[vocab["|"]] == " "
    assert labels[vocab["س"]] == "س"
    assert labels[vocab["\u200c"]] == "\u200c"


def test_greedy_fallback_on_synthetic_logits():
    vocab = load_vocab()
    # سلام | دنیا, with a repeated token and blanks that must collapse/drop.
    ids = [vocab[t] for t in ["س", "س", "ل", "ا", "م", "|", "<pad>", "د", "ن", "ی", "ا"]]
    assert greedy_ctc_decode(_logits_for(ids), vocab) == "سلام دنیا"


def test_beam_search_hook_with_stub_decoder():
    vocab = load_vocab()
    seen = {}

    class StubDecoder:
        def decode(self, logits, beam_width=100):
            seen["logits"] = logits
            seen["beam_width"] = beam_width
            return "سلام<unk> دنیا"

    def factory(labels, kenlm_model_path=None):
        seen["labels"] = labels
        seen["kenlm_model_path"] = kenlm_model_path
        return StubDecoder()

    decoder = build_lm_decoder(vocab, "fa-4gram.binary", decoder_factory=factory)
    logits = _logits_for([vocab["س"], vocab["ل"]])
    text = decode_with_lm(logits, decoder, beam_width=25)

    assert text == "سلام دنیا"  # special token stripped
    assert seen["beam_width"] == 25
    assert seen["logits"] is logits
    assert seen["kenlm_model_path"] == "fa-4gram.binary"
    assert seen["labels"][vocab["<pad>"]] == ""
    assert seen["labels"][vocab["|"]] == " "


def test_zwnj_survives_decode_with_lm_end_to_end():
    vocab = load_vocab()
    # می‌خواهم ("I want"): م ی ZWNJ خ و ا ه م. The stub decoder rebuilds
    # the text from the labels it was built with, argmaxing the logits,
    # so this covers labels_from_vocab -> build -> decode_with_lm.
    tokens = ["م", "ی", "\u200c", "خ", "و", "ا", "ه", "م"]

    class LabelStubDecoder:
        def __init__(self, labels):
            self.labels = labels

        def decode(self, logits, beam_width=100):
            text = "".join(
                self.labels[max(range(len(frame)), key=lambda i: frame[i])]
                for frame in logits
            )
            return text + "<unk>"

    decoder = build_lm_decoder(
        vocab,
        "fa-4gram.binary",
        decoder_factory=lambda labels, kenlm_model_path=None: LabelStubDecoder(labels),
    )
    text = decode_with_lm(_logits_for([vocab[t] for t in tokens]), decoder)

    assert text == "می\u200cخواهم"
    assert text.count("\u200c") == 1
    assert " \u200c" not in text and "\u200c " not in text


def test_missing_lm_extra_fails_fast_with_install_message(monkeypatch):
    monkeypatch.setattr(lm, "_module_available", lambda name: False)
    with pytest.raises(LMDecoderUnavailableError, match=r"negareh\[lm\]") as excinfo:
        ensure_lm_available()
    assert "pyctcdecode" in str(excinfo.value)
    assert "kenlm" in str(excinfo.value)
    with pytest.raises(LMDecoderUnavailableError, match=r"negareh\[lm\]"):
        build_lm_decoder(load_vocab(), "fa-4gram.binary")


@pytest.mark.parametrize("missing", ["pyctcdecode", "kenlm"])
def test_ensure_lm_available_requires_both_modules(monkeypatch, missing):
    monkeypatch.setattr(lm, "_module_available", lambda name: name != missing)
    with pytest.raises(LMDecoderUnavailableError, match=missing):
        ensure_lm_available()


def test_engine_defaults_to_greedy_and_validates_beam_width(tmp_path):
    engine = NegarehASREngine(model_dir=tmp_path)
    assert engine.lm_path is None
    assert engine._lm_decoder is None

    with pytest.raises(ValueError, match="beam_width"):
        NegarehASREngine(model_dir=tmp_path, lm_path="x.binary", beam_width=0)


def test_engine_rejects_missing_lm_file_on_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(lm, "_module_available", lambda name: True)
    missing = tmp_path / "no-such-model.binary"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        NegarehASREngine(model_dir=tmp_path, lm_path=missing)
    with pytest.raises(ValueError, match="not a file"):
        NegarehASREngine(model_dir=tmp_path, lm_path=tmp_path)


def test_engine_missing_lm_extra_errors_on_construction(tmp_path, monkeypatch):
    lm_file = tmp_path / "fa-4gram.binary"
    lm_file.write_bytes(b"stub")
    monkeypatch.setattr(lm, "_module_available", lambda name: name != "kenlm")
    with pytest.raises(LMDecoderUnavailableError, match=r"kenlm"):
        NegarehASREngine(model_dir=tmp_path, lm_path=lm_file)


def test_engine_transcribe_samples_uses_lm_branch(tmp_path, monkeypatch):
    """Stubbed torch/numpy/processor/model/decoder: no real deps needed."""
    vocab = load_vocab()
    tokens = ["م", "ی", "\u200c", "خ", "و", "ا", "ه", "م"]
    token_ids = [vocab[t] for t in tokens]
    seen = {}

    class FakeTensor:
        def __init__(self, data):
            self.data = data

        def float(self):
            return self

        def to(self, device):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.data

        def __getitem__(self, index):
            return FakeTensor(self.data[index])

        def mean(self):
            flat = [value for batch in self.data for value in batch]
            return FakeTensor(sum(flat) / len(flat))

        def item(self):
            return self.data

    def _softmax_rows(logits, log=False):
        rows = []
        for batch in logits.data:
            out_batch = []
            for frame in batch:
                peak = max(frame)
                denom = sum(math.exp(value - peak) for value in frame)
                if log:
                    out_batch.append([value - peak - math.log(denom) for value in frame])
                else:
                    out_batch.append([math.exp(value - peak) / denom for value in frame])
            rows.append(out_batch)
        return FakeTensor(rows)

    def fake_max(tensor, dim=-1):
        values = [[max(frame) for frame in batch] for batch in tensor.data]
        indices = [
            [max(range(len(frame)), key=lambda i: frame[i]) for frame in batch]
            for batch in tensor.data
        ]
        return FakeTensor(values), FakeTensor(indices)

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = lambda: contextlib.nullcontext()
    fake_torch.softmax = lambda tensor, dim=-1: _softmax_rows(tensor)
    fake_torch.log_softmax = lambda tensor, dim=-1: _softmax_rows(tensor, log=True)
    fake_torch.max = fake_max
    fake_numpy = types.ModuleType("numpy")
    fake_numpy.float32 = float
    fake_numpy.asarray = lambda samples, dtype=None: list(samples)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "numpy", fake_numpy)
    monkeypatch.setattr(lm, "_module_available", lambda name: True)

    class StubDecoder:
        def decode(self, logits, beam_width=100):
            seen["log_probs"] = logits
            seen["beam_width"] = beam_width
            return "می\u200cخواهم<unk>"

    def fake_build_lm_decoder(build_vocab, lm_path):
        seen["build_vocab"] = build_vocab
        seen["build_lm_path"] = lm_path
        return StubDecoder()

    monkeypatch.setattr(engine_module, "build_lm_decoder", fake_build_lm_decoder)

    class StubProcessor:
        tokenizer = types.SimpleNamespace(get_vocab=lambda: vocab)

        def __call__(self, samples, sampling_rate=None, return_tensors=None, padding=None):
            seen["samples"] = samples
            seen["sampling_rate"] = sampling_rate
            return types.SimpleNamespace(input_values=FakeTensor(samples))

        def batch_decode(self, pred_ids, skip_special_tokens=True):
            raise AssertionError("greedy batch_decode must not run on the LM branch")

    class StubModel:
        def __call__(self, input_values):
            return types.SimpleNamespace(logits=FakeTensor([_logits_for(token_ids)]))

    lm_file = tmp_path / "fa-4gram.binary"
    lm_file.write_bytes(b"stub")
    engine = NegarehASREngine(model_dir=tmp_path, lm_path=lm_file, beam_width=7)
    engine.model = StubModel()
    engine.processor = StubProcessor()

    text, confidence = engine.transcribe_samples([0.0, 0.1, -0.1], sample_rate=16_000)

    assert text == "می\u200cخواهم"  # ZWNJ preserved through normalisation
    assert confidence > 0.99
    assert seen["beam_width"] == 7
    assert seen["build_vocab"] == vocab
    assert seen["build_lm_path"] == lm_file
    assert seen["sampling_rate"] == 16_000
    argmax_ids = [
        max(range(len(frame)), key=lambda i: frame[i]) for frame in seen["log_probs"]
    ]
    assert argmax_ids == token_ids


def test_cli_transcribe_exposes_lm_options():
    from click.testing import CliRunner

    from negareh.cli import cli

    result = CliRunner().invoke(cli, ["transcribe", "--help"])
    assert result.exit_code == 0
    assert "--lm-path" in result.output
    assert "--beam-width" in result.output
