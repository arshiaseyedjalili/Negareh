"""Optional KenLM / pyctcdecode beam-search CTC decoding.

Greedy CTC argmax decoding is Negareh's default and needs no extra
dependencies. When a KenLM language model is supplied (``--lm-path``),
decoding instead goes through ``pyctcdecode`` beam search. The LM
weighting parameters (``alpha``/``beta``) are not exposed by Negareh
yet, so pyctcdecode's defaults apply, and no Persian WER numbers have
been measured for this path yet -- treat any accuracy change as
unbenchmarked until an evaluation is published. Those dependencies
live in the ``lm`` extra only and are imported lazily::

    pip install 'negareh[lm]'

The decoder builder is injectable (:func:`build_lm_decoder` takes a
``decoder_factory``) so tests can exercise the beam-search hook on
synthetic logits with a stub decoder: the test suite never needs
``pyctcdecode`` or a KenLM model installed.
:func:`ensure_lm_available` is a cheap pre-flight check (no model load,
no audio decoding) so a missing extra fails fast, before any file is
decoded -- mirroring the Silero VAD extra in :mod:`negareh.core.vad`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

MISSING_EXTRA_MESSAGE = (
    "KenLM beam-search decoding requires the optional 'lm' extra; "
    "install with pip install 'negareh[lm]'"
)

# CTC special tokens that must never appear in a transcript. ``<pad>``
# is the CTC blank and ``|`` is the word delimiter; both are mapped to
# what pyctcdecode expects in :func:`labels_from_vocab`.
SPECIAL_TOKENS = ("<pad>", "<s>", "</s>", "<unk>")


class LMDecoderUnavailableError(RuntimeError):
    """Raised when an LM is requested but the ``lm`` extra is missing."""


def _module_available(name: str) -> bool:
    """True if ``name`` looks importable, without importing it."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def ensure_lm_available() -> None:
    """Fail fast if the ``lm`` extra is missing, before decoding audio.

    Both ``pyctcdecode`` and ``kenlm`` are required: pyctcdecode alone
    cannot load a KenLM model. Cheap presence check only: it imports
    nothing heavy and loads no model. Raises
    :class:`LMDecoderUnavailableError` naming the missing module(s)
    otherwise.
    """
    missing = [name for name in ("pyctcdecode", "kenlm") if not _module_available(name)]
    if missing:
        raise LMDecoderUnavailableError(
            f"{MISSING_EXTRA_MESSAGE} (missing module(s): {', '.join(missing)})"
        )


def labels_from_vocab(vocab: Mapping[str, int]) -> List[str]:
    """Return pyctcdecode labels ordered by token id.

    The CTC blank (``<pad>``, id 0) becomes the empty string and the
    word delimiter ``|`` becomes a space, matching how the greedy
    processor decode renders them. Other special tokens keep their
    literal spelling so ids stay aligned with the model output; they
    are stripped from decoded text in :func:`decode_with_lm`.
    """
    labels = [""] * (max(vocab.values()) + 1 if vocab else 0)
    for token, idx in vocab.items():
        if token == "<pad>":
            labels[idx] = ""
        elif token == "|":
            labels[idx] = " "
        else:
            labels[idx] = token
    return labels


def build_lm_decoder(
    vocab: Mapping[str, int],
    lm_path: str | Path,
    *,
    decoder_factory: Optional[Callable[..., Any]] = None,
) -> Any:
    """Build a pyctcdecode beam-search decoder for ``lm_path``.

    ``decoder_factory`` defaults to ``pyctcdecode.build_ctcdecoder``;
    tests pass a stub factory instead. A missing ``lm`` extra raises
    :class:`LMDecoderUnavailableError` with the install message.
    ``alpha``/``beta`` LM weighting is not exposed, so pyctcdecode's
    defaults are used; no Persian WER benchmark exists for this path
    yet.
    """
    labels = labels_from_vocab(vocab)
    if decoder_factory is None:
        ensure_lm_available()
        try:
            from pyctcdecode import build_ctcdecoder
        except ImportError as exc:
            raise LMDecoderUnavailableError(MISSING_EXTRA_MESSAGE) from exc
        decoder_factory = build_ctcdecoder
    return decoder_factory(labels, kenlm_model_path=str(lm_path))


def decode_with_lm(logits: Any, decoder: Any, beam_width: int = 100) -> str:
    """Beam-search decode one utterance's ``(frames, vocab)`` logits.

    ``logits`` may be a NumPy array (the real pyctcdecode path) or any
    nested sequence (stub decoders in tests). Special tokens are
    stripped from the result.
    """
    if beam_width < 1:
        raise ValueError(f"beam_width must be at least 1, got {beam_width}.")
    text = decoder.decode(logits, beam_width=beam_width)
    for token in SPECIAL_TOKENS:
        text = text.replace(token, "")
    return " ".join(text.split())


def greedy_ctc_decode(logits: Sequence[Sequence[float]], vocab: Mapping[str, int]) -> str:
    """Greedy CTC argmax decode of ``(frames, vocab)`` logits.

    Test/reference helper only: the engine does not call this -- its
    production greedy path is the processor's ``batch_decode``. This
    mirrors those fallback semantics (collapse repeated tokens, drop
    the blank (``<pad>``) and other specials, render ``|`` as a space)
    in dependency-free form so they can be tested on synthetic logits
    without PyTorch.
    """
    id_to_token: Dict[int, str] = {idx: token for token, idx in vocab.items()}
    pieces: List[str] = []
    previous: Optional[int] = None
    for frame in logits:
        if not frame:
            continue
        best = max(range(len(frame)), key=lambda i: frame[i])
        if best != previous:
            token = id_to_token.get(best, "")
            if token == "|":
                pieces.append(" ")
            elif token not in SPECIAL_TOKENS:
                pieces.append(token)
        previous = best
    return " ".join("".join(pieces).split())
