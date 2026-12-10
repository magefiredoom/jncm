"""Tests for the ``split_eos`` diagnostic score (SPEC 6.1 v1.10, TASKS E11 B5).

CPU only: a recording fake scorer stands in for GPT-2, and a two-token
``tokenizers`` file stands in for the dataset tokenizer.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models

from jncm.eval.split_eos import special_token_ids, split_at_eos, split_eos_metrics

EOS, PAD = 1, 0


def test_split_at_every_eos_and_drop_pad() -> None:
    ids = [5, 6, EOS, 7, PAD, 8, EOS, EOS, 9, PAD, PAD]
    assert split_at_eos(ids, eos_id=EOS, pad_id=PAD) == [[5, 6], [7, 8], [9]]


def test_a_sample_without_eos_is_one_piece() -> None:
    assert split_at_eos([4, 5, 6], eos_id=EOS, pad_id=PAD) == [[4, 5, 6]]


def test_a_sample_of_only_specials_has_no_piece() -> None:
    assert split_at_eos([EOS, PAD, EOS], eos_id=EOS, pad_id=PAD) == []


def test_eos_and_pad_must_differ() -> None:
    with pytest.raises(ValueError, match="differ"):
        split_at_eos([1, 2], eos_id=1, pad_id=1)


class _RecordingScorer:
    """Scores ``n`` words as ``n - 1`` tokens (the first is unscored); NLL per token
    is 4.0 for a text starting with ``w8`` and 1.0 otherwise."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def score_texts(self, texts: list[str]) -> tuple[float, int]:
        self.texts.extend(texts)
        total_nll, total_tokens = 0.0, 0
        for text in texts:
            tokens = max(len(text.split()) - 1, 0)
            total_nll += tokens * (4.0 if text.startswith("w8") else 1.0)
            total_tokens += tokens
        return total_nll, total_tokens


def _decode(ids: list[int]) -> str:
    return " ".join(f"w{i}" for i in ids)


def test_each_piece_is_scored_as_its_own_text_and_tokens_are_weighted() -> None:
    scorer = _RecordingScorer()
    id_lists = [[5, 6, 7, EOS, 8, 9], [4, 4, 4, 4, PAD, PAD]]

    metrics = split_eos_metrics(
        id_lists, decode_fn=_decode, scorer=scorer, eos_id=EOS, pad_id=PAD
    )

    assert scorer.texts == ["w5 w6 w7", "w8 w9", "w4 w4 w4 w4"]
    # Scored tokens 2 + 1 + 3 = 6, NLL 2*1 + 1*4 + 3*1 = 9: token-weighted mean 1.5.
    assert metrics["ppl_split_eos"] == pytest.approx(math.exp(1.5))
    assert metrics["eos_per_sample"] == pytest.approx(0.5)


def test_eos_count_includes_eos_at_the_edges() -> None:
    metrics = split_eos_metrics(
        [[EOS, 5, 6, EOS], [7, 8, 9, 9]],
        decode_fn=_decode,
        scorer=_RecordingScorer(),
        eos_id=EOS,
        pad_id=PAD,
    )
    assert metrics["eos_per_sample"] == pytest.approx(1.0)


def test_no_samples_is_refused() -> None:
    with pytest.raises(ValueError, match="sample"):
        split_eos_metrics([], decode_fn=_decode, scorer=_RecordingScorer(), eos_id=EOS, pad_id=PAD)


def _tokenizer_file(tmp_path: Path, specials: list[str]) -> Path:
    tok = Tokenizer(models.BPE())
    tok.add_special_tokens(specials)
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    return path


def test_special_token_ids_come_from_the_dataset_tokenizer(tmp_path: Path) -> None:
    path = _tokenizer_file(tmp_path, ["<pad>", "<eos>"])
    assert special_token_ids(path) == (1, 0)


def test_a_tokenizer_without_eos_is_refused(tmp_path: Path) -> None:
    path = _tokenizer_file(tmp_path, ["<pad>"])
    with pytest.raises(ValueError, match="<eos>"):
        special_token_ids(path)
