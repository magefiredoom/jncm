"""Tests for protocol gate evaluation script using mock tokenizers and fake scorers."""

from pathlib import Path
import numpy as np
import pytest
from scripts.eval_data_row import eval_openings, eval_real_data


class MockTokenizer:
    """Mock dataset tokenizer mapping IDs to space-separated token strings."""

    def decode(self, ids: list[int]) -> str:
        return " ".join(f"w_{i}" for i in ids)


class MockGPT2Tokenizer:
    """Mock GPT-2 tokenizer mapping space-separated words to integer IDs."""

    def encode(self, text: str) -> list[int]:
        return [abs(hash(w)) % 1000 for w in text.split()]


class MockScorer:
    """Mock scorer returning a deterministic constant negative log likelihood."""

    def __init__(self, token_nll: float = 2.27) -> None:
        self.token_nll = token_nll

    def score_texts(self, texts: list[str]) -> tuple[float, int]:
        total_tokens = sum(len(t.split()) for t in texts)
        return (total_tokens * self.token_nll, total_tokens)


def test_eval_real_data_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Create synthetic validation bin: 30 sequences of length 16
    val_bin = tmp_path / "val.bin"
    num_seqs = 30
    seq_len = 16
    data = np.arange(num_seqs * seq_len, dtype=np.uint16) % 100
    data.tofile(val_bin)

    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text("{}", encoding="utf-8")

    # Monkeypatch Tokenizer.from_file to return MockTokenizer
    from tokenizers import Tokenizer

    monkeypatch.setattr(Tokenizer, "from_file", lambda path: MockTokenizer())

    scorer = MockScorer(token_nll=2.27)
    gpt2_tok = MockGPT2Tokenizer()

    results = eval_real_data(
        data_bin_path=val_bin,
        tokenizer_path=tok_file,
        scorer=scorer,
        gpt2_tokenizer=gpt2_tok,
        seq_len=seq_len,
        n_samples=10,
        n_seeds=2,
    )

    assert "ppl_mean" in results
    assert "h_gpt2_mean" in results
    assert "h_dataset_mean" in results
    assert len(results["ppl_runs"]) == 2
    assert results["n_samples"] == 10
    assert results["n_seeds"] == 2
    # Verify PPL exp(2.27) ~ 9.679
    assert abs(results["ppl_mean"] - np.exp(2.27)) < 1e-4


# --- E11 B5 (SPEC 6.1 v1.10): split_eos on the data row, and the openings row --------

EOS, PAD = 1, 0


class RecordingScorer(MockScorer):
    def __init__(self, token_nll: float = 2.27) -> None:
        super().__init__(token_nll)
        self.calls: list[list[str]] = []

    def score_texts(self, texts: list[str]) -> tuple[float, int]:
        self.calls.append(list(texts))
        return super().score_texts(texts)


def _mock_tokenizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from tokenizers import Tokenizer

    monkeypatch.setattr(Tokenizer, "from_file", lambda path: MockTokenizer())
    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text("{}", encoding="utf-8")
    return tok_file


def test_split_eos_on_the_data_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seq_len, num_seqs = 16, 30
    data = (np.arange(num_seqs * seq_len, dtype=np.uint16) % 50) + 2
    data[5::seq_len] = EOS  # exactly one EOS per window, at position 5
    val_bin = tmp_path / "val.bin"
    data.tofile(val_bin)
    scorer = RecordingScorer(token_nll=2.27)

    results = eval_real_data(
        data_bin_path=val_bin,
        tokenizer_path=_mock_tokenizer(tmp_path, monkeypatch),
        scorer=scorer,
        gpt2_tokenizer=MockGPT2Tokenizer(),
        seq_len=seq_len,
        n_samples=10,
        n_seeds=2,
        split_eos=True,
        special_ids=(EOS, PAD),
    )

    assert abs(results["ppl_mean"] - np.exp(2.27)) < 1e-4
    assert abs(results["ppl_split_eos_mean"] - np.exp(2.27)) < 1e-4
    assert results["eos_per_sample_mean"] == pytest.approx(1.0)
    assert len(results["ppl_split_eos_runs"]) == 2
    # Per seed: one call with 10 whole windows, then one with 20 pieces (5 + 10 tokens).
    whole, pieces = scorer.calls[0], scorer.calls[1]
    assert len(whole) == 10 and len(pieces) == 20
    assert all(f"w_{EOS}" not in text.split() for text in pieces)
    assert sorted({len(text.split()) for text in pieces}) == [5, 10]


def test_the_data_row_has_no_split_keys_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    val_bin = tmp_path / "val.bin"
    (np.arange(30 * 16, dtype=np.uint16) % 100).tofile(val_bin)

    results = eval_real_data(
        data_bin_path=val_bin,
        tokenizer_path=_mock_tokenizer(tmp_path, monkeypatch),
        scorer=MockScorer(),
        gpt2_tokenizer=MockGPT2Tokenizer(),
        seq_len=16,
        n_samples=10,
        n_seeds=2,
    )

    assert "ppl_split_eos_mean" not in results


def _story_stream(lengths: list[int], seq_len: int) -> np.ndarray:
    """Story i is ``lengths[i]`` copies of token 100 + i, each followed by EOS."""
    parts: list[int] = []
    for index, length in enumerate(lengths):
        parts += [100 + index] * length + [EOS]
    usable = len(parts) // seq_len * seq_len
    return np.array(parts[:usable], dtype=np.uint16)


def test_openings_start_after_an_eos_and_stop_at_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seq_len = 16
    lengths = [5, 20, 7, 3, 30, 9, 12, 4, 18, 6, 25, 8]
    stream = _story_stream(lengths, seq_len)
    val_bin = tmp_path / "val.bin"
    stream.tofile(val_bin)
    scorer = RecordingScorer()

    results = eval_openings(
        data_bin_path=val_bin,
        tokenizer_path=_mock_tokenizer(tmp_path, monkeypatch),
        scorer=scorer,
        gpt2_tokenizer=MockGPT2Tokenizer(),
        seq_len=seq_len,
        n_samples=4,
        n_seeds=2,
        special_ids=(EOS, PAD),
    )

    # Story 0 starts the stream, not after an EOS, so it is never an opening; a story
    # cut by the end of the stream may appear only up to the stream's end.
    expected = {
        " ".join([f"w_{100 + i}"] * min(length, seq_len)) for i, length in enumerate(lengths) if i
    }
    texts = [text for call in scorer.calls for text in call]
    assert len(scorer.calls) == 2 and all(len(call) == 4 for call in scorer.calls)
    for text in texts:
        words = text.split()
        assert f"w_{EOS}" not in words and len(words) <= seq_len
        assert text in expected or set(words) <= {w for e in expected for w in e.split()}
    assert "w_100" not in " ".join(texts)
    assert scorer.calls[0] != scorer.calls[1]
    assert abs(results["ppl_mean"] - np.exp(2.27)) < 1e-4
    assert results["row"] == "openings" and results["n_samples"] == 4


def test_openings_need_enough_story_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    val_bin = tmp_path / "val.bin"
    _story_stream([40, 40], 16).tofile(val_bin)

    with pytest.raises(ValueError, match="story starts"):
        eval_openings(
            data_bin_path=val_bin,
            tokenizer_path=_mock_tokenizer(tmp_path, monkeypatch),
            scorer=MockScorer(),
            gpt2_tokenizer=MockGPT2Tokenizer(),
            seq_len=16,
            n_samples=4,
            n_seeds=1,
            special_ids=(EOS, PAD),
        )

