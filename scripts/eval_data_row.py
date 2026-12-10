"""
Protocol gate evaluation script (SPEC 6.1, TASKS T1.2).
Evaluates real validation sequences to report Gen PPL and unigram entropy H.

E11 B5 (SPEC 6.1 v1.10): ``--split_eos`` adds the split_eos score of the same
random windows, and ``--openings`` scores the NCM-style row instead: windows that
start right after an EOS, cut at the next EOS (or at L tokens), one text each.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
import numpy as np
import torch

# `python scripts/eval_data_row.py` puts scripts/, not the repo root, on sys.path, and
# the cluster venv has no editable install of jncm (tests/test_script_imports.py).
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jncm.data import MemmapDataset  # noqa: E402
from jncm.eval.genppl import GPT2Scorer, gen_ppl, unigram_entropy  # noqa: E402
from jncm.eval.split_eos import special_token_ids, split_eos_metrics  # noqa: E402
from jncm.utils import seed_everything  # noqa: E402


def _gpt2_token_lists(gpt2_tokenizer: Any, texts: list[str]) -> list[list[int]]:
    """GPT-2 ids of each text (a ``tokenizers`` Encoding or a plain id list)."""
    lists: list[list[int]] = []
    for text in texts:
        enc = gpt2_tokenizer.encode(text)
        lists.append(list(enc.ids) if hasattr(enc, "ids") else list(enc))
    return lists


def _score_rows(
    id_lists: list[list[int]], tok: Any, scorer: Any, gpt2_tokenizer: Any
) -> tuple[float, float, float]:
    """``(Gen PPL, H on GPT-2 tokens, H on dataset tokens)`` of one seed's texts."""
    texts = [tok.decode(ids) for ids in id_lists]
    return (
        gen_ppl(texts, scorer),
        unigram_entropy(_gpt2_token_lists(gpt2_tokenizer, texts)),
        unigram_entropy(id_lists),
    )


def _summary(runs: dict[str, list[float]], n_samples: int, n_seeds: int) -> dict[str, Any]:
    """Mean, std and per-seed values of every metric, plus the sample counts."""
    out: dict[str, Any] = {}
    for key, values in runs.items():
        out[f"{key}_mean"] = float(np.mean(values))
        out[f"{key}_std"] = float(np.std(values))
    for key, values in runs.items():
        out[f"{key}_runs"] = values
    out["n_samples"] = n_samples
    out["n_seeds"] = n_seeds
    return out


def eval_real_data(
    data_bin_path: str | Path,
    tokenizer_path: str | Path,
    scorer: Any,
    gpt2_tokenizer: Any,
    seq_len: int = 128,
    n_samples: int = 256,
    n_seeds: int = 5,
    split_eos: bool = False,
    special_ids: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """
    Evaluate random validation windows across multiple seeds (the T1.2 data row).
    Decodes sequences to text, re-tokenizes with GPT-2 tokenizer,
    computes unigram entropy on GPT-2 and dataset tokens, and scores with GPT-2.
    ``split_eos`` also scores the same windows split at every EOS (SPEC 6.1 v1.10);
    ``special_ids`` = ``(eos_id, pad_id)``, by default read from the tokenizer file.
    """
    from tokenizers import Tokenizer

    dataset = MemmapDataset(data_bin_path, seq_len=seq_len)
    tok = Tokenizer.from_file(str(tokenizer_path))
    num_total = len(dataset)
    if num_total < n_samples:
        raise ValueError(f"Dataset has {num_total} sequences, less than n_samples {n_samples}")
    if split_eos and special_ids is None:
        special_ids = special_token_ids(tokenizer_path)

    runs: dict[str, list[float]] = {"ppl": [], "h_gpt2": [], "h_dataset": []}
    if split_eos:
        runs.update({"ppl_split_eos": [], "eos_per_sample": []})
    for seed_idx in range(n_seeds):
        rng = np.random.RandomState(seed_idx + 42)
        indices = rng.choice(num_total, size=n_samples, replace=False)
        id_lists = [dataset[i].tolist() for i in indices]
        ppl, h_gpt2, h_dataset = _score_rows(id_lists, tok, scorer, gpt2_tokenizer)
        runs["ppl"].append(ppl)
        runs["h_gpt2"].append(h_gpt2)
        runs["h_dataset"].append(h_dataset)
        if split_eos:
            assert special_ids is not None
            split = split_eos_metrics(
                id_lists, decode_fn=tok.decode, scorer=scorer,
                eos_id=special_ids[0], pad_id=special_ids[1],
            )
            runs["ppl_split_eos"].append(split["ppl_split_eos"])
            runs["eos_per_sample"].append(split["eos_per_sample"])
    result = _summary(runs, n_samples, n_seeds)
    result["row"] = "random_windows"
    return result


def eval_openings(
    data_bin_path: str | Path,
    tokenizer_path: str | Path,
    scorer: Any,
    gpt2_tokenizer: Any,
    seq_len: int = 128,
    n_samples: int = 256,
    n_seeds: int = 5,
    special_ids: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """The NCM-style data row (SPEC 6.1 v1.10): story openings, one text each.

    A start is a stream position right after an EOS whose own token is not EOS;
    the text is the next ``seq_len`` ids cut at the first EOS, pad dropped.
    Seed ``s`` draws ``n_samples`` distinct starts with ``RandomState(s + 42)``.
    """
    from tokenizers import Tokenizer

    dataset = MemmapDataset(data_bin_path, seq_len=seq_len)
    tok = Tokenizer.from_file(str(tokenizer_path))
    eos_id, pad_id = special_ids if special_ids is not None else special_token_ids(tokenizer_path)
    stream = np.asarray(dataset.data).reshape(-1)
    starts = np.nonzero(stream[:-1] == eos_id)[0] + 1
    starts = starts[stream[starts] != eos_id]
    if len(starts) < n_samples:
        raise ValueError(
            f"{data_bin_path} has {len(starts)} story starts, fewer than n_samples {n_samples}"
        )

    runs: dict[str, list[float]] = {"ppl": [], "h_gpt2": [], "h_dataset": []}
    for seed_idx in range(n_seeds):
        rng = np.random.RandomState(seed_idx + 42)
        chosen = starts[rng.choice(len(starts), size=n_samples, replace=False)]
        id_lists: list[list[int]] = []
        for start in chosen:
            window = [int(t) for t in stream[start : start + seq_len]]
            if eos_id in window:
                window = window[: window.index(eos_id)]
            id_lists.append([t for t in window if t != pad_id])
        ppl, h_gpt2, h_dataset = _score_rows(id_lists, tok, scorer, gpt2_tokenizer)
        runs["ppl"].append(ppl)
        runs["h_gpt2"].append(h_gpt2)
        runs["h_dataset"].append(h_dataset)
    result = _summary(runs, n_samples, n_seeds)
    result["row"] = "openings"
    result["story_starts"] = int(len(starts))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Gen PPL and H on real validation data")
    parser.add_argument("--data", type=str, default="data/tinystories/val.bin")
    parser.add_argument("--tokenizer", type=str, default="data/tinystories/tokenizer.json")
    default_gpt2 = os.environ.get("GPT2_LARGE_PATH", "models/gpt2-large")
    parser.add_argument("--gpt2", type=str, default=default_gpt2)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--n_samples", type=int, default=256)
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--split_eos", action="store_true",
                        help="E11 B5: also score the random windows split at every EOS")
    parser.add_argument("--openings", action="store_true",
                        help="E11 B5: score the NCM-style openings row instead of random windows")
    args = parser.parse_args()
    if args.openings and args.split_eos:
        parser.error("--openings has no EOS inside a text; it cannot be combined with --split_eos")

    scorer = GPT2Scorer(model_path=args.gpt2, device=args.device)
    # The scorer's own tokenizer: no `transformers` import (jncm/eval/gpt2_lean.py).
    gpt2_tokenizer = scorer.tokenizer

    print(f"Running Protocol Gate on {args.data} with {args.n_samples} samples across {args.n_seeds} seeds...")
    common = dict(
        data_bin_path=args.data,
        tokenizer_path=args.tokenizer,
        scorer=scorer,
        gpt2_tokenizer=gpt2_tokenizer,
        seq_len=args.seq_len,
        n_samples=args.n_samples,
        n_seeds=args.n_seeds,
    )
    if args.openings:
        results = eval_openings(**common)
    else:
        results = eval_real_data(**common, split_eos=args.split_eos)

    print("\n=== Protocol Gate Results ===")
    print(f"Gen PPL:           {results['ppl_mean']:.2f} +/- {results['ppl_std']:.2f} (Target: ~9.67, tol 15% [8.22, 11.12])")
    print(f"H (GPT-2 tokens):  {results['h_gpt2_mean']:.2f} +/- {results['h_gpt2_std']:.2f} (Target: ~3.96, tol 0.15 [3.81, 4.11])")
    print(f"H (Dataset tokens):{results['h_dataset_mean']:.2f} +/- {results['h_dataset_std']:.2f}")
    print(f"Row: {results['row']}")
    if "ppl_split_eos_mean" in results:
        print(f"split_eos Gen PPL: {results['ppl_split_eos_mean']:.2f} +/- {results['ppl_split_eos_std']:.2f}, "
              f"EOS per sample {results['eos_per_sample_mean']:.3f}")

    ref_ppl, ref_h = 9.67, 3.96
    pass_ppl = abs(results["ppl_mean"] - ref_ppl) / ref_ppl <= 0.15
    pass_h = abs(results["h_gpt2_mean"] - ref_h) <= 0.15 or abs(results["h_dataset_mean"] - ref_h) <= 0.15

    verdict = "PASS" if (pass_ppl and pass_h) else "CHECK TOLERANCE"
    print(f"Verdict: {verdict}")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()