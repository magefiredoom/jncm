#!/usr/bin/env python
"""Evaluate generator checkpoints (SPEC 6.1/6.2, TASKS T4.2).

Loads a generator checkpoint and the tokenizer it was trained against, samples
``n_samples`` sequences for each seed, and reports Gen PPL (mean/std over
seeds), unigram entropy H on GPT-2 tokens and on dataset tokens, the SPEC 6.1
diversity metrics, and the position accounting recorded in the checkpoint.

A staged (Phase-1) checkpoint needs the frozen tokenizer passed with
``--tokenizer``. A ``train_jepa`` joint checkpoint carries its own tokenizer
under the ``tokenizer`` key, so no ``--tokenizer`` is needed for it, and its
records carry the SPEC 6.2 joint accounting (``joint_positions``,
``total_positions`` and ``total_positions_conservative``) instead of the staged
``tok_positions``/``gen_positions`` pair.

The trainer writes milestone checkpoints at 10/25/50/100% of the budget to
``results/<run_id>/ckpt/milestone_<pct>.pt`` when ``generator.train.save_milestones``
is on (default). By default this script evaluates exactly those; ``--ckpt``
selects checkpoints explicitly instead.

Output is ``results/<run_id>/eval/step_<n>.json`` per checkpoint, where ``<n>``
is the completed training step, zero-padded like the checkpoint file names. A
per-seed shard (``step_<n>.seed_<i>.json``) is written for every seed so a Slurm
seed array can run in parallel; ``--merge`` folds the shards of each step into
its aggregate file without rescoring.

Per-level R2 (TASKS E7b, ``jncm.eval.r2``): for a ``regress`` or ``flow`` head the
task that holds seed 0 also writes ``results/<run_id>/eval/r2/step_<n>.json`` for the
final milestone only (one writer, its own RNG, so Gen PPL is unchanged; the eval wall
stays sized for sampling); ``--no_r2`` skips it, ``--r2_only`` writes only those records
for every checkpoint given (no sampling, no GPT-2), and ``--final`` never writes them.
They need the held-out ``<data_dir>/val.bin``.

``--final`` (T4.16) writes the SPEC 10.4 final eval (the final milestone again,
1024 samples x 5 seeds) into ``results/<run_id>/eval/final/`` instead, so the
256-sample record of the same step survives; ``--merge --final`` merges only that
folder. Without ``--final`` an eval refuses to replace a record of another sample
count, and a merge refuses a step whose shards mix sample counts.

Usage:
    python scripts/run_eval.py --run_id gen_vq_ce_dev \\
        --tokenizer results/tok_vq_dev/ckpt/latest.pt
    python scripts/run_eval.py --run_id gen_vq_ce_dev --merge
    python scripts/run_eval.py --run_id gen_vq_ce_dev --final --n_samples 1024 \\
        --tokenizer results/tok_vq_dev/ckpt/latest.pt \\
        --ckpt results/gen_vq_ce_dev/ckpt/milestone_100.pt
    python scripts/run_eval.py --run_id gen_vq_ce_dev --merge --final
    python scripts/run_eval.py --run_id gen_noisy_flow_dev --head flow --r2_only \\
        --tokenizer results/tok_noisy_dev/ckpt/latest.pt
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import torch

# `python scripts/run_eval.py` puts scripts/, not the repo root, on sys.path, and the
# cluster venv has no editable install of jncm (tests/test_script_imports.py).
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jncm.config import Config, config_from_dict, load_config  # noqa: E402
from jncm.eval.genppl import (  # noqa: E402
    GPT2Scorer,
    gen_ppl,
    require_gpt2_weights,
    unigram_entropy,
)
from jncm.eval import r2 as r2_eval  # noqa: E402
from jncm.eval.split_eos import special_token_ids, split_eos_metrics  # noqa: E402
from jncm.generator.backbone import GeneratorBackbone
from jncm.generator.heads import LevelHead
from jncm.generator.sample import sample_tokens
from jncm.tokenizer.trunk import MultiscaleTokenizer
from jncm.train_generator import (
    build_decode_fn,
    build_generator,
    diversity_metrics,
    load_tokenizer,
)
from jncm.utils import parameter_counts, resolve_device, seed_everything

SHARD_RE = re.compile(r"^step_\d{6}\.seed_\d+\.json$")
FINAL_DIR = "final"  # T4.16: results/<run_id>/eval/final/ holds the SPEC 10.4 final eval
METRIC_KEYS = ("ppl", "h_gpt2", "h_dataset", "unique_frac", "pairwise_agree")
# E11 B5 (SPEC 6.1 v1.10): eval/split_eos/ holds the 6.1 score plus the split_eos one.
SPLIT_EOS_DIR = "split_eos"
# The researcher's yes of 2026-12-11 (E11 B5): split_eos re-evals also keep each
# seed's sampled dataset ids, int32 [n_samples, L], under eval/split_eos/ids/.
IDS_DIR = "ids"
SPLIT_EOS_KEYS = ("ppl_split_eos", "eos_per_sample")
META_KEYS = (
    "run_id",
    "checkpoint",
    "step",
    "fraction",
    "tok_positions",
    "gen_positions",
    "joint_positions",
    "total_positions",
    "total_positions_conservative",
    "n_samples",
    "n_seeds",
    "n_params_tokenizer",
    "n_params_backbone",
    "n_params_head",
    "n_params_total",
)


def _gpt2_ids(gpt2_tokenizer: Any, text: str) -> list[int]:
    """Token ids under the GPT-2 tokenizer (HF returns ids directly)."""
    ids = gpt2_tokenizer.encode(text)
    if hasattr(ids, "ids"):
        ids = ids.ids
    return [int(token) for token in ids]


def is_joint_checkpoint(state: dict[str, Any]) -> bool:
    """True for a ``train_jepa`` checkpoint (tokenizer and generator together)."""
    return "tokenizer" in state


def tokenizer_from_joint_checkpoint(
    state: dict[str, Any], cfg: Config
) -> MultiscaleTokenizer:
    """Rebuild the online tokenizer stored inside a joint checkpoint."""
    tokenizer = MultiscaleTokenizer(cfg.tokenizer, L=cfg.L, V=cfg.V)
    tokenizer.load_state_dict(state["tokenizer"])
    tokenizer.eval()
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    return tokenizer


# SPEC 5.3: the head fixes the tokenizer variant (same pairing as gen.sbatch).
HEAD_QUANTIZER = {"ce": "vq", "regress": "noisy", "flow": "noisy"}


def apply_head(cfg: Config, head: str | None) -> Config:
    """Select the generator head, and the tokenizer variant it pairs with.

    A staged run's checkpoint is checked against the CLI config
    (``resolve_checkpoint_config``). The shipped YAMLs say ``ce`` / ``vq``, so a
    ``flow`` or ``regress`` run (G1) needs this override or its evaluation stops
    with a head mismatch (T5.7, REVIEW M1). ``None`` leaves the config alone.

    Args:
        cfg: Config loaded from the CLI YAML (modified in place).
        head: ``ce``, ``regress``, ``flow`` or ``None``.

    Returns:
        ``cfg``.
    """
    if head is None:
        return cfg
    if head not in HEAD_QUANTIZER:
        raise ValueError(
            f"head must be one of {sorted(HEAD_QUANTIZER)}, got {head!r}"
        )
    cfg.generator.head = head
    cfg.tokenizer.quantizer = HEAD_QUANTIZER[head]
    return cfg


def resolve_checkpoint_config(
    cfg: Config, state: dict[str, Any], checkpoint: Path
) -> Config:
    """Return the checkpoint's saved config, validated against the CLI config.

    The checkpoint carries the architecture it was trained with, so eval must
    rebuild from it (a smoke run's H or layer count need not appear in the CLI
    YAML). The CLI config must still describe the same task: L, V, head,
    quantizer and K are checked and a mismatch fails loudly.
    """
    saved = state.get("config") or {}
    if not saved:
        return cfg
    if int(saved.get("L", cfg.L)) != cfg.L or int(saved.get("V", cfg.V)) != cfg.V:
        raise ValueError(
            f"checkpoint {checkpoint} L={saved.get('L')}, V={saved.get('V')} "
            f"does not match config L={cfg.L}, V={cfg.V}"
        )
    if is_joint_checkpoint(state):
        # A joint checkpoint carries its encoder and generator together, so its
        # own config is authoritative: there is no separate tokenizer
        # checkpoint whose head, quantizer or K could disagree with it.
        return config_from_dict(saved)
    saved_generator = saved.get("generator") or {}
    if saved_generator.get("head", cfg.generator.head) != cfg.generator.head:
        raise ValueError(
            f"checkpoint {checkpoint} head={saved_generator.get('head')!r} does "
            f"not match config head {cfg.generator.head!r}"
        )
    saved_tokenizer = saved.get("tokenizer") or {}
    if saved_tokenizer.get("quantizer", cfg.tokenizer.quantizer) != (
        cfg.tokenizer.quantizer
    ):
        raise ValueError(
            f"checkpoint {checkpoint} quantizer="
            f"{saved_tokenizer.get('quantizer')!r} does not match config "
            f"quantizer {cfg.tokenizer.quantizer!r}"
        )
    if int(saved_tokenizer.get("K", cfg.tokenizer.K)) != cfg.tokenizer.K:
        raise ValueError(
            f"checkpoint {checkpoint} K={saved_tokenizer.get('K')} does not "
            f"match config K={cfg.tokenizer.K}"
        )
    return config_from_dict(saved)


def _checkpoint_meta(
    cfg: Config, state: dict[str, Any], checkpoint: Path, run_id: str
) -> dict[str, Any]:
    """Validate the checkpoint against ``cfg`` and build the shared metadata."""
    resolve_checkpoint_config(cfg, state, checkpoint)
    step = int(state["step"]) + 1
    meta: dict[str, Any] = {
        "run_id": run_id,
        "checkpoint": str(checkpoint),
        "step": step,
        "fraction": state.get("milestone"),
    }
    if state.get("total_positions_conservative") is not None:
        joint_positions = int(
            state.get("joint_positions", state.get("total_positions", 0))
        )
        meta["joint_positions"] = joint_positions
        meta["total_positions"] = int(state.get("total_positions", joint_positions))
        meta["total_positions_conservative"] = int(
            state["total_positions_conservative"]
        )
    else:
        tok_positions = int(state.get("tok_positions", 0))
        gen_positions = int(
            state.get(
                "gen_positions", step * cfg.generator.train.batch_size * cfg.L
            )
        )
        meta["tok_positions"] = tok_positions
        meta["gen_positions"] = gen_positions
        meta["total_positions"] = tok_positions + gen_positions
    meta["n_samples"] = 0
    meta["n_seeds"] = 0
    return meta


def aggregate_records(
    records: list[dict[str, Any]], *, meta: dict[str, Any]
) -> dict[str, Any]:
    """Mean/std over one record per seed, keeping the per-seed values as runs."""
    seeds = sorted(int(record["seed"]) for record in records)
    expected = list(range(int(meta["n_seeds"])))
    if seeds != expected:
        raise ValueError(f"expected one record per seed {expected}, got seeds {seeds}")
    result = dict(meta)
    for key in METRIC_KEYS:
        values = [float(record[key]) for record in records]
        result[f"{key}_mean"] = float(np.mean(values))
        result[f"{key}_std"] = float(np.std(values))
        result[f"{key}_runs"] = values
    for key in SPLIT_EOS_KEYS:
        present = [key in record for record in records]
        if any(present) and not all(present):
            raise ValueError(f"the records mix shards with and without {key}; nothing merged")
        if all(present):
            values = [float(record[key]) for record in records]
            result[f"{key}_mean"] = float(np.mean(values))
            result[f"{key}_std"] = float(np.std(values))
            result[f"{key}_runs"] = values
    result["seeds"] = seeds
    return result


def evaluate_seed(
    cfg: Config,
    tokenizer: MultiscaleTokenizer,
    backbone: GeneratorBackbone,
    head: LevelHead,
    *,
    n_samples: int,
    seed: int,
    decode_fn: Any,
    scorer: Any,
    gpt2_tokenizer: Any,
    device: torch.device,
    split_ids: tuple[int, int] | None = None,
    ids_path: Path | None = None,
) -> dict[str, float]:
    """Sample ``n_samples`` sequences for one seed and compute SPEC 6.1 metrics.

    ``split_ids = (eos_id, pad_id)`` adds the ``split_eos`` score of the same
    samples (SPEC 6.1 v1.10). ``ids_path`` also saves the sampled dataset ids
    there, int32 [n_samples, L].
    """
    generator = torch.Generator(device=device).manual_seed(int(cfg.seed) + int(seed))
    was_training = (tokenizer.training, backbone.training, head.training)
    tokenizer.eval()
    backbone.eval()
    head.eval()
    try:
        tokens = sample_tokens(
            tokenizer, backbone, head, n_samples, generator=generator
        )
    finally:
        tokenizer.train(was_training[0])
        backbone.train(was_training[1])
        head.train(was_training[2])

    if ids_path is not None:
        _save_ids(ids_path, tokens)
    id_lists = tokens.tolist()
    texts = [decode_fn(ids) for ids in id_lists]
    metrics: dict[str, float] = {
        "ppl": gen_ppl(texts, scorer),
        "h_dataset": unigram_entropy(id_lists),
        "h_gpt2": unigram_entropy(
            [_gpt2_ids(gpt2_tokenizer, text) for text in texts]
        ),
    }
    metrics.update(diversity_metrics(id_lists))
    if split_ids is not None:
        metrics.update(
            split_eos_metrics(
                id_lists,
                decode_fn=decode_fn,
                scorer=scorer,
                eos_id=split_ids[0],
                pad_id=split_ids[1],
            )
        )
    return metrics


def _save_ids(path: Path, tokens: torch.Tensor) -> None:
    """Write sampled ids [n_samples, L] as int32 ``.npy``, via ``<path>.tmp`` then rename.

    The records pack skips ``*.tmp``, so a pack taken mid-write never holds half a file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, tokens.detach().cpu().numpy().astype(np.int32))
    os.replace(tmp, path)


def evaluate_checkpoint(
    *,
    cfg: Config,
    tokenizer: MultiscaleTokenizer,
    backbone: GeneratorBackbone,
    head: LevelHead,
    state: dict[str, Any],
    checkpoint: str | Path,
    run_id: str,
    n_samples: int,
    n_seeds: int,
    seeds: list[int],
    decode_fn: Any,
    scorer: Any,
    gpt2_tokenizer: Any,
    device: torch.device,
    split_ids: tuple[int, int] | None = None,
    ids_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Score one checkpoint for every requested seed.

    ``ids_dir`` saves each seed's sampled ids as ``step_<n>.seed_<i>.npy`` there.

    Returns:
        ``(seed_records, aggregate)`` where the aggregate is built only when
        ``seeds`` covers ``0..n_seeds-1`` (a full local run); a partial seed
        set (a Slurm array task) writes shards only.
    """
    if not seeds:
        raise ValueError("seeds must not be empty")
    for seed in seeds:
        if not 0 <= int(seed) < int(n_seeds):
            raise ValueError(f"seed {seed} is outside 0..{int(n_seeds) - 1}")

    meta = _checkpoint_meta(cfg, state, Path(checkpoint), run_id)
    # T5.5b F15: the eval table reports the same sizes as the first metric.
    meta.update(parameter_counts(tokenizer=tokenizer, backbone=backbone, head=head))
    meta["n_samples"] = int(n_samples)
    meta["n_seeds"] = int(n_seeds)

    seed_records: list[dict[str, Any]] = []
    for seed in seeds:
        record = dict(meta)
        record["seed"] = int(seed)
        record.update(
            evaluate_seed(
                cfg,
                tokenizer,
                backbone,
                head,
                n_samples=n_samples,
                seed=int(seed),
                decode_fn=decode_fn,
                scorer=scorer,
                gpt2_tokenizer=gpt2_tokenizer,
                device=device,
                split_ids=split_ids,
                ids_path=(
                    None
                    if ids_dir is None
                    else Path(ids_dir) / f"step_{int(meta['step']):06d}.seed_{int(seed)}.npy"
                ),
            )
        )
        seed_records.append(record)

    aggregate = None
    if sorted(int(seed) for seed in seeds) == list(range(int(n_seeds))):
        aggregate = aggregate_records(seed_records, meta=meta)
    return seed_records, aggregate


def discover_milestones(run_dir: str | Path) -> list[Path]:
    """Milestone checkpoints of a run, in training order (file names sort)."""
    ckpt_dir = Path(run_dir) / "ckpt"
    found = sorted(ckpt_dir.glob("milestone_*.pt"))
    if not found:
        raise FileNotFoundError(
            f"no milestone checkpoints under {ckpt_dir}; train with "
            "generator.train.save_milestones=true (the default) or pass --ckpt"
        )
    return found


def _write_json(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")


def refuse_other_sample_count(
    eval_dir: Path, step: int, seeds: list[int], n_samples: int
) -> None:
    """Refuse, before any scoring, to replace a record of another sample count (T4.16).

    Re-evaluating the final milestone at 1024 samples into ``eval/`` would overwrite
    its 256-sample shards (review 2026-11-26, M1); that eval belongs in ``eval/final/``.
    """
    names = [f"step_{step:06d}.seed_{seed}.json" for seed in seeds]
    for path in [eval_dir / name for name in names] + [eval_dir / f"step_{step:06d}.json"]:
        if not path.is_file():
            continue
        old = json.loads(path.read_text(encoding="utf-8")).get("n_samples")
        if old is not None and int(old) != int(n_samples):
            raise ValueError(
                f"{path} holds a {int(old)}-sample record and this eval draws {n_samples}; "
                "refusing to replace it. The SPEC 10.4 final eval goes to eval/final/ "
                "(run_eval.py --final, eval.sbatch FINAL=1)."
            )


def merge_shards(eval_dir: str | Path) -> list[Path]:
    """Fold ``step_<n>.seed_<i>.json`` shards into ``step_<n>.json`` files.

    Raises ``ValueError``, before writing anything, when a step's shards mix
    ``n_samples`` (T4.16) or miss a seed.
    """
    directory = Path(eval_dir)
    groups: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(directory.glob("step_*.seed_*.json")):
        if not SHARD_RE.match(path.name):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        key = f"step_{int(record['step']):06d}"
        groups.setdefault(key, []).append(record)
    if not groups:
        raise ValueError(f"no per-seed eval shards found under {directory}")
    for key, records in sorted(groups.items()):
        counts = sorted({int(record.get("n_samples") or 0) for record in records})
        if len(counts) > 1:
            raise ValueError(
                f"{directory / key}: the shards mix n_samples {counts}; nothing was merged. "
                "The SPEC 10.4 final eval belongs in eval/final/ (run_eval.py --final)."
            )

    written: list[Path] = []
    for key in sorted(groups):
        records = groups[key]
        meta = {
            name: value
            for name in META_KEYS
            if (value := records[0].get(name)) is not None
        }
        path = directory / f"{key}.json"
        _write_json(path, aggregate_records(records, meta=meta))
        written.append(path)
    return written


def run_eval(
    cfg: Config,
    *,
    run_id: str,
    tokenizer_ckpt: str | Path | None = None,
    results_dir: str | Path = "results",
    data_dir: str | Path = "data/tinystories",
    n_samples: int = 256,
    n_seeds: int = 5,
    seeds: list[int] | None = None,
    ckpt_paths: list[str | Path] | None = None,
    decode_fn: Any = None,
    scorer: Any = None,
    gpt2_tokenizer: Any = None,
    device: str | torch.device = "cpu",
    final: bool = False,
    r2: bool = False,
    r2_only: bool = False,
    r2_sequences: int = r2_eval.R2_SEQUENCES,
    r2_batch: int = r2_eval.R2_BATCH,
    r2_flow_draws: int = r2_eval.R2_FLOW_DRAWS,
    split_eos: bool = False,
    special_ids: tuple[int, int] | None = None,
) -> list[Path]:
    """Evaluate milestone checkpoints and write the eval JSON files.

    ``final=True`` (T4.16) writes into ``eval/final/`` and needs ``ckpt_paths``.
    ``r2=True`` (TASKS E7b) adds ``eval/r2/step_<n>.json`` for a regress or flow head
    at the final milestone (``milestone == 1.0``) when ``seeds`` holds 0 and ``final``
    is off; ``r2_only=True`` writes only those, for every checkpoint.
    ``split_eos=True`` (E11 B5) writes into ``eval/split_eos/`` and adds the SPEC 6.1
    v1.10 ``split_eos`` score; ``special_ids`` is ``(eos_id, pad_id)``, by default read
    from ``<data_dir>/tokenizer.json``. It also saves each seed's sampled ids to
    ``eval/split_eos/ids/step_<n>.seed_<i>.npy`` (int32 [n_samples, L]).
    """
    if split_eos and (final or r2_only):
        raise ValueError("split_eos writes eval/split_eos/; it cannot be combined with final or r2_only")
    if r2_only and final:
        raise ValueError("--r2_only writes eval/r2/ only; it cannot be combined with --final")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if final and ckpt_paths is None:
        raise ValueError(
            "--final evaluates the checkpoints given with --ckpt (SPEC 10.4: the final "
            "milestone, e.g. results/<run_id>/ckpt/milestone_100.pt); pass --ckpt"
        )
    seed_everything(cfg.seed)
    run_dir = Path(results_dir) / run_id
    eval_dir = run_dir / "eval" / FINAL_DIR if final else run_dir / "eval"
    if split_eos:
        eval_dir = run_dir / "eval" / SPLIT_EOS_DIR
    if not r2_only:
        eval_dir.mkdir(parents=True, exist_ok=True)
    device_obj = torch.device(device)

    seed_list = (
        list(range(n_seeds))
        if seeds is None
        else sorted(int(seed) for seed in seeds)
    )
    ckpts = (
        [Path(path) for path in ckpt_paths]
        if ckpt_paths is not None
        else discover_milestones(run_dir)
    )
    if decode_fn is None and not r2_only:
        decode_fn = build_decode_fn(Path(data_dir) / "tokenizer.json")
    split_ids = None
    if split_eos:
        split_ids = special_ids or special_token_ids(Path(data_dir) / "tokenizer.json")
    # One R2 writer per checkpoint: the seed-0 task (TASKS E7b), never --final.
    write_r2 = r2_only or (r2 and not final and not split_eos and 0 in seed_list)
    r2_tokens: torch.Tensor | None = None

    shared_tokenizer: MultiscaleTokenizer | None = None

    written: list[Path] = []
    for checkpoint in ckpts:
        state = torch.load(checkpoint, map_location="cpu")
        model_cfg = resolve_checkpoint_config(cfg, state, Path(checkpoint))
        if r2_only and not r2_eval.r2_applies(model_cfg):
            raise ValueError(
                f"--r2_only needs a regress or flow head; {checkpoint} has "
                f"{model_cfg.generator.head!r}"
            )
        r2_here = write_r2 and r2_eval.r2_applies(model_cfg) and (
            r2_only or float(state.get("milestone") or 0.0) == 1.0
        )
        if r2_here and r2_tokens is None:
            r2_tokens = r2_eval.heldout_tokens(
                data_dir, L=model_cfg.L, V=model_cfg.V, n=r2_sequences
            )
        if not r2_only:
            refuse_other_sample_count(
                eval_dir, int(state["step"]) + 1, seed_list, n_samples
            )
        if is_joint_checkpoint(state):
            tokenizer = tokenizer_from_joint_checkpoint(state, model_cfg)
        else:
            if tokenizer_ckpt is None:
                raise ValueError(
                    f"checkpoint {checkpoint} is a staged generator checkpoint; "
                    "pass --tokenizer (a joint JEPA checkpoint carries its own)"
                )
            if shared_tokenizer is None:
                shared_tokenizer, _ = load_tokenizer(tokenizer_ckpt, cfg)
                shared_tokenizer = shared_tokenizer.to(device_obj)
                shared_tokenizer.eval()
            tokenizer = shared_tokenizer
        tokenizer = tokenizer.to(device_obj).eval()
        backbone, head = build_generator(model_cfg, tokenizer)
        backbone.load_state_dict(state["backbone"])
        head.load_state_dict(state["head"])
        backbone.to(device_obj).eval()
        head.to(device_obj).eval()

        if r2_only:
            written.append(_write_r2(model_cfg, tokenizer, backbone, head, state, checkpoint,
                                     run_id, run_dir, r2_tokens, r2_batch, device_obj,
                                     r2_flow_draws))
            continue
        seed_records, aggregate = evaluate_checkpoint(
            cfg=model_cfg,
            tokenizer=tokenizer,
            backbone=backbone,
            head=head,
            state=state,
            checkpoint=checkpoint,
            run_id=run_id,
            n_samples=n_samples,
            n_seeds=n_seeds,
            seeds=seed_list,
            decode_fn=decode_fn,
            scorer=scorer,
            gpt2_tokenizer=gpt2_tokenizer,
            device=device_obj,
            split_ids=split_ids,
            ids_dir=eval_dir / IDS_DIR if split_eos else None,
        )
        for record in seed_records:
            path = eval_dir / f"step_{record['step']:06d}.seed_{record['seed']}.json"
            _write_json(path, record)
            written.append(path)
            print(
                f"step {record['step']} seed {record['seed']}: "
                f"Gen PPL {record['ppl']:.2f}, H {record['h_dataset']:.2f}"
                + (
                    f", split_eos {record['ppl_split_eos']:.2f}, "
                    f"EOS/sample {record['eos_per_sample']:.3f}"
                    if "ppl_split_eos" in record
                    else ""
                )
            )
        if aggregate is not None:
            path = eval_dir / f"step_{aggregate['step']:06d}.json"
            _write_json(path, aggregate)
            written.append(path)
            line = (
                f"step {aggregate['step']} ({aggregate['fraction']}): "
                f"Gen PPL {aggregate['ppl_mean']:.2f} +/- "
                f"{aggregate['ppl_std']:.2f}, total_positions "
                f"{aggregate['total_positions']}"
            )
            if aggregate.get("total_positions_conservative") is not None:
                line += (
                    f" (conservative {aggregate['total_positions_conservative']})"
                )
            print(line)
        if r2_here:
            written.append(_write_r2(model_cfg, tokenizer, backbone, head, state, checkpoint,
                                     run_id, run_dir, r2_tokens, r2_batch, device_obj,
                                     r2_flow_draws))
    return written


def _write_r2(
    cfg: Config,
    tokenizer: MultiscaleTokenizer,
    backbone: GeneratorBackbone,
    head: LevelHead,
    state: dict[str, Any],
    checkpoint: str | Path,
    run_id: str,
    run_dir: Path,
    tokens: torch.Tensor | None,
    batch: int,
    device: torch.device,
    flow_draws: int,
) -> Path:
    """Compute and write one checkpoint's ``eval/r2/step_<n>.json`` (TASKS E7b)."""
    if tokens is None:
        raise ValueError("the R2 held-out tokens were not loaded")
    joint = is_joint_checkpoint(state)
    target_tokenizer = r2_eval.ema_target_tokenizer(state, cfg) if joint else None
    if target_tokenizer is not None:
        target_tokenizer = target_tokenizer.to(device)
    seed = int(cfg.seed)
    result = r2_eval.per_level_r2(
        cfg, tokenizer, backbone, head, tokens, joint=joint,
        target_tokenizer=target_tokenizer,
        generator=torch.Generator(device=device).manual_seed(seed), batch=batch,
        flow_draws=flow_draws,
    )
    meta = _checkpoint_meta(cfg, state, Path(checkpoint), run_id)
    record = r2_eval.r2_record(meta, cfg, result, joint=joint,
                               n_sequences=int(tokens.shape[0]), batch=batch, seed=seed,
                               flow_draws=flow_draws)
    path = run_dir / "eval" / r2_eval.R2_DIR / f"step_{record['step']:06d}.json"
    _write_json(path, record)
    print(f"step {record['step']} R2 per level: "
          + ", ".join(f"{value:.3f}" for value in record["r2"]) + f" -> {path}")
    return path


def main(argv: list[str] | None = None) -> None:
    default_gpt2 = os.environ.get("GPT2_LARGE_PATH", "models/gpt2-large")
    parser = argparse.ArgumentParser(
        description="Evaluate generator checkpoints (SPEC 6.1)"
    )
    parser.add_argument("--run_id", required=True, help="results/<run_id> of the generator run")
    parser.add_argument("--config", type=str, default="configs/tinystories_dev.yaml")
    parser.add_argument(
        "--head",
        choices=sorted(HEAD_QUANTIZER),
        default=None,
        help=(
            "generator head of a staged run (sets the tokenizer variant too); "
            "required for flow/regress because the YAMLs say ce/vq. Not needed "
            "for joint JEPA checkpoints, which carry their own config."
        ),
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help=(
            "Frozen tokenizer checkpoint for a staged generator run; a joint "
            "train_jepa checkpoint carries its own and needs none"
        ),
    )
    parser.add_argument("--data_dir", type=str, default="data/tinystories")
    parser.add_argument(
        "--ckpt",
        dest="ckpts",
        action="append",
        default=None,
        help="Checkpoint path (repeatable); default: ckpt/milestone_*.pt",
    )
    parser.add_argument("--n_samples", type=int, default=256)
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seed indices, e.g. 2 for one array task (default: all)",
    )
    parser.add_argument("--gpt2", type=str, default=default_gpt2)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=(
            "default: cuda, or the CPU when no GPU is visible, unless "
            "JNCM_REQUIRE_CUDA=1 (the Slurm templates), which then raises"
        ),
    )
    parser.add_argument("--results", type=str, default="results")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Fold per-seed shards into step_<n>.json without rescoring",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help=(
            "SPEC 10.4 final eval (T4.16): write to, or with --merge merge only, "
            "eval/final/; needs --ckpt when scoring"
        ),
    )
    parser.add_argument(
        "--split_eos",
        action="store_true",
        help=(
            "E11 B5 (SPEC 6.1 v1.10): also score each sample split at every EOS; write to, "
            "or with --merge merge only, eval/split_eos/; not with --final or --r2_only"
        ),
    )
    parser.add_argument(
        "--no_r2",
        action="store_true",
        help="skip the eval-time per-level R2 (TASKS E7b) of a regress or flow head",
    )
    parser.add_argument(
        "--r2_only",
        action="store_true",
        help="write only eval/r2/step_<n>.json (no sampling, no GPT-2); not with --final",
    )
    parser.add_argument("--r2_sequences", type=int, default=r2_eval.R2_SEQUENCES,
                        help="held-out windows of val.bin for R2 (the first N)")
    parser.add_argument("--r2_batch", type=int, default=r2_eval.R2_BATCH)
    parser.add_argument("--r2_flow_draws", type=int, default=r2_eval.R2_FLOW_DRAWS,
                        help="flow heads: R2 scores the mean of this many draws (Q21)")
    args = parser.parse_args(argv)
    if args.r2_only and (args.no_r2 or args.merge or args.final):
        parser.error("--r2_only cannot be combined with --no_r2, --merge or --final")
    if args.split_eos and (args.final or args.r2_only):
        parser.error("--split_eos cannot be combined with --final or --r2_only")

    run_dir = Path(args.results) / args.run_id
    eval_dir = run_dir / "eval" / FINAL_DIR if args.final else run_dir / "eval"
    if args.split_eos:
        eval_dir = run_dir / "eval" / SPLIT_EOS_DIR
    if args.merge:
        for path in merge_shards(eval_dir):
            print(f"wrote {path}")
        return

    if args.device is None:
        args.device = str(resolve_device("cuda"))
    cfg = apply_head(load_config(args.config), args.head)
    seeds = None
    if args.seeds:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    r2_kwargs = {"r2": not args.no_r2, "r2_only": args.r2_only,
                 "r2_sequences": args.r2_sequences, "r2_batch": args.r2_batch,
                 "r2_flow_draws": args.r2_flow_draws}
    if args.r2_only:
        paths = run_eval(cfg, run_id=args.run_id, tokenizer_ckpt=args.tokenizer,
                         results_dir=args.results, data_dir=args.data_dir,
                         ckpt_paths=args.ckpts, device=args.device, **r2_kwargs)
        print(f"wrote {len(paths)} R2 records under {run_dir / 'eval' / r2_eval.R2_DIR}")
        return
    require_gpt2_weights(args.gpt2)
    scorer = GPT2Scorer(model_path=args.gpt2, device=args.device)
    paths = run_eval(
        cfg,
        run_id=args.run_id,
        tokenizer_ckpt=args.tokenizer,
        results_dir=args.results,
        data_dir=args.data_dir,
        n_samples=args.n_samples,
        n_seeds=args.n_seeds,
        seeds=seeds,
        ckpt_paths=args.ckpts,
        scorer=scorer,
        gpt2_tokenizer=scorer.tokenizer,
        device=args.device,
        final=args.final,
        split_eos=args.split_eos,
        **r2_kwargs,
    )
    print(f"wrote {len(paths)} eval records under {eval_dir}")


if __name__ == "__main__":
    main()
