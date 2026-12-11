"""Tests for scripts/run_eval.py and generator milestone checkpoints (T4.2).

CPU only: a smoke-scale tokenizer and generator checkpoint, a fake scorer and a
fake GPT-2 tokenizer stand in for the real models.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from jncm.config import Config, load_config
from jncm.tokenizer.trunk import MultiscaleTokenizer
from jncm.train_generator import (
    build_generator,
    load_tokenizer,
    milestone_steps,
    train,
)
from jncm.train_jepa import train as train_jepa
from jncm.utils import seed_everything
from scripts.run_eval import (
    main,
    apply_head,
    discover_milestones,
    evaluate_checkpoint,
    merge_shards,
    resolve_checkpoint_config,
    run_eval,
)

TOK_POSITIONS = 1024


def _smoke_cfg() -> Config:
    cfg = load_config(Path("configs/smoke.yaml"))
    cfg.generator.H = 32
    cfg.generator.n_layers = 1
    cfg.generator.n_heads = 2
    cfg.generator.dropout = 0.0
    cfg.generator.train.batch_size = 4
    cfg.eval.n_samples = 2
    cfg.device = "cpu"
    return cfg


def _save_tokenizer_ckpt(tmp_path: Path, cfg: Config) -> Path:
    seed_everything(0)
    tok = MultiscaleTokenizer(cfg.tokenizer, L=cfg.L, V=cfg.V)
    path = tmp_path / "tok.pt"
    torch.save(
        {
            "step": 0,
            "model_state_dict": tok.state_dict(),
            "config": asdict(cfg),
            "tok_positions": TOK_POSITIONS,
        },
        path,
    )
    return path


def _save_generator_ckpt(
    path: Path,
    cfg: Config,
    tok_ckpt: Path,
    step: int,
    fraction: float | None = None,
) -> Path:
    tokenizer, _ = load_tokenizer(tok_ckpt, cfg)
    backbone, head = build_generator(cfg, tokenizer)
    state = {
        "step": step,
        "backbone": backbone.state_dict(),
        "head": head.state_dict(),
        "config": asdict(cfg),
        "gen_positions": (step + 1) * cfg.generator.train.batch_size * cfg.L,
        "tok_positions": TOK_POSITIONS,
    }
    if fraction is not None:
        state["milestone"] = fraction
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return path


def _decode_fn(ids: list[int]) -> str:
    return " ".join(str(i % 5) for i in ids)


class _FakeScorer:
    """2.0 nats per token, 4 scored tokens per text."""

    def score_texts(self, texts: list[str]) -> tuple[float, int]:
        tokens = 4 * len(texts)
        return 2.0 * tokens, tokens


class _FakeGPT2Tokenizer:
    def encode(self, text: str) -> list[int]:
        return [len(word) for word in text.split()] or [0]


def _evaluate(cfg: Config, tok_ckpt: Path, ckpt: Path, seeds: tuple[int, ...] = (0, 1)):
    tokenizer, _ = load_tokenizer(tok_ckpt, cfg)
    backbone, head = build_generator(cfg, tokenizer)
    state = torch.load(ckpt, map_location="cpu")
    backbone.load_state_dict(state["backbone"])
    head.load_state_dict(state["head"])
    return evaluate_checkpoint(
        cfg=cfg,
        tokenizer=tokenizer,
        backbone=backbone,
        head=head,
        state=state,
        checkpoint=ckpt,
        run_id="run_a",
        n_samples=2,
        n_seeds=len(seeds),
        seeds=list(seeds),
        decode_fn=_decode_fn,
        scorer=_FakeScorer(),
        gpt2_tokenizer=_FakeGPT2Tokenizer(),
        device=torch.device("cpu"),
    )


def test_evaluate_checkpoint_reports_spec_61_metrics(tmp_path: Path) -> None:
    cfg = _smoke_cfg()
    tok_ckpt = _save_tokenizer_ckpt(tmp_path, cfg)
    ckpt = _save_generator_ckpt(
        tmp_path / "milestone_050.pt", cfg, tok_ckpt, step=9, fraction=0.5
    )

    seed_records, record = _evaluate(cfg, tok_ckpt, ckpt)

    assert [seed["seed"] for seed in seed_records] == [0, 1]
    assert record["step"] == 10
    assert record["fraction"] == 0.5
    assert record["tok_positions"] == TOK_POSITIONS
    assert record["gen_positions"] == 10 * 4 * cfg.L
    assert record["total_positions"] == TOK_POSITIONS + 10 * 4 * cfg.L
    assert record["n_samples"] == 2
    assert record["n_seeds"] == 2
    assert record["ppl_mean"] == pytest.approx(math.exp(2.0))
    assert record["ppl_std"] == pytest.approx(0.0)
    assert len(record["ppl_runs"]) == 2
    assert record["h_dataset_mean"] >= 0.0
    assert record["h_gpt2_mean"] >= 0.0
    assert 0.0 <= record["unique_frac_mean"] <= 1.0
    assert 0.0 <= record["pairwise_agree_mean"] <= 1.0
    # T5.5b F15: eval aggregates carry the same parameter counts as training.
    tokenizer, _ = load_tokenizer(tok_ckpt, cfg)
    backbone, head = build_generator(cfg, tokenizer)
    expected = {
        "n_params_tokenizer": sum(p.numel() for p in tokenizer.parameters()),
        "n_params_backbone": sum(p.numel() for p in backbone.parameters()),
        "n_params_head": sum(p.numel() for p in head.parameters()),
    }
    expected["n_params_total"] = sum(expected.values())
    assert {key: record[key] for key in expected} == expected


def test_evaluate_checkpoint_rejects_a_different_generator(tmp_path: Path) -> None:
    cfg = _smoke_cfg()
    tok_ckpt = _save_tokenizer_ckpt(tmp_path, cfg)
    ckpt = _save_generator_ckpt(tmp_path / "milestone_050.pt", cfg, tok_ckpt, step=9)
    state = torch.load(ckpt, map_location="cpu")
    state["config"]["generator"]["head"] = "flow"

    tokenizer, _ = load_tokenizer(tok_ckpt, cfg)
    backbone, head = build_generator(cfg, tokenizer)
    with pytest.raises(ValueError, match="head"):
        evaluate_checkpoint(
            cfg=cfg,
            tokenizer=tokenizer,
            backbone=backbone,
            head=head,
            state=state,
            checkpoint=ckpt,
            run_id="run_a",
            n_samples=2,
            n_seeds=1,
            seeds=[0],
            decode_fn=_decode_fn,
            scorer=_FakeScorer(),
            gpt2_tokenizer=_FakeGPT2Tokenizer(),
            device=torch.device("cpu"),
        )


def test_run_eval_uses_the_checkpoint_architecture(tmp_path: Path) -> None:
    """A checkpoint trained with overridden H rebuilds from its own config."""
    cfg = _smoke_cfg()
    tok_ckpt = _save_tokenizer_ckpt(tmp_path, cfg)
    results = tmp_path / "results"
    ckpt_dir = results / "run_a" / "ckpt"
    _save_generator_ckpt(ckpt_dir / "milestone_100.pt", cfg, tok_ckpt, step=9, fraction=1.0)

    other = _smoke_cfg()
    other.generator.H = 64
    other.generator.n_layers = 2
    written = run_eval(
        other,
        run_id="run_a",
        tokenizer_ckpt=tok_ckpt,
        results_dir=results,
        n_samples=2,
        n_seeds=2,
        decode_fn=_decode_fn,
        scorer=_FakeScorer(),
        gpt2_tokenizer=_FakeGPT2Tokenizer(),
        device=torch.device("cpu"),
    )

    aggregates = sorted(path.name for path in written if ".seed_" not in path.name)
    assert aggregates == ["step_000010.json"]


def test_run_eval_writes_step_json_and_seed_shards(tmp_path: Path) -> None:
    cfg = _smoke_cfg()
    tok_ckpt = _save_tokenizer_ckpt(tmp_path, cfg)
    results = tmp_path / "results"
    ckpt_dir = results / "run_a" / "ckpt"
    _save_generator_ckpt(ckpt_dir / "milestone_010.pt", cfg, tok_ckpt, step=1, fraction=0.1)
    _save_generator_ckpt(ckpt_dir / "milestone_100.pt", cfg, tok_ckpt, step=9, fraction=1.0)

    written = run_eval(
        cfg,
        run_id="run_a",
        tokenizer_ckpt=tok_ckpt,
        results_dir=results,
        n_samples=2,
        n_seeds=2,
        decode_fn=_decode_fn,
        scorer=_FakeScorer(),
        gpt2_tokenizer=_FakeGPT2Tokenizer(),
        device=torch.device("cpu"),
    )

    aggregates = sorted(path.name for path in written if ".seed_" not in path.name)
    assert aggregates == ["step_000002.json", "step_000010.json"]
    eval_dir = results / "run_a" / "eval"
    record = json.loads((eval_dir / "step_000002.json").read_text(encoding="utf-8"))
    assert record["run_id"] == "run_a"
    assert record["step"] == 2
    assert record["fraction"] == 0.1
    assert record["ppl_mean"] == pytest.approx(math.exp(2.0))
    for seed in (0, 1):
        assert (eval_dir / f"step_000002.seed_{seed}.json").exists()


def test_discover_milestones_is_sorted_and_fails_loudly(tmp_path: Path) -> None:
    cfg = _smoke_cfg()
    tok_ckpt = _save_tokenizer_ckpt(tmp_path, cfg)
    ckpt_dir = tmp_path / "run_a" / "ckpt"
    _save_generator_ckpt(ckpt_dir / "milestone_100.pt", cfg, tok_ckpt, step=9, fraction=1.0)
    _save_generator_ckpt(ckpt_dir / "milestone_010.pt", cfg, tok_ckpt, step=1, fraction=0.1)

    found = discover_milestones(tmp_path / "run_a")

    assert [path.name for path in found] == ["milestone_010.pt", "milestone_100.pt"]
    with pytest.raises(FileNotFoundError):
        discover_milestones(tmp_path / "no_such_run")


def test_merge_shards_combines_seeds_and_requires_all_of_them(tmp_path: Path) -> None:
    eval_dir = tmp_path / "run_a" / "eval"
    eval_dir.mkdir(parents=True)

    def shard(step: int, seed: int, ppl: float) -> None:
        record = {
            "run_id": "run_a",
            "checkpoint": "milestone_010.pt",
            "step": step,
            "fraction": 0.1,
            "tok_positions": 100,
            "gen_positions": 900,
            "total_positions": 1000,
            "n_samples": 2,
            "n_seeds": 2,
            "seed": seed,
            "ppl": ppl,
            "h_gpt2": 4.0,
            "h_dataset": 4.1,
            "unique_frac": 0.5,
            "pairwise_agree": 0.1,
        }
        (eval_dir / f"step_{step:06d}.seed_{seed}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )

    shard(2, 0, 2.0)
    shard(2, 1, 4.0)
    written = merge_shards(eval_dir)

    assert written == [eval_dir / "step_000002.json"]
    record = json.loads(written[0].read_text(encoding="utf-8"))
    assert record["ppl_mean"] == pytest.approx(3.0)
    assert record["ppl_std"] == pytest.approx(1.0)
    assert record["ppl_runs"] == [2.0, 4.0]
    assert record["total_positions"] == 1000
    assert record["n_seeds"] == 2

    (eval_dir / "step_000002.seed_1.json").unlink()
    with pytest.raises(ValueError, match="seed"):
        merge_shards(eval_dir)


def test_milestone_steps_rounds_clamps_and_validates() -> None:
    assert milestone_steps(1000, [0.1, 0.25, 0.5, 1.0]) == {
        100: 0.1,
        250: 0.25,
        500: 0.5,
        1000: 1.0,
    }
    assert milestone_steps(3, [0.1, 0.5, 1.0]) == {1: 0.1, 2: 0.5, 3: 1.0}
    for bad in ([], [0.0], [1.5]):
        with pytest.raises(ValueError):
            milestone_steps(10, bad)


def test_trainer_saves_milestone_checkpoints_behind_the_flag(tmp_path: Path) -> None:
    cfg = _smoke_cfg()
    cfg.generator.train.milestones = [0.1, 0.5, 1.0]
    cfg.generator.train.eval_every = 10
    tok_ckpt = _save_tokenizer_ckpt(tmp_path, cfg)
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    run_dir = train(
        cfg,
        tok_ckpt,
        max_steps=20,
        run_id="milestones",
        results_dir=tmp_path / "results",
        data_dir=data_dir,
        allow_synthetic=True,
    )

    ckpt_dir = run_dir / "ckpt"
    names = sorted(path.name for path in ckpt_dir.glob("milestone_*.pt"))
    assert names == ["milestone_010.pt", "milestone_050.pt", "milestone_100.pt"]
    state = torch.load(ckpt_dir / "milestone_050.pt", map_location="cpu")
    assert state["milestone"] == pytest.approx(0.5)
    assert state["step"] + 1 == 10
    assert state["gen_positions"] == 10 * cfg.generator.train.batch_size * cfg.L
    # T5.5b F14: milestone files carry no Adam state; latest.pt still does.
    assert "optimizer_state_dict" not in state
    latest = torch.load(ckpt_dir / "latest.pt", map_location="cpu")
    assert "optimizer_state_dict" in latest

    cfg.generator.train.save_milestones = False
    run_dir_off = train(
        cfg,
        tok_ckpt,
        max_steps=4,
        run_id="no_milestones",
        results_dir=tmp_path / "results",
        data_dir=data_dir,
        allow_synthetic=True,
    )
    assert not list((run_dir_off / "ckpt").glob("milestone_*.pt"))


def _jepa_cfg() -> Config:
    """configs/jepa_smoke.yaml shrunk to a fast CPU JEPA run."""
    cfg = load_config(Path("configs/jepa_smoke.yaml"))
    cfg.tokenizer.d = 32
    cfg.tokenizer.decoder_heads = 4
    cfg.generator.H = 32
    cfg.generator.n_layers = 1
    cfg.generator.n_heads = 2
    cfg.generator.dropout = 0.0
    cfg.generator.n_rep = 1
    cfg.generator.flow_steps = 2
    cfg.generator.train.batch_size = 4
    cfg.eval.n_samples = 2
    cfg.device = "cpu"
    return cfg


def test_run_eval_reads_a_joint_jepa_checkpoint(tmp_path: Path) -> None:
    """T5.4: tokenizer and generator both come from the joint checkpoint."""
    cfg = _jepa_cfg()
    tok_ckpt = _save_tokenizer_ckpt(tmp_path, cfg)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    results = tmp_path / "results"

    run_dir = train_jepa(
        cfg,
        tok_ckpt,
        max_steps=20,
        run_id="jepa_eval",
        results_dir=results,
        data_dir=data_dir,
        allow_synthetic=True,
    )
    milestones = sorted(
        path.name for path in (run_dir / "ckpt").glob("milestone_*.pt")
    )
    assert milestones == [
        "milestone_010.pt",
        "milestone_025.pt",
        "milestone_050.pt",
        "milestone_100.pt",
    ]

    written = run_eval(
        cfg,
        run_id="jepa_eval",
        tokenizer_ckpt=None,
        results_dir=results,
        n_samples=2,
        n_seeds=2,
        decode_fn=_decode_fn,
        scorer=_FakeScorer(),
        gpt2_tokenizer=_FakeGPT2Tokenizer(),
        device=torch.device("cpu"),
    )

    aggregates = sorted(path.name for path in written if ".seed_" not in path.name)
    assert aggregates == [
        "step_000002.json",
        "step_000005.json",
        "step_000010.json",
        "step_000020.json",
    ]
    record = json.loads(
        (run_dir / "eval" / "step_000020.json").read_text(encoding="utf-8")
    )
    for key in (
        "ppl_mean",
        "ppl_std",
        "h_gpt2_mean",
        "h_dataset_mean",
        "unique_frac_mean",
        "pairwise_agree_mean",
        "joint_positions",
        "total_positions",
        "total_positions_conservative",
    ):
        assert key in record, key
    joint_positions = 20 * cfg.generator.train.batch_size * cfg.L
    # Q14: the warm-started tokenizer's positions are part of the totals.
    assert record["joint_positions"] == joint_positions
    assert record["total_positions"] == TOK_POSITIONS + joint_positions
    assert record["total_positions_conservative"] == TOK_POSITIONS + 2 * joint_positions
    assert "tok_positions" not in record and "gen_positions" not in record
    assert record["ppl_mean"] == pytest.approx(math.exp(2.0))

    merged = merge_shards(run_dir / "eval")
    merged_record = json.loads(merged[-1].read_text(encoding="utf-8"))
    assert merged_record["total_positions_conservative"] == (
        TOK_POSITIONS + 2 * joint_positions
    )


# --------------------------------------------------------------------------- #
# T5.7 (REVIEW M1): --head, so G1 (flow, regress) checkpoints can be evaluated
# --------------------------------------------------------------------------- #


def test_apply_head_selects_the_head_and_its_tokenizer_variant() -> None:
    cfg = _smoke_cfg()  # smoke defaults: head ce, quantizer vq

    assert apply_head(cfg, None) is cfg and cfg.generator.head == "ce"
    assert (apply_head(cfg, "flow").generator.head, cfg.tokenizer.quantizer) == ("flow", "noisy")
    assert (apply_head(cfg, "regress").generator.head, cfg.tokenizer.quantizer) == ("regress", "noisy")
    assert (apply_head(cfg, "ce").generator.head, cfg.tokenizer.quantizer) == ("ce", "vq")
    with pytest.raises(ValueError, match="head"):
        apply_head(cfg, "bogus")


def test_flow_checkpoint_needs_the_head_flag_under_the_dev_config(tmp_path: Path) -> None:
    """eval.sbatch passes the dev YAML (head ce, quantizer vq); a flow run's
    checkpoint was trained with head flow / quantizer noisy. The guard stays,
    and --head is what makes the two agree."""
    trained = _smoke_cfg()
    trained.generator.head = "flow"
    trained.tokenizer.quantizer = "noisy"
    tok_ckpt = _save_tokenizer_ckpt(tmp_path, trained)
    ckpt = _save_generator_ckpt(tmp_path / "milestone_050.pt", trained, tok_ckpt, step=9)
    state = torch.load(ckpt, map_location="cpu")

    with pytest.raises(ValueError, match="head"):
        resolve_checkpoint_config(_smoke_cfg(), state, ckpt)
    resolved = resolve_checkpoint_config(apply_head(_smoke_cfg(), "flow"), state, ckpt)

    assert resolved.generator.head == "flow"
    assert resolved.tokenizer.quantizer == "noisy"


def _tiny_gpt2_dir(tmp_path: Path) -> Path:
    """A random one-layer GPT-2 with the real tokenizer.json, in the real file layout."""
    import shutil

    from transformers import GPT2Config, GPT2LMHeadModel

    real_tokenizer = Path("models/gpt2-large/tokenizer.json")
    if not real_tokenizer.exists():
        pytest.skip("needs models/gpt2-large/tokenizer.json")
    path = tmp_path / "tiny_gpt2"
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=50257, n_positions=128, n_embd=16, n_layer=1, n_head=2)
    GPT2LMHeadModel(config).eval().save_pretrained(path, safe_serialization=True)
    shutil.copy(real_tokenizer, path / "tokenizer.json")
    return path


def test_run_eval_works_with_the_real_scorer_and_its_tokenizer(tmp_path: Path) -> None:
    """The fakes above hid it: on FIR (canary 3, 2026-11-20) every eval died with
    `'LeanGPT2Tokenizer' object has no attribute 'encode'`, because run_eval calls
    `gpt2_tokenizer.encode(text)` on `scorer.tokenizer`. This runs the same path with
    the real GPT2Scorer over a tiny model."""
    from jncm.eval.genppl import GPT2Scorer

    cfg = _smoke_cfg()
    tok_ckpt = _save_tokenizer_ckpt(tmp_path, cfg)
    results = tmp_path / "results"
    _save_generator_ckpt(
        results / "run_a" / "ckpt" / "milestone_100.pt", cfg, tok_ckpt, step=9, fraction=1.0
    )
    scorer = GPT2Scorer(model_path=_tiny_gpt2_dir(tmp_path), device="cpu")

    written = run_eval(
        cfg,
        run_id="run_a",
        tokenizer_ckpt=tok_ckpt,
        results_dir=results,
        n_samples=2,
        n_seeds=1,
        decode_fn=_decode_fn,
        scorer=scorer,
        gpt2_tokenizer=scorer.tokenizer,
        device=torch.device("cpu"),
    )

    aggregate = next(path for path in written if ".seed_" not in path.name)
    record = json.loads(aggregate.read_text(encoding="utf-8"))
    assert math.isfinite(record["ppl_mean"]) and record["ppl_mean"] > 1.0
    assert record["h_gpt2_mean"] > 0.0


# --- E11 B5: the split_eos diagnostic score (SPEC 6.1 v1.10) ----------------------


def _split_run(tmp_path: Path, **kwargs):
    cfg = _smoke_cfg()
    tok_ckpt = _save_tokenizer_ckpt(tmp_path, cfg)
    results = tmp_path / "results"
    ckpt = _save_generator_ckpt(
        results / "run_a" / "ckpt" / "milestone_100.pt", cfg, tok_ckpt, step=9, fraction=1.0
    )
    options = dict(
        run_id="run_a",
        tokenizer_ckpt=tok_ckpt,
        results_dir=results,
        n_samples=2,
        n_seeds=2,
        ckpt_paths=[ckpt],
        decode_fn=_decode_fn,
        scorer=_FakeScorer(),
        gpt2_tokenizer=_FakeGPT2Tokenizer(),
        device=torch.device("cpu"),
        split_eos=True,
        special_ids=(1, 0),
    )
    options.update(kwargs)
    return cfg, results, ckpt, run_eval(cfg, **options)


def test_split_eos_writes_both_scores_into_eval_split_eos(tmp_path: Path) -> None:
    _, results, _, written = _split_run(tmp_path)

    split_dir = results / "run_a" / "eval" / "split_eos"
    assert written and all(path.parent == split_dir for path in written)
    assert not list((results / "run_a" / "eval").glob("step_*.json"))
    record = json.loads((split_dir / "step_000010.json").read_text(encoding="utf-8"))
    for key in ("ppl", "ppl_split_eos", "eos_per_sample"):
        assert f"{key}_mean" in record and f"{key}_std" in record
        assert len(record[f"{key}_runs"]) == 2
    shard = json.loads((split_dir / "step_000010.seed_0.json").read_text(encoding="utf-8"))
    # The fake scorer gives 2.0 nats per token for any text, so every piece too.
    assert shard["ppl_split_eos"] == pytest.approx(math.exp(2.0))
    assert shard["eos_per_sample"] >= 0.0


def test_a_plain_eval_carries_no_split_eos_keys(tmp_path: Path) -> None:
    _, results, _, _ = _split_run(tmp_path, split_eos=False)

    record = json.loads(
        (results / "run_a" / "eval" / "step_000010.json").read_text(encoding="utf-8")
    )
    assert "ppl_split_eos_mean" not in record and "eos_per_sample_mean" not in record


def test_split_eos_cannot_be_combined_with_final(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="split_eos"):
        _split_run(tmp_path, final=True)


def test_merge_folds_split_eos_shards_and_refuses_a_mix(tmp_path: Path) -> None:
    cfg, results, ckpt, _ = _split_run(tmp_path, seeds=[0])
    _split_run_again = dict(
        run_id="run_a",
        tokenizer_ckpt=tmp_path / "tok.pt",
        results_dir=results,
        n_samples=2,
        n_seeds=2,
        seeds=[1],
        ckpt_paths=[ckpt],
        decode_fn=_decode_fn,
        scorer=_FakeScorer(),
        gpt2_tokenizer=_FakeGPT2Tokenizer(),
        device=torch.device("cpu"),
        split_eos=True,
        special_ids=(1, 0),
    )
    run_eval(cfg, **_split_run_again)
    split_dir = results / "run_a" / "eval" / "split_eos"
    assert not (split_dir / "step_000010.json").exists()

    main(["--run_id", "run_a", "--results", str(results), "--merge", "--split_eos"])
    record = json.loads((split_dir / "step_000010.json").read_text(encoding="utf-8"))
    assert len(record["ppl_split_eos_runs"]) == 2

    shard = split_dir / "step_000010.seed_1.json"
    data = json.loads(shard.read_text(encoding="utf-8"))
    del data["ppl_split_eos"]
    shard.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="ppl_split_eos"):
        merge_shards(split_dir)



def test_split_eos_saves_each_seeds_sampled_ids(tmp_path: Path) -> None:
    """The researcher's yes of 2026-12-11: the G0 re-evals keep their sampled ids."""
    decoded: list[list[int]] = []

    def recording_decode(ids: list[int]) -> str:
        decoded.append(list(ids))
        return _decode_fn(ids)

    cfg, results, _, _ = _split_run(tmp_path, decode_fn=recording_decode)

    split_dir = results / "run_a" / "eval" / "split_eos"
    ids_dir = split_dir / "ids"
    assert sorted(p.name for p in ids_dir.iterdir()) == [
        "step_000010.seed_0.npy",
        "step_000010.seed_1.npy",
    ]
    saved = {seed: np.load(ids_dir / f"step_000010.seed_{seed}.npy") for seed in (0, 1)}
    for seed, ids in saved.items():
        assert ids.dtype == np.int32
        assert ids.shape == (2, cfg.L)
        assert 0 <= int(ids.min()) and int(ids.max()) < cfg.V
        shard = json.loads((split_dir / f"step_000010.seed_{seed}.json").read_text(encoding="utf-8"))
        # The saved ids are the scored samples: each row was decoded for scoring,
        # and their EOS count is the record's.
        for row in ids.tolist():
            assert row in decoded, f"seed {seed}: a saved row was never decoded"
        assert float((ids == 1).sum(axis=1).mean()) == pytest.approx(shard["eos_per_sample"])
    assert not np.array_equal(saved[0], saved[1])

    # A second run of the same seed draws the same ids; the merge skips ids/.
    (tmp_path / "again").mkdir()
    _split_run(tmp_path / "again", seeds=[0])
    again = np.load(
        tmp_path / "again" / "results" / "run_a" / "eval" / "split_eos" / "ids"
        / "step_000010.seed_0.npy"
    )
    assert np.array_equal(again, saved[0])
    main(["--run_id", "run_a", "--results", str(results), "--merge", "--split_eos"])
    assert not list(split_dir.rglob("*.tmp"))


def test_a_plain_eval_saves_no_ids(tmp_path: Path) -> None:
    _, results, _, _ = _split_run(tmp_path, split_eos=False)

    assert not list((results / "run_a").rglob("*.npy"))
