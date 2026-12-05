"""TASKS E7b: per-level R2 of the staged predictors at eval time (review 2026-11-26 M3).

R2_k = 1 - MSE_k / Var(target_k) (SPEC 8) on a fixed held-out batch (the first N windows
of val.bin), teacher-forced on the uncorrupted chain with the channel noise on. Staged
arms use the frozen tokenizer's clean codes c_k; a joint (JEPA) checkpoint uses its own
t_k, built exactly as ``joint_loss`` builds them. Records go to results/<run>/eval/r2/,
written once per checkpoint (the seed-0 array task, or ``--r2_only``), never by
``--final``, and never read by the Gen PPL loaders. CPU only, smoke-scale models.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from jncm.config import Config, load_config
from jncm.eval import r2 as r2mod
from jncm.jepa.diagnostics import explained_variance
from jncm.jepa.ema import EMAModule
from jncm.jepa.joint import joint_loss, predicted_codes
from jncm.tokenizer.trunk import MultiscaleTokenizer
from jncm.train_generator import build_generator, load_tokenizer
from jncm.utils import seed_everything
from scripts import gate_report, paper_results, plot_curves
from scripts.run_eval import apply_head, merge_shards, run_eval
from scripts.run_eval import main as run_eval_main

N_SEQ = 6


def _cfg(head: str = "regress") -> Config:
    cfg = apply_head(load_config(Path("configs/smoke.yaml")), head)
    cfg.generator.H = 32
    cfg.generator.n_layers = 1
    cfg.generator.n_heads = 2
    cfg.generator.dropout = 0.0
    cfg.generator.flow_steps = 2
    cfg.generator.train.batch_size = 4
    cfg.device = "cpu"
    return cfg


def _data(directory: Path, cfg: Config, n: int = 10) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    rng.randint(0, cfg.V, size=n * cfg.L).astype(np.uint16).tofile(directory / "val.bin")
    (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
    return directory


def _staged(tmp_path: Path, head: str = "regress") -> tuple[Config, Path, Path, Path]:
    """A staged run with one final milestone; returns cfg, tok ckpt, ckpt, results."""
    cfg = _cfg(head)
    seed_everything(0)
    tok = MultiscaleTokenizer(cfg.tokenizer, L=cfg.L, V=cfg.V)
    tok_ckpt = tmp_path / "tok.pt"
    torch.save({"step": 0, "model_state_dict": tok.state_dict(), "config": asdict(cfg),
                "tok_positions": 1024}, tok_ckpt)
    tokenizer, _ = load_tokenizer(tok_ckpt, cfg)
    backbone, head_module = build_generator(cfg, tokenizer)
    results = tmp_path / "results"
    ckpt = results / "run_a" / "ckpt" / "milestone_100.pt"
    ckpt.parent.mkdir(parents=True)
    torch.save({"step": 9, "backbone": backbone.state_dict(),
                "head": head_module.state_dict(), "config": asdict(cfg),
                "gen_positions": 10 * 4 * cfg.L, "tok_positions": 1024,
                "milestone": 1.0}, ckpt)
    return cfg, tok_ckpt, ckpt, results


def _modules(cfg: Config) -> tuple[MultiscaleTokenizer, object, object]:
    seed_everything(1)
    tok = MultiscaleTokenizer(cfg.tokenizer, L=cfg.L, V=cfg.V).eval()
    backbone, head = build_generator(cfg, tok)
    return tok, backbone.eval(), head.eval()


def _decode_fn(ids: list[int]) -> str:
    return " ".join(str(i % 5) for i in ids)


class _FakeScorer:
    def score_texts(self, texts: list[str]) -> tuple[float, int]:
        tokens = 4 * len(texts)
        return 2.0 * tokens, tokens


class _FakeGPT2Tokenizer:
    def encode(self, text: str) -> list[int]:
        return [len(word) for word in text.split()] or [0]


def _eval(cfg: Config, tok_ckpt: Path, ckpt: Path, results: Path, data: Path, *,
          seeds: list[int], r2: bool, final: bool = False, n_samples: int = 2) -> list[Path]:
    return run_eval(cfg, run_id="run_a", tokenizer_ckpt=tok_ckpt, results_dir=results,
                    data_dir=data, n_samples=n_samples, n_seeds=2, seeds=seeds,
                    ckpt_paths=[ckpt], decode_fn=_decode_fn, scorer=_FakeScorer(),
                    gpt2_tokenizer=_FakeGPT2Tokenizer(), device=torch.device("cpu"),
                    final=final, r2=r2, r2_sequences=N_SEQ, r2_batch=4)


def _record(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- held-out data -------------------------------------------------------------------

def test_heldout_tokens_are_the_first_windows_of_val_bin(tmp_path: Path) -> None:
    cfg = _cfg()
    data = _data(tmp_path / "data", cfg)
    tokens = r2mod.heldout_tokens(data, L=cfg.L, V=cfg.V, n=3)
    raw = np.fromfile(data / "val.bin", dtype=np.uint16).astype(np.int64)
    assert tokens.dtype == torch.long and tokens.shape == (3, cfg.L)
    assert torch.equal(tokens, torch.from_numpy(raw[: 3 * cfg.L].reshape(3, cfg.L)))


def test_heldout_tokens_raise_without_val_bin(tmp_path: Path) -> None:
    cfg = _cfg()
    with pytest.raises(FileNotFoundError, match="val.bin"):
        r2mod.heldout_tokens(tmp_path, L=cfg.L, V=cfg.V, n=2)


def test_heldout_tokens_raise_when_too_few_windows(tmp_path: Path) -> None:
    cfg = _cfg()
    data = _data(tmp_path / "data", cfg, n=3)
    with pytest.raises(ValueError, match="3 windows"):
        r2mod.heldout_tokens(data, L=cfg.L, V=cfg.V, n=4)


def test_heldout_tokens_raise_on_ids_outside_the_vocabulary(tmp_path: Path) -> None:
    cfg = _cfg()
    data = tmp_path / "data"
    data.mkdir()
    np.full(2 * cfg.L, cfg.V, dtype=np.uint16).tofile(data / "val.bin")
    with pytest.raises(ValueError, match="vocabulary"):
        r2mod.heldout_tokens(data, L=cfg.L, V=cfg.V, n=2)


# --- the statistic -------------------------------------------------------------------

def test_chunked_r2_equals_explained_variance_on_the_whole_batch() -> None:
    torch.manual_seed(0)
    preds = [torch.randn(10, 3, 4), torch.randn(10, 5, 4)]
    targets = [p + 0.5 * torch.randn_like(p) + 0.3 for p in preds]
    acc = r2mod.LevelR2(K=2)
    for start in range(0, 10, 4):
        acc.add([p[start:start + 4] for p in preds], [t[start:start + 4] for t in targets])
    result = acc.result()
    for k in range(2):
        assert result["r2"][k] == pytest.approx(explained_variance(preds[k], targets[k]),
                                                abs=1e-6)
        assert result["mse"][k] == pytest.approx(
            float(((preds[k] - targets[k]) ** 2).mean()), rel=1e-6)
        assert result["target_var"][k] == pytest.approx(
            float(targets[k].var(unbiased=False)), rel=1e-6)


def test_r2_applies_only_to_continuous_heads() -> None:
    assert r2mod.r2_applies(_cfg("regress")) and r2mod.r2_applies(_cfg("flow"))
    assert not r2mod.r2_applies(load_config(Path("configs/smoke.yaml")))


@pytest.mark.parametrize("head", ["regress", "flow"])
def test_staged_r2_is_teacher_forced_on_the_uncorrupted_chain(head: str) -> None:
    """One chunk: the same RNG order as encode -> forward -> predicted_codes."""
    cfg = _cfg(head)
    cfg.generator.corrupt.mode = "swap"  # corruption must not reach the eval-time R2
    tok, backbone, head_module = _modules(cfg)
    x = torch.randint(0, cfg.V, (N_SEQ, cfg.L))
    got = r2mod.per_level_r2(cfg, tok, backbone, head_module, x, joint=False,
                             target_tokenizer=None,
                             generator=torch.Generator().manual_seed(7), batch=N_SEQ,
                             flow_draws=1)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        enc = tok.encode(x, generator=g)
        hidden = backbone.forward_codes(tok, enc.codes)
        preds = predicted_codes(head_module, hidden, generator=g)
    want = [explained_variance(p, t) for p, t in zip(preds, enc.targets)]
    assert got["r2"] == pytest.approx(want, abs=1e-6)
    assert len(got["r2"]) == cfg.tokenizer.K


def test_flow_r2_scores_the_mean_of_its_draws() -> None:
    """Q21, the researcher's choice of 2026-12-05: a flow arm is scored by the mean of
    n draws (an estimate of the conditional mean, like regress), drawn after encode."""
    cfg = _cfg("flow")
    tok, backbone, head = _modules(cfg)
    x = torch.randint(0, cfg.V, (N_SEQ, cfg.L))
    got = r2mod.per_level_r2(cfg, tok, backbone, head, x, joint=False, target_tokenizer=None,
                             generator=torch.Generator().manual_seed(5), batch=N_SEQ,
                             flow_draws=3)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        enc = tok.encode(x, generator=g)
        hidden = backbone.forward_codes(tok, enc.codes)
        draws = [predicted_codes(head, hidden, generator=g) for _ in range(3)]
    means = [torch.stack([d[k] for d in draws]).mean(0) for k in range(len(draws[0]))]
    want = [explained_variance(m, t) for m, t in zip(means, enc.targets)]
    assert got["r2"] == pytest.approx(want, abs=1e-6)


def test_regress_r2_ignores_flow_draws_and_draws_must_be_positive() -> None:
    cfg = _cfg("regress")
    tok, backbone, head = _modules(cfg)
    x = torch.randint(0, cfg.V, (N_SEQ, cfg.L))
    runs = [r2mod.per_level_r2(cfg, tok, backbone, head, x, joint=False,
                               target_tokenizer=None,
                               generator=torch.Generator().manual_seed(5), batch=N_SEQ,
                               flow_draws=n)["r2"] for n in (1, 4)]
    assert runs[0] == runs[1]
    with pytest.raises(ValueError, match="flow_draws"):
        r2mod.per_level_r2(cfg, tok, backbone, head, x, joint=False, target_tokenizer=None,
                           generator=torch.Generator().manual_seed(5), flow_draws=0)


def test_run_eval_passes_the_number_of_flow_draws(tmp_path: Path) -> None:
    cfg, tok_ckpt, ckpt, results = _staged(tmp_path, "flow")
    data = _data(tmp_path / "data", cfg)
    run_eval(cfg, run_id="run_a", tokenizer_ckpt=tok_ckpt, results_dir=results,
             data_dir=data, ckpt_paths=[ckpt], device=torch.device("cpu"), r2_only=True,
             r2_sequences=N_SEQ, r2_batch=4, r2_flow_draws=2)
    assert _record(results / "run_a" / "eval" / "r2" / "step_000010.json")[
        "r2_flow_draws"] == 2


# --- JEPA targets: exactly joint_loss's t_k ------------------------------------------

def _joint_modules(target_chain: str, ema: bool):
    cfg = _cfg("regress")
    cfg.jepa.enabled = True
    cfg.jepa.ema = ema
    cfg.jepa.target_chain = target_chain
    cfg.generator.corrupt.mode = "none"
    tok, backbone, head = _modules(cfg)
    ema_module = None
    if ema:
        ema_module = EMAModule(tok, total_steps=10)
        with torch.no_grad():  # an EMA copy that differs from the online encoder
            for parameter in ema_module.module.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))
    return cfg, tok, backbone, head, ema_module


@pytest.mark.parametrize("target_chain,ema", [("online", True), ("ema_clean", True),
                                              ("online", False)])
def test_joint_eval_targets_equal_joint_loss_targets(target_chain: str, ema: bool) -> None:
    cfg, tok, backbone, head, ema_module = _joint_modules(target_chain, ema)
    target_tok = None if ema_module is None else ema_module.module
    x = torch.randint(0, cfg.V, (4, cfg.L))
    step = joint_loss(cfg, tok, backbone, head, x, target_tokenizer=target_tok,
                      generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        enc = tok.encode(x, generator=torch.Generator().manual_seed(3))
        got = r2mod.eval_targets(cfg, tok, x, enc, joint=True, target_tokenizer=target_tok)
    for mine, theirs in zip(got, step.targets):
        assert torch.allclose(mine, theirs, atol=1e-6)
    with torch.no_grad():
        staged = r2mod.eval_targets(cfg, tok, x, enc, joint=False, target_tokenizer=None)
    assert all(torch.equal(a, b) for a, b in zip(staged, enc.targets))


def test_ema_target_tokenizer_strips_the_module_prefix() -> None:
    cfg, tok, _, _, ema_module = _joint_modules("online", True)
    state = {"ema": ema_module.state_dict()}
    assert all(key.startswith("module.") for key in state["ema"])
    rebuilt = r2mod.ema_target_tokenizer(state, cfg)
    for (name, a), (_, b) in zip(rebuilt.state_dict().items(),
                                 ema_module.module.state_dict().items()):
        assert torch.equal(a, b), name
    assert not rebuilt.training
    assert not any(p.requires_grad for p in rebuilt.parameters())


def test_ema_target_tokenizer_none_when_ema_is_off_and_raises_when_missing() -> None:
    cfg, _, _, _, _ = _joint_modules("online", False)
    assert r2mod.ema_target_tokenizer({"ema": None}, cfg) is None
    cfg.jepa.ema = True
    with pytest.raises(ValueError, match="ema"):
        r2mod.ema_target_tokenizer({"ema": None}, cfg)


# --- run_eval integration -------------------------------------------------------------

def test_seed_zero_task_writes_one_r2_record_with_its_settings(tmp_path: Path) -> None:
    cfg, tok_ckpt, ckpt, results = _staged(tmp_path, "flow")
    data = _data(tmp_path / "data", cfg)
    written = _eval(cfg, tok_ckpt, ckpt, results, data, seeds=[0], r2=True)
    path = results / "run_a" / "eval" / "r2" / "step_000010.json"
    assert path in written
    record = _record(path)
    assert record["step"] == 10 and record["fraction"] == 1.0
    assert record["head"] == "flow" and record["joint"] is False
    assert len(record["r2"]) == cfg.tokenizer.K
    assert len(record["r2_mse"]) == len(record["r2_target_var"]) == cfg.tokenizer.K
    assert record["r2_source"] == "eval"
    assert record["r2_n_sequences"] == N_SEQ and record["r2_batch"] == 4
    assert record["r2_corruption"] == "none" and record["r2_channel_noise"] is True
    assert record["r2_flow_draws"] == r2mod.R2_FLOW_DRAWS == 16
    assert record["r2_targets"] == "frozen tokenizer c_k"
    assert record["total_positions"] == 1024 + 10 * 4 * cfg.L


def test_other_seed_tasks_and_the_final_eval_write_no_r2(tmp_path: Path) -> None:
    cfg, tok_ckpt, ckpt, results = _staged(tmp_path)
    data = _data(tmp_path / "data", cfg)
    _eval(cfg, tok_ckpt, ckpt, results, data, seeds=[1], r2=True)
    _eval(cfg, tok_ckpt, ckpt, results, data, seeds=[0, 1], r2=True, final=True,
          n_samples=4)
    assert not (results / "run_a" / "eval" / "r2").exists()


def test_r2_record_is_reproducible_and_leaves_gen_ppl_unchanged(tmp_path: Path) -> None:
    """Two checkpoints: the R2 pass of the first runs before the second is sampled,
    so a shared RNG would change the second checkpoint's samples."""
    cfg, tok_ckpt, ckpt, results = _staged(tmp_path, "flow")
    early = ckpt.parent / "milestone_050.pt"
    state = torch.load(ckpt, map_location="cpu")
    state.update(step=4, milestone=0.5, gen_positions=5 * 4 * cfg.L)
    torch.save(state, early)
    data = _data(tmp_path / "data", cfg)
    eval_dir = results / "run_a" / "eval"
    shards = [eval_dir / f"step_{n:06d}.seed_0.json" for n in (5, 10)]
    r2_path = eval_dir / "r2" / "step_000010.json"

    def run(r2: bool) -> None:
        run_eval(cfg, run_id="run_a", tokenizer_ckpt=tok_ckpt, results_dir=results,
                 data_dir=data, n_samples=3, n_seeds=2, seeds=[0],
                 ckpt_paths=[early, ckpt], decode_fn=_decode_fn, scorer=_FakeScorer(),
                 gpt2_tokenizer=_FakeGPT2Tokenizer(), device=torch.device("cpu"),
                 r2=r2, r2_sequences=N_SEQ, r2_batch=4)

    run(False)
    without = [_record(path) for path in shards]
    assert not r2_path.exists()
    run(True)
    first = _record(r2_path)
    assert [_record(path) for path in shards] == without
    run(True)
    assert _record(r2_path)["r2"] == first["r2"]


def test_r2_only_needs_no_scorer_and_writes_no_gen_ppl_record(tmp_path: Path) -> None:
    cfg, tok_ckpt, ckpt, results = _staged(tmp_path)
    data = _data(tmp_path / "data", cfg)
    written = run_eval(cfg, run_id="run_a", tokenizer_ckpt=tok_ckpt, results_dir=results,
                       data_dir=data, ckpt_paths=[ckpt], device=torch.device("cpu"),
                       r2_only=True, r2_sequences=N_SEQ, r2_batch=4)
    assert written == [results / "run_a" / "eval" / "r2" / "step_000010.json"]
    assert sorted(p.name for p in (results / "run_a" / "eval").iterdir()) == ["r2"]


def test_r2_only_refuses_the_ce_head_and_the_final_eval(tmp_path: Path) -> None:
    cfg, tok_ckpt, ckpt, results = _staged(tmp_path)
    data = _data(tmp_path / "data", cfg)
    with pytest.raises(ValueError, match="--final"):
        run_eval(cfg, run_id="run_a", tokenizer_ckpt=tok_ckpt, results_dir=results,
                 data_dir=data, ckpt_paths=[ckpt], device=torch.device("cpu"),
                 r2_only=True, final=True)
    ce_cfg = load_config(Path("configs/smoke.yaml"))
    ce_cfg.generator.H, ce_cfg.generator.n_layers, ce_cfg.generator.n_heads = 32, 1, 2
    seed_everything(0)
    tok = MultiscaleTokenizer(ce_cfg.tokenizer, L=ce_cfg.L, V=ce_cfg.V)
    ce_tok = tmp_path / "tok_vq.pt"
    torch.save({"step": 0, "model_state_dict": tok.state_dict(),
                "config": asdict(ce_cfg), "tok_positions": 1024}, ce_tok)
    tokenizer, _ = load_tokenizer(ce_tok, ce_cfg)
    backbone, head = build_generator(ce_cfg, tokenizer)
    ce_ckpt = tmp_path / "results" / "run_ce" / "ckpt" / "milestone_100.pt"
    ce_ckpt.parent.mkdir(parents=True)
    torch.save({"step": 9, "backbone": backbone.state_dict(), "head": head.state_dict(),
                "config": asdict(ce_cfg), "milestone": 1.0}, ce_ckpt)
    with pytest.raises(ValueError, match="regress or flow"):
        run_eval(ce_cfg, run_id="run_ce", tokenizer_ckpt=ce_tok, results_dir=results,
                 data_dir=data, ckpt_paths=[ce_ckpt], device=torch.device("cpu"),
                 r2_only=True)


def test_missing_val_bin_raises_before_anything_is_written(tmp_path: Path) -> None:
    cfg, tok_ckpt, ckpt, results = _staged(tmp_path)
    empty = tmp_path / "no_data"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="val.bin"):
        run_eval(cfg, run_id="run_a", tokenizer_ckpt=tok_ckpt, results_dir=results,
                 data_dir=empty, ckpt_paths=[ckpt], device=torch.device("cpu"),
                 r2_only=True, r2_sequences=N_SEQ)
    assert not (results / "run_a" / "eval" / "r2").exists()


def test_joint_checkpoint_r2_uses_its_ema_targets(tmp_path: Path) -> None:
    cfg, tok, backbone, head, ema_module = _joint_modules("online", True)
    results = tmp_path / "results"
    ckpt = results / "jepa_a" / "ckpt" / "milestone_100.pt"
    ckpt.parent.mkdir(parents=True)
    torch.save({"step": 4, "tokenizer": tok.state_dict(), "backbone": backbone.state_dict(),
                "head": head.state_dict(), "ema": ema_module.state_dict(),
                "config": asdict(cfg), "tok_offset": 100, "joint_positions": 5 * 4 * cfg.L,
                "total_positions": 100 + 5 * 4 * cfg.L,
                "total_positions_conservative": 100 + 10 * 4 * cfg.L,
                "milestone": 1.0}, ckpt)
    data = _data(tmp_path / "data", cfg)
    run_eval(cfg, run_id="jepa_a", results_dir=results, data_dir=data, ckpt_paths=[ckpt],
             device=torch.device("cpu"), r2_only=True, r2_sequences=N_SEQ, r2_batch=N_SEQ)
    record = _record(results / "jepa_a" / "eval" / "r2" / "step_000005.json")
    assert record["joint"] is True
    assert record["r2_targets"] == "JEPA t_k (EMA encoder, online chain)"
    x = r2mod.heldout_tokens(data, L=cfg.L, V=cfg.V, n=N_SEQ)
    want = r2mod.per_level_r2(cfg, tok, backbone, head, x, joint=True,
                              target_tokenizer=ema_module.module,
                              generator=torch.Generator().manual_seed(int(cfg.seed)),
                              batch=N_SEQ)
    assert record["r2"] == pytest.approx(want["r2"], abs=1e-6)
    assert record["r2_seed"] == int(cfg.seed)


def test_cli_r2_only_skips_gpt2_and_no_r2_skips_the_record(tmp_path: Path, monkeypatch) -> None:
    cfg, tok_ckpt, ckpt, results = _staged(tmp_path)
    data = _data(tmp_path / "data", cfg)
    cfg_path = tmp_path / "cfg.yaml"
    import yaml
    cfg_path.write_text(yaml.safe_dump(asdict(cfg)), encoding="utf-8")
    run_eval_main(["--run_id", "run_a", "--config", str(cfg_path), "--head", "regress",
                   "--tokenizer", str(tok_ckpt), "--results", str(results),
                   "--data_dir", str(data), "--ckpt", str(ckpt), "--device", "cpu",
                   "--gpt2", str(tmp_path / "no_gpt2"), "--r2_only",
                   "--r2_sequences", str(N_SEQ), "--r2_batch", "4"])
    assert (results / "run_a" / "eval" / "r2" / "step_000010.json").is_file()
    with pytest.raises(SystemExit):
        run_eval_main(["--run_id", "run_a", "--r2_only", "--no_r2"])


# --- nothing else reads eval/r2/ -------------------------------------------------------

def test_gen_ppl_loaders_and_merge_never_read_eval_r2(tmp_path: Path) -> None:
    cfg, tok_ckpt, ckpt, results = _staged(tmp_path)
    data = _data(tmp_path / "data", cfg)
    _eval(cfg, tok_ckpt, ckpt, results, data, seeds=[0, 1], r2=True)
    run_dir = results / "run_a"
    r2_path = run_dir / "eval" / "r2" / "step_000010.json"
    assert r2_path.is_file()
    merged = merge_shards(run_dir / "eval")
    assert all(path.parent == run_dir / "eval" for path in merged)
    records = gate_report.load_run(results, "run_a")
    assert [int(r["step"]) for r in records] == [10]
    assert all("r2" not in r for r in records)
    points = plot_curves.collect_points(results)["run_a"]
    assert len(points) == 1 and "r2" not in points[0]
    rows, _ = paper_results.table_rows(results, [("arm", "run_a")])
    assert rows[0]["record"]["ppl_mean"] is not None and "r2" not in rows[0]["record"]


def test_regular_eval_writes_r2_for_the_final_milestone_only(tmp_path: Path) -> None:
    """The seed-0 task's wall is sized for sampling: R2 there covers the final milestone
    (the one Figure B reads); --r2_only covers every checkpoint it is given."""
    cfg, tok_ckpt, ckpt, results = _staged(tmp_path)
    early = ckpt.parent / "milestone_050.pt"
    state = torch.load(ckpt, map_location="cpu")
    state.update(step=4, milestone=0.5, gen_positions=5 * 4 * cfg.L)
    torch.save(state, early)
    data = _data(tmp_path / "data", cfg)
    r2_dir = results / "run_a" / "eval" / "r2"
    run_eval(cfg, run_id="run_a", tokenizer_ckpt=tok_ckpt, results_dir=results,
             data_dir=data, n_samples=2, n_seeds=2, seeds=[0], ckpt_paths=[early, ckpt],
             decode_fn=_decode_fn, scorer=_FakeScorer(), gpt2_tokenizer=_FakeGPT2Tokenizer(),
             device=torch.device("cpu"), r2=True, r2_sequences=N_SEQ, r2_batch=4)
    assert sorted(p.name for p in r2_dir.iterdir()) == ["step_000010.json"]
    run_eval(cfg, run_id="run_a", tokenizer_ckpt=tok_ckpt, results_dir=results,
             data_dir=data, ckpt_paths=[early, ckpt], device=torch.device("cpu"),
             r2_only=True, r2_sequences=N_SEQ, r2_batch=4)
    assert sorted(p.name for p in r2_dir.iterdir()) == ["step_000005.json",
                                                        "step_000010.json"]
