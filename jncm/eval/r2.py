"""Per-level R2 of a continuous predictor at eval time (TASKS E7b; review 2026-11-26 M3).

``R2_k = 1 - MSE_k / Var(target_k)`` (SPEC 8) over all elements of level k, on a fixed
held-out batch: the first N windows of ``val.bin``. The generator is teacher-forced on
the tokenizer chain with the channel noise on (``encode`` always transmits it, SPEC 4.3)
and without the SPEC 5.4 corruption, the same for every arm. Predictions are
``predicted_codes`` (SPEC 8, the JEPA diagnostic): the raw regression output, or, for a
flow head, the mean of ``R2_FLOW_DRAWS`` noiseless Euler draws from random starts (the
researcher's choice of 2026-12-05, Q21: one draw scores the sampling spread, about
twice the conditional variance, so its R2 sits near -1 even for a good sampler).

Targets: a staged run uses the frozen tokenizer's clean codes c_k (``enc.targets``); a
joint (JEPA) checkpoint uses its own t_k, built exactly as ``joint_loss`` step 2 builds
them (the EMA encoder from the checkpoint, or the online one when ``jepa.ema`` is off).
This is not the training-batch R2 that ``train_jepa`` logs (moving targets, corrupted
chain); Figure B keeps the two apart.

ASSUMPTIONs (docs/QUESTIONS.md Q21): no corruption at eval. With n draws a perfect
flow sampler's MSE is about ``(1 + 1/n) Var(t|c)`` against regress's ``Var(t|c)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from jncm.config import Config
from jncm.data import MemmapDataset
from jncm.generator.backbone import GeneratorBackbone
from jncm.generator.heads import LevelHead
from jncm.jepa.joint import encode_clean, encode_online_targets, predicted_codes
from jncm.tokenizer.trunk import Encoded, MultiscaleTokenizer

R2_HEADS = ("regress", "flow")
R2_DIR = "r2"  # results/<run_id>/eval/r2/step_<n>.json
R2_SEQUENCES = 1024  # level 1 has l_1 = 1, so R2_1 rests on N vectors
R2_BATCH = 64  # the dev micro-batch
R2_FLOW_DRAWS = 16  # Q21: flow is scored by the mean of 16 draws


def r2_applies(cfg: Config) -> bool:
    """True for the continuous heads; the ce head predicts code indices (no R2)."""
    return cfg.generator.head in R2_HEADS


def heldout_tokens(data_dir: str | Path, *, L: int, V: int, n: int) -> torch.Tensor:
    """The first ``n`` windows of ``<data_dir>/val.bin``, LongTensor [n, L] on the CPU.

    Raises instead of falling back: a missing file, fewer than ``n`` windows, or an id
    outside ``0..V-1``.
    """
    path = Path(data_dir) / "val.bin"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: the eval-time R2 (TASKS E7b) needs the held-out split "
            "(pass --data_dir, or --no_r2 to skip it)"
        )
    dataset = MemmapDataset(path, L)
    if len(dataset) < n:
        raise ValueError(f"{path} has {len(dataset)} windows of length {L}; R2 needs {n}")
    tokens = torch.from_numpy(np.asarray(dataset.data[:n], dtype=np.int64))
    if int(tokens.max()) >= V:
        raise ValueError(
            f"{path} holds token id {int(tokens.max())}, outside the vocabulary of size {V}"
        )
    return tokens


class LevelR2:
    """Streaming per-level SSE and target moments, so R2 can be taken over chunks."""

    def __init__(self, K: int) -> None:
        self.K = int(K)
        self.sse = [0.0] * self.K
        self.total = [0.0] * self.K
        self.total_sq = [0.0] * self.K
        self.count = [0] * self.K

    def add(self, predictions: Sequence[torch.Tensor], targets: Sequence[torch.Tensor]) -> None:
        """Add one chunk: per level, prediction and target of shape [B, l_k, d_k]."""
        if not len(predictions) == len(targets) == self.K:
            raise ValueError(
                f"expected {self.K} levels, got {len(predictions)} predictions and "
                f"{len(targets)} targets"
            )
        for k, (pred, tgt) in enumerate(zip(predictions, targets)):
            if pred.shape != tgt.shape:
                raise ValueError(
                    f"level {k + 1}: prediction {tuple(pred.shape)} vs target "
                    f"{tuple(tgt.shape)}"
                )
            p = pred.detach().double()
            t = tgt.detach().double()
            self.sse[k] += float(((p - t) ** 2).sum())
            self.total[k] += float(t.sum())
            self.total_sq[k] += float((t * t).sum())
            self.count[k] += t.numel()

    def result(self) -> dict[str, list[float]]:
        """``r2``, ``mse`` and ``target_var`` per level; R2 is 0.0 for a constant
        target, as in ``jncm.jepa.diagnostics.explained_variance``."""
        if not all(self.count):
            raise ValueError("no data added for some level")
        out: dict[str, list[float]] = {"r2": [], "mse": [], "target_var": []}
        for k in range(self.K):
            n = self.count[k]
            mse = self.sse[k] / n
            mean = self.total[k] / n
            var = max(self.total_sq[k] / n - mean * mean, 0.0)
            out["mse"].append(mse)
            out["target_var"].append(var)
            out["r2"].append(1.0 - mse / var if var > 0.0 else 0.0)
        return out


def ema_target_tokenizer(state: dict[str, Any], cfg: Config) -> MultiscaleTokenizer | None:
    """E-bar rebuilt from a joint checkpoint's ``ema`` entry (``EMAModule`` keys carry a
    ``module.`` prefix); ``None`` when ``jepa.ema`` is off (targets from the online
    encoder, as in training). Raises when the config wants an EMA the file lacks."""
    if not cfg.jepa.ema:
        return None
    ema = state.get("ema")
    if not ema:
        raise ValueError("jepa.ema is on but the checkpoint carries no 'ema' state")
    prefix = "module."
    stripped = {key[len(prefix):]: value for key, value in ema.items()
                if key.startswith(prefix)}
    if len(stripped) != len(ema):
        raise ValueError("the checkpoint's 'ema' state has keys outside 'module.'")
    tokenizer = MultiscaleTokenizer(cfg.tokenizer, L=cfg.L, V=cfg.V)
    tokenizer.load_state_dict(stripped)
    tokenizer.eval()
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    return tokenizer


def eval_targets(
    cfg: Config,
    tokenizer: MultiscaleTokenizer,
    x: torch.Tensor,
    enc: Encoded,
    *,
    joint: bool,
    target_tokenizer: MultiscaleTokenizer | None,
) -> list[torch.Tensor]:
    """Targets per level [B, l_k, d_k]: staged ``enc.targets``; joint t_k as
    ``joint_loss`` step 2 (``online`` or ``ema_clean`` chain)."""
    if not joint:
        return list(enc.targets)
    source = tokenizer if target_tokenizer is None else target_tokenizer
    if cfg.jepa.target_chain == "online":
        return encode_online_targets(source, x, [z.detach() for z in enc.zhat])
    if cfg.jepa.target_chain == "ema_clean":
        targets, _ = encode_clean(source, x)
        return targets
    raise ValueError(f"unknown jepa.target_chain {cfg.jepa.target_chain!r}")


def target_label(cfg: Config, joint: bool) -> str:
    """What the targets are, for the record."""
    if not joint:
        return "frozen tokenizer c_k"
    encoder = "EMA encoder" if cfg.jepa.ema else "online encoder (ema off)"
    return f"JEPA t_k ({encoder}, {cfg.jepa.target_chain} chain)"


@torch.no_grad()
def per_level_r2(
    cfg: Config,
    tokenizer: MultiscaleTokenizer,
    backbone: GeneratorBackbone,
    head: LevelHead,
    tokens: torch.Tensor,
    *,
    joint: bool,
    target_tokenizer: MultiscaleTokenizer | None,
    generator: torch.Generator,
    batch: int = R2_BATCH,
    flow_draws: int = R2_FLOW_DRAWS,
) -> dict[str, list[float]]:
    """Per-level R2 over ``tokens`` [N, L] in chunks of ``batch``; modules in eval mode.

    The RNG order per chunk is encode (channel noise), then ``predicted_codes`` once per
    flow draw (``flow_draws`` of them, averaged; a regress head is deterministic and
    predicts once), so a seed, a batch size and a draw count reproduce the result. The
    tokenizer runs in fp32 with autocast off (T5.5b F17).
    """
    if batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch}")
    if flow_draws < 1:
        raise ValueError(f"flow_draws must be >= 1, got {flow_draws}")
    draws = flow_draws if cfg.generator.head == "flow" else 1
    device = next(backbone.parameters()).device
    accumulator = LevelR2(tokenizer.K)
    for chunk in tokens.split(batch):
        x = chunk.to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            enc = tokenizer.encode(x, generator=generator)
            targets = eval_targets(cfg, tokenizer, x, enc, joint=joint,
                                   target_tokenizer=target_tokenizer)
        hidden = backbone.forward_codes(tokenizer, enc.codes)
        predictions = predicted_codes(head, hidden, generator=generator)
        for _ in range(draws - 1):
            more = predicted_codes(head, hidden, generator=generator)
            predictions = [p + m for p, m in zip(predictions, more)]
        predictions = [p / draws for p in predictions]
        accumulator.add(predictions, targets)
    return accumulator.result()


def r2_record(
    meta: dict[str, Any],
    cfg: Config,
    result: dict[str, list[float]],
    *,
    joint: bool,
    n_sequences: int,
    batch: int,
    seed: int,
    flow_draws: int = R2_FLOW_DRAWS,
) -> dict[str, Any]:
    """The JSON record of one checkpoint's eval-time R2, settings included."""
    record = {key: value for key, value in meta.items()
              if key not in ("n_samples", "n_seeds")}
    record.update({
        "head": cfg.generator.head,
        "joint": bool(joint),
        "r2": result["r2"],
        "r2_mse": result["mse"],
        "r2_target_var": result["target_var"],
        "r2_source": "eval",
        "r2_split": "val",
        "r2_n_sequences": int(n_sequences),
        "r2_batch": int(batch),
        "r2_seed": int(seed),
        "r2_corruption": "none",
        "r2_channel_noise": True,
        "r2_targets": target_label(cfg, joint),
    })
    if cfg.generator.head == "flow":
        record["r2_flow_draws"] = int(flow_draws)
        record["r2_prediction"] = f"mean of {int(flow_draws)} flow draws"
    else:
        record["r2_prediction"] = "regression output"
    return record
