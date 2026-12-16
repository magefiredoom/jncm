"""Generator training script (SPEC 5.5 to 5.7, TASKS T3.5).

The tokenizer is frozen: it is loaded from a tokenizer checkpoint, put in eval
mode, and its parameters get no gradients. One training step

1. encodes the token batch with the frozen tokenizer and collects the chain
   codes and the clean targets (SPEC 5.1),
2. corrupts the chain codes once for the whole hierarchy; targets stay clean
   (SPEC 5.4),
3. runs all K levels through the backbone in one packed pass (SPEC 5.2),
4. minimizes the position-weighted sum of the per-level losses (SPEC 5.5).

Periodic diagnostics sample the hierarchy coarse to fine with ``sample_tokens``
(SPEC 5.6), log the unigram entropy of the generated dataset tokens, optionally
compute Gen PPL through a scorer, and write up to 32 decoded samples to
``results/<run_id>/samples/step_<n>.txt`` (SPEC 6.3).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import random
import time
from typing import Any, Callable, Iterable

import torch

from jncm.config import Config, load_config, save_config
from jncm.data import InfiniteBatchIterator
from jncm.eval.genppl import gen_ppl, unigram_entropy
from jncm.generator.backbone import GeneratorBackbone
from jncm.generator.corruption import corrupt_codes
from jncm.generator.heads import LevelHead, build_head, weighted_total
from jncm.generator.sample import sample_tokens
from jncm.tokenizer.trunk import MultiscaleTokenizer
from jncm.train_tokenizer import (
    detect_data_source,
    get_git_sha,
    get_lr,
    setup_data,
)
from jncm.utils import (
    JSONLLogger,
    atomic_torch_save,
    capture_rng_state,
    parameter_counts,
    resolve_device,
    restore_rng_state,
    seed_everything,
    write_done,
)

DecodeFn = Callable[[list[int]], str]


def load_tokenizer(
    ckpt_path: str | Path,
    cfg: Config,
) -> tuple[MultiscaleTokenizer, int]:
    """Load the frozen tokenizer from a tokenizer checkpoint (SPEC 5.1).

    Args:
        ckpt_path: Path to a checkpoint written by ``train_tokenizer``.
        cfg: Config whose ``tokenizer`` section and ``L``/``V`` must match the
            checkpoint.

    Returns:
        ``(tokenizer, tok_positions)`` where the tokenizer is in eval mode with
        ``requires_grad`` off, and ``tok_positions`` is the tokenizer budget
        recorded in the checkpoint (0 if the checkpoint has none).
    """
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint {path} has no 'model_state_dict'")

    saved = checkpoint.get("config") or {}
    if saved:
        if int(saved.get("L", cfg.L)) != cfg.L or int(saved.get("V", cfg.V)) != cfg.V:
            raise ValueError(
                f"tokenizer checkpoint L={saved.get('L')}, V={saved.get('V')} does "
                f"not match config L={cfg.L}, V={cfg.V}"
            )
        saved_tok = saved.get("tokenizer") or {}
        if saved_tok.get("quantizer", cfg.tokenizer.quantizer) != cfg.tokenizer.quantizer:
            raise ValueError(
                "tokenizer checkpoint variant "
                f"{saved_tok.get('quantizer')!r} does not match config "
                f"quantizer {cfg.tokenizer.quantizer!r}"
            )
        if int(saved_tok.get("K", cfg.tokenizer.K)) != cfg.tokenizer.K:
            raise ValueError(
                f"tokenizer checkpoint K={saved_tok.get('K')} does not match "
                f"config K={cfg.tokenizer.K}"
            )

    model = MultiscaleTokenizer(cfg.tokenizer, L=cfg.L, V=cfg.V)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, int(checkpoint.get("tok_positions", 0))


def build_generator(
    cfg: Config,
    tokenizer: MultiscaleTokenizer,
) -> tuple[GeneratorBackbone, LevelHead]:
    """Build the backbone and the configured head for a frozen tokenizer.

    ``ce`` is the discrete (vq) head; ``regress`` and ``flow`` are the
    continuous (noisy) heads (SPEC 5.3).
    """
    if tokenizer.quantizer_type != cfg.tokenizer.quantizer:
        raise ValueError(
            f"tokenizer is {tokenizer.quantizer_type!r} but config says "
            f"{cfg.tokenizer.quantizer!r}"
        )
    if cfg.generator.head == "ce" and cfg.tokenizer.quantizer != "vq":
        raise ValueError("head 'ce' is for the vq variant (SPEC 5.3)")
    if cfg.generator.head in ("regress", "flow") and cfg.tokenizer.quantizer != "noisy":
        raise ValueError(
            f"head {cfg.generator.head!r} is for the noisy variant (SPEC 5.3)"
        )
    backbone = GeneratorBackbone.from_tokenizer(tokenizer, cfg.generator)
    head = build_head(
        cfg.generator,
        H=cfg.generator.H,
        K=tokenizer.K,
        V_k=cfg.tokenizer.V_k,
        d_k=cfg.tokenizer.d_k,
        sigma_k=cfg.tokenizer.sigma_k,
    )
    return backbone, head


def build_optimizer(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    *,
    lr: float,
    weight_decay: float,
    betas: list[float],
) -> torch.optim.AdamW:
    """AdamW with weight decay only on weights (not embeddings, norms, biases)."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "emb" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    groups = [group for group in groups if group["params"]]
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas))


def validate_grad_accum(batch_size: int, grad_accum: int) -> None:
    """Require equal, non-empty micro-batches (T5.5a F13).

    Averaging micro-batch losses equals the full-batch loss only when every
    micro-batch has the same number of sequences.
    """
    if grad_accum < 1:
        raise ValueError(
            f"generator.train.grad_accum must be >= 1, got {grad_accum}"
        )
    if batch_size % grad_accum != 0:
        raise ValueError(
            f"generator.train.batch_size ({batch_size}) must be divisible by "
            f"grad_accum ({grad_accum})"
        )


STREAM_STATE_KEYS = ("data_state", "rng_state", "step_rng")


def require_stream_state(checkpoint: dict[str, Any], path: Path) -> None:
    """Refuse to resume from a checkpoint that cannot continue the streams.

    Checkpoints from before T5.8 lack the data-iterator and RNG state. Resuming
    from one would replay the data and every random draw from step 0, which
    silently changes what a chunked run sees (REVIEW M2), so it raises.

    Raises:
        ValueError: when any of ``STREAM_STATE_KEYS`` is missing.
    """
    missing = [key for key in STREAM_STATE_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(
            f"checkpoint {path} cannot continue the run: it has no "
            f"{', '.join(missing)} (written before T5.8). Resuming would replay "
            "the data and the random draws from step 0; start the run again."
        )


def frozen_codes(
    tokenizer: MultiscaleTokenizer,
    x: torch.Tensor,
    cfg: Config,
    generator: torch.Generator | None = None,
) -> tuple[Any, list[torch.Tensor]]:
    """Frozen tokenizer chain and corrupted conditioning, always in fp32.

    T5.5b F17: the staged trainer runs the rest of the step under bf16 autocast
    on CUDA. The frozen tokenizer must not, or the clean targets and the
    conditioning codes would carry bf16 rounding.

    Args:
        tokenizer: Frozen tokenizer (eval mode, no gradients).
        x: Token ids of shape [B, L].
        cfg: Config with the corruption schedule.
        generator: Optional RNG shared with the rest of the step.

    Returns:
        ``(Encoded, corrupted code list)``.
    """
    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        enc = tokenizer.encode(x, generator=generator)
        # B3a (SPEC 5.4 v1.9): ``uniform`` draws from each level's VQ codebook. A
        # noisy tokenizer has none, so it reaches corrupt_codes and gets its error.
        codebooks = None
        if cfg.generator.corrupt.mode == "uniform" and cfg.tokenizer.quantizer == "vq":
            codebooks = [q.embedding.weight for q in tokenizer.quantizers]
        # B6 (SPEC 5.4 v1.12): ``prior`` adds each level's channel noise. A vq
        # tokenizer has none, so it reaches corrupt_codes and gets its error.
        sigmas = None
        if cfg.generator.corrupt.mode == "prior" and cfg.tokenizer.quantizer == "noisy":
            sigmas = [q.sigma_k for q in tokenizer.quantizers]
        codes = corrupt_codes(
            enc.codes,
            cfg.generator.corrupt,
            generator=generator,
            quantizer=cfg.tokenizer.quantizer,
            codebooks=codebooks,
            sigmas=sigmas,
        )
    return enc, codes


def compute_generator_loss(
    tokenizer: MultiscaleTokenizer,
    backbone: GeneratorBackbone,
    head: LevelHead,
    x: torch.Tensor,
    cfg: Config,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """One SPEC 5.5 loss for a token batch ``x`` of shape [B, L].

    The frozen tokenizer runs under ``no_grad``; its chain codes are corrupted
    once for the whole hierarchy while the targets stay clean; all K levels go
    through the backbone in one packed forward pass. All randomness (channel
    noise, corruption draws, flow-matching draws) consumes the single
    ``generator`` in that order, so a seed reproduces the step.

    Returns:
        (weighted total loss, list of per-level mean losses).
    """
    enc, codes = frozen_codes(tokenizer, x, cfg, generator=generator)
    # input_embed is generator-owned and must train (T5.5a F11); embed_levels
    # keeps only the tokenizer-side pooled reconstructions under no_grad.
    level_inputs = backbone.embed_levels(tokenizer, codes)
    hidden = backbone.forward_levels(level_inputs)
    _, per_level = head.loss(hidden, enc.targets, generator=generator)
    total = weighted_total(per_level, backbone.schedule, cfg.generator.alpha)
    return total, per_level


def diversity_metrics(
    id_lists: list[list[int]],
    max_pairs: int = 1000,
) -> dict[str, float]:
    """Sample diversity metrics (SPEC 6.1) on dataset tokens.

    ``unique_frac`` is the number of distinct token sequences divided by the
    number of samples. ``pairwise_agree`` is the mean fraction of identical
    token positions over up to ``max_pairs`` distinct sample pairs; with fewer
    than two samples there are no pairs and it is 0.

    Args:
        id_lists: ``n_samples`` token-id sequences, each of length L.
        max_pairs: Pair budget; all pairs are used when there are fewer.

    Returns:
        ``{"unique_frac": float, "pairwise_agree": float}``.
    """
    n_samples = len(id_lists)
    if n_samples < 1:
        raise ValueError("id_lists must contain at least one sample")
    unique_frac = len({tuple(ids) for ids in id_lists}) / n_samples
    pairs = [
        (i, j) for i in range(n_samples) for j in range(i + 1, n_samples)
    ]
    if len(pairs) > max_pairs:
        pairs = random.Random(0).sample(pairs, max_pairs)
    agreements: list[float] = []
    for i, j in pairs:
        left, right = id_lists[i], id_lists[j]
        length = min(len(left), len(right))
        if length == 0:
            agreements.append(0.0)
        else:
            same = sum(x == y for x, y in zip(left, right))
            agreements.append(same / length)
    pairwise_agree = sum(agreements) / len(agreements) if agreements else 0.0
    return {
        "unique_frac": float(unique_frac),
        "pairwise_agree": float(pairwise_agree),
    }


def sample_and_score(
    tokenizer: MultiscaleTokenizer,
    backbone: GeneratorBackbone,
    head: LevelHead,
    n_samples: int,
    generator: torch.Generator | None = None,
    decode_fn: DecodeFn | None = None,
    scorer: Any = None,
) -> tuple[torch.Tensor, list[str] | None, dict[str, float]]:
    """Sample ``n_samples`` sequences and score them (SPEC 5.6/6.1).

    The modules are switched to eval mode for sampling and restored to their
    previous train/eval modes afterwards.

    Returns:
        ``(tokens [n_samples, L], texts or None, metrics)`` where metrics has
        ``sample_entropy`` (nats, dataset tokens), ``unique_frac`` and
        ``pairwise_agree`` (SPEC 6.1), and, when both a decoder and a scorer
        are given, ``gen_ppl``.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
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

    id_lists = tokens.tolist()
    metrics: dict[str, float] = {"sample_entropy": unigram_entropy(id_lists)}
    metrics.update(diversity_metrics(id_lists))
    texts = None
    if decode_fn is not None:
        texts = [decode_fn(ids) for ids in id_lists]
        if scorer is not None:
            metrics["gen_ppl"] = gen_ppl(texts, scorer)
    return tokens, texts, metrics


def run_diagnostics(
    tokenizer: MultiscaleTokenizer,
    backbone: GeneratorBackbone,
    head: LevelHead,
    cfg: Config,
    step: int,
    train_loss: float,
    per_level_loss: list[float],
    current_lr: float,
    tok_positions: int,
    gen_positions: int,
    sec_per_step: float,
    train_sec_per_step: float,
    data_source: str = "unknown",
    decode_fn: DecodeFn | None = None,
    scorer: Any = None,
    samples_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Metrics record for one evaluation step (SPEC 6.2 account fields included)."""
    device = tokenizer.tok_emb.weight.device
    sample_generator = torch.Generator(device=device).manual_seed(cfg.seed + step)
    _, texts, sample_metrics = sample_and_score(
        tokenizer,
        backbone,
        head,
        cfg.eval.n_samples,
        generator=sample_generator,
        decode_fn=decode_fn,
        scorer=scorer,
    )
    if texts is not None and samples_dir is not None:
        sample_path = Path(samples_dir) / f"step_{step:06d}.txt"
        sample_path.write_text(
            "\n".join(texts[:32]) + "\n", encoding="utf-8"
        )

    record: dict[str, Any] = {
        "step": step,
        "train_loss": float(train_loss),
        "per_level_loss": [float(value) for value in per_level_loss],
        "lr": float(current_lr),
        "sec_per_step": float(sec_per_step),
        # T5.7 m1: the training step only (no diagnostics, scoring or saves).
        "train_sec_per_step": float(train_sec_per_step),
        "data_source": data_source,
        "tok_positions": int(tok_positions),
        "gen_positions": int(gen_positions),
        "total_positions": int(tok_positions + gen_positions),
    }
    record.update(sample_metrics)
    return record


def milestone_steps(
    max_steps: int, fractions: list[float]
) -> dict[int, float]:
    """Map 1-based completed-step numbers to milestone fractions (T4.2).

    Each fraction becomes ``round(fraction * max_steps)`` clamped to
    ``[1, max_steps]``. When two fractions round to the same step the first
    one keeps it, so the saved file is never overwritten twice per step.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if not fractions:
        raise ValueError("milestones must contain at least one fraction")
    steps: dict[int, float] = {}
    for fraction in fractions:
        value = float(fraction)
        if not 0.0 < value <= 1.0:
            raise ValueError(f"milestone fraction must be in (0, 1], got {fraction}")
        step = min(max_steps, max(1, int(round(value * max_steps))))
        steps.setdefault(step, value)
    return steps


def train(
    cfg: Config,
    tokenizer_ckpt: str | Path,
    max_steps: int | None = None,
    run_id: str | None = None,
    resume_path: str | Path | None = None,
    results_dir: str | Path = "results",
    data_dir: str | Path = "data/tinystories",
    allow_synthetic: bool | None = None,
    decode_fn: DecodeFn | None = None,
    scorer: Any = None,
) -> Path:
    """Train the generator against a frozen tokenizer checkpoint (SPEC 5.5-5.7).

    Returns the run directory under ``results_dir``.
    """
    seed_everything(cfg.seed)
    gen_train = cfg.generator.train
    validate_grad_accum(gen_train.batch_size, gen_train.grad_accum)
    if max_steps is not None:
        gen_train.max_steps = max_steps

    device = resolve_device(cfg.device)

    if run_id is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        run_id = f"gen_{cfg.generator.head}_{ts}"

    run_dir = Path(results_dir) / run_id
    ckpt_dir = run_dir / "ckpt"
    samples_dir = run_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    save_config(cfg, run_dir / "config.yaml")
    (run_dir / "git_sha.txt").write_text(get_git_sha(), encoding="utf-8")
    logger = JSONLLogger(run_dir / "metrics.jsonl")

    # Data (all tokenizer training inputs are reused unchanged).
    data_source = detect_data_source(data_dir)
    train_ds, _ = setup_data(
        cfg, data_dir=data_dir, allow_synthetic=allow_synthetic
    )
    train_loader = InfiniteBatchIterator(
        train_ds, batch_size=gen_train.batch_size, seed=cfg.seed, shuffle=True
    )

    # Frozen tokenizer and generator.
    tokenizer, tok_positions = load_tokenizer(tokenizer_ckpt, cfg)
    tokenizer = tokenizer.to(device)
    backbone, head = build_generator(cfg, tokenizer)
    backbone = backbone.to(device)
    head = head.to(device)
    params = list(backbone.parameters()) + list(head.parameters())
    optimizer = build_optimizer(
        list(backbone.named_parameters()) + list(head.named_parameters()),
        lr=gen_train.lr,
        weight_decay=gen_train.weight_decay,
        betas=gen_train.betas,
    )

    start_step = 0
    if resume_path:
        r_path = Path(resume_path)
        if not r_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {r_path}")
        checkpoint = torch.load(r_path, map_location=device)
        require_stream_state(checkpoint, r_path)
        backbone.load_state_dict(checkpoint["backbone"])
        head.load_state_dict(checkpoint["head"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        train_loader.load_state_dict(checkpoint["data_state"])
        start_step = checkpoint["step"] + 1
        tok_positions = int(checkpoint.get("tok_positions", tok_positions))
        print(f"Resumed from step {start_step}")

    backbone.train()
    head.train()
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    if resume_path:
        # T5.8 M2: continue the random streams, not restart them at the seed.
        rng.set_state(checkpoint["step_rng"].cpu())
        restore_rng_state(checkpoint["rng_state"])
    use_autocast = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_autocast and torch.cuda.is_bf16_supported())
        else torch.float32
    )

    print(
        f"Starting generator run {run_id} (head={cfg.generator.head}, "
        f"quantizer={cfg.tokenizer.quantizer}, corrupt={cfg.generator.corrupt.mode}) "
        f"for {gen_train.max_steps} steps on {device}..."
    )

    milestones = (
        milestone_steps(gen_train.max_steps, gen_train.milestones)
        if gen_train.save_milestones
        else {}
    )
    counts = parameter_counts(tokenizer=tokenizer, backbone=backbone, head=head)
    first_record = True

    recent_loss = 0.0
    recent_per_level = [0.0] * tokenizer.K
    sec_per_step = 0.0
    train_seconds = 0.0
    loop_start = time.time()
    for step in range(start_step, gen_train.max_steps):
        curr_lr = get_lr(
            step,
            warmup_steps=gen_train.warmup_steps,
            max_steps=gen_train.max_steps,
            lr=gen_train.lr,
            min_lr=gen_train.min_lr,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = curr_lr

        step_start = time.perf_counter()
        x_batch = next(train_loader).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        per_level_value = [0.0] * tokenizer.K
        for micro_batch in x_batch.chunk(gen_train.grad_accum):
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_autocast
            ):
                micro_loss, micro_per_level = compute_generator_loss(
                    tokenizer, backbone, head, micro_batch, cfg, generator=rng
                )
            (micro_loss / gen_train.grad_accum).backward()
            loss_value += float(micro_loss.detach()) / gen_train.grad_accum
            for index, value in enumerate(micro_per_level):
                per_level_value[index] += (
                    float(value.detach()) / gen_train.grad_accum
                )
        if gen_train.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, gen_train.grad_clip)
        optimizer.step()
        train_seconds += time.perf_counter() - step_start

        recent_loss = loss_value
        recent_per_level = per_level_value
        gen_positions = (step + 1) * gen_train.batch_size * cfg.L
        sec_per_step = (time.time() - loop_start) / float(step + 1 - start_step)

        is_last = step + 1 == gen_train.max_steps
        if (step + 1) % gen_train.eval_every == 0 or is_last or step == 0:
            metrics = run_diagnostics(
                tokenizer=tokenizer,
                backbone=backbone,
                head=head,
                cfg=cfg,
                step=step + 1,
                train_loss=recent_loss,
                per_level_loss=recent_per_level,
                current_lr=curr_lr,
                tok_positions=tok_positions,
                gen_positions=gen_positions,
                sec_per_step=sec_per_step,
                train_sec_per_step=train_seconds / float(step + 1 - start_step),
                data_source=data_source,
                decode_fn=decode_fn,
                scorer=scorer,
                samples_dir=samples_dir,
            )
            if first_record:
                # T5.5b F15: the first record carries the three arms' sizes.
                metrics.update(counts)
                first_record = False
            logger.log(metrics)
            line = (
                f"Step {step + 1:5d} | Loss: {recent_loss:.4f} | "
                f"gen_pos: {gen_positions} | total_pos: {metrics['total_positions']}"
            )
            if "gen_ppl" in metrics:
                line += f" | Gen PPL: {metrics['gen_ppl']:.2f}"
            print(line)

        milestone = milestones.get(step + 1)
        is_periodic = (step + 1) % gen_train.save_every == 0 or is_last
        if is_periodic or milestone is not None:
            state = {
                "step": step,
                "backbone": backbone.state_dict(),
                "head": head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": asdict(cfg),
                "gen_positions": gen_positions,
                "tok_positions": tok_positions,
                # T5.8 M2: where the data stream and the random streams are, so
                # a resumed chunk continues them (see require_stream_state).
                "data_state": train_loader.state_dict(),
                "rng_state": capture_rng_state(),
                "step_rng": rng.get_state(),
            }
            if milestone is not None:
                # T5.5b F14: milestone files carry no Adam state (about 3x
                # smaller); resume always uses latest.pt, which keeps it.
                milestone_state = {
                    key: value
                    for key, value in state.items()
                    if key != "optimizer_state_dict"
                }
                atomic_torch_save(
                    {**milestone_state, "milestone": milestone},
                    ckpt_dir / f"milestone_{round(milestone * 100):03d}.pt",
                )
            if is_periodic:
                atomic_torch_save(state, ckpt_dir / f"step_{step + 1:06d}.pt")
            # T5.7 B1: every milestone is also a resume point. With only
            # save_every (5,000) a chain chunk shorter than 5,000 steps never
            # wrote latest.pt and restarted from step 0.
            atomic_torch_save(state, ckpt_dir / "latest.pt")

    write_done(run_dir, step=gen_train.max_steps, sec_per_step=sec_per_step)
    print(f"Training completed. Results written to {run_dir}")
    return run_dir


def build_decode_fn(tokenizer_json: str | Path) -> DecodeFn:
    """Decode dataset token ids with the dataset tokenizer (offline)."""
    from tokenizers import Tokenizer

    path = Path(tokenizer_json)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tokenizer not found at {path} (needed to decode samples)"
        )
    tokenizer = Tokenizer.from_file(str(path))
    return lambda ids: tokenizer.decode(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the multiscale generator")
    parser.add_argument("--config", type=str, default="configs/smoke.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="Path to a tokenizer checkpoint (e.g. results/<tok_run>/ckpt/latest.pt)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/tinystories",
        help="Directory with train.bin/val.bin and optional tokenizer.json",
    )
    parser.add_argument(
        "--allow_synthetic",
        action="store_true",
        help="Explicitly allow random synthetic data when real memmaps are missing",
    )
    parser.add_argument(
        "--gen_ppl",
        action="store_true",
        help="Score samples with GPT-2-large (needs models/gpt2-large, offline)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)

    decode_fn: DecodeFn | None = None
    scorer: Any = None
    if args.gen_ppl:
        decode_fn = build_decode_fn(Path(args.data_dir) / "tokenizer.json")
        from jncm.eval import genppl

        device = str(resolve_device(cfg.device))
        gpt2_path = genppl.resolve_gpt2_path(cfg.eval.gpt2_model_path)
        scorer = genppl.GPT2Scorer(model_path=gpt2_path, device=device)

    train(
        cfg=cfg,
        tokenizer_ckpt=args.tokenizer,
        max_steps=args.steps,
        run_id=args.run_id,
        resume_path=args.resume,
        data_dir=args.data_dir,
        allow_synthetic=True if args.allow_synthetic else None,
        decode_fn=decode_fn,
        scorer=scorer,
    )


if __name__ == "__main__":
    main()
