"""Conditioning corruption for generator training (SPEC 5.4, TASKS T3.3).

Corruption is applied once to the whole hierarchy of chain codes before the
backbone runs; the tokenizer targets stay clean (SPEC 5.1 steps 1-2).

Modes (``generator.corrupt.mode``):
- ``none``: identity.
- ``swap``: for level j at rate p_j, replace the code at (b, i) with the code at
  a uniformly random other (batch, position) of the same level. p_j decreases
  linearly from ``p_first`` (level 1) to ``p_last`` (level K).
- ``uniform`` (v1.9, ``vq`` only): for level j at rate p_j (the same schedule
  as ``swap``), replace the code at (b, i) with the codebook entry E_j[u], u
  drawn uniformly from 0..V_k-1; the draw may return the original code.
- ``prior`` (v1.12, ``noisy`` staged runs only; the counterpart of ``uniform``):
  for level j at rate p_j (the same schedule), replace the code at (b, i) with a
  random valid one, LayerNorm(g) + sigma_j * eps', g and eps' fresh N(0, I).
- ``noise``: add N(0, s_j^2) to the chain codes of level j (``noisy`` variant
  only). s_j decreases linearly from ``s_first`` to ``s_last``.

All functions are out-of-place: the input code tensors are never modified.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from jncm.config import CorruptionConfig

MODES: tuple[str, ...] = ("none", "swap", "uniform", "prior", "noise")

# The eps of the channel's power constraint (SPEC 4.3, NoisyChannelQuantizer.norm).
CHANNEL_NORM_EPS = 1e-8


def linear_schedule(K: int, first: float, last: float) -> list[float]:
    """Linear schedule with ``first`` at level 1 and ``last`` at level K.

    Args:
        K: Number of levels (>= 1).
        first: Value at level 1.
        last: Value at level K.

    Returns:
        K floats. For K = 1 the single level is the first level, so ``[first]``.
    """
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    if K == 1:
        return [float(first)]
    step = (float(last) - float(first)) / (K - 1)
    return [float(first) + i * step for i in range(K)]


def _check_lengths(values: Sequence[float], codes: Sequence[torch.Tensor], what: str) -> None:
    """Validate one rate/sigma per code tensor."""
    if len(values) != len(codes):
        raise ValueError(f"got {len(values)} {what} for {len(codes)} levels")
    if not codes:
        raise ValueError("codes must be non-empty")


def _rand(
    n: int,
    generator: torch.Generator | None,
    device: torch.device,
) -> torch.Tensor:
    """Uniform [0, 1) draws of shape [n], reproducible when a generator is given."""
    return torch.rand(n, generator=generator, device=device)


def swap_codes(
    codes: Sequence[torch.Tensor],
    rates: Sequence[float],
    generator: torch.Generator | None = None,
) -> list[torch.Tensor]:
    """Replace each level's codes with codes from other positions of that level.

    For every (batch, position) of level j, with probability p_j the code is
    replaced by the code of a uniformly drawn *other* (batch, position) of the
    same level, taken from the uncorrupted input.

    Args:
        codes: One tensor [B, l_j, ...] per level (indices or code vectors).
        rates: One probability p_j per level, in [0, 1].
        generator: Optional RNG for reproducible draws.

    Returns:
        New tensors with the same shapes and dtypes; a level with fewer than two
        (batch, position) slots has no other position to draw from and is
        returned unchanged.
    """
    _check_lengths(rates, codes, "rates")
    out: list[torch.Tensor] = []
    for level, (code, rate) in enumerate(zip(codes, rates), start=1):
        if not 0.0 <= float(rate) <= 1.0:
            raise ValueError(f"level {level}: swap rate must be in [0, 1], got {rate}")
        if code.dim() < 1:
            raise ValueError(f"level {level}: codes must have at least 1 dim")
        if code.shape[0] < 1:
            raise ValueError(f"level {level}: batch size must be >= 1")
        n = int(code.shape[0])
        if code.dim() >= 2:
            n *= int(code.shape[1])
        if n < 2 or float(rate) == 0.0:
            out.append(code)
            continue

        flat = code.reshape(n, *code.shape[2:])
        device = code.device
        mask = _rand(n, generator, device) < float(rate)
        own = torch.arange(n, device=device)
        # Uniform over the n-1 *other* positions: draw in [0, n-1) and skip self.
        pick = torch.randint(0, n - 1, (n,), generator=generator, device=device)
        pick = pick + (pick >= own).to(pick.dtype)
        replacement = flat[pick]
        mask_shape = (n,) + (1,) * (code.dim() - 2)
        swapped = torch.where(mask.reshape(mask_shape), replacement, flat)
        out.append(swapped.reshape(code.shape))
    return out


def uniform_codes(
    codes: Sequence[torch.Tensor],
    rates: Sequence[float],
    codebooks: Sequence[torch.Tensor],
    generator: torch.Generator | None = None,
) -> list[torch.Tensor]:
    """Replace codes at rate p_j by uniformly drawn codebook entries (SPEC 5.4 v1.9).

    For every (batch, position) of level j, with probability p_j the code
    vector is replaced by E_j[u], u uniform over 0..V_j-1. The draw may return
    the original entry (probability 1/V_j), as in NCM.

    Args:
        codes: One float tensor [B, l_j, d_code] per level (code vectors).
        rates: One probability p_j per level, in [0, 1].
        codebooks: One codebook E_j of shape [V_j, d_code] per level, on the
            codes' device.
        generator: Optional RNG for reproducible draws.

    Returns:
        New tensors with the same shapes and dtypes as ``codes``.
    """
    _check_lengths(rates, codes, "rates")
    if len(codebooks) != len(codes):
        raise ValueError(f"got {len(codebooks)} codebooks for {len(codes)} levels")
    out: list[torch.Tensor] = []
    for level, (code, rate, book) in enumerate(zip(codes, rates, codebooks), start=1):
        if not 0.0 <= float(rate) <= 1.0:
            raise ValueError(f"level {level}: uniform rate must be in [0, 1], got {rate}")
        if not code.is_floating_point() or code.dim() != 3:
            raise ValueError(
                f"level {level}: uniform corruption needs float code vectors "
                f"[B, l, d_code], got dtype {code.dtype} and shape {tuple(code.shape)}"
            )
        if book.dim() != 2 or book.shape[0] < 1:
            raise ValueError(
                f"level {level}: codebook must be [V_k, d_code], got {tuple(book.shape)}"
            )
        if book.shape[1] != code.shape[-1]:
            raise ValueError(
                f"level {level}: codebook width {book.shape[1]} != code width "
                f"{code.shape[-1]}"
            )
        if float(rate) == 0.0:
            out.append(code)
            continue
        n = int(code.shape[0]) * int(code.shape[1])
        flat = code.reshape(n, code.shape[-1])
        device = code.device
        mask = _rand(n, generator, device) < float(rate)
        pick = torch.randint(0, int(book.shape[0]), (n,), generator=generator, device=device)
        replacement = book.to(device=device, dtype=code.dtype)[pick]
        mixed = torch.where(mask.unsqueeze(1), replacement, flat)
        out.append(mixed.reshape(code.shape))
    return out


def prior_codes(
    codes: Sequence[torch.Tensor],
    rates: Sequence[float],
    sigmas: Sequence[float],
    generator: torch.Generator | None = None,
) -> list[torch.Tensor]:
    """Replace codes at rate p_j by random valid channel codes (SPEC 5.4 v1.12).

    For every (batch, position) of level j, with probability p_j the code is
    replaced by ``LayerNorm(g) + sigma_j * eps'``: the power and noise level of
    a real chain code (SPEC 4.3) and no information about the text. The other
    codes keep their own channel noise. Draw order per level: mask, g, eps'.

    Args:
        codes: One float tensor [B, l_j, d_j] per level (noisy chain codes).
        rates: One probability p_j per level, in [0, 1].
        sigmas: The tokenizer's channel noise std sigma_j >= 0 per level.
        generator: Optional RNG for reproducible draws.

    Returns:
        New tensors with the same shapes and dtypes as ``codes``.
    """
    _check_lengths(rates, codes, "rates")
    _check_lengths(sigmas, codes, "sigmas")
    out: list[torch.Tensor] = []
    for level, (code, rate, sigma) in enumerate(zip(codes, rates, sigmas), start=1):
        if not 0.0 <= float(rate) <= 1.0:
            raise ValueError(f"level {level}: prior rate must be in [0, 1], got {rate}")
        if float(sigma) < 0.0:
            raise ValueError(f"level {level}: channel sigma must be >= 0, got {sigma}")
        if not code.is_floating_point() or code.dim() != 3:
            raise ValueError(
                f"level {level}: prior corruption needs float code vectors "
                f"[B, l, d_k], got dtype {code.dtype} and shape {tuple(code.shape)}"
            )
        if float(rate) == 0.0:
            out.append(code)
            continue
        n, width = int(code.shape[0]) * int(code.shape[1]), int(code.shape[-1])
        flat = code.reshape(n, width)
        draw = {"generator": generator, "device": code.device, "dtype": code.dtype}
        mask = _rand(n, generator, code.device) < float(rate)
        clean = F.layer_norm(torch.randn(n, width, **draw), (width,), eps=CHANNEL_NORM_EPS)
        # Drawn at sigma 0 too, so the random stream does not depend on sigma.
        replacement = clean + float(sigma) * torch.randn(n, width, **draw)
        mixed = torch.where(mask.unsqueeze(1), replacement, flat)
        out.append(mixed.reshape(code.shape))
    return out


def add_code_noise(
    codes: Sequence[torch.Tensor],
    sigmas: Sequence[float],
    generator: torch.Generator | None = None,
) -> list[torch.Tensor]:
    """Add N(0, s_j^2) to each level's chain codes (SPEC 5.4, ``noisy`` only).

    Args:
        codes: One float tensor [B, l_j, d_k] per level.
        sigmas: One noise std s_j >= 0 per level (linear from s_first to s_last).
        generator: Optional RNG for reproducible draws.

    Returns:
        New float tensors with the same shapes and dtypes.
    """
    _check_lengths(sigmas, codes, "sigmas")
    out: list[torch.Tensor] = []
    for level, (code, sigma) in enumerate(zip(codes, sigmas), start=1):
        if float(sigma) < 0.0:
            raise ValueError(f"level {level}: noise std must be >= 0, got {sigma}")
        if not code.is_floating_point():
            raise ValueError(
                f"level {level}: noise corruption needs float chain codes, "
                f"got dtype {code.dtype}"
            )
        if float(sigma) == 0.0:
            out.append(code)
            continue
        noise = torch.randn(
            code.shape,
            generator=generator,
            device=code.device,
            dtype=code.dtype,
        )
        out.append(code + float(sigma) * noise)
    return out


def corrupt_codes(
    codes: Sequence[torch.Tensor],
    cfg: CorruptionConfig,
    generator: torch.Generator | None = None,
    quantizer: str | None = None,
    codebooks: Sequence[torch.Tensor] | None = None,
    sigmas: Sequence[float] | None = None,
) -> list[torch.Tensor]:
    """Apply the configured corruption to the whole hierarchy (SPEC 5.4).

    Args:
        codes: Chain codes, one tensor [B, l_j, ...] per level.
        cfg: ``generator.corrupt`` config (mode and schedule endpoints).
        generator: Optional RNG for reproducible draws.
        quantizer: Tokenizer variant; ``noise`` and ``prior`` require ``"noisy"``
            and ``uniform`` requires ``"vq"``.
        codebooks: One codebook [V_k, d_code] per level, needed by ``uniform``.
        sigmas: The tokenizer's channel noise sigma_k per level, needed by
            ``prior``. Only the staged trainer passes it.

    Returns:
        One corrupted tensor per level, shapes unchanged. ``mode="none"``
        returns the input tensors unchanged.
    """
    if not codes:
        raise ValueError("codes must be non-empty")
    if cfg.mode == "none":
        return list(codes)
    if cfg.mode == "swap":
        rates = linear_schedule(len(codes), cfg.p_first, cfg.p_last)
        return swap_codes(codes, rates, generator=generator)
    if cfg.mode == "uniform":
        if quantizer != "vq":
            raise ValueError(
                "corrupt.mode='uniform' is for the vq variant only "
                f"(SPEC 5.4), got quantizer={quantizer!r}"
            )
        if codebooks is None:
            raise ValueError("corrupt.mode='uniform' needs the tokenizer's codebooks")
        rates = linear_schedule(len(codes), cfg.p_first, cfg.p_last)
        return uniform_codes(codes, rates, codebooks, generator=generator)
    if cfg.mode == "prior":
        if quantizer != "noisy":
            raise ValueError(
                "corrupt.mode='prior' is for the noisy variant only "
                f"(SPEC 5.4), got quantizer={quantizer!r}"
            )
        if sigmas is None:
            raise ValueError(
                "corrupt.mode='prior' needs the tokenizer's channel noise sigma_k, "
                "which only the staged trainer passes (SPEC 5.4: rejected in joint mode)"
            )
        rates = linear_schedule(len(codes), cfg.p_first, cfg.p_last)
        return prior_codes(codes, rates, sigmas, generator=generator)
    if cfg.mode == "noise":
        if quantizer != "noisy":
            raise ValueError(
                "corrupt.mode='noise' is for the noisy variant only "
                f"(SPEC 5.4), got quantizer={quantizer!r}"
            )
        sigmas = linear_schedule(len(codes), cfg.s_first, cfg.s_last)
        return add_code_noise(codes, sigmas, generator=generator)
    raise ValueError(f"Unknown corrupt.mode: {cfg.mode!r} (expected one of {MODES})")
