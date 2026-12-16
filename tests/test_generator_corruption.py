"""Tests for conditioning corruption (SPEC 5.4, TASKS T3.3).

Acceptance:
- empirical swap rate matches p_j within 0.03;
- targets are untouched;
- ``none`` is the identity.

B3a (SPEC 5.4 v1.9): ``uniform`` replaces a chain code at rate p_j by a codebook
entry E_j[u], u uniform over 0..V_k-1 (may equal the original), vq only.

B6 (SPEC 5.4 v1.12): ``prior`` replaces a chain code at rate p_j by a random valid
one, LayerNorm(g) + sigma_j * eps', noisy staged runs only.
"""

import pytest
import torch

import jncm.generator as jg
from jncm.config import CorruptionConfig, TokenizerConfig
from jncm.generator import (
    MODES,
    GeneratorBackbone,
    add_code_noise,
    corrupt_codes,
    linear_schedule,
    swap_codes,
    uniform_codes,
)
from jncm.config import GeneratorConfig
from jncm.levels import get_level_schedule
from jncm.tokenizer import MultiscaleTokenizer
from jncm.tokenizer.noisy import NoisyChannelQuantizer
from jncm.utils import seed_everything

L = 32
V = 64
K = 4
SCHEDULE = get_level_schedule(L, K)  # [1, 11, 22, 32]


def _synthetic_codes(
    batch: int = 8, width: int = 8, seed: int = 0, dtype: torch.dtype = torch.float32
) -> list[torch.Tensor]:
    """Distinct random chain codes [B, l_k, width], one per level."""
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.randn(batch, length, width, generator=gen).to(dtype)
        for length in SCHEDULE
    ]


def _changed_fraction(before: torch.Tensor, after: torch.Tensor) -> float:
    """Fraction of (batch, position) slots whose code tensor changed."""
    assert before.shape == after.shape
    changed = (before.reshape(before.shape[0], before.shape[1], -1) != after.reshape(
        after.shape[0], after.shape[1], -1
    )).any(dim=-1)
    return float(changed.float().mean())


def test_linear_schedule_endpoints_and_monotone() -> None:
    rates = linear_schedule(K, 0.8, 0.2)
    assert len(rates) == K
    assert rates[0] == pytest.approx(0.8)
    assert rates[-1] == pytest.approx(0.2)
    assert rates == pytest.approx([0.8, 0.6, 0.4, 0.2])
    assert all(a > b for a, b in zip(rates, rates[1:]))
    assert linear_schedule(1, 0.8, 0.2) == pytest.approx([0.8])
    with pytest.raises(ValueError):
        linear_schedule(0, 0.8, 0.2)


def test_none_is_identity() -> None:
    # Acceptance: mode "none" returns the codes unchanged.
    codes = _synthetic_codes(batch=4)
    cfg = CorruptionConfig(mode="none")
    out = corrupt_codes(codes, cfg, generator=torch.Generator().manual_seed(0))
    assert len(out) == len(codes)
    for got, want in zip(out, codes):
        assert got is want
        assert torch.equal(got, want)


def test_swap_rate_matches_schedule() -> None:
    # Acceptance: empirical swap rate matches p_j within 0.03 at every level.
    batch = 1024  # level 1 has l_1 = 1, so 1024 slots is the tightest estimate
    codes = _synthetic_codes(batch=batch, width=4, seed=3)
    cfg = CorruptionConfig(mode="swap", p_first=0.8, p_last=0.2)
    rates = linear_schedule(K, cfg.p_first, cfg.p_last)
    out = corrupt_codes(codes, cfg, generator=torch.Generator().manual_seed(11))

    for level, (before, after, rate) in enumerate(zip(codes, out, rates), start=1):
        assert after.shape == before.shape
        observed = _changed_fraction(before, after)
        assert abs(observed - rate) < 0.03, (
            f"level {level}: swap rate {observed:.3f} vs p_j={rate:.3f}"
        )

    # A single batch/position slot cannot be swapped with "another" position.
    single = swap_codes([torch.randn(1, 1, 4)], [0.8], generator=torch.Generator().manual_seed(1))
    assert single[0].shape == (1, 1, 4)


def test_swap_uses_other_positions_of_the_same_level() -> None:
    # Every swapped code is another position's code from its own level.
    batch = 16
    width = 3
    codes = _synthetic_codes(batch=batch, width=width, seed=5)
    rates = [1.0] * K
    out = swap_codes(codes, rates, generator=torch.Generator().manual_seed(2))

    for level, (before, after, length) in enumerate(zip(codes, out, SCHEDULE), start=1):
        pool = {tuple(row) for row in before.reshape(-1, width).tolist()}
        for row in after.reshape(-1, width).tolist():
            assert tuple(row) in pool, f"level {level}: swapped in a foreign code"
        # Distinct random codes: a swap never leaves the position untouched.
        if batch * length > 1:
            assert _changed_fraction(before, after) == pytest.approx(1.0)


def test_swap_is_seeded_and_out_of_place() -> None:
    codes = _synthetic_codes(batch=8, seed=7)
    snapshot = [c.clone() for c in codes]
    cfg = CorruptionConfig(mode="swap")

    a = corrupt_codes(codes, cfg, generator=torch.Generator().manual_seed(4))
    b = corrupt_codes(codes, cfg, generator=torch.Generator().manual_seed(4))
    c = corrupt_codes(codes, cfg, generator=torch.Generator().manual_seed(5))

    for level, (x, y) in enumerate(zip(a, b), start=1):
        assert torch.equal(x, y), f"level {level} is not reproducible"
    assert any(not torch.equal(x, y) for x, y in zip(a, c))
    for before, after in zip(codes, snapshot):
        assert torch.equal(before, after), "corruption modified its input"


def test_swap_leaves_targets_untouched_through_tokenizer() -> None:
    # Acceptance: the tokenizer targets (and the encoder codes) stay clean.
    seed_everything(0)
    tok = MultiscaleTokenizer(
        TokenizerConfig(d=64, K=K, quantizer="vq", V_k=64, d_code=16, d_k=8),
        L=L,
        V=V,
    )
    tok.eval()
    backbone = GeneratorBackbone.from_tokenizer(
        tok, GeneratorConfig(H=32, n_layers=1, n_heads=2, dropout=0.0)
    )
    backbone.eval()

    x = torch.randint(0, V, (4, L), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        enc = tok.encode(x)
        reference = list(enc.codes)
        targets_before = [t.clone() for t in enc.targets]
        clean_hidden = backbone.forward_codes(tok, enc.codes)

        corrupted = corrupt_codes(
            enc.codes,
            CorruptionConfig(mode="swap", p_first=1.0, p_last=1.0),
            generator=torch.Generator().manual_seed(3),
        )
        dirty_hidden = backbone.forward_codes(tok, corrupted)

    for level, (before, after) in enumerate(zip(enc.targets, targets_before), start=1):
        assert torch.equal(before, after), f"level {level} targets changed"
        assert before.dtype in (torch.long, torch.int64)
    for level, (before, after) in enumerate(zip(enc.codes, reference), start=1):
        assert torch.equal(before, after), f"level {level} encoder codes changed"
    # Corruption is applied to the conditioning, so level outputs do change.
    assert any(not torch.equal(a, b) for a, b in zip(clean_hidden, dirty_hidden))


def test_noise_mode_matches_sigma_schedule() -> None:
    codes = [torch.zeros(512, length, 8) for length in SCHEDULE]
    cfg = CorruptionConfig(mode="noise", s_first=0.5, s_last=0.1)
    sigmas = linear_schedule(K, cfg.s_first, cfg.s_last)
    out = corrupt_codes(
        codes,
        cfg,
        generator=torch.Generator().manual_seed(6),
        quantizer="noisy",
    )

    for level, (after, sigma) in enumerate(zip(out, sigmas), start=1):
        assert after.shape == (512, SCHEDULE[level - 1], 8)
        assert torch.isfinite(after).all()
        observed_std = float(after.std())
        observed_mean = float(after.mean())
        assert abs(observed_std - sigma) < 0.02, (
            f"level {level}: noise std {observed_std:.3f} vs s_j={sigma:.3f}"
        )
        assert abs(observed_mean) < 0.02, f"level {level}: noise mean {observed_mean:.3f}"


def test_noise_requires_noisy_variant() -> None:
    codes = _synthetic_codes(batch=4)
    cfg = CorruptionConfig(mode="noise")
    with pytest.raises(ValueError):
        corrupt_codes(codes, cfg, quantizer="vq")
    with pytest.raises(ValueError):
        corrupt_codes(codes, cfg)
    with pytest.raises(ValueError):
        add_code_noise([torch.zeros(2, 3, dtype=torch.long)], [0.5])


def test_invalid_arguments_raise() -> None:
    codes = _synthetic_codes(batch=4)
    with pytest.raises(ValueError):
        corrupt_codes(codes, CorruptionConfig(mode="nope"))
    with pytest.raises(ValueError):
        swap_codes(codes, [0.5])  # wrong number of rates
    with pytest.raises(ValueError):
        swap_codes(codes, [1.5, 0.5, 0.5, 0.5])
    with pytest.raises(ValueError):
        add_code_noise(codes, [0.5, 0.5, -0.1, 0.5])


def _codebooks(V_k: int = V, width: int = 4, seed: int = 0) -> list[torch.Tensor]:
    """One random codebook [V_k, width] per level (distinct rows almost surely)."""
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(V_k, width, generator=gen) for _ in SCHEDULE]


def _rows_in(rows: torch.Tensor, book: torch.Tensor) -> torch.Tensor:
    """For each row of ``rows`` [n, w], the index of the equal row of ``book`` [V, w], or -1."""
    eq = (rows.unsqueeze(1) == book.unsqueeze(0)).all(dim=-1)  # [n, V]
    hit = eq.any(dim=1)
    return torch.where(hit, eq.float().argmax(dim=1), torch.full_like(hit, -1, dtype=torch.long))


def test_uniform_is_a_mode() -> None:
    assert "uniform" in MODES
    books = _codebooks()
    codes = [book[torch.zeros(2, length, dtype=torch.long)] for book, length in zip(books, SCHEDULE)]
    out = corrupt_codes(
        codes,
        CorruptionConfig(mode="uniform"),
        generator=torch.Generator().manual_seed(0),
        quantizer="vq",
        codebooks=books,
    )
    assert [o.shape for o in out] == [c.shape for c in codes]


def test_uniform_rate_matches_schedule() -> None:
    # A slot changes when it is picked (p_j) and the draw is not its own entry (1 - 1/V).
    batch = 1024
    books = _codebooks(V_k=V, width=4, seed=1)
    gen = torch.Generator().manual_seed(2)
    codes = [
        book[torch.randint(0, V, (batch, length), generator=gen)]
        for book, length in zip(books, SCHEDULE)
    ]
    cfg = CorruptionConfig(mode="uniform", p_first=0.8, p_last=0.2)
    rates = linear_schedule(K, cfg.p_first, cfg.p_last)
    out = corrupt_codes(
        codes, cfg, generator=torch.Generator().manual_seed(3), quantizer="vq", codebooks=books
    )
    for level, (before, after, rate) in enumerate(zip(codes, out, rates), start=1):
        assert after.shape == before.shape
        expected = rate * (1.0 - 1.0 / V)
        observed = _changed_fraction(before, after)
        assert abs(observed - expected) < 0.03, (
            f"level {level}: uniform change rate {observed:.3f} vs {expected:.3f}"
        )


def test_uniform_draws_are_codebook_rows_with_uniform_frequency() -> None:
    V_small = 8
    width = 4
    batch = 2048
    books = _codebooks(V_k=V_small, width=width, seed=4)
    # Off-codebook inputs: at rate 1 every output must still be a codebook row.
    codes = _synthetic_codes(batch=batch, width=width, seed=5)
    out = uniform_codes(codes, [1.0] * K, books, generator=torch.Generator().manual_seed(6))
    for level, (after, book) in enumerate(zip(out, books), start=1):
        idx = _rows_in(after.reshape(-1, width), book)
        assert bool((idx >= 0).all()), f"level {level}: a draw is not a codebook row"
        freq = torch.bincount(idx, minlength=V_small).float() / idx.numel()
        assert torch.all((freq - 1.0 / V_small).abs() < 0.05), (
            f"level {level}: entry frequencies {freq.tolist()}"
        )


def test_uniform_is_seeded_and_out_of_place() -> None:
    books = _codebooks(width=8, seed=7)
    codes = _synthetic_codes(batch=8, width=8, seed=8)
    snapshot = [c.clone() for c in codes]
    books_snapshot = [b.clone() for b in books]
    cfg = CorruptionConfig(mode="uniform")

    def run(seed: int) -> list[torch.Tensor]:
        return corrupt_codes(
            codes, cfg, generator=torch.Generator().manual_seed(seed), quantizer="vq", codebooks=books
        )

    a, b, c = run(4), run(4), run(5)
    for level, (x, y) in enumerate(zip(a, b), start=1):
        assert torch.equal(x, y), f"level {level} is not reproducible"
    assert any(not torch.equal(x, y) for x, y in zip(a, c))
    for before, after in zip(codes, snapshot):
        assert torch.equal(before, after), "corruption modified its input"
    for before, after in zip(books, books_snapshot):
        assert torch.equal(before, after), "corruption modified a codebook"


def test_uniform_invalid_arguments_raise() -> None:
    books = _codebooks(width=8)
    codes = _synthetic_codes(batch=4, width=8)
    cfg = CorruptionConfig(mode="uniform")
    with pytest.raises(ValueError, match="5.4"):
        corrupt_codes(codes, cfg, quantizer="noisy", codebooks=books)
    with pytest.raises(ValueError, match="5.4"):
        corrupt_codes(codes, cfg, codebooks=books)  # quantizer not given
    with pytest.raises(ValueError, match="codebook"):
        corrupt_codes(codes, cfg, quantizer="vq")  # codebooks missing
    with pytest.raises(ValueError):
        uniform_codes(codes, [0.5] * K, _codebooks(width=5))  # width mismatch
    with pytest.raises(ValueError):
        uniform_codes(codes, [0.5] * K, books[:-1])  # one codebook short
    with pytest.raises(ValueError):
        uniform_codes(codes, [0.5] * K, [b[0] for b in books])  # 1-D codebooks
    with pytest.raises(ValueError):
        uniform_codes(codes, [0.5, 0.5, 1.5, 0.5], books)  # rate outside [0, 1]
    with pytest.raises(ValueError):
        uniform_codes(codes, [0.5] * (K - 1), books)  # one rate short
    index_codes = [torch.zeros(4, length, dtype=torch.long) for length in SCHEDULE]
    with pytest.raises(ValueError):
        uniform_codes(index_codes, [0.5] * K, books)  # indices, not vectors


def test_uniform_through_tokenizer_draws_its_codebooks_and_keeps_targets() -> None:
    seed_everything(0)
    tok = MultiscaleTokenizer(
        TokenizerConfig(d=64, K=K, quantizer="vq", V_k=64, d_code=16, d_k=8),
        L=L,
        V=V,
    )
    tok.eval()
    backbone = GeneratorBackbone.from_tokenizer(
        tok, GeneratorConfig(H=32, n_layers=1, n_heads=2, dropout=0.0)
    )
    backbone.eval()
    books = [q.embedding.weight for q in tok.quantizers]

    x = torch.randint(0, V, (4, L), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        enc = tok.encode(x)
        reference = [c.clone() for c in enc.codes]
        targets_before = [t.clone() for t in enc.targets]
        clean_hidden = backbone.forward_codes(tok, enc.codes)
        corrupted = corrupt_codes(
            enc.codes,
            CorruptionConfig(mode="uniform", p_first=1.0, p_last=1.0),
            generator=torch.Generator().manual_seed(3),
            quantizer="vq",
            codebooks=books,
        )
        dirty_hidden = backbone.forward_codes(tok, corrupted)

    for level, (after, book) in enumerate(zip(corrupted, books), start=1):
        idx = _rows_in(after.reshape(-1, book.shape[1]), book)
        assert bool((idx >= 0).all()), f"level {level}: not a row of the tokenizer codebook"
    for level, (now, before) in enumerate(zip(enc.targets, targets_before), start=1):
        assert torch.equal(now, before), f"level {level} targets changed"
    for level, (now, before) in enumerate(zip(enc.codes, reference), start=1):
        assert torch.equal(now, before), f"level {level} encoder codes changed"
    assert any(not torch.equal(a, b) for a, b in zip(clean_hidden, dirty_hidden))


def _prior_cfg(rate: float | None = None) -> CorruptionConfig:
    """``prior`` at swap's default rates, or at one rate for every level."""
    if rate is None:
        return CorruptionConfig(mode="prior", p_first=0.8, p_last=0.2)
    return CorruptionConfig(mode="prior", p_first=rate, p_last=rate)


def test_prior_is_a_mode() -> None:
    assert "prior" in MODES
    codes = _synthetic_codes(batch=4)
    out = corrupt_codes(
        codes,
        _prior_cfg(),
        generator=torch.Generator().manual_seed(0),
        quantizer="noisy",
        sigmas=[0.4] * K,
    )
    for before, after in zip(codes, out):
        assert after.shape == before.shape
        assert after.dtype == before.dtype
        assert torch.isfinite(after).all()


def test_prior_rate_matches_schedule_and_rate_zero_is_identity() -> None:
    codes = _synthetic_codes(batch=1024, seed=3)
    rates = linear_schedule(K, 0.8, 0.2)
    out = corrupt_codes(
        codes,
        _prior_cfg(),
        generator=torch.Generator().manual_seed(11),
        quantizer="noisy",
        sigmas=[0.4] * K,
    )
    for level, (before, after, rate) in enumerate(zip(codes, out, rates), start=1):
        observed = _changed_fraction(before, after)
        assert abs(observed - rate) < 0.03, (
            f"level {level}: prior rate {observed:.3f} vs p_j={rate:.3f}"
        )

    untouched = jg.prior_codes(
        codes, [0.0] * K, [0.4] * K, generator=torch.Generator().manual_seed(1)
    )
    for before, after in zip(codes, untouched):
        assert torch.equal(before, after)


def test_prior_without_noise_is_the_channel_layernorm_of_a_gaussian() -> None:
    """Zero mean and unit power per row, drawn mask, then g, then eps' per level."""
    width = 8
    codes = _synthetic_codes(batch=64, width=width, seed=2)
    out = jg.prior_codes(
        codes, [1.0] * K, [0.0] * K, generator=torch.Generator().manual_seed(9)
    )
    norm = NoisyChannelQuantizer(d_in=4, d_k=width).norm
    replay = torch.Generator().manual_seed(9)
    for level, (code, after) in enumerate(zip(codes, out), start=1):
        rows = after.reshape(-1, width)
        assert float(rows.mean(dim=1).abs().max()) < 1e-4, f"level {level}: mean"
        power = rows.pow(2).mean(dim=1)
        assert float((power - 1.0).abs().max()) < 1e-4, f"level {level}: power"

        n = code.shape[0] * code.shape[1]
        torch.rand(n, generator=replay)  # the mask
        g = torch.randn(n, width, generator=replay)
        torch.randn(n, width, generator=replay)  # eps', drawn at sigma 0 too
        assert torch.equal(rows, norm(g)), f"level {level}: not LayerNorm(g)"


def test_prior_adds_the_channel_noise_and_keeps_the_other_codes() -> None:
    codes = _synthetic_codes(batch=512, seed=4)
    rates = linear_schedule(K, 0.8, 0.2)
    sigmas = [0.4, 0.4, 0.2, 0.6]
    clean = jg.prior_codes(
        codes, rates, [0.0] * K, generator=torch.Generator().manual_seed(6)
    )
    noisy = jg.prior_codes(
        codes, rates, sigmas, generator=torch.Generator().manual_seed(6)
    )
    for level, (before, a, b, sigma) in enumerate(
        zip(codes, clean, noisy, sigmas), start=1
    ):
        replaced = (a != before).any(dim=-1)
        assert 0 < int(replaced.sum()) < replaced.numel()
        assert torch.equal(b[~replaced], before[~replaced]), f"level {level}: kept code changed"
        observed = float((b - a)[replaced].std())
        assert abs(observed - sigma) < 0.02, (
            f"level {level}: channel noise std {observed:.3f} vs sigma_j={sigma}"
        )


def test_prior_replacement_does_not_depend_on_the_input() -> None:
    first = jg.prior_codes(
        _synthetic_codes(seed=0), [1.0] * K, [0.4] * K,
        generator=torch.Generator().manual_seed(5),
    )
    second = jg.prior_codes(
        _synthetic_codes(seed=1), [1.0] * K, [0.4] * K,
        generator=torch.Generator().manual_seed(5),
    )
    for level, (a, b) in enumerate(zip(first, second), start=1):
        assert torch.equal(a, b), f"level {level}: the replacement depends on the code"


def test_prior_is_seeded_and_out_of_place() -> None:
    codes = _synthetic_codes(batch=8, seed=7)
    snapshot = [c.clone() for c in codes]

    def run(seed: int) -> list[torch.Tensor]:
        return corrupt_codes(
            codes,
            _prior_cfg(),
            generator=torch.Generator().manual_seed(seed),
            quantizer="noisy",
            sigmas=[0.4] * K,
        )

    a, b, c = run(4), run(4), run(5)
    for level, (x, y) in enumerate(zip(a, b), start=1):
        assert torch.equal(x, y), f"level {level} is not reproducible"
    assert any(not torch.equal(x, y) for x, y in zip(a, c))
    for now, before in zip(codes, snapshot):
        assert torch.equal(now, before), "corruption modified its input"


def test_prior_invalid_arguments_raise() -> None:
    codes = _synthetic_codes(batch=4)
    sigmas = [0.4] * K
    with pytest.raises(ValueError, match="5.4"):
        corrupt_codes(codes, _prior_cfg(), quantizer="vq", sigmas=sigmas)
    with pytest.raises(ValueError, match="5.4"):
        corrupt_codes(codes, _prior_cfg(), sigmas=sigmas)  # quantizer not given
    with pytest.raises(ValueError, match="5.4"):
        corrupt_codes(codes, _prior_cfg(), quantizer="noisy")  # sigmas missing
    with pytest.raises(ValueError, match="rate"):
        jg.prior_codes(codes, [0.5, 0.5, 1.5, 0.5], sigmas)
    with pytest.raises(ValueError, match="sigma"):
        jg.prior_codes(codes, [0.5] * K, [0.4, 0.4, -0.1, 0.4])
    with pytest.raises(ValueError, match="sigmas"):
        jg.prior_codes(codes, [0.5] * K, sigmas[:-1])
    with pytest.raises(ValueError, match="rates"):
        jg.prior_codes(codes, [0.5] * (K - 1), sigmas)
    index_codes = [torch.zeros(4, length, dtype=torch.long) for length in SCHEDULE]
    with pytest.raises(ValueError, match="float"):
        jg.prior_codes(index_codes, [0.5] * K, sigmas)
