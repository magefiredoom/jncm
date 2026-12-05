# QUESTIONS — jncm

Record of questions, ambiguities, and assumptions. Spec decisions belong to the researcher; do not change anything marked [DECISION].

## Status
SPEC v1.2 resolves the level-schedule tie ambiguity. F1–F10 review fixes are implemented and tested as of 2026-11-06. No test needed a finding-unrelated change (no test was edited to work around a different kwarg name or API).

## Q1 — VQ `Encoded.codes`: indices or straight-through vectors? (resolved)
SPEC 4.1 (v1.1+) says `codes` are "the codes actually used in the residual chain" and explicitly documents vq codes as straight-through code vectors; `targets` are the integer indices. The generator conditions on `targets`.
**Decision:** keep `codes` as straight-through float vectors so decoder CE gradients reach the encoder; keep `targets` as integer indices. `reconstruct(enc.codes)` and `reconstruct(enc.targets)` both reproduce `enc.zhat`; the F7 test uses `targets`, exactly as the generator will.

## Q2 — Rounding ties in the level schedule (resolved)
SPEC v1.2 defines `l_k = 1 + (2*(k-1)*(L-1) + (K-1)) // (2*(K-1))`, i.e. exact half-up integer rounding, not Python's banker's rounding.
**Decision:** implemented the exact integer formula (F10). Tests cover `(4, 3) == [1, 3, 4]` and `(128, 11)[5] == 65`.

## Q3 — Q/K/V projections in the "pre-LN transformer" (resolved)
SPEC 4.1/5.2 say "pre-LN transformer block" and now explicitly require learned q, k, v and output projections (`12d^2 + 13d` parameters). The draft's parameter-free attention was a bug.
**Decision:** keep the standard learned `qkv = Linear(d, 3d)` and `out_proj = Linear(d, d)` (F1). All pre-QKV checkpoints are deleted.

## Q4 — Synthetic data fallback (resolved)
SPEC 3 forbids a silent fallback. `setup_data` now raises `FileNotFoundError` unless real memmaps exist or synthetic data is explicitly allowed; `meta.json` L/V mismatches raise `ValueError`; every metrics record carries `data_source`.
**Decision:** use `allow_synthetic=True` / `--allow_synthetic` only for smoke tests; `smoke.yaml` keeps `train.allow_synthetic_data: true`.

## Q6 — T3.2 head details SPEC 5.3 leaves open (ASSUMPTION, non-blocking)
These are recorded as ASSUMPTIONs in STATE.md; none changes a SPEC decision.
- Flow residual block: SPEC says "3 residual blocks (Linear 512 -> 512, SiLU)". Implemented as `x + SiLU(Linear(x))` (one linear per block, nonlinear, residual). A two-linear bottleneck/pre-LN form is the alternative if the researcher prefers.
- Time embedding: "sinusoidal, 128 dims" without a range. Implemented as 64 log-spaced frequencies from 1 to 1e-4 cycles over `2*pi*t`, t in [0, 1], sin and cos concatenated — the same convention as the backbone positions (5.1).
- Regress `cosine` option: SPEC names the option but not a config key. Added `generator.regress_cosine: false` (false = MSE).
- Loss granularity: each head's `loss` returns per-level means; SPEC 5.5's `sum_k w_k * sum_i loss_{k,i}` is `weighted_total` = `sum_k w_k * l_k * mean_k`, which is exact for per-position losses (`alpha=0` gives the position-weighted mean, `alpha=1` the equal-per-level mean; both tested).
- Overfit acceptance batches use B = 1: at level 1 the input comes from `zhat_0 = 0`, so all rows of a level-1 batch are identical and a per-position head can predict only one level-1 code (likewise the regression floor is the variance of the level-1 targets). A 100% batch fit requires one sequence; that is a property of SPEC 5.1/5.3, not a weakened test.

## Q7 — Sampler module mode and no_grad (ASSUMPTION, non-blocking)
SPEC 5.6 gives the sampling loop but not the module state it runs in. `sample_tokens` leaves train/eval modes untouched (a sampler that flips modes would surprise a training loop) and wraps the loop in `torch.no_grad()`; callers that care about dropout/init-noise semantics must call `.eval()` first. All randomness (head sampling, flow start, channel noise) consumes one explicit `torch.Generator`, per level in order, so `Generator().manual_seed(s)` reproduces a whole sample. Recorded as an ASSUMPTION in STATE.md; SPEC.md not edited.

## Q8 — T3.5 memorization acceptance for `regress` (RESOLVED 2026-11-07)
Decision: do not change SPEC 5.1 or the regress head. A deterministic head at level 1 (one position, zero conditioning) can only emit one code, so the old 8-sequence unconditional acceptance was an invalid test, not a model bug.

T3.5 now accepts: (a) memorization of ONE fixed sequence at >= 0.90 token accuracy; (b) teacher-forced level 1 — supply the true level-1 code and sample levels 2..K from the regress head — reproducing all 8 sequences at >= 0.90. Both arms pass (one sequence: 1000 steps; teacher-forced 8 sequences: 2500 steps). The `xfail` arm is removed, SPEC 5.1 and the regress head are unchanged, and TASKS T3.5 is ticked. SPEC 5.3 documents the unconditional level-1 collapse as expected for this ablation arm.

## Q5 — Remaining F9 minor items (open, non-blocking)
- `GPT2Scorer.score_sample` still scores one text at a time. Batching is deferred to T4.2, as the review recommends.
- Resume restores model and optimizer (including the new decay/no-decay groups) but not the data iterator or RNG. Acceptable for dev; same batch size and seed required for reproducible resume.
- Weight decay now excludes embeddings, LayerNorm parameters and biases. This changes optimizer parameter groups, so pre-F9 checkpoints cannot be resumed (model-only loading still works).
- `git_sha.txt` is suffixed with `-dirty` when the working tree has uncommitted changes.

## Q9 — T4.1 offline variables versus `prep.sbatch` (ASSUMPTION, non-blocking)
TASKS T4.1 asks every Slurm template for the offline environment variables (`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`). `scripts/slurm/prep.sbatch` exists to download `roneneldan/TinyStories` (SPEC 3, AGENTS rule 6: downloads live only in `scripts/prep_*.py`), so setting them would make the job it exists to run fail.
**Assumption:** `tok.sbatch` and `gen.sbatch` (and later `eval.sbatch`) set all three; `prep.sbatch` sets none and documents that it needs Hub access (internet-enabled partition or a login node). Reversible: add the three exports to `prep.sbatch` if the researcher wants prep to fail rather than reach the network.

## Q10 — JEPA E-bar is a full deep copy of the tokenizer (ASSUMPTION, non-blocking)
SPEC 8 says "EMA encoder E-bar (deep copy)". `jncm/jepa/ema.py` copies the whole `MultiscaleTokenizer` — embedding, encoder blocks, all K quantizers and reconstruction operators, and the decoder blocks plus token head — and EMA-updates every parameter. The target chains (`online` and `ema_clean`) use only `encode_trunk` and the quantizers; the decoder copy is never used, but the full copy keeps "deep copy" literal, makes `state_dict` loading symmetric, and costs one extra tokenizer of memory (about the same as the online tokenizer). Reversible: EMA only the encode path if dev-scale memory matters.

## Q11 — VICReg's c-hat_k is the deterministic prediction (ASSUMPTION, non-blocking)
SPEC 8 step 6 applies VICReg "on online c_k and on c-hat_k" but does not define c-hat_k. Implemented as the prediction the head makes for the target, without the channel noise (sampling-time renormalization and noise would make the variance term trivially satisfied):
- `regress`: `c-hat_k` is the raw linear output `heads[k-1](h_k)` — no renorm.
- `flow`: `c-hat_k` is the noiseless Euler integration of the flow ODE, starting from `eps ~ N(0, I)` in [B*l_k, d_k]: `x_0 = eps`, then `x_{i+1} = x_i + (1/flow_steps) * net_k(x_i, t_i, h_k)` for `i = 0..flow_steps-1` with `t_i = i / flow_steps`, and `c-hat_k = x_final` reshaped to [B, l_k, d_k]. The start `eps` comes from the step's single generator (drawn after the flow-matching draws in the loss), so a seed reproduces the term, but the `nets` are called `flow_steps` times per level: a `flow` + VICReg joint step costs more than a Phase-1 flow step.
Recorded as an ASSUMPTION in STATE.md; SPEC.md not edited.

## Q12 — collapse alarm watches the online c_k only (ASSUMPTION, non-blocking)
SPEC 8's diagnostics ask for "min and mean std of c_k and t_k" per level and a collapse alarm "if mean std < 0.1 for 200 consecutive steps" without naming the tensor. `CollapseAlarm` counts consecutive steps with `std_mean(c_k) < 0.1` per level and alarms at 200 (`COLLAPSE_STD`, `COLLAPSE_PATIENCE`); `std_min(c_k)`, `target_std_min(t_k)` and `target_std_mean(t_k)` are logged but never drive the alarm. Rationale: c_k is the representation that must not collapse; t_k is its EMA, and c-hat_k is directly penalised by VICReg, so an early collapsed prediction is expected and should not raise the alarm.

## Q13 — `jepa.enabled` is not consulted (ASSUMPTION, non-blocking)
SPEC does not say how joint mode is selected. `jncm/train_jepa.py` runs joint mode by being invoked; the config flag `jepa.enabled` is never read (it stays `false` in both shipped configs). This keeps the entry point explicit and avoids a second "silently did nothing" path, matching the SPEC 3/4 rule that a misconfiguration must fail loudly. The four SPEC 8 ablation flags (`ema`, `vicreg`, `decoder_through_E`, `head`) and the `target_chain` switch are all consumed and tested. Reversible: require `jepa.enabled = true` in `validate_jepa_config` if the researcher prefers a config-level guard.

## Q14 — JEPA warm start and position accounting (RESOLVED by the researcher 2026-11-19; SPEC v1.6 of 2026-11-20 carries the text below in 6.2 and 8, written by the agent at the researcher's request)
Found in docs/REVIEW_2026-11-19.md (B2): `train_jepa.py` starts E and D from the finished `tok_noisy_10k` (655,360,000 positions) but charged them nothing, so a joint curve would start 655M positions to the left of the staged curves with the same trained tokenizer inside. **Decision (researcher, 2026-11-19): keep the warm start and charge it.** `total_positions = tok_offset + joint_positions` and `total_positions_conservative = tok_offset + 2 * joint_positions`, with `tok_offset` the staged tokenizer's `tok_positions`. A from-scratch JEPA run is an optional ablation only if budget is left. Implemented in T5.9 (the trainer change does not need the SPEC edit, but SPEC must match before the paper cites the numbers).
**Researcher to edit docs/SPEC.md (agents never do):**
- 6.2, replace the sentence "Joint (JEPA) runs train tokenizer and generator in one loop, so each sample is seen once by both objectives: record `joint_positions` = steps x B x L, `total_positions = joint_positions`, and `total_positions_conservative = 2 x joint_positions` (the count comparable to staged runs if both objectives are charged); plot both." with: "Joint (JEPA) runs warm-start E and D from the finished staged noisy tokenizer and then train E, D and G in one loop, so each joint sample is seen once by both objectives: record `joint_positions` = steps x B x L and `tok_offset` = the staged tokenizer's `tok_positions` (655,360,000 for `tok_noisy_10k`), and set `total_positions = tok_offset + joint_positions` and `total_positions_conservative = tok_offset + 2 x joint_positions` (the count comparable to staged runs if both objectives are charged); plot both."
- 8, after "Requires `quantizer: noisy`.": "E and D are initialized from the staged noisy tokenizer checkpoint; the generator and head are trained from scratch; the tokenizer's training positions are charged to the joint run (6.2)."

## Q15 - `swap` corruption versus NCM's uniform codebook replacement (INFO for the researcher, non-blocking)
Found 2026-11-20 while checking the references (paper/references_verified.md). A helper's quote of NCM Sec. 3.4 / App. F.3 says NCM replaces some conditioning codes with entries "sampled uniformly from the same level's codebook" at a linearly decreasing rate, targets clean, selected mean rate 0.50. SPEC 5.4 `swap` replaces the code at (b, i) with the code at a random other (batch, position) of the same level, i.e. a draw from the data distribution of that level, not uniform over the codebook; for vq the two differ whenever code usage is uneven (usage is 73 to 99 percent at levels 2 to 10 and 57 to 79 percent at the two finest, G0a). SPEC calls the corruption a [DECISION] with guessed schedule values, so nothing was changed. If the researcher wants the NCM variant for the vq arm, it is a new `corrupt.mode` (for example `uniform`, vq only) plus a test; the F16 sweep would then compare the two. The noisy variant has no codebook, so `swap` stays its only discrete-style option. Also: the NCM text, as quoted, selects mean rate 0.50 and does not argue that it is best, so SPEC 5.4's "NCM found moderate mean rates best" is stronger than that quote.

## Q16 - Metric packages for XSum and WMT14 (OPEN, blocks T6.5)
ROUGE and BLEU need packages outside the AGENTS.md list (for example `rouge-score` and `sacrebleu`). Options: add them as eval-only dependencies, which the researcher approves under AGENTS rule 7; or write the metrics ourselves, which risks numbers that cannot be compared with published ones. ASSUMPTION until answered: none; T6.5 waits.

## Q17 - Sudoku data source and serialization (OPEN, blocks T6.3)
NCM (helper summary of arXiv 2610.14162 section 4.4) follows S-FLM and FMLM+, with a target of 89 tokens, a prefix of 91 and a vocabulary of 12, and evaluates at 40, 35 and 30 clues. Which dataset, split and token layout? The agent re-reads NCM and the S-FLM and FMLM+ papers before T6.3 and proposes SPEC 11.2 text, but the dataset choice is the researcher's.

## Q18 - LM1B packing (OPEN, blocks T6.4)
"[CLS] separators" (the earlier TASKS M6 line) suggests the MDLM-style setup: sentences tokenized with bert-base-uncased, concatenated with [CLS] between them and cut into blocks of 128. Wrapped (concatenated) or padded per sentence, and which split? NCM's text read so far does not say. ASSUMPTION for planning only: wrapped, the standard LM1B train and test split.

## Q19 - Is T6.1a in paper 1? (OPEN, the researcher's call)
T6.1a is eval-only (about 1 H100-h) and would show whether regress's collapse is a level-1 problem (claim C3). It adds a paragraph or a small table to a 4-page paper. Default: yes, if G1 regress is flagged as SPEC 10.5 describes.

## Q20 - Pack the records of a run that has no DONE yet? (RESOLVED by the researcher 2026-11-26: keep, with the warning; T4.11)
SPEC 7 (v1.7) says a run's small records are copied to the local repository "after a run ends". `scripts/pack_records.sh` also packs a run without `DONE` and prints `absent: DONE (training not finished)`, rather than refusing it. ASSUMPTION (STATE, T4.11): an early copy protects a long chain's records against the scratch purge, and the warning keeps the run's status visible. The cost: a later pack of the same run differs in `metrics.jsonl`, so `unpack_records.py` refuses it until the local copy is moved aside (RUNBOOK 1.3.1). To reverse: make a missing `DONE` exit 2, or allow it only behind a flag. Decision (researcher, 2026-11-26): keep the current behaviour, packing with the warning; nothing changes in the code.

## Q21 - How the eval-time per-level R2 is measured (flow scoring RESOLVED by the researcher 2026-12-05: the mean of 16 draws; the rest ASSUMPTION; TASKS E7b)
SPEC 8 defines `R2_k = 1 - MSE_k / Var(t_k)` as a JEPA training diagnostic; E7b (review 2026-11-26 M3) adds the same statistic at eval time for every regress or flow arm, so Figure B can compare them. SPEC does not say how. ASSUMPTIONs (`jncm/eval/r2.py`, written into every record):
- **Data:** the first 1024 windows of `val.bin` (level 1 has one vector per sequence, so R2_1 rests on 1024 vectors), chunks of 64, one fixed RNG per run (the config seed), separate from the sampling RNG, so Gen PPL is unchanged. The regular eval measures the final milestone only (the one Figure B reads; the eval wall stays sized for sampling); `--r2_only` measures every checkpoint it is given. Figure B refuses arms whose records differ in N, split, corruption, channel noise or (between flow arms) the number of flow draws.
- **Conditioning:** teacher-forced on the tokenizer's chain with the channel noise on (`encode` always transmits it, SPEC 4.3) and without the SPEC 5.4 corruption, the same for every arm. JEPA's training-batch R2 is taken on the corrupted chain against moving targets, so Figure B never draws it next to the eval-time one.
- **Targets:** the frozen tokenizer's clean c_k for staged runs; for JEPA its own t_k as `joint_loss` builds them (the EMA encoder from the checkpoint, the configured `target_chain`).
- **Predictions:** `predicted_codes` (the SPEC 8 diagnostic): regress's raw output, a point prediction; for flow one noiseless Euler draw from a random start, a sample. A perfect flow sampler has MSE about twice the conditional variance, so its R2 sits well below a regression head's and can be negative. Regress and flow are therefore not like-for-like on one axis; staged flow and JEPA flow are. This matters for claim C3 (regress collapsing at level 1, `paper/draft.md` 4.3): the comparison that carries it is regress's level 1 against its own finer levels, not regress against flow.
Reversible: corruption on, more flow draws (their mean, or `r2_flow_draws` > 1), or another N. Each is one argument in `per_level_r2`; the records say which settings made them.
**Evidence (2026-12-03, a pipeline check, not a result):** `run_eval.py --r2_only` on CPU, 64 held-out sequences, on the E1 pilot checkpoints (300 steps staged, 200 JEPA). Level-1 target variance 1.00 (LayerNorm codes) everywhere. Regress: MSE 0.91, R2 0.09 at level 1, rising to 0.38 at level 12. Staged flow: MSE 1.99, R2 -0.99 at levels 1 to 6, rising to -0.35 at level 12. JEPA base (flow): R2 -1.25 at level 1, rising to -0.50. MSE close to twice the variance is what one independent draw from the marginal gives, so the single-draw R2 of a flow arm mostly measures its sampling spread. **Decision for the researcher:** keep the single draw (the SPEC 8 diagnostic as written, comparable with JEPA's training R2 but not with regress); score the mean of n draws (n = 16: for a perfect sampler the extra MSE is Var(t|c)/16, so it approaches regress's quantity, at 16x the flow cost, still small on a GPU); or report flow as `1 - MSE / (2 Var)` (0 for an independent draw, 1 for a perfect one). **Decision (researcher, 2026-12-05): the mean of 16 draws**, for staged flow and JEPA flow alike (`R2_FLOW_DRAWS = 16`, `--r2_flow_draws`; each record carries `r2_flow_draws` and `r2_prediction`). For a perfect sampler the MSE is then about `(1 + 1/16) Var(t|c)` against regress's `Var(t|c)`, so regress and flow can share Figure B's axis with that 6% caveat. The CPU pilot numbers above are single-draw and predate the decision.
