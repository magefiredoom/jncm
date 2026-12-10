# Draft SPEC v1.9: G0 diagnosis probes (TASKS E11, QUESTIONS Q22 option B)

Drafted 2026-12-09 by the planning session after the researcher chose option B ("B: diagnose first"). **APPLIED to `docs/SPEC.md` as drafted on 2026-12-09 at the researcher's "Apply as drafted"** (version note dated 2026-12-09). SPEC.md is now the text to follow; this file is the record of the draft. This draft covers the first wave only. Probes for the tied head, RoPE with QK norm and NCM's level-input blend (Q22 items 3 to 9) get their own SPEC text after E11 B1 has checked those items in NCM's code.

## 1. Version note (top of SPEC, after v1.8)

> **v1.9 changes** (2026-12-xx; drafted by the agent at the researcher's request, QUESTIONS Q22 option B): G0 diagnosis probes (10.8); corruption mode `uniform` (5.4); one probe tokenizer outside the 10.1 retrain rule (10.1). No change to any default, gate, or the main runs.

## 2. Section 5.4, conditioning corruption

Replace the first line, `corrupt.mode` is one of `none | swap | noise`, with:

> `corrupt.mode` is one of `none | swap | uniform | noise`.

Add after the `swap` bullet:

> - `uniform` (v1.9, vq only; NCM Sec. 3.4 and App. F.3): for level j with rate p_j (the same `p_first` to `p_last` schedule as `swap`), replace the code at (b, i) with the codebook entry E_j[u], u drawn uniformly from 0 to V_k - 1. The draw may return the original code (probability 1/V_k). The input path then treats E_j[u] exactly as it treats a clean code. Targets stay clean. Rejected for the noisy variant, which has no codebook. The default stays `swap`.

## 3. Section 10.1, runs and sizes

Add after the tokenizer bullet:

> - Probe tokenizer (v1.9, 10.8 only): `tok_vq_40k`, the vq tokenizer of the dev configuration trained for 40,000 steps at batch 512 (2,621,440,000 positions; NCM's TinyStories tokenizer had about 15.7B), otherwise unchanged. It may run as a single job of at most 24 hours without the tokenizer trainer's resume state (TASKS E8); a job that dies restarts from step 0. G0a's accuracy bar applies (`acc_full` >= 0.999). It does not replace `tok_vq_10k` unless the researcher adopts it (option C of Q22).

## 4. New section 10.8, after 10.7

> ### 10.8 G0 diagnosis probes (v1.9)
>
> Purpose: find why G0's final Gen PPL (41.83, 3.87x the data row) is about twice NCM's at the same generator budget (App. F.2.3: 18.9 to 19.0, 1.96x its data row). Diagnostic runs; they are not Table 1 rows, and the paper may mention them only in an appendix.
>
> - A probe is `gen_vq_ce_dev` with exactly one change, seed 42, run id `probe_g0_<change>`.
> - It keeps the 10,000-step schedule (`STEPS` unset, so warmup and the cosine decay are G0's). Its wall stops it after `milestone_020` (step 2000) is written. A `STEPS=2000` run would anneal its learning rate by step 2000 and is not a valid probe.
> - Evaluation: `milestone_020` with 256 samples x 5 seeds (6.1). The control is G0's own `milestone_020`: same seed, same schedule, and the same batches (the data stream keeps its own state, apart from the step RNG that the encoding and the corruption draw from).
> - First wave, in this order: (a) `corrupt.mode: uniform` (5.4); (b) `tok_vq_40k` as the tokenizer (10.1), no generator change.
> - Reading: a probe helps when its `milestone_020` Gen PPL is at least 15% below G0's, with H >= 3.8 and `pairwise_agree` <= 0.5. Between 5% and 15% it is inconclusive and may be resumed to `milestone_040` and read again against G0's, since a 2,000-step effect can understate the 10,000-step one. Below 5% it does not help. The sampling std of a merged eval is about 2% (G0's final: 0.72 on 41.83), so 15% is well clear of sampling noise; it says nothing about training-seed noise. **[PROPOSED thresholds, the researcher's choice]**
> - A probe that helps can be resumed to 10,000 steps and become C's G0 run.
> - Decision by Dec 19, the researcher's: option A or C of Q22. Under C, a later SPEC version makes the changes that helped the default, and G0, G1, G2 and E9 rerun on it. A vq-only change (such as `uniform`) needs a counterpart for the noisy arms, chosen by the researcher then: for example keep `swap` for them and state the mismatch, or draw their replacements from the noisy codes' prior. Otherwise the VQ against continuous comparison is no longer matched on corruption.

## 5. Cost and approvals (not SPEC text)

- (a) about 1.5 to 2 GPU-h on Trillium (2,000 steps at 2.71 s/step plus the step-2000 Gen PPL diagnostics; Resume sizes the wall from the G0 record). Code: a new mode in `jncm/generator/corruption.py` with tests first; vq only.
- (b) about 9.4 GPU-h for `tok_vq_40k` (0.85 s/step measured on FIR; Trillium may be faster), then one probe as in (a).
- Each submission needs the researcher's yes; the probes need no download.
- Under a different reading of the threshold (10% or 20%), only the 10.8 Reading bullet changes.
