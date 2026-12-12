# Draft SPEC v1.11: the story-openings score on G0's saved samples (TASKS E11 B5, QUESTIONS Q22 item 11)

Drafted 2026-12-11 by the planning session at the researcher's "Go ahead and draft it". **NOT APPLIED.** `docs/SPEC.md` (v1.10) stays the text to follow until the researcher says to apply this. Every threshold below is PROPOSED, the researcher's choice.

Why:
- **The split result.** Probe 10.8 (c) is done (2026-12-11, merged on Trillium; QUESTIONS Q22 "B5 re-evals", commit 5396aef):

  | Checkpoint | 6.1 score | `split_eos` | Ratio | EOS per sample |
  |---|---|---|---|---|
  | `milestone_020` | 64.69 +/- 0.52 | 65.70 +/- 0.58 | 1.016 | 0.519 |
  | `milestone_100` | 41.83 +/- 0.72 | 41.92 +/- 0.70 | 1.002 | 0.604 |

  - Both 6.1 scores reproduce the earlier records exactly.
  - The data windows have 0.591 EOS per sample.
  - Both ratios are inside the 0.930 to 1.028 "does not explain" band, so splitting at story ends does not explain G0's gap.
  - Section 3a below therefore changes no reading. It only completes the (c) text and can be dropped.
- **The larger convention effect is still untested.** On the same validation data, scoring story openings instead of random windows lowers the row by 25.6% (8.04 against 10.80, Q22 "B5 data rows"); the split lowers it by 2.1%. NCM's samples are story openings. G0's samples start mid-story, so (c) cannot see this effect.
- **G0's own samples contain openings.** In G0's samples, the text after a generated EOS is a story opening that G0 wrote. Scoring those pieces, and the same pieces of real data windows cut the same way, gives a like-for-like openings ratio. It does not depend on how NCM built its 9.67, which is unknown (Q22 item 11).
- **No GPU is needed.** (c)'s re-evals saved each seed's sampled ids (`eval/split_eos/ids/`, the researcher's yes of 2026-12-11), so this is scored locally on CPU once the files are copied back.
- The (c) readings below fill the three cases v1.10 leaves open. They were proposed to the researcher on 2026-12-10, before any (c) result; the 0.50 to 0.70 EOS band among them predates G0's 0.519.

## 1. Version note (top of SPEC, after v1.10)

> **v1.11 changes** (2026-12-xx; drafted by the agent at the researcher's request, QUESTIONS Q22 item 11): a diagnostic `openings` score on the `split_eos` pieces (6.1); readings for the cases of 10.8 (c) that v1.10 left open, and an eval-only probe 10.8 (d) on (c)'s saved samples; the NCM-style data row is reported as ours (6.1). No change to the headline metric, any gate, or the main runs.

## 2. Section 6.1

### 2a. Add after the `split_eos` bullet

> - Diagnostic score `openings` (v1.11, 10.8 only), from the same pieces as `split_eos`: a piece is an opening when an EOS precedes it in the sample (pad ignored), so every piece but a sample's first, and the first too when the sample's first non-pad id is an EOS. Openings are scored exactly as in `split_eos` (each piece a separate text, its first GPT-2 token unscored); Gen PPL = exp(token-weighted mean NLL over the scored tokens of all opening pieces), mean and std over seeds. The record also stores, per seed, the number of opening pieces, their mean length in dataset tokens, their scored GPT-2 token count, and the same score over the remaining (non-opening) pieces.
> - In-window openings data row (v1.11, 10.8 only): the `openings` score applied to random validation windows drawn as for the T1.2 data row, so real openings are cut by the window end exactly as G0's are. Computed locally on CPU; 10.8 (d) sets the number of seeds.

### 2b. Replace the second sentence of the NCM-style data row bullet

Now: "It is compared with NCM's 9.67, after E11 has confirmed from NCM's released evaluation code how that row is built."

> E11 B1 found that NCM's released code and paper do not say how its 9.67 row is built (QUESTIONS Q22 item 11). The row is reported as ours, next to 9.67, and is not called NCM's.

## 3. Section 10.8

### 3a. Add after the (c) reading, inside (c)

> Cases the reading above leaves open **[PROPOSED, the researcher's choice]**: G0's EOS rate counts as close to the data's when its mean over seeds is between 0.50 and 0.70. Outside that band, the split is not read; the EOS rate is reported as a finding of its own (G0 ends stories too often or too rarely). Inside it: a `split_eos` ratio 5 to 15% below the 6.1 ratio means the split explains a small part of the gap, reported with both scores but not counted as explaining the gate miss; a `split_eos` ratio more than 5% above the 6.1 ratio means G0's pieces score worse on their own than glued, so the 6.1 score flatters G0; it is reported and the 6.1 score stays the headline.

### 3b. Add after (c)

> - (d) Eval only, no GPU (v1.11): the `openings` score (6.1) on the ids saved by (c) at `milestone_020` and `milestone_100`, computed locally on CPU through one pipeline with the data rows.
>   - Check first: the local pipeline must reproduce each (c) record's 6.1 and `split_eos` scores from the saved ids to within 0.1% (relative). If it does not, stop and record why in QUESTIONS before reading anything.
>   - Data side: the 6.1, `split_eos` and in-window openings scores all come from the same random validation windows, 256 x 20 seeds (seeds 0 to 4 are T1.2's). The extra seeds cost only local CPU and shrink the denominator's noise.
>   - Ratios, each G0 score divided by the data score of the same kind: R_6.1, R_split and R_open. Each G0 pair comes from the same samples. R_open / R_split isolates the openings. R_open / R_6.1 is the whole move from our convention to an openings one, and the A or C decision uses it.
>   - Reading, the same for both quotients:
>     - at least 15% below 1: the convention explains part of the gap;
>     - 5 to 15% below: a small part, reported with both scores;
>     - within 5%: it does not, so the gap is not a scoring artifact, and B's open question is training (probes a and b);
>     - more than 5% above: G0's openings score relatively worse than its other pieces, which is reported.
>   - Noise: the record keeps every score's seed std. A band is called only when the quotient's distance from 1 is more than twice its standard error; otherwise the reading is inconclusive. That standard error is the relative standard errors over seeds of the four means involved, added in quadrature. This overstates it a little, because G0's two scores come from the same samples.
>   - Length: if G0's mean opening length differs from the data's by more than 25%, the reading is marked length-confounded and is not used for the A or C decision.
>   - Beside NCM: R_open may be set beside NCM's 1.96 only with two caveats. It is like for like only if NCM's row is built from openings, which is unknown. And in-window openings are cut short by the window end, unlike NCM's whole openings.
>
>   **[PROPOSED thresholds, the researcher's choice]**

## 4. Cost, owners and approvals (not SPEC text)

- **Code** (Resume, tests first; `jncm/eval/split_eos.py`, `scripts/eval_data_row.py`, and a small script that scores saved ids, e.g. `scripts/score_saved_ids.py`; none is under plan mode):
  - the opening/non-opening split of the pieces;
  - the in-window data row;
  - the reproduction check against the (c) records.
- **Copy-back** (the researcher's MFA step): `results/gen_vq_ce_dev/eval/split_eos/` from Trillium, `ids/` included, about 0.66 MB per checkpoint.
- **Compute:** local CPU only, two checkpoints x 5 seeds plus the data rows at 20 seeds. No submission.
- **The 0.1% check:** the scorer path has no autocast, half precision or TF32 setting (`jncm/eval/gpt2_lean.py`, `genppl.py`, `run_eval.py`). PyTorch leaves TF32 matmuls off by default, so Trillium scored in fp32 like this PC, and 0.1% leaves ample room. A miss would point to a decode or bookkeeping difference, not precision.
- **Noise:** openings carry fewer tokens than whole samples, so their seed std may well exceed the 0.8 to 2.4% of the full scores (*estimate*, not measured). Hence the noise rule and the 20 data seeds. G0's side stays at 5 seeds, because more would need the GPU.
- **Scope:** two sections can be dropped without affecting the rest:
  - 2b, which reports the NCM-style row as ours, is housekeeping beyond the openings score;
  - 3a, the readings for (c)'s open cases, is moot now that both (c) results fall in a defined band.
- **Timing:** both checkpoints' ids are saved on Trillium (5 seeds each; `milestone_100`'s seed 0 is the re-run 1541077). Scoring can start once they are copied here.
- **Sample size:** about 130 opening pieces per seed at `milestone_020` (0.519 EOS per sample) and about 150 at `milestone_100` (0.604). These are *estimates*; a generated EOS at a sample's last position leaves no piece.
- **What it cannot show:**
  - Whether NCM's 9.67 row is built from openings.
  - How NCM's model scores mid-story text.
  - It compares G0 with real data under one convention; NCM's ratio stays a number from NCM's own pipeline.
