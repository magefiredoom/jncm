# Draft SPEC v1.12: the continuous counterpart of uniform corruption (TASKS E11, QUESTIONS Q22 item 2, PLAN 2026-12-15 section 3)

Drafted 2026-12-16 by the planning session at the researcher's "Yes, draft it". **APPLIED to `docs/SPEC.md` as drafted on 2026-12-16 at the researcher's "Apply as drafted"**, with both optional parts (3b and 3c; in the SPEC, 3c comes first). SPEC.md is now the text to follow; this file is the record of the draft. It does not depend on the v1.11 draft (the story-openings score), which has not been applied.

Why:
- **The discrete model got a better corruption, the continuous one did not.** Uniform corruption lowers the discrete model's Gen PPL at step 2,000 from 64.69 to 51.76 (a ratio of 0.800, one training seed). It draws replacements from a codebook, so it cannot run on continuous codes. Without a counterpart, nobody can say whether a better corruption would change the gap between the two.
- **The counterpart is a random valid code.** `uniform` replaces a code with any codebook entry, all equally likely. Every clean continuous code is the output of a LayerNorm, so the same idea is a random LayerNorm output. Drawing N(0, I) and normalizing it gives exactly that: a draw spread evenly over all possible LayerNorm outputs.
- **SPEC 10.8 names this option** ("draw their replacements from the noisy codes' prior"). The trained codes are close to this prior at levels 2 to 12 of `tok_noisy_10k`: the mean standard deviation per dimension is 0.99 to 1.00 and the effective rank 6.8 to 7.0 out of 7. Level 1 is less even (0.91 and 6.2).
- **The existing `noise` mode is not a counterpart.** It adds a small perturbation to every code and replaces none.

## 1. Version note (top of SPEC, after the last one)

> **v1.12 changes** (2026-12-xx; drafted by the agent at the researcher's request, QUESTIONS Q22 item 2): corruption mode `prior` (5.4, noisy only) and the probe `probe_flow_prior` (10.8), the continuous counterpart of `uniform` and `probe_g0_uniform`. No change to any default, gate, or the main runs.

## 2. Section 5.4

### 2a. Replace the list of modes

Now: "`corrupt.mode` is one of `none | swap | uniform | noise`."

> `corrupt.mode` is one of `none | swap | uniform | prior | noise`.

### 2b. Add after the `uniform` bullet

> - `prior` (v1.12, noisy only; the counterpart of `uniform`): for level j with rate p_j (the same `p_first` to `p_last` schedule as `swap`), replace the chain code at (b, i) with a random valid one, `LayerNorm(g) + sigma_j * eps'`, where g and eps' are fresh draws from N(0, I) in d_j dimensions, the LayerNorm is that of 4.3 (no affine), and sigma_j is the tokenizer's channel noise. The replacement therefore has the power and the noise level of a real chain code and carries no information about the text. Codes that are not replaced keep their own channel noise. The mask is drawn first, then g, then eps', all from the step RNG. Targets stay clean. Rejected for the vq variant, which has `uniform`, and in joint mode (8), where no run uses it. The default stays `swap`.

## 3. Section 10.8

### 3a. Add after (c), or after (d) if v1.11 has been applied

> - Counterpart probe `probe_flow_prior` (v1.12): `gen_noisy_flow_dev` with exactly one change, `corrupt.mode: prior` (5.4), seed 42. It follows the rules above, with flow's own `milestone_020` as its control (297.32 +/- 6.66, H 4.15): the 10,000-step schedule, a wall that stops it after `milestone_020`, and 256 samples x 5 seeds. It asks whether a better corruption would change the gap between discrete and continuous codes. It is not part of the A or C decision.
>   - Does it help? As in the Reading bullet below, with H >= 3.8 and `pairwise_agree` <= 0.5: yes at 252.72 or lower; inconclusive from there to 282.45, where it may be resumed to `milestone_040`; no above 282.45.
>   - What it says about the gap: compare its ratio to its control with that of `probe_g0_uniform` (0.800). Above 0.70 and below 0.90, both arms gain about alike, so the corruption does not explain the gap of Table 1. At 0.70 or lower, `swap` held the continuous arm back more, and Table 1 probably overstates the gap. At 0.90 or higher, the discrete arm gains more, and Table 1 probably understates it; at 0.95 or higher, only the discrete arm gains. One seed and an early step support no stronger wording.
>   - The paper reports both ratios whatever the result. **[PROPOSED thresholds, the researcher's choice]**

### 3b. Optional: the matched pair (can be dropped)

The decision rule adopted on 2026-12-16 plans for this case but needs SPEC text, because 10.8 keeps probes out of Table 1.

> - Matched pair (v1.12): if `probe_g0_uniform` and `probe_flow_prior` both help at `milestone_020`, `probe_flow_prior` is also resumed to 10,000 steps and evaluated like 10.4. The paper may then report the two full-length runs as a labelled pair ("each arm with its best tested corruption") beside Table 1. Table 1 keeps its four arms, all trained with `swap`, and the gates (10.5) are judged on those only.

### 3c. Optional, recommended: a second reading at step 3,000 (can be dropped)

At step 2,000 the flow model is still falling fast: 297.32 there and 163.31 at step 3,000, while the discrete one goes from 64.69 to 59.47. A corruption that only speeds up early learning a little could therefore look like a gain for flow. Step 3,000 is where flow levels off.

> - `probe_flow_prior` trains on to `milestone_030`, and both milestones are evaluated. The control there is flow's 163.31 +/- 3.74, so it helps at 138.81 or lower and does not help above 155.14. If the two milestones fall in different bands, the probe is inconclusive. The gap reading at `milestone_030` also needs `probe_g0_uniform` evaluated there, against G0's 59.47; its full-length run saves that checkpoint.

## 4. Cost, owners and approvals (not SPEC text)

- **Code** (Resume; `jncm/generator/corruption.py` and its caller in `jncm/train_generator.py`, so plan mode first, tests first). The caller has to pass the tokenizer's `sigma_k`, as it already passes the codebooks for `uniform`. Tests worth having:
  - rate 0 returns the codes unchanged, and the targets are never touched;
  - about p_j of each level's codes are replaced;
  - with sigma 0, every replacement has zero mean and unit power, like a LayerNorm output;
  - with sigma 0.4, the noise added to the replacements has that standard deviation;
  - the same generator state gives the same result;
  - vq and joint mode raise an error that names SPEC 5.4.
- **Run:** one training job with a 2 h wall, then the 5-seed eval and its merge: 4.5 requested GPU-hours, about 2 of actual running time (*estimate*; flow trains at 2.81 s per step). The matched pair of 3b would add about 6 more. The second reading of 3c makes the wall 3 h and adds a second eval, about 1 more. (All *estimates*.)
- **Check before submitting:** the same one-difference check Resume ran for `probe_g0_uniform`. Diff `jncm/`, `configs/tinystories_dev.yaml` and `scripts/slurm/gen.sbatch` between the commit in flow's `git_sha.txt` (`5f304e7`) and the commit the probe runs from. Only the new mode and eval-only code may differ.
- **Approvals still needed:** Resume's code plan, a push with a `git pull` on the cluster, and the submission. The push itself does not touch queued jobs. The `git pull` does change the code that jobs waiting on that cluster will run, so Resume checks for them first.
- **Timing:** it will probably land after Dec 19. The A or C decision does not wait for it.
- **What it cannot show:**
  - whether a different continuous corruption would do better. It tests one counterpart, the closest one to `uniform`;
  - without 3c, whether a gain at step 2,000 is more than faster early learning;
  - training-seed noise. Like the other probes, it is one seed;
  - anything about JEPA or the regression model, which would keep `swap`.
