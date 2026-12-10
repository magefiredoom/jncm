# Draft SPEC v1.10: eval-side G0 diagnosis (TASKS E11 B5, QUESTIONS Q22 item 11)

Drafted 2026-12-09 by the planning session after E11 B1 found that NCM and we score different text (Q22 item 11). **APPLIED to `docs/SPEC.md` as drafted on 2026-12-10 at the researcher's "Apply as drafted"** (version note dated 2026-12-10). SPEC.md is now the text to follow; this file is the record of the draft.

Why: NCM starts every sample after an EOS prefix and cuts it at its first EOS, so it scores story openings. We score whole 128-token windows cut from the packed stream, and the dataset tokenizer's decode drops `<eos>` and joins the two stories with no space (`'The cat sat.Once upon a time'`). In our validation set 59.5% of windows contain a story boundary (0.600 EOS per window on average, `val.bin`, 36,658 windows). The "about 21 on our scale" anchor of Q22 assumes NCM's model-to-data ratio carries over to our scoring; this probe tests that cheaply, without training.

## 1. Version note (top of SPEC, after v1.9)

> **v1.10 changes** (2026-12-xx; drafted by the agent at the researcher's request, QUESTIONS Q22 item 11): a diagnostic scoring variant `split_eos` and an NCM-style data row (6.1); an eval-only G0 probe (10.8). No change to the headline metric, any gate, or the main runs.

## 2. Section 6.1, add after the Merging bullet

> - Diagnostic scoring variant `split_eos` (v1.10, 10.8 only): split each sample's dataset-token ids at every EOS (id 1), drop pad (id 0), decode each non-empty piece on its own, and score each piece with GPT-2 as a separate text, its first GPT-2 token unscored as for a whole sample. Gen PPL = exp(token-weighted mean NLL over the scored tokens of all pieces), mean and std over seeds as above. H and the diversity metrics stay as defined above. The record also stores the mean EOS count per sample. The 6.1 whole-sample score stays the headline unless the researcher adopts the variant.
> - NCM-style data row (v1.10, 10.8 only): validation windows that start right after an EOS, cut at the next EOS (or at L tokens), 256 x 5 seeds, scored as one text each. It is compared with NCM's 9.67, after E11 has confirmed from NCM's released evaluation code how that row is built. Computed locally on CPU like the T1.2 data row.

## 3. Section 10.8, add to the first-wave list

> - (c) Eval only, no training: G0's `milestone_020` and `milestone_100` are sampled again (256 x 5, the 6.1 seeds) and each sample is scored both ways, the 6.1 score and `split_eos`. The data row is scored both ways too (locally). Reading: if G0's `split_eos` ratio to the `split_eos` data row is at least 15% below its 6.1 ratio (3.87 at `milestone_100`), the scoring convention explains part of the gap. If G0's EOS rate is close to the data's 0.600 and the ratio moves less than 5%, it does not. **[PROPOSED thresholds, the researcher's choice]**

## 4. Cost, owners and approvals (not SPEC text)

- Code (Resume, tests first; `scripts/run_eval.py`, `scripts/eval_data_row.py`, `jncm/eval/`, none of them under plan mode): the `split_eos` scorer, the EOS count, the NCM-style data row. Both scores come from the same samples in one pass.
- Data rows: local CPU, no submission.
- G0 re-evals: two checkpoints x 5 seeds on Trillium, a few GPU-minutes (*estimate* from the 45 to 60 s eval tasks of 12-09). They need main pushed, a `git pull` on Trillium, and a submission yes.
- What it cannot show: our samples start mid-story, so NCM's cut-at-first-EOS rule is not applied to them (their first piece is the tail of a story, not an opening).
