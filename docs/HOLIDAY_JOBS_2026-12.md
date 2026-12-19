# Holiday jobs: what to queue before Wednesday, Dec 23, 2026

Written 2026-12-18 by the planning session at the researcher's request ("Please submit or prep any long cluster jobs before the Alliance holiday shutdown"). **Nothing here is submitted.** The researcher pastes the blocks; **all five sets are approved (researcher, 2026-12-18), JEPA ablations included**, each once its conditions below are met.

**The closure.** status.alliancecan.ca (read 2026-12-18) lists FIR and Nibi as restricted from Dec 23 to Jan 5, without a time of day. It shows no holiday notice for Trillium, and no notice says what happens to queued jobs. This plan follows the researcher's message: no logins or file access from Dec 23 to Jan 5 on Trillium too, and queued jobs keep going. Finish by the evening of Tuesday, Dec 22.

## What to queue

All on **Trillium**. Hours are GPU-hours of running time, *estimates* from measured step times (flow 2.81 s, discrete 2.71 s, JEPA 5.62 s per step).

| # | Run | Why | Hours | Ready? |
|---|---|---|---|---|
| 1 | E9: `gen_vq_ce_dev_s43`, `gen_noisy_flow_dev_s43`, steps 9,000 to 10,000 | SPEC 10.7: second training seed for Table 1 | 2 | after the copy from Nibi (block B) |
| 2 | E10: flow with a size-matched head, 10,000 steps | SPEC 10.5: required, because flow lost to G0 | 9 | needs Resume's code, a push and a passed pilot |
| 3 | `probe_g0_uniform`, steps 2,000 to 10,000 | Fills the TBD in Appendix A and the missing step-3,000 score | 6.5 | yes |
| 4 | `probe_flow_prior`, steps 3,000 to 10,000 | The continuous half of SPEC 10.8's matched pair | 5.5 | yes |
| 5 | JEPA ablations 1 and 2 of SPEC 10.6 | Ask why JEPA fails; optional | 31 | needs two passed pilots |

About 54 in all, plus about 2 for pilots and evals. If time or allocation runs short, drop from the bottom.

**How they survive two weeks alone:**
- Offline: every template sets the Hugging Face offline flags, and the same data, tokenizers and GPT-2 already served finished Trillium jobs.
- Resumable: each training is two chained jobs, and each job is long enough to finish alone. The second one resumes from `latest.pt` if the first dies, or exits at once if `DONE` exists.
- Scored without us: the 256-sample evals, the 1,024-sample final evals and their merges are queued behind each training.

## When

| Day | Do |
|---|---|
| Fri 18 or Sat 19 | Block A, then blocks 3 and 4 (about 7 hours once they start). Start block B (the Nibi copy) |
| Sun 20 | When blocks 3 and 4 have **finished** and E10's code is on GitHub: block C (pull). Then block D (pilots) and block 1 (E9) |
| Mon 21 | Read the pilots, then blocks 2 and 5 |
| Tue 22 | Block E: last check, and copy the records to this PC |

**Do not pull on Trillium while a jncm job is running or waiting:** jobs read the checkout when they start, so a pull would change their code. Block C checks this. That is why block 1 comes after the pull. Two fallbacks:
- **Blocks 3 and 4 still waiting in the queue on Sunday evening:** cancel them (`scancel` their ids), run block C, and queue them again afterwards. E10 is required and they are not.
- **E10's code not on GitHub by Monday noon:** skip block C, E10 and its pilot, and queue everything else on the current code (`085abe9`).

**After each submit, paste the printed job ids into Resume's chat**, so that they are recorded in STATE.

## Block A. Trillium: log in and define the helper (every session)

From this PC (PowerShell, repo root, MFA):

```powershell
$u = ((Select-String -Path site.env -Pattern '^export FIR_USER=(.+)$').Matches[0].Groups[1].Value).Trim("`"' ")
```

```powershell
ssh "$u@trillium-gpu.scinet.utoronto.ca"
```

Then on Trillium:

```bash
cd $SCRATCH/jncm && source site.env
unset SETS GEN_PPL N_SAMPLES N_SEEDS SBATCH_GRES R2_ONLY FINAL SPLIT_EOS CKPT STEPS HEAD RUN_ID TOKENIZER QUANT CONFIG
VQ=TOKENIZER=results/tok_vq_10k/ckpt/latest.pt
NOISY=TOKENIZER=results/tok_noisy_10k/ckpt/latest.pt
queue_run() {  # RUN_ID TEMPLATE CHUNKS WALL TRAIN_EXPORT EVAL_EXPORT
  local run=$1 tpl=$2 n=$3 wall=$4 tr=$5 ev=$6 out last
  out=$(bash scripts/slurm/chain.sh scripts/slurm/$tpl.sbatch $n --wall=$wall --export=ALL,RUN_ID=$run,$tr $GO 2>&1); echo "$out"
  last=$(echo "$out" | sed -n 's/^CHAIN_LAST_ID=//p')
  if [ -n "$GO" ] && [ -z "$last" ]; then echo "STOP: $run was not submitted; no evals queued"; return 1; fi
  bash scripts/slurm/chain.sh scripts/slurm/eval.sbatch 1 --wall=00:30:00 --array=0-4 --export=ALL,RUN_ID=$run$ev --dependency=afterany:${last:-TRAIN} --merge-after $GO
  bash scripts/slurm/chain.sh scripts/slurm/eval.sbatch 1 --wall=00:30:00 --array=0-4 --export=ALL,RUN_ID=$run$ev,FINAL=1,CKPT=results/$run/ckpt/milestone_100.pt --dependency=afterany:${last:-TRAIN} --merge-after $GO
}
echo "site=$JNCM_SITE account_set=${SBATCH_ACCOUNT:+yes}"; git log --oneline -1; squeue -u $USER -o "%.10i %.10j %.9T %.12l %R"
ls -la results/tok_vq_10k/ckpt/latest.pt results/tok_noisy_10k/ckpt/latest.pt models/gpt2-large data/tinystories | head -20
```

Expect `site=trillium account_set=yes`.

**For every block below:** paste it first with `GO=` (prints the commands, submits nothing), then again with `GO=--submit`.

## Blocks 3 and 4. Trillium: the two corruption runs (ready now)

Check first that both have `latest.pt` and neither has `DONE`:

```bash
ls -la results/probe_g0_uniform/ckpt/latest.pt results/probe_flow_prior/ckpt/latest.pt; ls results/probe_g0_uniform/DONE results/probe_flow_prior/DONE
```

```bash
GO=
queue_run probe_g0_uniform gen 2 08:00:00 HEAD=ce,STEPS=10000,$VQ,SETS=generator.corrupt.mode=uniform ,HEAD=ce,$VQ
queue_run probe_flow_prior gen 2 08:00:00 HEAD=flow,STEPS=10000,$NOISY,SETS=generator.corrupt.mode=prior ,HEAD=flow,$NOISY
```

The evals name no checkpoint, so they score every milestone, step 3,000 included.

The same uniform run also waits on **FIR** from step 0 (11032409, 11032411, 11032412). Once Trillium's has started, cancel FIR's so that it is not trained twice:

```bash
scancel 11032409 11032411 11032412
```

## Block B. Nibi to Trillium: the two seed-43 checkpoints (about 2.7 GB)

On **Nibi** (`ssh nibi`). The hold keeps the waiting jobs from starting during the copy:

```bash
cd ~/jncm && squeue -u $USER -o "%.10i %.10j %.9T %R"
scontrol hold 29579956 29579966
mkdir -p results/_e9_move
for r in gen_vq_ce_dev_s43 gen_noisy_flow_dev_s43; do mkdir -p results/_e9_move/$r/ckpt; cp -p results/$r/{config.yaml,git_sha.txt,metrics.jsonl} results/_e9_move/$r/; cp -p results/$r/ckpt/latest.pt results/_e9_move/$r/ckpt/; done
(cd results/_e9_move && md5sum */ckpt/latest.pt > md5.txt && cat md5.txt && du -sh .)
```

If either chunk 4 is already running or finished, stop: leave E9 on Nibi and skip the rest of this block and block 1.

From this PC (PowerShell; `$u` from block A; MFA for each):

```powershell
scp -r nibi:jncm/results/_e9_move D:\e9_move
```

```powershell
scp -r D:\e9_move "$u@trillium-gpu.scinet.utoronto.ca:/scratch/$u/jncm/results/_e9_move"
```

On **Trillium**. Both md5 lines must say `OK`, and the `ls` must say that neither folder exists, before the `mv`:

```bash
cd $SCRATCH/jncm/results/_e9_move && md5sum -c md5.txt; cd $SCRATCH/jncm
ls -d results/gen_vq_ce_dev_s43 results/gen_noisy_flow_dev_s43
```

```bash
chmod -R u+rwX results/_e9_move
mv -n results/_e9_move/gen_vq_ce_dev_s43 results/_e9_move/gen_noisy_flow_dev_s43 results/
ls -ld results/*_s43/ckpt; ls -la results/*_s43/ckpt/latest.pt
```

## Block 1. Trillium: finish E9

```bash
GO=
queue_run gen_vq_ce_dev_s43 gen 2 02:00:00 HEAD=ce,STEPS=10000,$VQ,SETS=seed=43 ,HEAD=ce,$VQ
queue_run gen_noisy_flow_dev_s43 gen 2 02:00:00 HEAD=flow,STEPS=10000,$NOISY,SETS=seed=43 ,HEAD=flow,$NOISY
```

After the start, the log must say `Resumed from step 9000`:

```bash
grep -l s43 slurm-*.out | xargs grep -h "Resum"
```

Then, on **Nibi**, cancel the held copies so that they are not trained twice. The older milestones stay there for scoring in January:

```bash
scancel 29579956 29579958 29579959 29579966 29579967 29579968
```

**Same training code on both clusters:** Nibi trained steps 0 to 9,000 on `b587127`. Up to Trillium's `085abe9`, `git diff` shows additions only on the training path (the `uniform` and `prior` corruption modes, which a `swap` run never enters). E10's commit needs the same look before block 1.

If the copy does not work out, release them instead and leave E9 on Nibi: `scontrol release 29579956 29579966`.

## Block C. Trillium: pull E10's code

Only after Resume's E10 commit is on GitHub. The pull runs only if no jncm job is running or waiting:

```bash
n=$(squeue -u $USER -h -o "%j" | grep -c jncm); echo "jncm jobs: $n"
[ "$n" -eq 0 ] && git pull --ff-only && git log --oneline -1
```

## Block D. Trillium: three short check jobs (about 25 minutes each)

SPEC 10.2 asks for a pilot of each arm on the code its long run will use. `generator.flow_hidden` is the expected name of E10's setting; Resume confirms it when the code is done.

```bash
GO=
pilot() {  # RUN_ID TEMPLATE STEPS TRAIN_EXPORT EVAL_EXPORT
  local out last
  out=$(bash scripts/slurm/chain.sh scripts/slurm/$2.sbatch 1 --wall=00:40:00 --export=ALL,RUN_ID=$1,STEPS=$3,$NOISY,$4 $GO 2>&1); echo "$out"
  last=$(echo "$out" | sed -n 's/^CHAIN_LAST_ID=//p')
  if [ -n "$GO" ] && [ -z "$last" ]; then echo "STOP: $1 was not submitted"; return 1; fi
  bash scripts/slurm/chain.sh scripts/slurm/eval.sbatch 1 --wall=00:30:00 --array=0-0 --export=ALL,RUN_ID=$1,N_SAMPLES=32,N_SEEDS=1$5 --dependency=afterany:${last:-TRAIN} --merge-after $GO
}
pilot pilot_gen_noisy_flow_w896 gen 300 HEAD=flow,SETS=generator.flow_hidden=896 ,HEAD=flow,$NOISY
pilot pilot_jepa_no_dec_through_E jepa 200 SETS=jepa.decoder_through_E=false ""
pilot pilot_jepa_no_vicreg jepa 200 SETS=jepa.vicreg=false ""
```

A pilot passes with `DONE`, a `train_sec_per_step` and a finite Gen PPL:

```bash
for r in pilot_gen_noisy_flow_w896 pilot_jepa_no_dec_through_E pilot_jepa_no_vicreg; do echo "== $r"; cat results/$r/DONE; echo; tail -n 1 results/$r/metrics.jsonl | grep -o '"train_sec_per_step": [0-9.]*'; grep -ho '"ppl_mean": [^,]*' results/$r/eval/step_*.json | tail -n 1; done
```

## Blocks 2 and 5. Trillium: the long runs (each only if its pilot passed)

E10, about 9 hours:

```bash
GO=
queue_run gen_noisy_flow_w896_dev gen 2 14:00:00 HEAD=flow,STEPS=10000,$NOISY,SETS=generator.flow_hidden=896 ,HEAD=flow,$NOISY
```

JEPA ablations, about 16 hours each:

```bash
GO=
queue_run jepa_no_dec_through_E_dev jepa 2 20:00:00 STEPS=10000,$NOISY,SETS=jepa.decoder_through_E=false ""
queue_run jepa_no_vicreg_dev jepa 2 20:00:00 STEPS=10000,$NOISY,SETS=jepa.vicreg=false ""
```

## Block E. Tuesday, Dec 22: last check, and bring the records home

The paper needs these files during the break: its numbers must come from local `results/`, and the probe and final-eval records are on Trillium only.

On **Trillium**:

```bash
squeue -u $USER -o "%.10i %.10j %.9T %.12l %.24E %R"
bash scripts/pack_records.sh gen_vq_ce_dev gen_noisy_flow_dev gen_noisy_regress_dev jepa_base_dev probe_g0_tok40k tok_vq_40k
ls results/_records/
```

Add `probe_g0_uniform`, `probe_flow_prior`, `gen_vq_ce_dev_s43`, `gen_noisy_flow_dev_s43` to that line if they have finished. From this PC, with the date the pack printed:

```powershell
scp "$u@trillium-gpu.scinet.utoronto.ca:/scratch/$u/jncm/results/_records/*" results/_records/
```

Resume then unpacks it with `scripts/unpack_records.py`, which checks the md5 and overwrites nothing.

A job that shows `DependencyNeverSatisfied` will not run by itself: cancel it and queue that piece again before the closure.

## Not queued on purpose

- **T6.1a (where regression collapses):** needs new sampler code and takes about an hour, so it can wait for January.
- **JEPA ablations 3 to 6:** about 16 hours each, beyond what the paper needs.

## Checked

Every `queue_run` and `pilot` line above was dry-run locally on 2026-12-18 (`JNCM_SITE=trillium`, placeholder account), and nothing was submitted. Not checked by this session: anything on the clusters themselves, E10's setting name, which does not exist in the code yet, and Trillium's limit for the 20-hour JEPA jobs (14 hours has run there; a refused submit prints `STOP` and queues no evals).
