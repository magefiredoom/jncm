#!/usr/bin/env bash
#SBATCH --job-name=jncm_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32000M
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
#SBATCH --time=01:00:00
# CPU and memory are explicit on purpose: FIR defaults to 1 CPU and 256 MB, and the
# 2026-11-11 pilots were OOM-killed at ~230 MB while torch imported. 6 CPUs and
# 32000M are the values tok.sbatch ran with (GPT-2 large is loaded here too); the
# real need is UNVERIFIED until an eval reports MaxRSS (sacct -j <id> --format=JobID,MaxRSS).
# Wall clock: 01:00:00 is only a valid default; chain.sh passes --time=<wall>,
# and a manual sbatch overrides it on the command line (e.g. --time=03:00:00).
# TODO(placeholder): array range -- 0-4 matches N_SEEDS=5 (one task per seed).
#   Widen or narrow it together with N_SEEDS.
# TODO(placeholder): GPU type -- --gres=gpu:1 asks for one generic GPU; add a
#   type (for example gpu:A100:1) only if your FIR partition requires it.
# Modules: FIR supplies python 3.12 through the module system; it is loaded below
#   before the venv, exactly as tok.sbatch does (the tokenizer jobs that did so ran on
#   cuda; the 2026-11-20 canary without it logged "CUDA driver initialization failed",
#   cause not yet confirmed).
# TODO(placeholder): venv -- this script sources .venv/bin/activate at the repo
#   root (docs/STATE.md, Environment). Change the path if yours differs.
#
# Evaluate the milestone checkpoints of one generator run (SPEC 6.1, T4.2):
#   sbatch --account="$SBATCH_ACCOUNT" --partition="$SBATCH_PARTITION" \
#          --export=ALL,RUN_ID=gen_vq_ce_dev \
#          TOKENIZER=results/tok_vq_dev/ckpt/latest.pt scripts/slurm/eval.sbatch
#   then, once the array has finished:
#   python scripts/run_eval.py --run_id gen_vq_ce_dev --merge
#
# One array task is one seed: it writes results/<RUN_ID>/eval/step_<n>.seed_<i>.json
# for every milestone checkpoint (10/25/50/100% of training). --merge folds
# those shards into results/<RUN_ID>/eval/step_<n>.json, which
# scripts/plot_curves.py reads. Running scripts/run_eval.py once without --seeds
# does all seeds in one process and writes the aggregate directly.
#
# TOKENIZER is optional. A staged (Phase-1) generator run needs the frozen
# tokenizer checkpoint it was trained with; a joint train_jepa (JEPA) checkpoint
# carries its own tokenizer, so leave TOKENIZER unset for those runs and
# run_eval.py reads it from the checkpoint. RUN_ID names results/<RUN_ID>/ (its
# ckpt/milestone_*.pt files are evaluated).
# N_SEEDS (default 5) and N_SAMPLES (default 256) match SPEC 6.1. The GPT-2
# path is GPT2_MODEL_PATH, else GPT2_LARGE_PATH (the name the rest of the kit and
# RUNBOOK use), else models/gpt2-large. CONFIG is optional (default
# configs/tinystories_dev.yaml); the lite runs use
# CONFIG=configs/tinystories_lite.yaml (or configs/jepa_lite.yaml for a joint run).
# HEAD (ce, regress or flow) is required for a staged flow or regress run (G1):
# the YAMLs say ce/vq and run_eval.py refuses a checkpoint whose head differs.
# Leave it unset for ce runs and for joint JEPA checkpoints.
# CKPT (optional) evaluates that one checkpoint instead of every milestone. A
# missing file exits 2.
# FINAL=1 (T4.16) is the final eval of SPEC 10.4: the final milestone again with
# 1024 samples x 5 seeds (N_SAMPLES defaults to 1024 under FINAL=1), written to
# results/<RUN_ID>/eval/final/ (run_eval.py --final), so the 256-sample record of
# the same step survives. It needs CKPT=results/<RUN_ID>/ckpt/milestone_100.pt,
# and can run before the 256-sample merge. chain.sh --merge-after passes FINAL=1
# on to merge.sbatch, which then merges eval/final/ only. FINAL is 0 or 1.
# SPLIT_EOS=1 (E11 B5, SPEC 6.1 v1.10, 10.8 (c)) writes to results/<RUN_ID>/eval/split_eos/
# and adds the split_eos score (each sample split at every EOS, pieces scored on
# their own) next to the 6.1 score of the same samples; merge.sbatch with the same
# export merges that directory. SPLIT_EOS is 0 or 1, not with FINAL=1 or R2_ONLY=1.
# It also saves each seed's sampled ids to eval/split_eos/ids/ (int32 .npy, about
# 128 KB per seed at 256 x 128), which the records pack carries back.
# Per-level R2 (TASKS E7b): for a regress or flow head (HEAD=regress|flow, or a
# joint JEPA checkpoint) the array task with seed 0 also writes
# results/<RUN_ID>/eval/r2/step_<n>.json from the first 1024 windows of
# data/tinystories/val.bin (a missing file fails the task); FINAL=1 writes none. It
# writes R2 for the final milestone only (the eval wall stays sized for sampling).
# R2_ONLY=1 runs only that pass over every milestone (or CKPT): no sampling, no
# GPT-2, no seeds, so finished runs get R2 afterwards. Submit it with --array=0-0;
# under the default --array=0-4 the tasks other than 0 exit 0 without running.
# R2_ONLY is 0 or 1, refuses HEAD=ce and cannot be combined with FINAL=1.
#
# Account and partition are deliberately absent from this file (SPEC 7): Slurm
# does not expand shell variables in #SBATCH lines, so they come from the sbatch
# command line above (or from your site's submit wrapper, which may read
# $SLURM_ACCOUNT). Submit from the repo root.
#
# The compute node is offline: the HF_*_OFFLINE variables below forbid downloads
# and any cache miss (GPT-2 weights, tokenizer) fails loudly instead of reaching
# the network.

set -euo pipefail

: "${RUN_ID:?set RUN_ID, e.g. sbatch --export=ALL,RUN_ID=gen_vq_ce_dev TOKENIZER=results/tok_vq_dev/ckpt/latest.pt scripts/slurm/eval.sbatch}"
# TOKENIZER stays unset for a joint JEPA checkpoint (it carries its own
# tokenizer); when it is set, the file must exist.

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
config="${CONFIG:-configs/tinystories_dev.yaml}"
if [[ -n "${CONFIG:-}" && ! -f "${config}" ]]; then
  echo "ERROR: CONFIG ${config} not found" >&2
  exit 1
fi
case "${HEAD:-}" in
  "" | ce | regress | flow) ;;
  *)
    echo "ERROR: HEAD must be 'ce', 'regress' or 'flow', got '${HEAD}'" >&2
    exit 2
    ;;
esac
if [[ -n "${CKPT:-}" && ! -f "${CKPT}" ]]; then
  echo "ERROR: CKPT ${CKPT} not found (one checkpoint file, relative to the repo root)" >&2
  exit 2
fi
final="${FINAL:-0}"
if [[ "${final}" != 0 && "${final}" != 1 ]]; then
  echo "ERROR: FINAL must be 0 or 1, got '${FINAL}'" >&2
  exit 2
fi
r2_only="${R2_ONLY:-0}"
if [[ "${r2_only}" != 0 && "${r2_only}" != 1 ]]; then
  echo "ERROR: R2_ONLY must be 0 or 1, got '${R2_ONLY}'" >&2
  exit 2
fi
if [[ "${r2_only}" == 1 && "${final}" == 1 ]]; then
  echo "ERROR: R2_ONLY=1 writes eval/r2/ only and cannot be combined with FINAL=1" >&2
  exit 2
fi
if [[ "${r2_only}" == 1 && "${HEAD:-}" == ce ]]; then
  echo "ERROR: R2_ONLY=1 needs a regress or flow head (the ce head has no R2), got HEAD=ce" >&2
  exit 2
fi
split_eos="${SPLIT_EOS:-0}"
if [[ "${split_eos}" != 0 && "${split_eos}" != 1 ]]; then
  echo "ERROR: SPLIT_EOS must be 0 or 1, got '${SPLIT_EOS}'" >&2
  exit 2
fi
if [[ "${split_eos}" == 1 && ( "${final}" == 1 || "${r2_only}" == 1 ) ]]; then
  echo "ERROR: SPLIT_EOS=1 writes eval/split_eos/ and cannot be combined with FINAL=1 or R2_ONLY=1" >&2
  exit 2
fi
if [[ "${final}" == 1 && -z "${CKPT:-}" ]]; then
  echo "ERROR: FINAL=1 needs CKPT, the final milestone (SPEC 10.4), e.g. CKPT=results/${RUN_ID}/ckpt/milestone_100.pt" >&2
  exit 2
fi
if [[ ! -f scripts/run_eval.py ]]; then
  echo "ERROR: scripts/run_eval.py not found in ${PWD}; submit from the repo root" >&2
  exit 1
fi
if [[ -n "${TOKENIZER:-}" && ! -f "${TOKENIZER}" ]]; then
  echo "ERROR: tokenizer checkpoint ${TOKENIZER} not found" >&2
  exit 1
fi
if [[ ! -d "results/${RUN_ID}/ckpt" ]]; then
  echo "ERROR: results/${RUN_ID}/ckpt not found; train the generator first (gen.sbatch)" >&2
  exit 1
fi

# Cluster environment from docs/STATE.md "Environment".
module load python/3.12
if [[ ! -f .venv/bin/activate ]]; then
  echo "ERROR: .venv/bin/activate not found; create the cluster venv (docs/STATE.md)" >&2
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
# A GPU job must stop when it sees no GPU instead of scoring on the CPU.
export JNCM_REQUIRE_CUDA=1

n_seeds="${N_SEEDS:-5}"
if [[ "${final}" == 1 ]]; then
  n_samples="${N_SAMPLES:-1024}"
else
  n_samples="${N_SAMPLES:-256}"
fi
gpt2="${GPT2_MODEL_PATH:-${GPT2_LARGE_PATH:-models/gpt2-large}}"
seed="${SLURM_ARRAY_TASK_ID:-0}"

cmd=(
  python scripts/run_eval.py
  --config "${config}"
  --run_id "${RUN_ID}"
)
if [[ -n "${TOKENIZER:-}" ]]; then
  cmd+=(--tokenizer "${TOKENIZER}")
fi
if [[ -n "${HEAD:-}" ]]; then
  cmd+=(--head "${HEAD}")
fi
if [[ -n "${CKPT:-}" ]]; then
  cmd+=(--ckpt "${CKPT}")
fi
if [[ "${final}" == 1 ]]; then
  cmd+=(--final)
fi
if [[ "${split_eos}" == 1 ]]; then
  cmd+=(--split_eos)
fi
if [[ "${r2_only}" == 1 ]]; then
  if [[ "${seed}" != 0 ]]; then
    echo "R2_ONLY=1: array task ${seed} skipped; only task 0 writes eval/r2/ (submit with --array=0-0)"
    exit 0
  fi
  cmd+=(--r2_only)
  echo "Running: ${cmd[*]}"
  "${cmd[@]}"
  exit 0
fi
cmd+=(
  --seeds "${seed}"
  --n_seeds "${n_seeds}"
  --n_samples "${n_samples}"
  --gpt2 "${gpt2}"
)

echo "Running: ${cmd[*]}"
"${cmd[@]}"
