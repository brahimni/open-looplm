#!/usr/bin/env bash
#SBATCH --job-name=open-looplm-rigor-60m
#SBATCH --output=runs/slurm-rigor-60m-%j.out
#SBATCH --error=runs/slurm-rigor-60m-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --time=24:00:00

# Strictly pinned-manifest 60m_core rigor / RQ2 training-dynamics runner (`open_looplm`).
# Refuses to run without an explicit frozen SHARD_MANIFEST.
# Submit from repo root with cluster-specific -p <partition> --gres=gpu:1 flags:
#   sbatch -p <partition> --gres=gpu:1 --export=ALL,RUN_NAME=...,SHARD_MANIFEST=... slurms/rigor_60m.sbatch

set -euo pipefail

REPO="${OPEN_LOOPLM_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"

: "${RUN_NAME:?Must set RUN_NAME}"
: "${SHARD_MANIFEST:?Must set SHARD_MANIFEST to a frozen shard manifest JSON}"
if [[ ! -f "${SHARD_MANIFEST}" ]]; then
  echo "ERROR: SHARD_MANIFEST does not exist: ${SHARD_MANIFEST}" >&2
  exit 1
fi

PRESET="${PRESET:-60m_core}"
DATA_ROOT="${DATA_ROOT:-${REPO}/data/corpus_v1}"
TOKENS_DIR="${TOKENS_DIR:-${DATA_ROOT}/tokens}"
OUT_ROOT="${OUT_ROOT:-${REPO}/runs/rigor_60m}"
DATA_MIX="${DATA_MIX:-mix_a_marin_balanced}"
MAX_STEPS="${MAX_STEPS:-15260}"          # 15,260 * 65,536 = 1.00B tokens
NUM_STEPS="${NUM_STEPS:-4}"              # 4 for LoopLM, 1 for dense control
NORM_TYPE="${NORM_TYPE:-sandwich}"       # sandwich | pre
OPTIMIZER="${OPTIMIZER:-muon}"           # adamw | muon | dion2
LR="${LR:-6e-4}"
MUON_LR="${MUON_LR:-}"
BETA_KL="${BETA_KL:-0.1}"
BETA_KL_FINAL="${BETA_KL_FINAL:-}"
QK_NORM="${QK_NORM:-0}"                  # 0 | 1
USE_FP8="${USE_FP8:-1}"                  # 1 | 0
FP32_GA="${FP32_GA:-0}"                  # 0 | 1
NO_AFFINE="${NO_AFFINE:-0}"              # 0 | 1
SEED="${SEED:-42}"
CURRIC_PCT="${CURRIC_PCT:-0}"            # 0 or 30
EVAL_EVERY="${EVAL_EVERY:-1000}"
MILESTONE_STEPS="${MILESTONE_STEPS:-}"
EVAL_ONLY_MILESTONES="${EVAL_ONLY_MILESTONES:-1}"
EXP_ID="${EXP_ID:-}"
DECAY_STEPS=$(( MAX_STEPS / 10 ))
SAVE_EVERY="${SAVE_EVERY:-$(( MAX_STEPS < 5000 ? MAX_STEPS : 5000 ))}"

PYTHON="${REPO}/.venv/bin/python"
export HF_HOME="${HF_HOME:-${REPO}/../hf-cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd "${REPO}"
OUT_DIR="${OUT_ROOT}/${RUN_NAME}"
mkdir -p "${OUT_DIR}"

ARGS=(
  --preset "${PRESET}"
  --vocab-size 49152
  --tokenizer-dir "${DATA_ROOT}/tokenizer_49k"
  --tokens-dir "${TOKENS_DIR}"
  --mixture "${DATA_MIX}"
  --shard-manifest "${SHARD_MANIFEST}"
  --val-jsonl "${DATA_ROOT}/validation.jsonl"
  --eval-every "${EVAL_EVERY}"
  --val-window-mode truncate
  --dump-final-per-doc
  --seq-len 2048
  --batch-size 4
  --grad-accum 8
  --num-steps "${NUM_STEPS}"
  --norm-type "${NORM_TYPE}"
  --optimizer "${OPTIMIZER}"
  --lr "${LR}"
  --beta-kl "${BETA_KL}"
  --seed "${SEED}"
  --lr-schedule wsd
  --warmup-steps 200
  --decay-steps "${DECAY_STEPS}"
  --max-steps "${MAX_STEPS}"
  --log-every 50
  --save-every "${SAVE_EVERY}"
  --keep-last-k 2
  --output-dir "${OUT_DIR}"
)

if [[ -n "${EXP_ID}" ]]; then
  ARGS+=(--exp-id "${EXP_ID}")
fi
if [[ -n "${MUON_LR}" ]]; then
  ARGS+=(--muon-lr "${MUON_LR}")
fi
if [[ -n "${BETA_KL_FINAL}" ]]; then
  ARGS+=(--beta-kl-final "${BETA_KL_FINAL}")
fi
if [[ "${QK_NORM}" == "1" ]]; then
  ARGS+=(--qk-norm)
fi
if [[ "${USE_FP8}" == "1" ]]; then
  ARGS+=(--use-fp8)
fi
if [[ "${FP32_GA}" == "1" ]]; then
  ARGS+=(--fp32-grad-accum)
fi
if [[ "${NO_AFFINE}" == "1" ]]; then
  ARGS+=(--no-norm-affine)
fi
if [[ "${CURRIC_PCT}" -gt 0 ]]; then
  CURRIC_STEPS=$(( MAX_STEPS * CURRIC_PCT / 100 ))
  ARGS+=(--loop-curriculum-steps "${CURRIC_STEPS}" --loop-curriculum-t 2)
fi
if [[ -n "${MILESTONE_STEPS}" ]]; then
  ARGS+=(--milestone-steps "${MILESTONE_STEPS}")
  if [[ "${EVAL_ONLY_MILESTONES}" == "1" ]]; then
    ARGS+=(--eval-only-milestones)
  fi
fi

echo "=== Open-LoopLM Rigor Run: ${RUN_NAME} on $(hostname) ==="
echo "  preset=${PRESET} manifest=${SHARD_MANIFEST} mix=${DATA_MIX} T=${NUM_STEPS} norm=${NORM_TYPE} opt=${OPTIMIZER} lr=${LR} fp8=${USE_FP8} fp32ga=${FP32_GA} seed=${SEED} steps=${MAX_STEPS}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"${PYTHON}" -m open_looplm.cli_train "${ARGS[@]}"
