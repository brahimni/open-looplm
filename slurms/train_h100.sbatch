#!/bin/bash
# Multi-GPU H100 pretraining launcher for LoopLM (4x or 8x H100 80GB).
# Submit from repo root with cluster-specific -p <partition> --gres=gpu:h100_80gb:4 flags.
# Usage:
#   sbatch -p <partition> slurms/train_h100.sbatch --model-config 145m --fast --optimizer muon --norm-type sandwich ...
#   sbatch -p <partition> --gres=gpu:h100_80gb:8 slurms/train_h100.sbatch --workers 8 --model-config 1b --fast ...
#SBATCH --job-name=looplm-pretrain
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=runs/slurm-train-%j.out

set -euo pipefail
ROOT="${OPEN_LOOPLM_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
mkdir -p "$ROOT/runs"
cd "$ROOT"

workers=4
if [[ ${1:-} == --workers ]]; then
    workers=$2
    shift 2
fi

export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="${HF_HOME:-${ROOT}/../hf-cache}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "job $SLURM_JOB_ID on $(hostname) ($workers GPUs): $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

forward_stop() {
    if [[ -n "${child:-}" ]]; then
        pkill -USR1 -P "$child" 2>/dev/null || kill -USR1 "$child" 2>/dev/null || true
    fi
}
trap forward_stop USR1 TERM

.venv/bin/torchrun --standalone --nproc_per_node="$workers" -m open_looplm.cli_train "$@" &
child=$!
wait "$child"
