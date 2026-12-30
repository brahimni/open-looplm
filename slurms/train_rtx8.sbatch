#!/bin/bash
# Full-node 8-GPU pretraining launcher for LoopLM.
# Submit from repo root with cluster-specific -p <partition> --gres / --exclude flags.
#
# Usage:
#   sbatch -p <partition> --gres=gpu:8 slurms/train_rtx8.sbatch --model-config 220m_core --fast --use-fp8 ...
#SBATCH --job-name=looplm-rtx8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=384G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=runs/slurm-rtx8-%j.out

set -euo pipefail
ROOT="${OPEN_LOOPLM_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
mkdir -p "$ROOT/runs"
cd "$ROOT"

workers="${SLURM_GPUS_ON_NODE:-8}"
if [[ ${1:-} == --workers ]]; then
    workers=$2
    shift 2
fi

export OMP_NUM_THREADS=6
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
