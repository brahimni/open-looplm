#!/bin/bash
# Run LoopLM pretraining benchmark/profiler on 1 GPU.
# Usage (submit from repo root, pass -p <partition> as needed):
#   sbatch -p <partition> slurms/bench.sbatch --sweep-presets --profile
#   sbatch -p <partition> --gres=gpu:h100_80gb:1 slurms/bench.sbatch --sweep-presets --profile
#SBATCH --job-name=looplm-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm-bench-%j.out

set -euo pipefail
ROOT="${OPEN_LOOPLM_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
mkdir -p "$ROOT/runs"
cd "$ROOT"

export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1

echo "job $SLURM_JOB_ID on $(hostname): $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
.venv/bin/python -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__, 'avail', torch.cuda.is_available())"
.venv/bin/python scripts/bench_pretrain.py "$@"
