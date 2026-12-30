#!/usr/bin/env bash
#SBATCH --job-name=open-looplm-1b-bench
#SBATCH --output=runs/slurm-1b-8gpu-bench-%j.out
#SBATCH --error=runs/slurm-1b-8gpu-bench-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=01:30:00

# Steady-state 1B LoopLM DDP throughput benchmark (30 steps: 5 warmup + 25 timed steps).
# Submit from repo root with cluster-specific -p <partition> --gres=gpu:<N> flags.

set -euo pipefail

REPO="${OPEN_LOOPLM_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
PYTHON="${REPO}/.venv/bin/python"
TORCHRUN="${REPO}/.venv/bin/torchrun"
DATA_ROOT="${DATA_ROOT:-${REPO}/data/corpus_v1}"
MANIFEST="${1:-${DATA_ROOT}/frozen_60b_manifest.json}"
OUT_BASE="${REPO}/runs/bench_1b_8gpu"

export HF_HOME="${HF_HOME:-${REPO}/../hf-cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd "${REPO}"
mkdir -p "${OUT_BASE}"

NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "=== 1B Multi-GPU DDP Benchmark (${NGPU} GPUs, open_looplm) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_cfg() {
  local name="$1"
  local bsz="$2"
  local accum="$3"
  local steps="$4"
  shift 4
  local out_dir="${OUT_BASE}/${name}"
  rm -rf "${out_dir}"
  mkdir -p "${out_dir}"
  echo ""
  echo "--- 1B DDP [${NGPU} GPUs]: ${name} (B=${bsz}, accum=${accum}, extra=$*) ---"
  if "${TORCHRUN}" --standalone --nproc_per_node="${NGPU}" -m open_looplm.cli_train \
      --preset 1b \
      --vocab-size 49152 \
      --tokenizer-dir "${DATA_ROOT}/tokenizer_49k" \
      --tokens-dir "${DATA_ROOT}/tokens" \
      --mixture mix_a_marin_balanced \
      --shard-manifest "${MANIFEST}" \
      --seq-len 2048 \
      --batch-size "${bsz}" \
      --grad-accum "${accum}" \
      --num-steps 4 \
      --use-fp8 --norm-type sandwich --optimizer muon \
      --lr 3e-4 --lr-schedule wsd --warmup-steps 5 --decay-steps 5 \
      --max-steps "${steps}" --log-every 5 --save-every "${steps}" --keep-last-k 2 \
      --seed 42 \
      --output-dir "${out_dir}" "$@"; then
    "${PYTHON}" -c "
import json, statistics
rows = [json.loads(l) for l in open('${out_dir}/metrics.jsonl') if 'tok_s' in l]
steady = [r for r in rows if r['step'] >= 10]
if steady:
    med_tps = statistics.median(r['tok_s'] for r in steady)
    mean_tps = statistics.mean(r['tok_s'] for r in steady)
    med_mfu = statistics.median(r['mfu'] for r in steady)
    peak_gb = max(r.get('peak_vram_gb', 0) for r in steady)
    print(f'[STEADY {len(steady)} windows, steps 10..{steady[-1][\"step\"]}] ${name}: median={med_tps:,.0f} tok/s | mean={mean_tps:,.0f} tok/s | MFU={med_mfu:.1f}% | peak={peak_gb:.1f} GB')
"
    echo "[OK] ${name}"
  else
    echo "[FAILED / OOM] ${name}"
  fi
}

# Production DDP configs (native overlapped BF16 bucketed allreduce + larger global batch to amortize PCIe)
run_cfg no_ckpt_b2_prod 2 16 20
run_cfg ckpt_loop_b4_prod 4 8 20 --grad-checkpoint --ckpt-mode loop
run_cfg no_ckpt_b1_fp32ga 1 8 20 --fp32-grad-accum

echo ""
echo "--- Verifying --resume-from (step 20 -> step 24) on no_ckpt_b2_prod ---"
"${TORCHRUN}" --standalone --nproc_per_node="${NGPU}" -m open_looplm.cli_train \
  --preset 1b \
  --vocab-size 49152 \
  --tokenizer-dir "${DATA_ROOT}/tokenizer_49k" \
  --tokens-dir "${DATA_ROOT}/tokens" \
  --mixture mix_a_marin_balanced \
  --shard-manifest "${MANIFEST}" \
  --seq-len 2048 \
  --batch-size 2 \
  --grad-accum 16 \
  --num-steps 4 \
  --use-fp8 --norm-type sandwich --optimizer muon \
  --lr 3e-4 --lr-schedule wsd --warmup-steps 5 --decay-steps 5 \
  --max-steps 24 --log-every 2 --save-every 24 --keep-last-k 2 \
  --seed 42 \
  --resume-from "${OUT_BASE}/no_ckpt_b2_prod/checkpoints/ckpt_0000020.pt" \
  --output-dir "${OUT_BASE}/no_ckpt_b2_prod"

echo "=== 1B 8-GPU BENCHMARK COMPLETE ==="
