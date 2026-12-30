#!/usr/bin/env bash
#SBATCH --job-name=eval-open-base
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=runs/slurm-eval-open-baselines-%j.out
#SBATCH --error=runs/slurm-eval-open-baselines-%j.out

# Step 3B Open Dense Baseline Evals on Frozen validation.jsonl (token-matched ~35B & ~50B).
# Submit from repo root with cluster-specific -p <partition> --gres=gpu:1 flags.
#   - EleutherAI/pythia-1.4b @ step17000 (35.7B) & step24000 (50.3B)
#   - allenai/OLMo-1B-0724-hf @ step17000-tokens35B (35B) & step24000-tokens50B (50B)
#   - Re-verify fixed sliding-window paired 448-doc bootstrap CI for arm2 vs arm5.

set -euo pipefail

REPO="${OPEN_LOOPLM_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
PYTHON="${REPO}/.venv/bin/python"
DATA_ROOT="${DATA_ROOT:-${REPO}/data/corpus_v1}"
OUT_DIR="${REPO}/runs/open_baselines"
mkdir -p "${OUT_DIR}"

export HF_HOME="${HF_HOME:-${REPO}/../hf-cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

cd "${REPO}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for SPEC in \
  "EleutherAI/pythia-1.4b:step17000:pythia_1.4b_35b" \
  "EleutherAI/pythia-1.4b:step24000:pythia_1.4b_50b" \
  "allenai/OLMo-1B-0724-hf:step17000-tokens35B:olmo_1b_0724_35b" \
  "allenai/OLMo-1B-0724-hf:step24000-tokens50B:olmo_1b_0724_50b"
do
  IFS=":" read -r REPO_ID REV TAG <<< "${SPEC}"
  for WMODE in truncate sliding; do
    "${PYTHON}" scripts/eval_hf_baselines.py \
      --model-id "${REPO_ID}" \
      --revision "${REV}" \
      --validation-path "${DATA_ROOT}/validation.jsonl" \
      --max-seq-len 2048 \
      --window-mode "${WMODE}" \
      --output-json "${OUT_DIR}/${TAG}_${WMODE}.json"
  done
done

echo "=== OPEN BASELINES EVAL COMPLETE ==="
