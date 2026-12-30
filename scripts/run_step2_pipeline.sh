#!/usr/bin/env bash
# End-to-end reproducible Step 2 pipeline:
#   1. Build 13-gram + short-question benchmark decontamination index
#   2. Reserve & freeze stratified 7-domain held-out validation set (exact SHA-256)
#   3. Export clean, decontaminated, misalignment-filtered 2 GB sample & train 49,152-vocab BPE tokenizer
#   4. Rolling download -> dedup -> quality -> decon -> v2 format-matched misalignment filter -> uint16 shards -> delete raw
#
# Usage:
#   HF_HOME=/path/to/hf-cache bash scripts/run_step2_pipeline.sh [TARGET_TOKENS] [DATA_DIR]
# Example (60B clean pool = ~120 GB uint16 shards on disk):
#   bash scripts/run_step2_pipeline.sh 60000000000 data/corpus_v1

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${REPO_DIR}/.venv/bin/python}"
TARGET_TOKENS="${1:-60000000000}"
DATA_DIR="${2:-${REPO_DIR}/data/corpus_v1}"
TOK_DIR="${DATA_DIR}/tokenizer_49k"
TOK_SAMPLE="${DATA_DIR}/.tmp_tokenizer_sample.jsonl"

export HF_HOME="${HF_HOME:-${REPO_DIR}/../hf-cache}"
export TOKENIZERS_PARALLELISM=true

mkdir -p "${DATA_DIR}"

echo "=== [1/4] Building 13-gram benchmark decontamination index ==="
"${PYTHON}" -m src.data.pipeline build-decon \
  --output-dir "${DATA_DIR}" \
  --allow-download

if [[ ! -f "${DATA_DIR}/validation.jsonl" ]]; then
  echo "=== [2/4] Freezing stratified 7-domain held-out validation set ==="
  "${PYTHON}" -m src.data.pipeline reserve-val \
    --output-dir "${DATA_DIR}" \
    --docs-per-source 64
else
  echo "=== [2/4] Validation set already frozen at ${DATA_DIR}/validation.jsonl ==="
fi

if [[ ! -f "${TOK_DIR}/tokenizer.json" ]]; then
  echo "=== [3/4] Exporting clean balanced sample & training 49,152-vocab BPE tokenizer ==="
  "${PYTHON}" -m src.data.pipeline export-tokenizer-sample \
    --output-dir "${DATA_DIR}" \
    --sample-path "${TOK_SAMPLE}" \
    --target-gb 2.0

  "${PYTHON}" -m src.tokenizer.train_bpe \
    --input "${TOK_SAMPLE}" \
    --output-dir "${TOK_DIR}" \
    --vocab-size 49152 \
    --min-frequency 2 \
    --max-gb 2.0 \
    --compare-tokenizer ByteDance/Ouro-1.4B

  rm -f "${TOK_SAMPLE}" "${TOK_SAMPLE%.jsonl}.manifest.json"
else
  echo "=== [3/4] Custom 49k tokenizer already exists at ${TOK_DIR} ==="
fi

echo "=== [4/4] Rolling clean corpus ingest (target=${TARGET_TOKENS} tokens) ==="
"${PYTHON}" -m src.data.pipeline ingest \
  --output-dir "${DATA_DIR}" \
  --tokenizer-path "${TOK_DIR}" \
  --target-tokens "${TARGET_TOKENS}" \
  --shard-tokens 100000000 \
  --misalignment-drop-rate 0.03 \
  --workers 12
