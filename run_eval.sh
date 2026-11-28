#!/usr/bin/env bash
# Reproduce predictions:  bash run_eval.sh --input data/test.jsonl --output preds.jsonl
# Builds the corpus index on first run (cache/), then answers every question at concurrency 8.
set -euo pipefail
cd "$(dirname "$0")"
INPUT=data/test.jsonl; OUTPUT=preds.jsonl; CONC=8
while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) INPUT="$2"; shift 2;;
    --output) OUTPUT="$2"; shift 2;;
    --concurrency) CONC="$2"; shift 2;;
    *) echo "unknown argument $1"; exit 1;;
  esac
done
export PYTHONHASHSEED=0
if [[ ! -f cache/store.pkl ]]; then
  python3 src/build_index.py
fi
python3 src/pipeline.py --input "$INPUT" --output "$OUTPUT" --concurrency "$CONC" --log "${OUTPUT%.jsonl}.log.jsonl"
