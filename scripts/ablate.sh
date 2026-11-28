#!/usr/bin/env bash
# Cumulative ablation on dev: each step turns one more feature ON. Writes ablation/*.txt
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p ablation
ALL="supersession,clean,ops,prose,gutter,guess,generic"
steps=(
  "A0_baseline|supersession,clean,ops,prose,gutter,guess,generic"
  "A1_+supersession|clean,ops,prose,gutter,guess,generic"
  "A2_+injection_strip|ops,prose,gutter,guess,generic"
  "A3_+finqa_ops|prose,gutter,guess,generic"
  "A4_+prose_numbers|gutter,guess,generic"
  "A5_+two_column_split|guess,generic"
  "A6_+answer_named_filing+generic|"
)
for s in "${steps[@]}"; do
  name="${s%%|*}"; off="${s#*|}"
  RAG_ABLATE="$off" python3 src/pipeline.py --input data/dev.jsonl --output "ablation/$name.jsonl" > "ablation/$name.timing"
  python3 tools/evaluate_dev.py --preds "ablation/$name.jsonl" > "ablation/$name.txt"
  echo "$name done"
done
