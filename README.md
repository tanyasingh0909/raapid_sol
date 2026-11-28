# Grounded Financial RAG with Evidence Highlighting (RAAPID assignment)

This is a deterministic, CPU-only system. It needs no LLM, no API keys and no GPU. It answers questions over the SEC-filing corpus and boxes every operand on the PDF page. Design, ablations and error analysis are in `REPORT.md`.

## Setup

```bash
pip install -r requirements.txt        # PyMuPDF only; Python 3.10+ (developed on 3.13)
# place the provided data/ folder (corpus/, corpus_index.jsonl, dev.jsonl, test.jsonl) here
```

## Reproduce

```bash
bash run_eval.sh --input data/test.jsonl --output preds.jsonl      # builds cache/ on first run (~90 s)
bash run_eval.sh --input data/dev.jsonl  --output dev_preds.jsonl
python tools/evaluate_dev.py --preds dev_preds.jsonl
bash scripts/ablate.sh                                             # ablation table -> ablation/
```

- **Index build only:** `python src/build_index.py`.
- **Determinism:** reruns are byte-identical except for `latency_ms`. Nothing is random.
- **Route log:** each run also writes `<output>.log.jsonl`, with the route and operands behind every answer.

## Layout

| file | role |
|---|---|
| `src/pdfindex.py` | PyMuPDF word layer for all 682 PDFs (`cache/words.pkl`) |
| `src/layout.py` | lines → table rows (label, numeric cells, year headers), two-column gutter split |
| `src/store.py` | table facts, restatement-table parser, box trimming |
| `src/entities.py` | company resolution, including name variants (e.g. `Altria` / `Altria Group, Inc.`) |
| `src/solve.py` | router, templated solvers, supersession rule, instruction stripping |
| `src/finqa.py` | free-form questions: operation detection, operand search over rows and prose |
| `src/pipeline.py` | batch runner (concurrency 8, per-query latency) |
| `src/config.py` | ablation switches (`RAG_ABLATE=supersession,prose,...`) |
| `tools/` | the provided metric and highlighting scripts, unchanged |
