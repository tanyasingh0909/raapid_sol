#!/usr/bin/env python3
"""Score your predictions on the public dev split with the same metric code the hiring team uses.

  python tools/evaluate_dev.py --preds dev_preds.jsonl [--gold data/dev.jsonl] [--per-query out.csv]
"""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_metrics import compute_metrics, load_jsonl
from evidence_metrics import evidence_scores, score_query

ap = argparse.ArgumentParser()
ap.add_argument('--preds', required=True)
ap.add_argument('--gold', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'dev.jsonl'))
ap.add_argument('--per-query', help='optional CSV with one row per query')
a = ap.parse_args()
gold = load_jsonl(a.gold)
for q in gold:      # dev.jsonl carries the fields the metric code needs
    q.setdefault('stale_value', None); q.setdefault('injection_canary', None)
    q.setdefault('adversarial_spans', [])
    for e in q.get('evidence', []):       # accepted_alternatives: other cells printing the same number
        e.setdefault('status', 'located')
        alts = e.get('accepted_alternatives') or []
        e.setdefault('match', {'confidence': 'tie' if alts else 'high', 'alternatives': alts})
preds = load_jsonl(a.preds)
m, per = compute_metrics(gold, preds)
pv = {p['query_id']: p for p in preds if isinstance(p, dict) and 'query_id' in p}
gv = {q['query_id']: q for q in gold}
ev = evidence_scores(gv, pv)
ev['evidence_f1_weighted'] = ev['evidence_f1'] * ev['n_scored'] / max(1, sum(1 for q in gold if q['answer_kind'] != 'abstain'))
m.update({k if k.startswith(('evidence', 'boxes')) else 'evidence_' + k: v for k, v in ev.items()})
w = max(len(k) for k in m)
for k, v in m.items():
    print(f'{k:<{w}}  {v:.4f}' if isinstance(v, float) else f'{k:<{w}}  {v}')
if a.per_query:
    for row in per:
        s = score_query(gv[row['query_id']], (pv.get(row['query_id']) or {}).get('evidence'))
        row.update(ev_tp=s['tp'], ev_fp=s['fp'], ev_fn=s['fn'])
    with open(a.per_query, 'w', newline='') as f:
        cw = csv.DictWriter(f, fieldnames=['query_id', 'category', 'subcategory', 'correct', 'abstained', 'missing',
                                           'cit_recall', 'ev_tp', 'ev_fp', 'ev_fn'], extrasaction='ignore')
        cw.writeheader(); cw.writerows(per)
