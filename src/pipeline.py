"""End-to-end runner: questions in, preds.jsonl out, at a fixed concurrency.

  python src/pipeline.py --input data/test.jsonl --output preds.jsonl [--concurrency 8]

Latency is measured per query, end to end (routing, retrieval, arithmetic and evidence boxes),
while the whole batch runs on a pool of `concurrency` workers.
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from store import load_store            # noqa: E402
from solve import Solver                # noqa: E402


def predict(solver, q):
    t0 = time.perf_counter()
    try:
        r = solver.solve(q['question'])
    except Exception as e:              # never lose a query; log and abstain
        from solve import Result
        r = Result(route='error', note=repr(e))
    ev = [] if r.abstained else [f.box for f in r.facts]
    cites = [] if r.abstained else sorted({f.doc_id for f in r.facts})
    lat = (time.perf_counter() - t0) * 1000
    return {'query_id': q['query_id'], 'answer': str(r.answer), 'abstained': r.abstained, 'citations': cites,
            'evidence': ev, 'latency_ms': round(lat, 3), 'prompt_tokens': 0, 'completion_tokens': 0,
            'estimated_cost_usd': 0.0}, {'query_id': q['query_id'], 'route': r.route, 'note': r.note,
                                          'facts': [(f.doc_id, f.page, f.label, f.year, f.text) for f in r.facts]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--concurrency', type=int, default=8)
    ap.add_argument('--log', default=None, help='optional JSONL with the route and operands of every answer')
    a = ap.parse_args()
    t = time.time()
    solver = Solver(load_store())
    load_s = time.time() - t
    qs = [json.loads(l) for l in open(a.input) if l.strip()]
    t = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(lambda q: predict(solver, q), qs))
    wall = time.time() - t
    with open(a.output, 'w') as f:
        for p, _ in res:
            f.write(json.dumps(p) + '\n')
    if a.log:
        with open(a.log, 'w') as f:
            for _, l in res:
                f.write(json.dumps(l) + '\n')
    lat = sorted(p['latency_ms'] for p, _ in res)
    pct = lambda q: lat[min(len(lat) - 1, int(round(q * (len(lat) - 1))))]
    print(json.dumps({'n': len(qs), 'load_s': round(load_s, 2), 'wall_s': round(wall, 2),
                      'mean_ms': round(sum(lat) / len(lat), 3), 'p50_ms': pct(.5), 'p95_ms': pct(.95)}))


if __name__ == '__main__':
    main()
