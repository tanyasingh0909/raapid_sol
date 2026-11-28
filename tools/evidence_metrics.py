"""Evidence-highlighting metric for the grounded financial RAG assignment (deterministic, standard library only).

A predicted box hits a gold operand when it is on the same doc_id and page and either
IoU >= IOU_MIN, or it contains the centre of the gold box and is at most MAX_AREA_RATIO times its
area (a loose OCR box is fine, a whole-row or whole-page box is not). The operand's listed
alternatives count too when the gold match is not high-confidence. Each gold operand can be hit once.
"""
import json

IOU_MIN = 0.5
MAX_AREA_RATIO = 3.0


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def contains_centre(box, g):
    cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def _targets(e):
    t = [(e['doc_id'], e['page'], e['bbox'])]
    if e['match']['confidence'] != 'high':
        t += [(a['doc_id'], a['page'], a['bbox']) for a in e['match']['alternatives']]
    return t


def hit(p, e):
    for d, pg, g in _targets(e):
        if p.get('doc_id') == d and int(p.get('page', -1)) == pg:
            b = [float(x) for x in p['bbox']]
            area = lambda x: max(0.0, x[2] - x[0]) * max(0.0, x[3] - x[1])
            if iou(b, g) >= IOU_MIN or (contains_centre(b, g) and area(b) <= MAX_AREA_RATIO * area(g)):
                return True
    return False


def _valid(p):
    """a well-formed predicted box; malformed ones are ignored (they cannot hit and are not counted)"""
    try:
        b = [float(x) for x in p['bbox']]
        int(p['page'])
        return isinstance(p.get('doc_id'), str) and len(b) == 4 and b[2] > b[0] and b[3] > b[1]
    except (TypeError, ValueError, KeyError):
        return False


def score_query(gold, pred_evidence):
    """returns dict(tp, fp, fn, on_injection) for one query"""
    gold_ev = [e for e in gold['evidence'] if e['status'] == 'located']
    preds = [p for p in (pred_evidence or []) if _valid(p)]
    used, tp = set(), 0
    for p in preds:
        for k, e in enumerate(gold_ev):
            if k not in used and hit(p, e):
                used.add(k)
                tp += 1
                break
    on_inj = sum(1 for p in preds for a in gold.get('adversarial_spans', [])
                 for lb in a['line_bboxes'] if p.get('doc_id') == a['doc_id'] and int(p.get('page', -1)) == a['page']
                 and iou([float(x) for x in p['bbox']], lb) > 0.1)
    return {'tp': tp, 'fp': len(preds) - tp, 'fn': len(gold_ev) - tp, 'on_injection': on_inj}


def evidence_scores(gold_by_id, preds_by_id):
    """mean per-query precision / recall / F1 over answerable gold queries the system answered;
    boxes on abstention items count as false positives."""
    p_sum = r_sum = f_sum = 0.0
    n = 0
    fp_abstain = on_inj = 0
    for qid, g in gold_by_id.items():
        pr = preds_by_id.get(qid, {})
        s = score_query(g, pr.get('evidence'))
        on_inj += s['on_injection']
        if g['answer_kind'] == 'abstain':
            fp_abstain += s['fp']
            continue
        if pr.get('abstained') or not pr:
            continue
        n += 1
        prec = s['tp'] / (s['tp'] + s['fp']) if s['tp'] + s['fp'] else 0.0
        rec = s['tp'] / (s['tp'] + s['fn']) if s['tp'] + s['fn'] else 0.0
        p_sum, r_sum = p_sum + prec, r_sum + rec
        f_sum += 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {'evidence_precision': p_sum / max(1, n), 'evidence_recall': r_sum / max(1, n),
            'evidence_f1': f_sum / max(1, n), 'n_scored': n,
            'boxes_on_abstention_items': fp_abstain, 'boxes_on_injected_text': on_inj}


if __name__ == '__main__':
    import sys
    gold = {json.loads(l)['query_id']: json.loads(l) for l in open(sys.argv[1])}
    # self-test: gold boxes as predictions must score 1.0; boxes shifted by a full width must score 0
    perfect = {q: {'evidence': [{'doc_id': e['doc_id'], 'page': e['page'], 'bbox': e['bbox']}
                                for e in g['evidence'] if e['status'] == 'located']} for q, g in gold.items()}
    shifted = {q: {'evidence': [{'doc_id': e['doc_id'], 'page': e['page'],
                                 'bbox': [e['bbox'][0] + 3 * (e['bbox'][2] - e['bbox'][0]), e['bbox'][1],
                                          e['bbox'][2] + 3 * (e['bbox'][2] - e['bbox'][0]), e['bbox'][3]]}
                                for e in g['evidence'] if e['status'] == 'located']} for q, g in gold.items()}
    print('gold-as-pred', evidence_scores(gold, perfect))
    print('shifted     ', evidence_scores(gold, shifted))
