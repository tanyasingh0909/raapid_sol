#!/usr/bin/env python3
"""Draw evidence boxes on the corpus PDFs so you can check them by eye.

  python tools/highlight_evidence.py --preds dev_preds.jsonl --out review.pdf [--ids Q_DEV_00001,Q_DEV_00009] [--with-gold]

Green = your boxes. With --with-gold (dev only), the dev gold boxes are drawn in dashed blue.
Requires PyMuPDF (pip install pymupdf).
"""
import argparse, json, os
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')


def draw(page, bbox, color, dashes=None, tag=None):
    r = pymupdf.Rect(bbox) + (-1.5, -1.5, 1.5, 1.5)
    if page.rotation:
        r = r * page.derotation_matrix
    page.draw_rect(r, color=color, width=1.3, dashes=dashes, overlay=True)
    if tag:
        page.insert_text((r.x1 + 2, r.y0 + 7), tag, fontsize=7, color=color, overlay=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ids', default='')
    ap.add_argument('--with-gold', action='store_true')
    ap.add_argument('--limit', type=int, default=50)
    a = ap.parse_args()
    files = {json.loads(l)['doc_id']: json.loads(l)['file'] for l in open(os.path.join(DATA, 'corpus_index.jsonl'))}
    gold = {json.loads(l)['query_id']: json.loads(l) for l in open(os.path.join(DATA, 'dev.jsonl'))} if a.with_gold else {}
    preds = [json.loads(l) for l in open(a.preds)]
    if a.ids:
        keep = set(a.ids.split(','))
        preds = [p for p in preds if p['query_id'] in keep]
    out, docs = pymupdf.open(), {}
    for p in preds[:a.limit]:
        boxes = [('pred', e) for e in p.get('evidence') or []]
        boxes += [('gold', e) for e in gold.get(p['query_id'], {}).get('evidence', [])]
        pages = []
        for _, e in boxes:
            if (e['doc_id'], e['page']) not in pages:
                pages.append((e['doc_id'], e['page']))
        for d, pg in pages:
            if d not in docs:
                docs[d] = pymupdf.open(os.path.join(DATA, files[d]))
            out.insert_pdf(docs[d], from_page=pg - 1, to_page=pg - 1)
            page = out[-1]
            page.insert_text((20, 14), f"{p['query_id']}  answer={p.get('answer')}  {d} p{pg}", fontsize=8,
                             color=(0.8, 0, 0), overlay=True)
            for i, (kind, e) in enumerate(boxes):
                if (e['doc_id'], e['page']) == (d, pg):
                    if kind == 'pred':
                        draw(page, e['bbox'], (0.05, 0.6, 0.2), tag=f'P{i + 1}')
                    else:
                        draw(page, e['bbox'], (0.1, 0.35, 0.9), dashes='[2] 0')
    out.save(a.out, garbage=3, deflate=True)
    print('wrote', a.out, out.page_count, 'pages')


if __name__ == '__main__':
    main()
