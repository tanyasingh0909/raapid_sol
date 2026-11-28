"""Build a word-level index of the corpus with PyMuPDF.

Every page is stored as a list of words (x0, y0, x1, y1, text) in PDF points with the
origin at the top-left of the displayed page: the same coordinate system the grader uses,
so any number we read off the text layer already carries its evidence box.
"""
import json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor

import pymupdf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
CACHE = os.path.join(ROOT, 'cache')


def load_meta():
    return [json.loads(l) for l in open(os.path.join(DATA, 'corpus_index.jsonl'))]


def parse_doc(meta):
    doc = pymupdf.open(os.path.join(DATA, meta['file']))
    pages = []
    for p in doc:
        ws = p.get_text('words')  # already rotation-applied, top-left origin
        pages.append([(round(w[0], 2), round(w[1], 2), round(w[2], 2), round(w[3], 2), w[4]) for w in ws])
    return meta['doc_id'], pages


def build(workers=2):
    t = time.time()
    metas = load_meta()
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for did, pages in ex.map(parse_doc, metas, chunksize=8):
            out[did] = pages
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, 'words.pkl'), 'wb') as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    return time.time() - t


def load_words():
    with open(os.path.join(CACHE, 'words.pkl'), 'rb') as f:
        return pickle.load(f)


if __name__ == '__main__':
    print('index built in %.1fs' % build(int(sys.argv[1]) if len(sys.argv) > 1 else 2))
