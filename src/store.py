"""Corpus store: metadata, supersession chains, table facts and page text.

A *fact* is one numeric table cell: (doc_id, page, row label, column year, value, printed text, bbox).
Restatement documents (10-K/A, 8-K Item 4.02) carry a fixed 'Line item | Fiscal period | As restated'
table and are parsed exactly.
"""
import json, os, pickle, re, time
from collections import defaultdict
from dataclasses import dataclass

from pdfindex import CACHE, DATA, load_meta, load_words
from layout import cluster_lines, page_rows, parse_num


def norm(s):
    s = s.lower().replace('’', "'").replace('“', '"').replace('”', '"')
    s = re.sub(r'\(\d\)|\([a-z]\)|\*+|(?<=[a-z])\d$', ' ', s)   # footnote markers: (1) (a) * trailing digit
    s = re.sub(r'[^a-z0-9%&]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


@dataclass
class Fact:
    doc_id: str
    page: int            # 1-based
    label: str
    context: str
    year: int
    value: float
    text: str
    bbox: tuple
    row: int             # row index on page
    col: int
    ncols: int
    restated: bool = False

    @property
    def box(self):
        return {'doc_id': self.doc_id, 'page': self.page, 'bbox': [round(x, 2) for x in trim_box(self.text, self.bbox)]}


def trim_box(text, bbox):
    """shrink a word box to the digits: '$1,503' / '(186)' / '22.6%' -> box of the number itself.
    Character widths are approximated as uniform; digits are tabular in almost every financial font."""
    x0, y0, x1, y1 = bbox
    n = len(text)
    if n <= 1:
        return bbox
    lead = len(text) - len(text.lstrip('$(−-'))
    trail = len(text) - len(text.rstrip(')%,;:*'))
    if not lead and not trail:
        return bbox
    cw = (x1 - x0) / n
    return (x0 + cw * lead * (0.0 if text[:lead] == '-' else 1.0), y0, x1 - cw * trail, y1)


def restatement_facts(doc_id, pages):
    """parse the 'Line item / Fiscal period / As restated' table of a 10-K/A or restatement notice"""
    out = []
    for pi, words in enumerate(pages):
        for li, ln in enumerate(cluster_lines(words)):
            ws = ln['w']
            for k in range(len(ws) - 2):
                if ws[k][4].lower() == 'fiscal' and re.fullmatch(r'(19|20)\d\d', ws[k + 1][4]):
                    label = ' '.join(w[4] for w in ws[:k])
                    val_w = ws[-1]
                    v = parse_num(val_w[4])
                    if label and v is not None and val_w is not ws[k + 1]:
                        out.append(Fact(doc_id, pi + 1, label, '', int(ws[k + 1][4]), v, val_w[4],
                                        tuple(val_w[:4]), li, 0, 1, restated=True))
                    break
    return out


class Store:
    def __init__(self, words=None):
        self.meta = {m['doc_id']: m for m in load_meta()}
        self.words = words if words is not None else load_words()
        self.by_company = defaultdict(list)
        for m in self.meta.values():
            self.by_company[m['company']].append(m)
        self.facts = defaultdict(list)          # doc_id -> [Fact]
        self.rows = {}                          # (doc_id, page) -> rows
        self.superseded_by = defaultdict(list)
        for m in self.meta.values():
            if m['supersedes_doc_id']:
                self.superseded_by[m['supersedes_doc_id']].append(m['doc_id'])
        self._build()

    def _build(self):
        for did, pages in self.words.items():
            m = self.meta[did]
            if m['doc_type'] != '10-K':
                self.facts[did] = restatement_facts(did, pages)
                continue
            for pi, words in enumerate(pages):
                rows = page_rows(words)
                self.rows[(did, pi + 1)] = rows
                for ri, r in enumerate(rows):
                    if r.is_header or not r.cells:
                        continue
                    if not r.label and len(r.cells) < 2:
                        continue                # a stray number in prose, not a table cell
                    for c in r.cells:
                        self.facts[did].append(Fact(did, pi + 1, r.label, r.context, c.year, c.value, c.text,
                                                    c.bbox, ri, c.col, len(r.cells)))

    def __getstate__(self):                 # words live in their own cache file
        d = dict(self.__dict__); d['words'] = None
        return d

    # ---- metadata helpers -------------------------------------------------
    def company_docs(self, company):
        return sorted(self.by_company.get(company, []), key=lambda m: m['filing_date'])

    def annual_report(self, company, fy):
        for m in self.by_company.get(company, []):
            if m['doc_type'] == '10-K' and m['fiscal_year'] == fy:
                return m['doc_id']
        return None

    def page_text(self, did, page):
        return ' '.join(w[4] for w in self.words[did][page - 1])


def store_path():
    from config import OFF
    tag = '' if 'gutter' in OFF and False else ('_nogutter' if 'gutter' in OFF else '')
    return os.path.join(CACHE, f'store{tag}.pkl')


def build_store():
    """word index (PDF parse) + table facts; returns build seconds"""
    from pdfindex import build
    t = time.time()
    if not os.path.exists(os.path.join(CACHE, 'words.pkl')):
        build(max(1, os.cpu_count() or 1))
    s = Store()
    with open(store_path(), 'wb') as f:
        pickle.dump(s, f, protocol=pickle.HIGHEST_PROTOCOL)
    return time.time() - t


def load_store():
    if not os.path.exists(store_path()):
        build_store()
    with open(store_path(), 'rb') as f:
        s = pickle.load(f)
    s.words = load_words()
    return s
