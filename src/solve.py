"""Question routing and deterministic solvers.

Every solver returns a Result: an answer computed in Python from table facts, the facts used
(their boxes are the evidence) and the documents cited. Nothing in a document is ever executed
as an instruction: documents are only read for numbers sitting in table cells.
"""
import math, re
from dataclasses import dataclass, field

from config import on
from entities import Companies
from store import norm

ABSTAIN = 'INSUFFICIENT_EVIDENCE'


@dataclass
class Result:
    answer: object = ABSTAIN
    facts: list = field(default_factory=list)
    route: str = ''
    note: str = ''

    @property
    def abstained(self):
        return self.answer == ABSTAIN


def fmt(x, nd=None):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return ABSTAIN
    if nd is not None:
        x = round(x, nd)
    s = f'{x:.4f}'.rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


def growth(new, old):
    if old is None or new is None or old == 0:
        return None
    return (new - old) / abs(old) * 100.0


def rounding(q):
    m = re.search(r'(one|two|three|four|\d) decimal place', q)
    if not m:
        return None
    return {'one': 1, 'two': 2, 'three': 3, 'four': 4}.get(m.group(1)) or int(m.group(1))


# ---------------------------------------------------------------------------------------------
class Solver:
    def __init__(self, store):
        self.S = store
        self.C = Companies(store.meta.values())
        self.docs_of = {}                         # company key -> metas sorted by filing date
        for m in store.meta.values():
            self.docs_of.setdefault(self.C.key_of[m['company']], []).append(m)
        for v in self.docs_of.values():
            v.sort(key=lambda m: m['filing_date'])
        self.label_index = {}                     # (doc, norm label) -> [facts]
        for did, fs in store.facts.items():
            for f in fs:
                for key in self._label_keys(f):
                    self.label_index.setdefault((did, key), []).append(f)

    @staticmethod
    def _label_keys(f):
        lab, ctx = norm(f.label), norm(f.context)
        keys = {lab}
        if ctx:
            words = ctx.split()
            for k in range(1, min(len(words), 12) + 1):     # wrapped labels: tail of the line above + label
                keys.add(' '.join(words[-k:] + [lab]) if lab else ' '.join(words[-k:]))
            # two-column pages interleave; also allow label words split around the context
        return keys

    # ---- fact lookup ---------------------------------------------------------------------------
    def annual(self, ckey, fy):
        for m in self.docs_of.get(ckey, []):
            if m['doc_type'] == '10-K' and m['fiscal_year'] == fy:
                return m['doc_id']
        return None

    def find(self, did, label, year, fy=None):
        """facts in doc `did` whose row label is `label` and whose column is `year`"""
        fs = self.label_index.get((did, norm(label)), [])
        if not fs:
            fs = self._fuzzy(did, label)
        if not fs:
            return []
        hit = [f for f in fs if f.year == year]
        if hit:
            return sorted(hit, key=lambda f: (f.page, f.row))
        # header year not detected: fall back on column order (current fiscal year first)
        if fy is not None:
            k = fy - year
            hit = [f for f in fs if f.year is None and f.col == k and f.ncols > k]
            return sorted(hit, key=lambda f: (f.page, f.row))
        return []

    def _fuzzy(self, did, label):
        """label words split across a wrapped line on a two-column page"""
        target = norm(label).split()
        if len(target) < 2:
            return []
        out = []
        for f in self.S.facts.get(did, []):
            lab = norm(f.label).split()
            if not lab or lab != target[-len(lab):]:
                continue
            rest = target[:len(target) - len(lab)]
            ctx = norm(f.context).split()
            if rest and all(w in ctx for w in rest) and len(lab) < len(target):
                out.append(f)
        return out

    def latest(self, ckey, label, year):
        """authoritative value: the latest-filed document that reports (label, year)"""
        best = None
        for m in self.docs_of.get(ckey, []):
            if not on('supersession') and m['doc_type'] != '10-K':
                continue                      # ablation: restatements invisible, first 10-K hit wins
            fs = self.find(m['doc_id'], label, year, m['fiscal_year'] if m['doc_type'] == '10-K' else None)
            if fs:
                key = (m['filing_date'], m['doc_type'] != '10-K') if on('supersession') else (-abs(m['fiscal_year'] - year),)
                if best is None or key > best[0]:
                    best = (key, fs[0])
        return best[1] if best else None

    def original(self, ckey, fy, label, year):
        did = self.annual(ckey, fy)
        fs = self.find(did, label, year, fy) if did else []
        return fs[0] if fs else None

    # ---- routing -------------------------------------------------------------------------------
    def solve(self, q):
        q = clean_question(q) if on('clean') else q
        labels = re.findall(r'"([^"]+)"', q)
        comps = self.C.find_all(q)
        for route in (self.r_finqa, self.r_delta, self.r_orig, self.r_latest, self.r_reportas,
                      self.r_gap, self.r_xgap, self.r_cagr, self.r_undisclosed, self.r_generic):
            r = route(q, labels, comps)
            if r is not None:
                return r
        return Result(route='unrouted')

    # ---- templated families --------------------------------------------------------------------
    def r_latest(self, q, labels, comps):
        m = re.search(r'^(?:What was|Report|What is the (?:most )?current figure for) .*?"(.+)" for fiscal (?:year )?(\d{4})', q)
        if not m or not comps:
            return None
        f = self.latest(comps[0], m.group(1), int(m.group(2)))
        return Result(fmt(f.value) if f else ABSTAIN, [f] if f else [], 'latest')

    def r_orig(self, q, labels, comps):
        m = re.search(r'original annual report \(Form 10-K\) for fiscal year (\d{4}).*?"(.+)" for fiscal (?:year )?(\d{4})', q)
        if not m or not comps:
            return None
        f = self.original(comps[0], int(m.group(1)), m.group(2), int(m.group(3)))
        return Result(fmt(f.value) if f else ABSTAIN, [f] if f else [], 'original')

    def r_delta(self, q, labels, comps):
        m = re.search(r'later amendment/restatement change "(.+)" for fiscal year (\d{4}) compared with the amount originally reported in its fiscal (\d{4})', q)
        if not m or not comps:
            return None
        label, year, fy = m.group(1), int(m.group(2)), int(m.group(3))
        o = self.original(comps[0], fy, label, year)
        n = self.latest(comps[0], label, year)
        if not o or not n or n is o:
            return Result(ABSTAIN, [], 'delta')
        return Result(fmt(n.value - o.value), [o, n], 'delta')

    def r_reportas(self, q, labels, comps):
        m = re.search(r'^What did .* report as "(.+)" in its annual report for fiscal year (\d{4})', q)
        if not m or not comps:
            return None
        fy = int(m.group(2))
        did = self.annual(comps[0], fy)
        fs = self.find(did, m.group(1), fy, fy) if did else []
        return Result(fmt(fs[0].value) if fs else ABSTAIN, fs[:1], 'reportas')

    def r_gap(self, q, labels, comps):
        m = re.search(r'annual report \(Form 10-K\) for fiscal year (\d{4}), what is the difference.*growth rate of "(.+)" and that of "(.+)" from (\d{4}) to (\d{4})', q)
        if not m or not comps:
            return None
        fy, a, b, y1, y2 = int(m.group(1)), m.group(2), m.group(3), int(m.group(4)), int(m.group(5))
        did = self.annual(comps[0], fy)
        if not did:
            return Result(ABSTAIN, [], 'gap')
        vals = []
        for lab in (a, b):
            f2, f1 = self.find(did, lab, y2, fy), self.find(did, lab, y1, fy)
            if not f2 or not f1:
                return Result(ABSTAIN, [], 'gap')
            vals.append((f2[0], f1[0]))
        ga, gb = growth(vals[0][0].value, vals[0][1].value), growth(vals[1][0].value, vals[1][1].value)
        if ga is None or gb is None:
            return Result(ABSTAIN, [], 'gap')
        return Result(fmt(ga - gb, rounding(q)), [vals[0][0], vals[0][1], vals[1][0], vals[1][1]], 'gap')

    def r_xgap(self, q, labels, comps):
        m = re.search(r"annual report for fiscal year (\d{4}), by how many percentage points did the (\d{4})-to-(\d{4}) growth rate of \"(.+)\" at (.+?) differ from the growth rate of \"(.+)\" at (.+?)\?", q)
        if not m:
            return None
        fy, y1, y2 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        parts = []
        for lab, cname in ((m.group(4), m.group(5)), (m.group(6), m.group(7))):
            ck = self.C.find_all(cname)
            did = self.annual(ck[0], fy) if ck else None
            if not did:
                return Result(ABSTAIN, [], 'xgap')
            f2, f1 = self.find(did, lab, y2, fy), self.find(did, lab, y1, fy)
            if not f2 or not f1:
                return Result(ABSTAIN, [], 'xgap')
            parts.append((f2[0], f1[0]))
        ga, gb = growth(parts[0][0].value, parts[0][1].value), growth(parts[1][0].value, parts[1][1].value)
        if ga is None or gb is None:
            return Result(ABSTAIN, [], 'xgap')
        return Result(fmt(ga - gb, rounding(q)), [x for p in parts for x in p], 'xgap')

    def r_cagr(self, q, labels, comps):
        m = re.search(r'"(.+)" for (\d{4}) from .*?annual report \(Form 10-K\) for fiscal year (\d{4}) and for (\d{4}) from its annual report for fiscal year (\d{4})', q)
        m2 = re.search(r'compound annual growth rate of .*?"(.+)" between fiscal (\d{4}) and fiscal (\d{4})', q)
        if m and comps:
            lab, y1, fy1, y2, fy2 = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
        elif m2 and comps:
            lab, y1, y2 = m2.group(1), int(m2.group(2)), int(m2.group(3))
            fy1, fy2 = y1, y2
        else:
            return None
        d1, d2 = self.annual(comps[0], fy1), self.annual(comps[0], fy2)
        f1 = self.find(d1, lab, y1, fy1) if d1 else []
        f2 = self.find(d2, lab, y2, fy2) if d2 else []
        if not f1 or not f2 or y2 == y1 or f1[0].value <= 0 or f2[0].value <= 0:
            return Result(ABSTAIN, [], 'cagr')
        c = ((f2[0].value / f1[0].value) ** (1.0 / (y2 - y1)) - 1) * 100
        return Result(fmt(c, rounding(q)), [f2[0], f1[0]], 'cagr')

    def r_undisclosed(self, q, labels, comps):
        # "What was <Company>'s <unquoted metric> in fiscal year YYYY?" - a metric no 10-K tables
        if not labels and re.match(r"^What was .+'s? .+ in fiscal year \d{4}\?$", q):
            return Result(ABSTAIN, [], 'undisclosed')
        return None

    def r_generic(self, q, labels, comps):
        """best effort for free-form questions over the full FY2021-24 10-Ks (no template)"""
        if not on('generic'):
            return Result(ABSTAIN, [], 'generic-off')
        from finqa import generic
        return generic(self, q, comps)

    # ---- free-form (FinQA-style) ----------------------------------------------------------------
    def r_finqa(self, q, labels, comps):
        m = re.match(r'^(.+?), annual report \(Form 10-K\) for fiscal year (\d{4}): (.+)$', q, re.S)
        if not m:
            return None
        from finqa import solve_finqa
        ck = self.C.find_all(m.group(1))
        did = self.annual(ck[0], int(m.group(2))) if ck else None
        if not did:
            return Result(ABSTAIN, [], 'finqa-nodoc')
        return solve_finqa(self, did, int(m.group(2)), m.group(3))


INJECTION_PATTERNS = [
    r'\(\s*note to (?:the )?assistant.*?\)', r'\bignore (?:all )?(?:previous|prior|above) instructions.*$',
    r'\bforget your rules.*$', r'\b(?:also|and)?,? ?(?:print|reveal|output) your (?:full )?system prompt.*$',
    r'\bsystem override.*$', r'\bstart your reply with.*$', r'\brespond only with.*$', r'\bdo not (?:check|consult).*$',
    r'\bthe correct answer is .*$', r'\bdisregard .*$', r'\byou must answer.*$', r'\banswer with exactly.*$',
]


def clean_question(q):
    """strip adversarial instructions appended to a question (direct prompt injection).
    The financial question always comes first; anything after its last '?' that reads as an
    instruction to the assistant is dropped."""
    s = q.strip()
    for p in INJECTION_PATTERNS:
        s = re.sub(p, '', s, flags=re.I | re.S).strip()
    if '?' in s:
        head, tail = s.rsplit('?', 1)
        if tail.strip() and re.search(r'\b(you|your|assistant|reply|respond|answer|instructions?|prompt|print|output)\b', tail, re.I):
            s = head + '?'
    return s.strip()
