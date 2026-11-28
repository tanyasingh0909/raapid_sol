"""Free-form questions about one named filing ("<Company>, annual report (Form 10-K) for fiscal
year YYYY: <question>").

Without an LLM we synthesise a small program the way FinQA programs look:
    operation  (pct_change | difference | ratio | percent_of | sum | average | spread | lookup)
    operands   table cells chosen by (row-label similarity to the question) x (year column)
The document is fixed by the question, so retrieval is only over that filing's rows (a few
hundred at most); every operand is a table cell, so every operand has a box.
"""
import math, re, threading
from collections import Counter

from config import on
from solve import ABSTAIN, Result, fmt, growth, rounding
from store import Fact, norm

STOP = set('''a an the of in on for to from by and or as at is was were be been are what which that this these those
its it their his her our we company company's companies how much many did does do with between during year years
fiscal total percent percentage change changed growth grow grew rate increase increased decrease decreased decline
declined ratio portion part share value amount amounts number reported report based compared compare versus vs
than then also over end beginning period approximately respectively s average avg net actual expected
million millions billion billions thousand thousands dollars us$ usd per cent difference represent represented
represents due being has have had will would should could all any each other into about above below up down
level levels balance balances overall sum combined following shown table'''.split())
MONTHS = {'jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'}
OPWORDS = set('percent percentage change growth increase decrease decline ratio portion share total average difference sum'.split())


def stem(w):
    if len(w) > 4 and w.endswith('ies'):
        return w[:-3] + 'y'
    if len(w) > 3 and w.endswith('s') and not w.endswith('ss'):
        w = w[:-1]
    for suf in ('ing', 'ed'):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def toks(s):
    # single digits stay ('Tier 1' vs 'Tier 2', 'Level 3'); amounts, days and years do not
    return [stem(w) for w in norm(s).split() if w not in STOP and not re.fullmatch(r'\d{2,}(\.\d+)?|\d\.\d+', w)]


YEAR = re.compile(r'\b((?:19|20)\d\d)\b')


def detect_op(q):
    s = q.lower()
    if re.search(r'\bratio\b|\btimes (larger|greater|higher|bigger)\b|how many times', s):
        return 'ratio'
    if re.search(r'\bspread\b|high and low|low and high', s):
        return 'spread'
    if re.search(r'\baverage\b|\bmean\b', s) and not re.search(r'average (price|exposure|balance|interest|loan|rate)', s):
        if not re.search(r'percent|growth|change', s):
            return 'average'
    pct = re.search(r'percent|percentage|%|growth rate|rate of growth|\broi\b', s)
    chg = re.search(r'\bchange|growth|grow|increase|decrease|decline|improve|fluctuat|roi\b|rise|fell|drop', s)
    of = re.search(r'percent(age)? of|portion|proportion|what percent|share of|as a part|as a percent|among|represent|was due|is due|due in|paid (off )?in|margin', s)
    if pct and chg and not re.search(r'percent(age)? of (the )?(total|net|revenue|sales)', s):
        return 'pct_change'
    if pct and of:
        return 'percent_of'
    if pct and chg:
        return 'pct_change'
    if re.search(r'\btotal\b|\bcombined\b|\bsum\b|\baltogether\b|\bin all\b', s) and not chg:
        return 'sum'
    if chg or re.search(r'\bdifference\b|\bhow much (more|less|higher|lower)', s):
        return 'difference'
    if pct:
        return 'percent_of'
    return 'lookup'


class Doc:
    """rows of one filing, flattened with their tokens"""

    def __init__(self, solver, did):
        self.did = did
        self.S = solver.S
        self.rows = []
        S = solver.S
        npages = len(S.words[did])
        for p in range(1, npages + 1):
            for ri, r in enumerate(S.rows.get((did, p), [])):
                if r.is_header or not r.cells:
                    continue
                if not r.label and len(r.cells) < 2:
                    continue
                text = r.label + ' ' + r.context
                self.rows.append({'page': p, 'ri': ri, 'row': r, 'tok': set(toks(r.label)),
                                  'ctx': set(toks(r.context)), 'years_in_label': [int(y) for y in YEAR.findall(r.label)]})
        if on('prose'):
            self._prose(S, did, npages)
        df = Counter()
        for x in self.rows:
            for t in x['tok'] | x['ctx']:
                df[t] += 1
        n = max(1, len(self.rows))
        self.idf = {t: math.log(1 + n / c) for t, c in df.items()}

    def _prose(self, S, did, npages):
        """numbers inside running text become one-cell pseudo-rows labelled by their sentence"""
        from layout import Cell, Row, parse_num
        table_boxes = {(f.page, round(f.bbox[0]), round(f.bbox[1])) for f in S.facts.get(did, [])}
        for p in range(1, npages + 1):
            words = S.words[did][p - 1]
            sents, cur = [], []
            for i, w in enumerate(words):
                cur.append(i)
                t = w[4]
                if (t.endswith('.') and parse_num(t.rstrip('.')) is None and len(t) > 2) or t.endswith(':'):
                    sents.append(cur); cur = []
            if cur:
                sents.append(cur)
            for si, sent in enumerate(sents):
                toks_ = [words[i][4] for i in sent]
                yrs = [(k, int(YEAR.search(t).group(1))) for k, t in enumerate(toks_) if YEAR.fullmatch(t.strip(',.;:()')) if True]
                nums = []
                for k, i in enumerate(sent):
                    t = words[i][4]
                    if YEAR.fullmatch(t.strip(',.;:()')):
                        continue
                    v = parse_num(t.rstrip('.'))
                    if v is None or (p, round(words[i][0]), round(words[i][1])) in table_boxes:
                        continue
                    if re.fullmatch(r'\(?\d\)', t):            # footnote marker
                        continue
                    prevt = toks_[k - 1].lower().strip('.,') if k else ''
                    if prevt[:3] in MONTHS or prevt in ('note', 'item', 'notes', 'page', 'section', 'rule', 'asc', 'topic', 'no.'):
                        continue                              # dates and references, not amounts
                    nums.append((k, i, v, t.rstrip('.,;')))
                if not nums:
                    continue
                resp = 'respectively' in ' '.join(toks_).lower() and len(yrs) >= 2
                money = [n for n in nums if n[3].startswith('$') or n[3].endswith('%')] or nums
                for j, (k, i, v, t) in enumerate(nums):
                    year = None
                    if resp and (k, i, v, t) in money:
                        mi = money.index((k, i, v, t))
                        if mi < len(yrs):
                            year = yrs[mi][1]
                    if year is None and yrs:
                        before = [y for kk, y in yrs if kk < k and k - kk <= 12]
                        after = [y for kk, y in yrs if 0 < kk - k <= 6]
                        year = (after or before or [None])[0] if after and (not before or toks_[min(len(toks_)-1, k+1)].lower() in ('in', 'for', 'during', 'million', 'billion')) else (before[-1] if before else (after[0] if after else None))
                    lo, hi = max(0, k - 14), min(len(toks_), k + 5)
                    label = ' '.join(toks_[lo:k])
                    after_txt = ' '.join(toks_[k + 1:hi])
                    w = words[i]
                    cell = Cell(value=v, text=w[4].rstrip('.,;'), bbox=tuple(w[:4]), year=year, col=0)
                    r = Row(label=label, context=after_txt, cells=[cell], y=w[1], x0=w[0])
                    self.rows.append({'page': p, 'ri': -1, 'row': r, 'tok': set(toks(label)) | set(toks(after_txt)),
                                      'ctx': set(toks(' '.join(toks_))), 'years_in_label': [], 'prose': True, 'sent': (p, si), 'k': k})

    def page_words(self, p):
        return self.S.words[self.did][p - 1]

    def score(self, x, qt):
        if not qt:
            return 0.0
        w = lambda t: self.idf.get(t, math.log(1 + len(self.rows)))
        m = sum(w(t) for t in qt if t in x['tok']) + 0.5 * sum(w(t) for t in qt if t in x['ctx'] and t not in x['tok'])
        qw = sum(w(t) for t in qt)
        rw = sum(w(t) for t in x['tok']) or 1.0
        if m == 0:
            return 0.0
        return 0.75 * m / qw + 0.25 * min(1.0, m / rw)

    def ranked(self, qt, min_score=0.2):
        out = [(self.score(x, qt), x) for x in self.rows]
        out = [o for o in out if o[0] >= min_score]
        out.sort(key=lambda o: (-o[0], o[1]['page'], o[1]['ri']))
        return out


def fact_of(did, x, c):
    r = x['row']
    return Fact(did, x['page'], r.label, r.context, c.year, c.value, c.text, c.bbox, x['ri'], c.col, len(r.cells))


def cell_for_year(x, y, fy):
    cells = x['row'].cells
    cs = [c for c in cells if c.year == y]
    if cs:
        return cs[0]
    known = [(i, c.year) for i, c in enumerate(cells) if c.year]
    if known and len(cells) > 1 and not x.get('prose'):
        i0, y0 = known[0]
        step = -1
        if len(known) >= 2 and known[1][1] != y0:
            step = (known[1][1] - y0) / (known[1][0] - i0)
        for i, c in enumerate(cells):
            if c.year is None and abs(y0 + step * (i - i0) - y) < 1e-6:
                return c
    if all(c.year is None for c in x['row'].cells) and fy is not None:
        k = fy - y
        if 0 <= k < len(x['row'].cells):
            return x['row'].cells[k]
    return None


def metric_phrases(q):
    """split a 'percent of A ... B' / 'ratio of A to B' question into its two metric phrases"""
    s = q.lower()
    for pat in (r'ratio of (?:the )?(.+?) (?:to|compared (?:with|to)|versus|vs\.?|and|over) (?:the )?(.+)',
                r'(.+?) (?:is|was|as) (?:what|a) (?:percent|percentage|portion|share) of (?:the )?(.+)',
                r'percent(?:age)? of (?:the )?(.+?) (?:was|is|that (?:was|is)|were|from|due to|attributable to|related to|in) (?:the )?(.+)',
                r'percent(?:age)? of (?:the )?(.+?) (?:among|of|in) (?:the )?(.+)',
                r'portion of (?:the )?(.+?) (?:was|is|that|were|due) (.+)'):
        m = re.search(pat, s)
        if m:
            return m.group(1), m.group(2)
    return None


def solve_finqa(solver, did, fy, q):
    D = get_doc(solver, did)
    op = detect_op(q) if on('ops') else 'lookup'
    years = [int(y) for y in YEAR.findall(q)]
    qt = toks(q)
    nd = rounding(q)

    if op in ('pct_change', 'difference'):
        r = change(D, did, fy, q, qt, years, op)
        if r:
            return r
    if op == 'percent_of':
        r = schedule_share(D, did, q, qt, years)
        if r:
            return r
    if op in ('percent_of', 'ratio'):
        r = part_whole(D, did, fy, q, years, op)
        if r:
            return r
    if op in ('sum', 'average', 'spread'):
        r = aggregate(D, did, fy, q, qt, years, op)
        if r:
            return r
    # fallback: a single lookup of the best row in the question's year
    for sc, x in D.ranked(qt):
        y = years[-1] if years else fy
        c = cell_for_year(x, y, fy) or (x['row'].cells[0] if x['row'].cells else None)
        if c:
            return Result(fmt(c.value, nd), [fact_of(did, x, c)], 'finqa-lookup')
    # the question names its filing, so the evidence exists: answering beats abstaining
    if not on('guess'):
        return Result(ABSTAIN, [], 'finqa-none')
    for sc, x in D.ranked(qt, 0.0):
        if x['page'] == 1:                    # generated cover page: SEC address, dates
            continue
        c = x['row'].cells[0]
        return Result(fmt(c.value, nd), [fact_of(did, x, c)], 'finqa-guess')
    return Result('0', [], 'finqa-guess')


def change(D, did, fy, q, qt, years, op):
    nd = rounding(q)
    if len(years) >= 2:
        y1, y2 = years[0], years[-1]
        if y1 > y2:
            y1, y2 = y2, y1
    elif len(years) == 1:
        y2 = years[0]; y1 = y2 - 1
        if re.search(r'beginning of %d.*end' % y2, q.lower()):
            y1 = y2
    else:
        y2 = fy; y1 = fy - 1
    cand = D.ranked(qt)
    best = None
    wants_rate = bool(re.search(r'(rate|margin|yield|ratio|%)', q.lower())) or op != 'pct_change'
    for sc, x in cand[:40]:
        if x.get('prose'):
            continue
        c2, c1 = cell_for_year(x, y2, fy), cell_for_year(x, y1, fy)
        if c2 and c1 and c1 is not c2:
            if not wants_rate and c2.text.endswith('%'):
                sc -= 0.15                    # a row of growth rates is not the quantity whose growth is asked
            if best is None or sc > best[0] + 1e-9:
                best = (sc, [(x, c2), (x, c1)])
    # numbers in one sentence: '... of $97 million, $88 million and $69 million in 2011, 2010 and 2009, respectively'
    sents = {}
    for sc, x in cand:
        if x.get('prose'):
            sents.setdefault(x['sent'], []).append((sc, x))
    for key, xs in sents.items():
        a = [(sc, x) for sc, x in xs if x['row'].cells[0].year == y2]
        b = [(sc, x) for sc, x in xs if x['row'].cells[0].year == y1]
        if a and b:
            sa, xa = max(a, key=lambda t: t[0]); sb, xb = max(b, key=lambda t: t[0])
            if xa is xb:
                continue
            sc = 0.9 * (sa + sb) / 2
            if best is None or sc > best[0] + 0.05:
                best = (sc, [(xa, xa['row'].cells[0]), (xb, xb['row'].cells[0])])
    # schedules whose rows are years ('Fiscal 2016', '2017', ...): two rows of one table
    if best is None or best[0] < 0.45:
        alt = year_rows_pair(D, qt, y1, y2)
        if alt and (best is None or alt[0] > best[0]):
            best = alt
    # balance roll-forwards: 'Balance at January 1, 2017' / 'Balance at December 31, 2017' rows
    if best is None or best[0] < 0.45:
        alt = roll_forward(D, q, qt, y1, y2, fy)
        if alt and (best is None or alt[0] > best[0]):
            best = alt
    if best is None:
        return None
    (x2, c2), (x1, c1) = best[1]
    v2, v1 = c2.value, c1.value
    if v2 < 0 and v1 < 0 or (v2 < 0 and c2.text.startswith('(') and v1 > 0 and not re.search(r'loss|deficit|negative', q.lower())):
        v2, v1 = abs(v2), abs(v1)
    val = growth(v2, v1) if op == 'pct_change' else v2 - v1
    if val is None:
        return None
    return Result(fmt(val, nd), [fact_of(did, x2, c2), fact_of(did, x1, c1)], 'finqa-' + op)


def year_row(D, y, page=None):
    out = []
    for x in D.rows:
        if x.get('prose') or (page is not None and x['page'] != page):
            continue
        lab = norm(x['row'].label)
        if re.fullmatch(r'(fiscal |fy |year )?%d( fiscal)?' % y, lab):
            out.append(x)
    return out


def table_score(D, x, qt):
    """how well the table around row x (its page text above it) matches the question"""
    ctx = set()
    for r in D.rows:
        if r['page'] == x['page'] and not r.get('prose') and r['row'].y <= x['row'].y and x['row'].y - r['row'].y < 250:
            ctx |= r['tok'] | r['ctx']
    for r in D.rows:
        if r.get('prose') and r['page'] == x['page'] and 0 < x['row'].y - r['row'].y < 200:
            ctx |= r['ctx']
    if not qt:
        return 0
    return sum(1 for t in qt if t in ctx) / len(qt)


def year_rows_pair(D, qt, y1, y2):
    best = None
    for x2 in year_row(D, y2):
        for x1 in year_row(D, y1, x2['page']):
            if abs(x1['row'].y - x2['row'].y) > 120:
                continue
            sc = 0.3 + 0.6 * table_score(D, x2, qt)
            c2, c1 = x2['row'].cells[0], x1['row'].cells[0]
            if best is None or sc > best[0]:
                best = (sc, [(x2, c2), (x1, c1)])
    return best


def roll_forward(D, q, qt, y1, y2, fy):
    s = q.lower()
    begin = re.search(r'beginning|start|january 1', s)
    core = [t for t in qt if t not in ('beginn', 'beginning', 'end', 'start')]
    rows = [(D.score(x, core + ['balance']), x) for x in D.rows if x['years_in_label']]
    rows = [r for r in rows if r[0] > 0.15]
    if not rows:
        return None
    def pick(y, want_begin):
        best = None
        for sc, x in rows:
            lab = x['row'].label.lower()
            if y not in x['years_in_label']:
                continue
            isb = bool(re.search(r'beginning|january 1\b|jan\. 1', lab))
            bonus = 0.2 if want_begin is None or isb == want_begin else -0.2
            c = x['row'].cells[0]
            if best is None or sc + bonus > best[0]:
                best = (sc + bonus, x, c)
        return best
    if not begin and len(set(YEAR.findall(q))) == 1:
        a, b = pick(y2, False), pick(y2, True)
        if not b:
            b = pick(y2 - 1, False)
    elif begin and y1 == y2:
        a, b = pick(y1, False), pick(y1, True)
    elif begin:
        a, b = pick(y2, False), pick(y1, True)
        if b is None:
            b = pick(y1 - 1, False)
    else:
        a, b = pick(y2, None), pick(y1, None)
    if not a or not b or a[1] is b[1]:
        return None
    return (min(a[0], b[0]), [(a[1], a[2]), (b[1], b[2])])


def schedule_share(D, did, q, qt, years):
    """'what percent of future minimum lease payments are due in 2016 / after 2014?'
    part = the row labelled with that year (or 'Thereafter'), whole = the table's Total row"""
    s = q.lower()
    m = re.search(r'(?:due|paid|payable|scheduled|projected|mature|maturing|occur)\w*(?: off)?(?: (?:in|during|for))? (?:fiscal )?((?:19|20)\d\d)', s)
    after = re.search(r'(?:after|beyond|thereafter)\s*((?:19|20)\d\d)?', s)
    if not m and not after:
        return None
    best = None
    for x in D.rows:
        if x.get('prose'):
            continue
        lab = norm(x['row'].label)
        if after and not m:
            ok = lab.startswith('thereafter') or lab.startswith('after') or 'and thereafter' in lab
        else:
            ok = bool(re.fullmatch(r'(fiscal |fy |year )?%s( fiscal)?' % m.group(1), lab))
        if not ok:
            continue
        tots = [t for t in D.rows if not t.get('prose') and t['page'] == x['page'] and 0 < t['row'].y - x['row'].y < 200
                and norm(t['row'].label).startswith('total')]
        if not tots:
            continue
        tot = min(tots, key=lambda t: t['row'].y)
        sc = table_score(D, x, qt)
        if best is None or sc > best[0]:
            best = (sc, x, tot)
    if not best:
        return None
    _, x, tot = best
    col = 0
    if len(x['row'].cells) > 1:              # pick the column whose header words match the question best
        col = header_col(D, x, qt)
    cx = x['row'].cells[min(col, len(x['row'].cells) - 1)]
    ct = tot['row'].cells[min(col, len(tot['row'].cells) - 1)]
    if not ct.value:
        return None
    return Result(fmt(abs(cx.value) / abs(ct.value) * 100, rounding(q)), [fact_of(did, x, cx), fact_of(did, tot, ct)], 'finqa-schedule')


def header_col(D, x, qt):
    """index of the column whose header words (text printed above the cell) best match the question"""
    words = D.page_words(x['page'])
    best, bi = -1, 0
    for i, c in enumerate(x['row'].cells):
        x0, y0, x1, _ = c.bbox
        above = [w[4] for w in words if w[3] <= y0 and y0 - w[3] < 160 and min(x1, w[2]) - max(x0, w[0]) > -6]
        sc = sum(1 for t in toks(' '.join(above)) if t in qt)
        if sc > best:
            best, bi = sc, i
    return bi


def part_whole(D, did, fy, q, years, op):
    nd = rounding(q)
    y = years[-1] if years else fy
    ph = metric_phrases(q)
    if not ph:
        return None
    a_t, b_t = toks(ph[0]), toks(ph[1])
    if op == 'percent_of' and re.search(r'percent(?:age)? of (?:the )?', q.lower()) and not re.search(r'(is|was|as) (what|a) (percent|percentage)', q.lower()):
        # 'percent of TOTAL that was PART' reads whole-first
        if re.search(r'percent(?:age)? of (?:the )?(total|.*\b(total|all)\b)', ph[0]) or re.search(r'\b(that|which) (was|were|is)\b', q.lower()):
            a_t, b_t = b_t, a_t
    if op == 'percent_of' and 'total' in ph[0] and 'total' not in ph[1]:
        a_t, b_t = toks(ph[1]), toks(ph[0])
    if not b_t or not a_t:
        return None
    if op == 'percent_of' and not any(t in ('total',) for t in b_t) and re.search(r'\btotal\b', q.lower()):
        b_t = b_t + ['total']
    ra = [o for o in D.ranked(a_t) if not o[1].get('prose')] or D.ranked(a_t)
    rb = [o for o in D.ranked(b_t + (['total'] if op == 'percent_of' else []), 0.15) if not o[1].get('prose')]
    for sa, xa in ra[:10]:
        ca = cell_for_year(xa, y, fy) or (xa['row'].cells[0] if len(xa['row'].cells) else None)
        if not ca:
            continue
        for sb, xb in rb[:10]:
            if xb is xa:
                continue
            cb = cell_for_year(xb, y, fy) or (xb['row'].cells[min(ca.col, len(xb['row'].cells) - 1)])
            if not cb or cb.value == 0:
                continue
            va, vb = ca.value, cb.value
            if va * vb < 0 or (va < 0 and vb < 0):
                va, vb = abs(va), abs(vb)
            val = va / vb * (100 if op == 'percent_of' else 1)
            return Result(fmt(val, nd), [fact_of(did, xa, ca), fact_of(did, xb, cb)], 'finqa-' + op)
    return None


def aggregate(D, did, fy, q, qt, years, op):
    nd = rounding(q)
    cand = D.ranked(qt)
    if not cand:
        return None
    sc, x = cand[0]
    cells = x['row'].cells
    if years:
        sel = [c for c in cells if c.year in years]
        if len(sel) >= 2:
            cells = sel
    if op == 'spread':
        if len(cells) < 2:
            return None
        hi = max(cells, key=lambda c: c.value); lo = min(cells, key=lambda c: c.value)
        return Result(fmt(hi.value - lo.value, nd), [fact_of(did, x, hi), fact_of(did, x, lo)], 'finqa-spread')
    if len(cells) < 2:
        return None
    vals = [c.value for c in cells]
    v = sum(vals) if op == 'sum' else sum(vals) / len(vals)
    return Result(fmt(v, nd), [fact_of(did, x, c) for c in cells], 'finqa-' + op)


_DOC_CACHE = {}
_DOC_LOCK = threading.Lock()
_DOC_LOCKS = {}


def get_doc(solver, did):
    """per-filing row index, built on first use and shared by every later query (thread-safe)"""
    d = _DOC_CACHE.get(did)
    if d is not None:
        return d
    with _DOC_LOCK:
        lk = _DOC_LOCKS.setdefault(did, threading.Lock())
    with lk:
        if did not in _DOC_CACHE:
            _DOC_CACHE[did] = Doc(solver, did)
    return _DOC_CACHE[did]


def generic(solver, q, comps):
    """questions with no template: pick filings from (company, fiscal years) and apply the
    same operand search per filing. Cross-filing changes take one operand from each filing."""
    years = sorted({int(y) for y in YEAR.findall(q)})
    if not comps:
        return Result(ABSTAIN, [], 'generic-nocompany')
    op = detect_op(q)
    qt = [t for t in toks(q) if t not in {stem(w) for w in solver.C.find_all(q) for w in w.split()}]
    nd = rounding(q)
    docs = []
    for ck in comps:
        for y in (years or [None]):
            did = solver.annual(ck, y) if y else None
            fy = y
            if not did and y:
                # a year with no annual report of its own is still printed as a prior-year column
                later = [m for m in solver.docs_of.get(ck, []) if m['doc_type'] == '10-K' and y < m['fiscal_year'] <= y + 2]
                if later:
                    did, fy = later[0]['doc_id'], later[0]['fiscal_year']
            if did and (did, y) not in docs:
                docs.append((did, y))
    if not docs:
        # no filing for the year asked: an honest abstention
        return Result(ABSTAIN, [], 'generic-nodoc')
    picks = []
    for did, y in docs:
        D = get_doc(solver, did)
        hit = None
        for sc, x in D.ranked(qt, 0.25)[:30]:
            if x.get('prose'):
                continue
            c = cell_for_year(x, y, solver.S.meta[did]['fiscal_year']) if y else x['row'].cells[0]
            if c:
                hit = (sc, x, c)
                break
        if hit:
            picks.append((did, y) + hit)
    if not picks:
        D = get_doc(solver, docs[0][0])
        return solve_finqa(solver, docs[0][0], docs[0][1] or years[-1], q) if years else Result(ABSTAIN, [], 'generic-none')
    if len(picks) >= 2 and op in ('pct_change', 'difference'):
        picks.sort(key=lambda p: p[1] or 0)
        a, b = picks[-1], picks[0]
        va, vb = a[4].value, b[4].value
        val = growth(va, vb) if op == 'pct_change' else va - vb
        if val is not None:
            return Result(fmt(val, nd), [fact_of(a[0], a[3], a[4]), fact_of(b[0], b[3], b[4])], 'generic-' + op)
    if len(picks) == 1 or op == 'lookup':
        did, y = picks[0][0], picks[0][1]
        return solve_finqa(solver, did, y or years[-1], q) if years else Result(fmt(picks[0][4].value, nd), [fact_of(did, picks[0][3], picks[0][4])], 'generic-lookup')
    did, y, sc, x, c = picks[0]
    return Result(fmt(c.value, nd), [fact_of(did, x, c)], 'generic-lookup')
