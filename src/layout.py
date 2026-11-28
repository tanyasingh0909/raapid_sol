"""Turn a page's words into table rows: (label, [numeric cells with column years and boxes]).

Financial tables survive PDF extraction badly as text, but very well as geometry: a cell is a
number sitting on the same baseline as its row label and under its column header. We therefore
rebuild rows by y-clustering words, split each row into label/number runs by horizontal gaps,
and assign every number the year header printed above it. Numbers keep their word bbox, which
is exactly the evidence box the grader wants.
"""
import re
from dataclasses import dataclass, field

NUM_RE = re.compile(r'^\(?-?\$?\(?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\)?%?\)?[,;:]?$|^\(?-?\$?\.(\d+)\)?%?$')
YEAR_RE = re.compile(r'^(?:FY|fiscal)?[\'’]?((?:19|20)\d\d)[,.:;)]?\*?$', re.I)
DOTS_RE = re.compile(r'^[.…·_]+$')
DASH = {'—', '–', '-', '--', '—-', '$—', '$-', '$–'}
CELL_GAP = 7.0      # pt: a number further than this from the previous word is a table cell
SEG_GAP = 18.0      # pt: words further apart than this belong to different runs


def parse_num(t):
    """value of a printed number token, or None. '(186)' -> -186, '22.6%' -> 22.6, '$1,503' -> 1503."""
    s = t.strip().replace('−', '-').replace('$', '')
    if s in DASH or s in ('—', '–'):
        return 0.0
    s = s.rstrip(',;:*')
    if s.endswith(')') and not s.startswith('(') and '(' not in s:
        s = s[:-1]                      # trailing footnote/paren leftovers
    neg = s.startswith('(') or s.startswith('-')
    s = s.strip('()-%')
    if not re.fullmatch(r'(\d{1,3}(,\d{3})+|\d+)(\.\d+)?|\.\d+', s):
        return None
    v = float(s.replace(',', ''))
    return -v if neg else v


def is_year(t):
    m = YEAR_RE.match(t.strip())
    return int(m.group(1)) if m else None


@dataclass
class Cell:
    value: float
    text: str
    bbox: tuple
    year: int = None          # year of the column header above, if any
    header: str = ''          # nearby header text (e.g. 'May 28, 2006')
    col: int = 0              # index of the cell within its row


@dataclass
class Row:
    label: str
    context: str              # label of the label-only line(s) right above (section/wrapped label)
    cells: list = field(default_factory=list)
    y: float = 0.0
    x0: float = 0.0
    is_header: bool = False


def cluster_lines(words):
    """group words into visual lines by vertical centre"""
    ws = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines = []
    for w in ws:
        yc, h = (w[1] + w[3]) / 2, max(1.0, w[3] - w[1])
        if lines and abs(yc - lines[-1]['yc']) <= 0.4 * max(h, lines[-1]['h']):
            ln = lines[-1]
            ln['w'].append(w)
            ln['yc'] = (ln['yc'] * (len(ln['w']) - 1) + yc) / len(ln['w'])
        else:
            lines.append({'yc': yc, 'h': h, 'w': [w]})
    for ln in lines:
        ln['w'].sort(key=lambda w: w[0])
    return lines


def _runs(line_words):
    """split a line into records: a text run followed by the numeric cells that belong to it"""
    recs, label, lx0, cells, prev, force = [], [], None, [], None, False
    for w in line_words:
        t = w[4]
        if DOTS_RE.match(t) or t in ('$', '$$'):
            force = True                  # dot leaders and a lone '$' always precede a cell
            prev = w
            continue
        v = parse_num(t)
        gap = 99 if (force or prev is None) else w[0] - prev[2]
        force = False
        is_cell = v is not None and (gap > CELL_GAP or cells or not label) and not re.fullmatch(r'\(\d\)|\d\)', t)
        if is_cell:
            cells.append((v, t, w[:4]))
        else:
            if cells or (label and gap > SEG_GAP * 2):
                recs.append((' '.join(label), lx0, cells))
                label, cells, lx0 = [], [], None
            if lx0 is None:
                lx0 = w[0]
            label.append(t)
        prev = w
    if label or cells:
        recs.append((' '.join(label), lx0 if lx0 is not None else line_words[0][0], cells))
    return recs


def find_gutter(words, page_w=612.0):
    """x of the vertical gap between two text columns, or None for one-column pages"""
    if len(words) < 150:
        return None
    best = None
    for x in range(int(page_w * 0.3), int(page_w * 0.7), 2):
        cross = sum(1 for w in words if w[0] < x < w[2])
        left = sum(1 for w in words if w[2] <= x)
        if left < 0.25 * len(words) or len(words) - left - cross < 0.25 * len(words):
            continue
        if best is None or cross < best[1]:
            best = (x, cross)
    if best and best[1] <= 0.01 * len(words):
        return best[0]
    return None


def split_columns(lines, gx):
    """split lines at the gutter when the right part starts a new text line (not a row's numbers),
    and read the left column before the right one so wrapped labels keep their own context"""
    left, right = [], []
    for ln in lines:
        L = [w for w in ln['w'] if w[2] <= gx]
        R = [w for w in ln['w'] if w[2] > gx]
        if L and R and parse_num(R[0][4]) is None and not DOTS_RE.match(R[0][4]) and R[0][4] != '$':
            left.append({'yc': ln['yc'], 'h': ln['h'], 'w': L})
            right.append({'yc': ln['yc'], 'h': ln['h'], 'w': R})
        elif ln['w'][0][0] < gx:
            left.append(ln)
        else:
            right.append(ln)
    return left + right


def page_rows(words):
    """rows of one page, with year headers resolved for every cell"""
    lines = cluster_lines(words)
    from config import on
    gx = find_gutter(words) if on('gutter') else None
    if gx:
        lines = split_columns(lines, gx)
    rows, header_words = [], []
    pending_ctx = []                      # label-only lines above the current row
    for ln in lines:
        recs = _runs(ln['w'])
        for label, x0, cells in recs:
            years = [is_year(c[1]) for c in cells]
            hdr = bool(cells) and all(y is not None for y in years) and len(cells) >= 1 and not any(',' in c[1] for c in cells)
            r = Row(label=label.strip(), context=' '.join(pending_ctx[-2:]), y=ln['yc'], x0=x0 or 0, is_header=hdr)
            r.cells = [Cell(value=v, text=t, bbox=tuple(b), col=i) for i, (v, t, b) in enumerate(cells)]
            rows.append(r)
            if hdr:
                header_words += [(c.bbox, is_year(c.text), ln['yc']) for c in r.cells]
        # label-only lines become context for the following rows
        if all(not c for _, _, c in recs):
            pending_ctx.append(' '.join(l for l, _, _ in recs))
            pending_ctx = pending_ctx[-3:]
        else:
            pending_ctx = []
    # standalone year words anywhere (e.g. 'May 28,' / '2006' two-line headers) are headers too
    for ln in lines:
        for w in ln['w']:
            y = is_year(w[4])
            if y and not any(abs(w[0] - hb[0][0]) < .5 and abs(w[1] - hb[0][1]) < .5 for hb in header_words):
                header_words.append((tuple(w[:4]), y, ln['yc']))
    for r in rows:
        if r.is_header:
            continue
        for c in r.cells:
            c.year = _year_above(c, header_words)
    return rows


def _year_above(c, headers):
    x0, y0, x1, _ = c.bbox
    best = None
    for (hb, yr, yc) in headers:
        if hb[3] > y0 + 0.5 or y0 - hb[3] > 420:
            continue
        ov = min(x1, hb[2]) - max(x0, hb[0])
        if ov < -4:                       # header must sit over the cell's column
            continue
        d = y0 - hb[3]
        if best is None or d < best[0] - 0.5:
            best = (d, yr)
    return best[1] if best else None
