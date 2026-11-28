"""Company resolution: map a company mention in a question to the corpus' company keys.

The corpus uses two spellings for some issuers (e.g. 'Altria' for the excerpt filings and
'Altria Group, Inc.' for the full FY2021-24 10-Ks). Both collapse to one key, so a question
about 'Altria' can reach every filing of that issuer.
"""
import re

SUFFIX = re.compile(r'\b(incorporated|inc|corporation|corp|company|co|group|plc|ltd|limited|holdings|the)\b\.?', re.I)
EXTRA_ALIASES = {'gm': 'general motors', 'exxonmobil': 'exxon mobil', 'p&g': 'procter & gamble',
                 'jpmorgan': 'jpmorgan chase', 'eli lilly': 'lilly (eli)'}


def company_key(name):
    s = name.lower().replace('’', "'")
    s = re.sub(r'\(class [a-z]\)', '', s)
    s = SUFFIX.sub(' ', s)
    s = re.sub(r'[^a-z0-9&()\-* ]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


class Companies:
    def __init__(self, metas):
        self.names = sorted({m['company'] for m in metas}, key=len, reverse=True)
        self.key_of = {n: company_key(n) for n in self.names}
        self.names_of = {}
        for n, k in self.key_of.items():
            self.names_of.setdefault(k, []).append(n)
        # mention patterns, longest first: full names, then suffix-stripped keys
        pats = [(n, self.key_of[n]) for n in self.names]
        pats += [(k, k) for k in self.names_of]
        pats += [(a, company_key(b)) for a, b in EXTRA_ALIASES.items() if company_key(b) in self.names_of]
        self.pats = sorted(set(pats), key=lambda p: -len(p[0]))

    def find_all(self, text):
        """company keys mentioned in text, in order of first appearance"""
        low = text.lower().replace('’', "'")
        taken, found = [], []
        for pat, key in self.pats:
            for m in re.finditer(r'(?<![a-z0-9])' + re.escape(pat.lower()) + r"(?![a-z0-9])", low):
                if any(a < m.end() and m.start() < b for a, b in taken):
                    continue
                taken.append((m.start(), m.end()))
                found.append((m.start(), key))
        out = []
        for _, k in sorted(found):
            if k not in out:
                out.append(k)
        return out
