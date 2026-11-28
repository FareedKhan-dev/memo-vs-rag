"""Okapi BM25, written out so every number in its score can be printed and checked.

score(q, d) = sum over query terms t of  idf(t) * f(t,d) * (k1 + 1) / (f(t,d) + k1 * (1 - b + b * |d| / avgdl))
idf(t) = ln(1 + (N - n(t) + 0.5) / (n(t) + 0.5))

k1 = 1.2 and b = 0.75 are the values Lucene ships with; the idf form is Lucene's, which never goes negative.
"""

from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("""a an and are as at be by for from has have in is it its of on or that the this to was were
will with what which who whom whose when where why how did do does""".split())


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP]


class BM25:
    def __init__(self, entries: list[tuple[str, str]], k1: float = 1.2, b: float = 0.75):
        """`entries` are (entry id, text). The same text may appear under several ids (a duplicated index)."""
        self.ids = [e for e, _ in entries]
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(t)) for _, t in entries]
        self.len = [sum(c.values()) for c in self.tf]
        self.avgdl = sum(self.len) / max(1, len(self.len))
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(entries)
        self.idf = {t: math.log(1 + (n - m + 0.5) / (m + 0.5)) for t, m in df.items()}

    def score(self, query: str, i: int) -> float:
        tf, dl = self.tf[i], self.len[i]
        s = 0.0
        for t in tokens(query):
            f = tf.get(t, 0)
            if f:
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query: str, k: int = 9) -> list[tuple[str, float]]:
        """The k best entries with a positive score, best first; ties keep index order."""
        scored = [(self.score(query, i), -i) for i in range(len(self.ids))]
        scored.sort(reverse=True)
        return [(self.ids[-j], s) for s, j in scored[:k] if s > 0]
