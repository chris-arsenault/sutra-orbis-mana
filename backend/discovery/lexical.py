"""Tokens, inverse document frequency and sliding lexical signals, independent of the embedding.

Tokens are maximal runs of letters, combining marks and digits in any script, lowercased, so
pointed Hebrew, vocalized Arabic and Indic scripts keep their marks inside the word.
"""

import math
import unicodedata
from collections import Counter

import numpy as np

# Basic Multilingual Plane separators; characters above it (cuneiform signs among them) stay in tokens.
_TABLE = {c: " " for c in range(0x10000) if unicodedata.category(chr(c))[0] not in "LMN"}


def tokens(text):
    return text.translate(_TABLE).lower().split()


class Vocabulary:
    """Token counts per unit and inverse document frequency over one sequence's units."""

    def __init__(self, texts):
        self.counts = [Counter(tokens(t)) for t in texts]
        self.df = Counter(t for c in self.counts for t in c)
        self.n = len(texts)
        self.idf = {t: math.log((self.n + 1) / (d + 1)) + 1.0 for t, d in self.df.items()}

    def rare(self, share):
        """Tokens in at least two units and at most `share` of them: recurring names and distinctive
        words that can carry continuity, without the edition's common vocabulary or the generic
        titles that recur everywhere. A token in one unit cannot persist across a gap."""
        return {t for t, d in self.df.items() if 2 <= d <= share * self.n}

    def types(self, start, stop, rare):
        return {t for c in self.counts[start:stop] for t in c if t in rare}


def overlap(a, b):
    """Jaccard overlap of two token-type sets."""
    return len(a & b) / len(a | b) if a or b else 0.0


class RareTokens:
    """Continuity evidence from rare tokens shared across spans; the lexical counterpart of
    entities.Participants, with the same methods, indexed like the sequence's units."""

    name = "lexical"

    def __init__(self, vocab, share):
        self.vocab, self.rare = vocab, vocab.rare(share)

    def types(self, start, stop):
        return self.vocab.types(start, stop, self.rare)

    def at(self, indices):
        return {t for i in indices for t in self.vocab.counts[i] if t in self.rare}

    def overlap(self, a, b):
        return overlap(a, b)

    def persistence(self, w):
        return persistence(self.vocab, w, self.rare)

    def describe(self, shared, top=12):
        return sorted(shared, key=lambda t: (-self.vocab.idf[t], t))[:top]


def _windows(n, w):
    """For each gap g = 1..n-1, the left [max(0,g-w), g) and right [g, min(n,g+w)) ranges."""
    for g in range(1, n):
        yield g, max(0, g - w), min(n, g + w)


def cohesion(vocab, w):
    """TextTiling-style lexical cohesion: tf-idf cosine between the w units left and right of each
    gap. Returns 1 - cosine per gap, maintained incrementally as the gap slides."""
    n = len(vocab.counts)
    left, right = Counter(), Counter()
    dot = ll = rr = 0.0
    out = np.full(max(0, n - 1), np.nan)

    def change(side, other, token, delta):
        nonlocal dot, ll, rr
        weight = vocab.idf.get(token, 0.0) * delta
        before = side[token]
        side[token] = before + weight
        if side is left:
            ll += 2 * before * weight + weight * weight
        else:
            rr += 2 * before * weight + weight * weight
        dot += weight * other[token]

    lo = hi = 0
    for g, new_lo, new_hi in _windows(n, w):
        # Left gains unit g-1 and drops units before new_lo; right drops units before g and gains up to new_hi.
        if g == 1:
            for t, c in vocab.counts[0].items():
                change(left, right, t, c)
            for k in range(1, new_hi):
                for t, c in vocab.counts[k].items():
                    change(right, left, t, c)
            lo, hi = 0, new_hi
        else:
            for t, c in vocab.counts[g - 1].items():
                change(right, left, t, -c)
                change(left, right, t, c)
            for k in range(lo, new_lo):
                for t, c in vocab.counts[k].items():
                    change(left, right, t, -c)
            for k in range(hi, new_hi):
                for t, c in vocab.counts[k].items():
                    change(right, left, t, c)
            lo, hi = new_lo, new_hi
        norm = math.sqrt(max(ll, 0.0) * max(rr, 0.0))
        out[g - 1] = 1.0 - dot / norm if norm > 1e-12 else np.nan
    return out


def persistence(vocab, w, rare):
    """Rare-token persistence: Jaccard overlap of the rare token types in the w units left and
    right of each gap, returned as 1 - overlap so that a high value is boundary evidence. Gaps
    with no rare tokens on either side are missing evidence (nan), not a boundary."""
    n = len(vocab.counts)
    out = np.full(max(0, n - 1), np.nan)
    sets = [{t for t in c if t in rare} for c in vocab.counts]
    for g, lo, hi in _windows(n, w):
        a = set().union(*sets[lo:g])
        b = set().union(*sets[g:hi])
        if a or b:
            out[g - 1] = 1.0 - overlap(a, b)
    return out
