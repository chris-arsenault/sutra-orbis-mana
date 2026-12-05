"""Calibration: hubness, background similarity, empirical nulls and false-discovery control.

Raw scores are never presented as probabilities. A local alignment's score is compared with
the scores the same procedure reaches on order-destroyed and unrelated material.
"""

import numpy as np

from .align import smith_waterman


def k_occurrence_skew(targets, size):
    """Skewness of how often each target appears in others' top-k lists; large values mean hubs."""
    counts = np.bincount(np.asarray(targets, dtype=int), minlength=size).astype(float)
    spread = counts.std()
    return float(((counts - counts.mean()) ** 3).mean() / spread ** 3) if spread else 0.0


def background(a, b, quantile, rng, samples=20000):
    """The given quantile of similarity between randomly paired units of two sequences: the
    level an alignment must exceed to count a pair as positive evidence."""
    i = rng.integers(0, len(a), samples)
    j = rng.integers(0, len(b), samples)
    return float(np.quantile(np.einsum("ij,ij->i", a[i], b[j]), quantile))


def null_scores(a, b, box, threshold, gap_open, gap_extend, rng, shuffles, unrelated):
    """Smith–Waterman maxima for the same left block against
      - the right block with its unit order shuffled (same content, no order), and
      - right blocks of the same length at random positions outside the box (unrelated text).
    Returns {"shuffled": [...], "unrelated": [...]}."""
    a0, a1, b0, b1 = box
    left = a[a0:a1]
    right = b[b0:b1]
    out = {"shuffled": [], "unrelated": []}
    for _ in range(shuffles):
        block = left @ right[rng.permutation(len(right))].T
        found = smith_waterman(block, threshold, gap_open, gap_extend)
        out["shuffled"].append(found["score"] if found else 0.0)
    width = b1 - b0
    starts = [s for s in range(0, max(0, len(b) - width) + 1) if s + width <= b0 or s >= b1]
    for s in (rng.choice(starts, size=min(unrelated, len(starts)), replace=False) if starts else []):
        found = smith_waterman(left @ b[s:s + width].T, threshold, gap_open, gap_extend)
        out["unrelated"].append(found["score"] if found else 0.0)
    return out


def empirical(score, null):
    """z against the null, the one-sided empirical p = (1 + #null >= score) / (1 + #null), and the
    null's mean and size."""
    null = np.asarray(null, dtype=float)
    if not null.size:
        return {"z": None, "p": None, "mean": None, "null": 0}
    spread = null.std() or 1e-9
    return {"z": round(float((score - null.mean()) / spread), 4),
            "p": round(float((1 + (null >= score).sum()) / (1 + null.size)), 6),
            "mean": round(float(null.mean()), 6), "null": int(null.size)}


def gumbel(score, null):
    """The upper tail of a Gumbel (extreme-value) distribution fitted to the null by moments: the
    form local-alignment maxima take (Karlin & Altschul 1990), so p is not floored at
    1 / (1 + null size) as the empirical p is. Returns {"mu", "beta", "p"}, with p None when the
    null has no spread."""
    null = np.asarray(null, dtype=float)
    spread = null.std() if null.size else 0.0
    if spread <= 0:
        return {"mu": None, "beta": None, "p": None}
    beta = spread * np.sqrt(6) / np.pi
    mu = null.mean() - 0.5772156649 * beta
    p = -np.expm1(-np.exp(-(score - mu) / beta))
    return {"mu": round(float(mu), 6), "beta": round(float(beta), 6), "p": float(f"{p:.6g}")}


def benjamini_hochberg(pvalues, q):
    """Which hypotheses survive false-discovery control at level q, in input order."""
    p = np.asarray(pvalues, dtype=float)
    if not p.size:
        return []
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, p.size + 1) / p.size
    cutoff = np.flatnonzero(passed).max() + 1 if passed.any() else 0
    keep = np.zeros(p.size, dtype=bool)
    keep[order[:cutoff]] = True
    return keep.tolist()
