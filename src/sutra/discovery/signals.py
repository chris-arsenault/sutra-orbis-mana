"""Boundary evidence at every gap between consecutive units of a sequence.

Gap k lies between units k and k+1 (k = 0..n-2). At scale w the left context is up to w units
ending at unit k and the right context up to w units starting at unit k+1. A gap without
`min_evidence * w` units on both sides has no value at that scale (nan): missing evidence is not
evidence of continuity or of a boundary.
"""

import math

import numpy as np

from . import lexical

VECTOR_SIGNALS = ("centroid", "pairwise", "energy", "mmd", "adjacent")


def _sides(n, w, min_evidence):
    g = np.arange(1, n)
    lo, hi = np.maximum(0, g - w), np.minimum(n, g + w)
    enough = np.minimum(g - lo, hi - g) >= max(1, math.ceil(w * min_evidence))
    return g, lo, hi, enough


def centroid(seq, w, min_evidence=0.5):
    """1 - cosine of the weighted mean vectors left and right of each gap, from prefix sums."""
    n = len(seq)
    if n < 2:
        return np.zeros(0)
    prefix = np.vstack([np.zeros(seq.vectors.shape[1]), np.cumsum(seq.weights[:, None] * seq.vectors, axis=0)])
    g, lo, hi, enough = _sides(n, w, min_evidence)
    left, right = prefix[g] - prefix[lo], prefix[hi] - prefix[g]
    cos = np.einsum("ij,ij->i", left, right) / (np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1))
    return np.where(enough, 1.0 - cos, np.nan)


def pairwise(seq, w, min_evidence=0.5):
    """1 - mean pairwise cosine between left and right units (weighted). Unlike the centroid
    cosine it does not normalize the means, so mixed contexts read as distant."""
    n = len(seq)
    if n < 2:
        return np.zeros(0)
    prefix = np.vstack([np.zeros(seq.vectors.shape[1]), np.cumsum(seq.weights[:, None] * seq.vectors, axis=0)])
    mass = np.concatenate([[0.0], np.cumsum(seq.weights)])
    g, lo, hi, enough = _sides(n, w, min_evidence)
    left = (prefix[g] - prefix[lo]) / (mass[g] - mass[lo])[:, None]
    right = (prefix[hi] - prefix[g]) / (mass[hi] - mass[g])[:, None]
    return np.where(enough, 1.0 - np.einsum("ij,ij->i", left, right), np.nan)


def _grams(seq, w, min_evidence, statistic):
    n = len(seq)
    out = np.full(max(0, n - 1), np.nan)
    g, lo, hi, enough = _sides(n, w, min_evidence)
    for k in np.flatnonzero(enough):
        left, right = seq.vectors[lo[k]:g[k]], seq.vectors[g[k]:hi[k]]
        out[k] = statistic(left @ left.T, right @ right.T, left @ right.T)
    return out


def energy(seq, w, min_evidence=0.5):
    """Energy distance between the left and right unit sets; unit vectors give |x-y| = sqrt(2-2x·y)."""
    def distance(dots):
        return np.sqrt(np.clip(2 - 2 * dots, 0, None))
    return _grams(seq, w, min_evidence,
                  lambda ll, rr, lr: 2 * distance(lr).mean() - distance(ll).mean() - distance(rr).mean())


def mmd(seq, w, min_evidence=0.5, gamma=1.0):
    """Squared maximum mean discrepancy with an RBF kernel exp(-gamma |x-y|^2) = exp(-2 gamma (1-x·y))."""
    def kernel(dots):
        return np.exp(-2 * gamma * (1 - dots))
    return _grams(seq, w, min_evidence,
                  lambda ll, rr, lr: kernel(ll).mean() + kernel(rr).mean() - 2 * kernel(lr).mean())


def adjacent(seq, w=1, min_evidence=0.5):
    """1 - cosine of consecutive units: the single-unit baseline."""
    if len(seq) < 2:
        return np.zeros(0)
    return 1.0 - np.einsum("ij,ij->i", seq.vectors[:-1], seq.vectors[1:])


def standardize(values):
    """Robust z-scores within one sequence and scale: (x - median) / (1.4826 MAD). nan stays nan."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return values.copy()
    median = np.median(finite)
    spread = 1.4826 * np.median(np.abs(finite - median))
    if spread < 1e-12:
        spread = finite.std() or 1.0
    return (values - median) / spread


def section_changes(seq):
    """1 where the source places a section break at a gap. A soft prior, not a forced boundary."""
    return np.array([float(a != b) for a, b in zip(seq.sections, seq.sections[1:])])


def evidence(seq, params, vocab=None, participants=None, discourse=None):
    """Every configured signal at every scale, standardized, plus the combined gap score.

    Participant persistence (entities.Participants over the sequence's units) joins when
    params["entity_weight"] is set and participants are given; discourse-mark persistence
    (tense, mood, speakers and addressees, sentence-opening connectives: events.marks indexed
    the same way) when params["discourse_weight"] is set and discourse is given. Returns (score per gap,
    {name: standardized array}). A gap's score is the weighted mean of the available standardized
    signals; a gap with none has score nan."""
    components, weights = {}, {}
    fn = {"centroid": centroid, "pairwise": pairwise, "energy": energy, "mmd": mmd, "adjacent": adjacent}
    scales = [1] if params["signal"] == "adjacent" else params["scales"]
    for w in scales:
        components[f"{params['signal']}@{w}"] = standardize(fn[params["signal"]](seq, w, params["min_evidence"]))
        weights[f"{params['signal']}@{w}"] = 1.0 / len(scales)
    if params.get("lexical_weight") or params.get("persistence_weight"):
        vocab = vocab or lexical.Vocabulary(seq.texts)
        for w in params["lexical_scales"]:
            if params.get("lexical_weight"):
                components[f"cohesion@{w}"] = standardize(lexical.cohesion(vocab, w))
                weights[f"cohesion@{w}"] = params["lexical_weight"] / len(params["lexical_scales"])
            if params.get("persistence_weight"):
                rare = vocab.rare(params["rare_share"])
                components[f"persistence@{w}"] = standardize(lexical.persistence(vocab, w, rare))
                weights[f"persistence@{w}"] = params["persistence_weight"] / len(params["lexical_scales"])
    if params.get("entity_weight") and participants is not None:
        for w in params["entity_scales"]:
            components[f"entities@{w}"] = standardize(participants.persistence(w))
            weights[f"entities@{w}"] = params["entity_weight"] / len(params["entity_scales"])
    if params.get("discourse_weight") and discourse is not None:
        for w in params["discourse_scales"]:
            components[f"discourse@{w}"] = standardize(discourse.persistence(w))
            weights[f"discourse@{w}"] = params["discourse_weight"] / len(params["discourse_scales"])
    if params.get("section_weight"):
        components["section"] = section_changes(seq)
        weights["section"] = params["section_weight"]
    n = max(0, len(seq) - 1)
    total, mass = np.zeros(n), np.zeros(n)
    for name, values in components.items():
        present = np.isfinite(values)
        total[present] += weights[name] * values[present]
        mass[present] += weights[name]
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(mass > 0, total / np.where(mass > 0, mass, 1), np.nan)
    return score, components
