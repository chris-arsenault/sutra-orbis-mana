"""Evaluation measures. References are whatever an experiment declares (source divisions, an
exhaustive run, evaluation judgments); these functions do not decide what counts as truth."""

import math

import numpy as np

from .ranking import interval_iou


def boundary_scores(predicted, reference, tolerance):
    """Precision, recall and F1 of boundary gaps, each reference matched at most once within
    `tolerance` gaps."""
    predicted, reference = sorted(predicted), sorted(reference)
    unmatched, hits = list(reference), 0
    for p in predicted:
        close = [r for r in unmatched if abs(r - p) <= tolerance]
        if close:
            unmatched.remove(min(close, key=lambda r: abs(r - p)))
            hits += 1
    precision = hits / len(predicted) if predicted else 0.0
    recall = hits / len(reference) if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "predicted": len(predicted), "reference": len(reference)}


def _labels(boundaries, n):
    labels, current = np.zeros(n, dtype=int), 0
    cuts = set(boundaries)
    for i in range(n):
        labels[i] = current
        if i in cuts:
            current += 1
    return labels


def pk(predicted, reference, n, k=None):
    """Beeferman's P_k: probability that units k apart are inconsistently placed in or across segments."""
    ref, hyp = _labels(reference, n), _labels(predicted, n)
    k = k or max(2, round(n / (2 * (len(reference) + 1))))
    if n <= k:
        return 0.0
    same_ref = ref[:-k] == ref[k:]
    same_hyp = hyp[:-k] == hyp[k:]
    return float((same_ref != same_hyp).mean())


def window_diff(predicted, reference, n, k=None):
    """Pevzner & Hearst's WindowDiff: share of windows whose boundary counts differ."""
    k = k or max(2, round(n / (2 * (len(reference) + 1))))
    if n <= k:
        return 0.0
    r = np.zeros(n - 1)
    h = np.zeros(n - 1)
    r[[b for b in reference if b < n - 1]] = 1
    h[[b for b in predicted if b < n - 1]] = 1
    rc = np.concatenate([[0], np.cumsum(r)])
    hc = np.concatenate([[0], np.cumsum(h)])
    starts = np.arange(n - k)
    return float(((rc[starts + k] - rc[starts]) != (hc[starts + k] - hc[starts])).mean())


def span_agreement(predicted, reference, threshold=0.5):
    """How predicted spans (start, stop) match reference spans: mean best IoU each way, and
    overmerge (a prediction covering several references by >= threshold of each) and oversplit
    (a reference covered by several predictions) rates."""
    def best(xs, ys):
        return float(np.mean([max(interval_iou(x, y) for y in ys) for x in xs])) if xs and ys else 0.0

    def covers(outer, inner):
        return max(0, min(outer[1], inner[1]) - max(outer[0], inner[0])) / (inner[1] - inner[0]) >= threshold

    overmerge = sum(sum(covers(p, r) for r in reference) > 1 for p in predicted) / len(predicted) if predicted else 0.0
    oversplit = sum(sum(covers(r, p) for p in predicted) > 1 for r in reference) / len(reference) if reference else 0.0
    return {"precision_iou": best(predicted, reference), "recall_iou": best(reference, predicted),
            "overmerge": overmerge, "oversplit": oversplit}


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant) if relevant else 0.0


def ndcg(ranked, gains, k):
    """Normalized discounted cumulative gain with graded gains {id: gain}."""
    dcg = sum(gains.get(item, 0) / math.log2(r + 2) for r, item in enumerate(ranked[:k]))
    ideal = sum(g / math.log2(r + 2) for r, g in enumerate(sorted(gains.values(), reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0


def pruning_recall(found, exhaustive):
    """Share of the exhaustive procedure's results the pruned procedure also found."""
    exhaustive = set(exhaustive)
    return len(set(found) & exhaustive) / len(exhaustive) if exhaustive else 1.0


def shuffle_degradation(score, shuffled):
    """How far the score falls when order is destroyed: (score - mean shuffled) / score."""
    return (score - float(np.mean(shuffled))) / score if score and len(shuffled) else 0.0
