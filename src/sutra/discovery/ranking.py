"""Combining and pruning ranked candidates."""

from collections import defaultdict


def reciprocal_rank_fusion(rankings, k=60):
    """Fuse ranked id lists from independent views: score = sum over views of 1 / (k + rank).
    Returns [(id, fused score, {view: rank})] best first; each view's rank stays visible."""
    fused, ranks = defaultdict(float), defaultdict(dict)
    for view, ids in rankings.items():
        for rank, item in enumerate(ids, 1):
            fused[item] += 1 / (k + rank)
            ranks[item][view] = rank
    return sorted(((i, round(s, 8), ranks[i]) for i, s in fused.items()), key=lambda r: (-r[1], str(r[0])))


def interval_iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union else 0.0


def collapse(items, iou):
    """Non-maximum suppression of redundant alignments between the same two editions: an item is
    dropped when both its sides overlap an already kept, better item by at least `iou`. Items are
    dicts with key, left (start, stop), right (start, stop) and score. Returns kept items and a
    map from each dropped key to the key that absorbed it."""
    kept, absorbed = [], {}
    for item in sorted(items, key=lambda x: -x["score"]):
        for other in kept:
            if (other["pair"] == item["pair"] and interval_iou(other["left"], item["left"]) >= iou
                    and interval_iou(other["right"], item["right"]) >= iou):
                absorbed[item["key"]] = other["key"]
                break
        else:
            kept.append(item)
    return kept, absorbed


def diversify(items, per_group, group):
    """Keep at most `per_group` items per group (e.g. per work pair), best first."""
    counts, kept = defaultdict(int), []
    for item in sorted(items, key=lambda x: -x["score"]):
        g = group(item)
        if counts[g] < per_group:
            counts[g] += 1
            kept.append(item)
    return kept
