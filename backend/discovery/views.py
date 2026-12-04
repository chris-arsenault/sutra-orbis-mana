"""Independent views of how two spans compare. Each view keeps its own score; none is a probability.

  pooled      cosine of weighted pooled vectors (meaning, not progression)
  direct      cosine of whole-span embeddings, when a vector for each span is supplied
  coverage    symmetric best-match coverage (shared content regardless of order)
  transport   expected similarity under entropic optimal transport (order-free)
  ordered     maximum increasing one-to-one alignment over both spans (research.ordered_pairs)
  sequence    monotone warping over both complete spans (research.sequence_score)
  local       Smith–Waterman score per aligned pair, with each side's coverage
  lexical     rare-token overlap, independent of the embedding
"""

import numpy as np

from ..research import ordered_pairs, sequence_score
from . import align, lexical


def compare(a, b, wa=None, wb=None, params=None, direct=None, texts=None):
    """Scores of span a against span b. a, b: unit vectors in order; wa, wb: unit weights;
    direct: optional (vector a, vector b); texts: optional (texts a, texts b) for the lexical view."""
    params = params or {}
    similarity = np.clip(a @ b.T, -1, 1)
    wa = np.ones(len(a)) if wa is None else np.asarray(wa, float)
    wb = np.ones(len(b)) if wb is None else np.asarray(wb, float)
    pa, pb = wa @ a, wb @ b
    scores = {"pooled": float(pa @ pb / (np.linalg.norm(pa) * np.linalg.norm(pb)))}
    if direct is not None:
        scores["direct"] = float(np.asarray(direct[0]) @ np.asarray(direct[1]))
    left, right = align.best_match(similarity)
    scores["coverage"] = (left + right) / 2
    scores["transport"] = align.transport(similarity, wa, wb, params.get("transport_reg", 0.05))["score"]
    pairs = ordered_pairs(similarity)
    scores["ordered"] = 2 * sum(float(similarity[i, j]) for i, j in pairs) / (len(a) + len(b))
    scores["sequence"] = sequence_score(similarity)
    local = align.smith_waterman(similarity, params.get("threshold", 0.5), params.get("gap_open", 0.3),
                                 params.get("gap_extend", 0.1))
    if local:
        aligned = local["pairs"]
        scores["local"] = local["score"] / len(aligned)
        scores["local_left_coverage"] = len({i for i, _ in aligned}) / len(a)
        scores["local_right_coverage"] = len({j for _, j in aligned}) / len(b)
    else:
        scores["local"] = scores["local_left_coverage"] = scores["local_right_coverage"] = 0.0
    if texts is not None:
        sets = [set(lexical.tokens(" ".join(t))) for t in texts]
        scores["lexical"] = lexical.overlap(*sets)
    return {k: round(v, 6) for k, v in scores.items()}
