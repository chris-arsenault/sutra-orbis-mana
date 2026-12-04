"""Default parameters and the intrinsic, threading, porting and comparative discovery pipelines.

The defaults are untuned starting points from the design; experiments override them by name,
and the entities, threads, compose, parallels and port build stages use them as declared here.
Results are written through a recorder (backend.recording.Recorder), which enforces the data
contract.
"""

from dataclasses import dataclass, field

import numpy as np

from . import align, boundaries, calibration, entities, hierarchy, lexical, ranking, readings, relations, signals

# Boundary evidence and boundary choice.
SEGMENT = {
    "signal": "centroid",            # centroid | pairwise | energy | mmd | adjacent
    "scales": [2, 4, 8, 16, 32],     # context sizes in units
    "min_evidence": 0.5,             # share of a scale each side needs for a value
    "lexical_weight": 0.0,           # tf-idf cohesion (TextTiling) beside the vectors
    "persistence_weight": 0.0,       # rare-token persistence across the gap
    "lexical_scales": [4, 8],
    "rare_share": 0.05,              # a rare token is in 2 or more units and at most this share of them
    "section_weight": 0.0,           # source section breaks as a soft prior
    "entity_weight": 0.0,            # participant (entity and coreference chain) persistence across the gap
    "entity_scales": [4, 8],
    "method": "peaks",               # peaks | pelt
    "min_prominence": 1.0,           # in robust z units of the gap score
    "min_distance": 2,               # gaps between accepted peaks
    "min_size": 2,                   # units per segment
    "penalty": 2.0,                  # pelt: multiple of log(n) times the noise scale
}

# Hierarchical composition over the segments.
COMPOSE = {
    "method": "agglomerate",         # agglomerate | divide
    "boundary_weight": 0.5,          # how much boundary evidence raises a merge's cost
    "continuity_weight": 0.0,        # how much continuity overlap lowers it
    "continuity": "entities",        # entities (shared participants, where extracted; else lexical) | lexical
    "rare_share": 0.05,
    "length_weight": 0.0,            # cost growth with merged length
    "stop": 4.0,                     # stop above this multiple of the median initial merge cost
    "min_gain": 1.0,                 # divide: minimum dispersion fall, in noise-scale units
    "min_size": 2,
}

# Discontinuous resumption candidates.
RESUME = {
    "enabled": True,
    "max_gap": 60,                   # intervening units
    "margin": 0.02,                  # similarity above every intervening segment's
    "min_overlap": 0.1,              # continuity overlap between the two parts
    "continuity": "entities",        # entities (shared participants, where extracted; else lexical) | lexical
    "rare_share": 0.05,
    "gap_cost": 0.01,
    "top": 50,                       # candidates kept per edition
}

# Comparative discovery between two editions.
ALIGN = {
    "anchors_k": 3,                  # experiments: targets per unit when anchors are computed here
    "anchor_method": "csls",
    "min_anchors": 3,                # anchors in a chain before it proposes a region
    "max_gap": 8,                    # units between consecutive chained anchors
    "margin": 4,                     # units around a chain's box
    "background_quantile": 0.9,      # random-pair similarity a pair must exceed to score
    "gap_open": 0.3,
    "gap_extend": 0.1,
    "min_pairs": 3,                  # aligned pairs in a reported alignment
    "shuffles": 20,                  # order-destroyed nulls per alignment
    "unrelated": 20,                 # unrelated-block nulls per alignment
    "fdr": 0.05,                     # Benjamini–Hochberg level within an edition pair
    "collapse_iou": 0.5,             # redundant alignments merged above this overlap on both sides
    "seed": 0,
}

# Participant extraction (backend/entities.py) over an edition's ordered units.
ENTITIES = {
    "block_chars": 5000,             # units of one section read together, so coreference crosses units
}

# Threads of participants through an edition.
THREADS = {
    "min_mentions": 3,               # mentions of the participant
    "min_units": 2,                  # units that mention it
    "max_share": 0.5,                # participants in more of the edition's units do not thread
    "bridge": 2,                     # absences up to this many units stay inside a run
    "max_gap": 40,                   # longer absences end the thread; shorter ones are its gaps
    "min_size": 3,                   # units in a thread
}

# Porting compositions from a translation onto its aligned original.
PORT = {
    "origins": ["thread"],           # which of the translation's compositions are ported
    "min_coverage": 0.5,             # share of members that must have an aligned original unit
}

# Model readings (readings.py through backend/generation.py).
TRANSLATE = {
    "generator": "haiku-5.5",
    "block_chars": 3000,             # consecutive passages of one section translated together
}
CONTRAST = {
    "generator": "haiku-5.5",
    "max_units": 40,                 # longer sides are not read; the count is reported
}
ADJUDICATE = {
    "enabled": False,                # compose asks the model about ambiguous gaps (paid, needs --spend-limit)
    "generator": "haiku-5.5",
    "band": 0.5,                     # peaks whose prominence is within this of SEGMENT min_prominence
    "max_gaps": 50,
    "width": 4,                      # units shown on each side of the gap
}
ACCOUNTS = {
    "generator": "haiku-5.5",
    "origins": ["segment"],          # which compositions get an account (origin prefix)
    "max_units": 40,
}
RELATIONS = {
    "anonymize": True,               # role tokens instead of names in the rendered accounts
    "k": 5,                          # nearest accounts in other editions matched per account
    "min_events": 2,
    "threshold": 0.5,                # event cosine a pair must exceed to score
    "gap_open": 0.3,
    "gap_extend": 0.1,
}


@dataclass
class Intrinsic:
    score: np.ndarray
    components: dict
    cuts: list
    cut_evidence: dict
    segments: list
    nodes: list
    tops: list
    resumptions: list = field(default_factory=list)
    continuity: dict = field(default_factory=dict)
    readings: dict = field(default_factory=dict)  # adjudicated gap -> decision, applied, was_cut, prominence


def intrinsic(seq, segment=SEGMENT, compose=COMPOSE, resume=RESUME, participants=None, adjudicator=None,
              adjudicate=ADJUDICATE):
    """Segments, hierarchy and resumptions of one sequence. Participants (entities.Participants
    over seq.units) add participant persistence to the boundary evidence and serve as continuity
    wherever a stage asks for entities; without them, continuity is rare-token overlap. An
    adjudicator (a list of readings.adjudication tasks -> their decisions) reads the gaps whose
    prominence lies near the cut threshold and may add or remove those cuts."""
    vocab = lexical.Vocabulary(seq.texts) if (segment.get("lexical_weight") or segment.get("persistence_weight")
                                             or compose.get("continuity_weight") or resume.get("enabled")) else None

    def continuity(params):
        if params.get("continuity", "lexical") == "entities" and participants is not None:
            return participants
        return lexical.RareTokens(vocab or lexical.Vocabulary(seq.texts), params["rare_share"])

    score, components = signals.evidence(seq, segment, vocab, participants)
    if segment["method"] == "pelt":
        cuts, cut_evidence = boundaries.pelt(seq, segment["penalty"], segment["min_size"])
    else:
        cuts, cut_evidence = boundaries.peaks(score, segment["min_prominence"], segment["min_distance"],
                                              segment["min_size"])
    read = {}
    if adjudicator is not None:
        gaps = readings.ambiguous(score, segment["min_prominence"], adjudicate["band"], adjudicate["max_gaps"])
        tasks = [readings.adjudication(*readings.context(seq, k, adjudicate["width"])) for k in gaps]
        cuts, read = readings.adjudicate(cuts, list(gaps), adjudicator(tasks) if tasks else [], len(seq),
                                         segment["min_size"])
        read = {k: {**v, "prominence": gaps[k]} for k, v in read.items()}
        cut_evidence = {k: {**cut_evidence.get(k, {}), **({"reading": read[k]} if k in read else {})} for k in cuts}
    for k in cuts:
        cut_evidence[k] = {**cut_evidence.get(k, {}), "gap_score": _round(score[k]),
                           **{name: _round(values[k]) for name, values in components.items()}}
    segs = boundaries.segments(cuts, len(seq))
    used = {}
    if compose["method"] == "divide":
        nodes, tops = hierarchy.divide(seq, compose)
    else:
        merging = continuity(compose) if compose.get("continuity_weight") else None
        if merging:
            used["compose"] = merging.name
        nodes, tops = hierarchy.agglomerate(seq, segs, score, compose, merging)
    found = []
    if resume.get("enabled"):
        resuming = continuity(resume)
        used["resume"] = resuming.name
        found = hierarchy.resumptions(seq, segs, resume, resuming)[: resume["top"]]
    return Intrinsic(score, components, cuts, cut_evidence, segs, nodes, tops, found, used, read)


def _round(value):
    return None if not np.isfinite(value) else round(float(value), 4)


def record_intrinsic(recorder, seq, result, method):
    """Write segments, hierarchy nodes with containment, and resumptions. Returns composition ids
    by node id."""
    origin = f"segment:{method}"
    for a, b in result.segments:
        recorder.composition(seq.edition, seq.units[a:b], origin, scale="segment", evidence={
            "start": result.cut_evidence.get(a - 1), "end": result.cut_evidence.get(b - 1)})
    heights, ids = {}, {}
    # A child is strictly smaller than its parent, so smallest first records every child before its parent.
    for node in sorted(result.nodes, key=lambda n: (n.stop - n.start, n.start)):
        heights[node.id] = 1 + max(heights[c] for c in node.children) if node.children else 0
        kind = node.evidence.get("origin", "node")
        ids[node.id] = recorder.composition(
            seq.edition, seq.units[node.start:node.stop], origin if kind == "segment" else f"hierarchy:{kind}",
            scale="segment" if kind == "segment" else f"height {heights[node.id]}",
            children=[ids[c] for c in node.children], evidence=None if kind == "segment" else node.evidence)
    for r in result.resumptions:
        (a, b), (c, d) = result.segments[r["first"]], result.segments[r["second"]]
        recorder.composition(seq.edition, seq.units[a:b] + seq.units[c:d], "resumption", scale="resumption",
                             gap_evidence=[{k: v for k, v in r.items() if k not in ("first", "second")}], evidence=r)
    return ids


def record_threads(recorder, edition, units, found):
    """Write participant threads (entities.threads) over `units`, the ids the participants index.
    Returns composition ids in the order of `found`."""
    ids = []
    for t in found:
        members, _ = entities.members_of(t, units)
        ids.append(recorder.composition(edition, members, "thread", scale="thread", gap_evidence=t["gaps"], evidence={
            "chains": t["chains"], "labels": t["labels"], "mentioning_units": t["mentioning_units"],
            "runs": len(t["runs"])}))
    return ids


def record_port(recorder, original, source, translation, origins, ported):
    """Write a composition ported (port.port) from a translation's composition `source` (its key)
    onto the original edition."""
    return recorder.composition(original, ported["units"], "port", scale="ported", gap_evidence=ported["gap_evidence"],
                                evidence={"from": source, "translation": translation, "origins": origins,
                                          "coverage": ported["coverage"], "unmapped": ported["unmapped"][:20],
                                          "unmapped_count": len(ported["unmapped"]), "filled": ported["filled"][:20],
                                          "filled_count": len(ported["filled"]), "inversions": ported["inversions"]})


def relational(accounts, renders, events, params=RELATIONS):
    """Pairs of accounts in different editions that tell matching event sequences.

    accounts: (key, edition, account) triples; renders: one unit vector per account (its rendered
    text); events: per account, one unit vector per event. Each account's `k` nearest accounts in
    other editions by render cosine are matched by relations.match; pairs with aligned events are
    returned once, best normalized score first."""
    if len(accounts) < 2:
        return []
    matrix = np.asarray(renders)
    editions = np.array([e for _, e, _ in accounts])
    candidates = set()
    for start in range(0, len(accounts), 1024):
        block = matrix[start:start + 1024] @ matrix.T
        for row, sims in enumerate(block):
            i = start + row
            sims = np.where(editions == editions[i], -np.inf, sims)
            for j in np.argsort(-sims)[: params["k"]]:
                if np.isfinite(sims[j]):
                    candidates.add((min(i, int(j)), max(i, int(j))))
    found = []
    for i, j in sorted(candidates):
        matched = relations.match(accounts[i][2], accounts[j][2], events[i], events[j], params)
        if matched and matched["pairs"]:
            found.append({"left": accounts[i][0], "right": accounts[j][0],
                          "render_cosine": round(float(matrix[i] @ matrix[j]), 6), **matched})
    return sorted(found, key=lambda f: (-f["normalized"], f["left"], f["right"]))


def pair_anchors(a, b, k, method):
    """Anchors from both directions, as (i, j, score) with the better score for duplicates."""
    best = {}
    for i, j, score, _, _ in align.anchors(a.vectors, b.vectors, k, method):
        best[(i, j)] = max(score, best.get((i, j), -np.inf))
    for j, i, score, _, _ in align.anchors(b.vectors, a.vectors, k, method):
        best[(i, j)] = max(score, best.get((i, j), -np.inf))
    return [(i, j, s) for (i, j), s in sorted(best.items())]


def comparative(a, b, points, params=ALIGN):
    """Alignments between sequences a and b grown from anchor points (i, j, score).

    Each chain of anchors proposes a region; Smith–Waterman traces an ordered alignment inside it;
    shuffled and unrelated nulls give an empirical p; Benjamini–Hochberg controls false discoveries
    within the pair; redundant overlapping alignments collapse into the best. Returns dicts with
    index ranges, pairs, gaps and scores, best first."""
    rng = np.random.default_rng(params["seed"])
    threshold = calibration.background(a.vectors, b.vectors, params["background_quantile"], rng)
    found = []
    for chain in align.chains(points, params["max_gap"], params["min_anchors"]):
        box = align.region(points, chain, params["margin"], len(a), len(b))
        a0, a1, b0, b1 = box
        local = align.smith_waterman(a.vectors[a0:a1] @ b.vectors[b0:b1].T, threshold, params["gap_open"],
                                     params["gap_extend"])
        if not local or len(local["pairs"]) < params["min_pairs"]:
            continue
        pairs = [(a0 + i, b0 + j) for i, j in local["pairs"]]
        null = calibration.null_scores(a.vectors, b.vectors, box, threshold, params["gap_open"], params["gap_extend"],
                                       rng, params["shuffles"], params["unrelated"])
        shuffled = calibration.empirical(local["score"], null["shuffled"])
        unrelated = calibration.empirical(local["score"], null["unrelated"])
        # An alignment has to beat both nulls; the larger p is the one that counts.
        available = [p for p in (shuffled["p"], unrelated["p"]) if p is not None]
        left = (pairs[0][0], pairs[-1][0] + 1)
        right = (pairs[0][1], pairs[-1][1] + 1)
        found.append({
            "key": len(found), "pair": (a.edition, b.edition), "left": left, "right": right, "pairs": pairs,
            "similarities": [round(float(a.vectors[i] @ b.vectors[j]), 6) for i, j in pairs],
            "gaps": [{**g, "start": g["start"] + (a0 if g["side"] == "left" else b0)} for g in local["gaps"]],
            "score": local["score"], "normalized": local["score"] / len(pairs),
            "left_coverage": len({i for i, _ in pairs}) / (left[1] - left[0]),
            "right_coverage": len({j for _, j in pairs}) / (right[1] - right[0]),
            "shuffled": shuffled, "unrelated": unrelated,
            "p": max(available) if available else None,
            "anchors": len(chain), "box": box, "threshold": round(threshold, 6),
        })
    keep = calibration.benjamini_hochberg([f["p"] if f["p"] is not None else 1.0 for f in found], params["fdr"])
    for f, k in zip(found, keep):
        f["discovery"] = bool(k)
    kept, absorbed = ranking.collapse(found, params["collapse_iou"])
    for f in kept:
        f["absorbed"] = sorted(k for k, v in absorbed.items() if v == f["key"])
    return kept


def record_alignment(recorder, a, b, found, origin):
    """Write one alignment and the span it covers on each side as compositions of origin
    `alignment`. Returns (alignment id, left composition id, right composition id)."""
    evidence = {k: found[k] for k in ("shuffled", "unrelated", "p", "discovery", "anchors", "threshold", "absorbed")}
    evidence["box"] = list(found["box"])
    evidence["gaps"] = [{"side": g["side"], "units": (a if g["side"] == "left" else b).units[g["start"]:g["start"] + g["length"]]}
                        for g in found["gaps"]]
    evidence["method"] = origin
    left = recorder.composition(a.edition, a.units[found["left"][0]:found["left"][1]], "alignment", scale="alignment",
                                evidence={"with": b.edition, "method": origin})
    right = recorder.composition(b.edition, b.units[found["right"][0]:found["right"][1]], "alignment", scale="alignment",
                                 evidence={"with": a.edition, "method": origin})
    aid = recorder.alignment(
        [(a.units[i], b.units[j], s) for (i, j), s in zip(found["pairs"], found["similarities"])],
        raw=round(found["score"], 6), normalized=round(found["normalized"], 6),
        left_coverage=round(found["left_coverage"], 6), right_coverage=round(found["right_coverage"], 6),
        left_composition=left, right_composition=right, evidence=evidence)
    return aid, left, right
