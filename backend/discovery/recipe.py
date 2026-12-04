"""Default parameters and the intrinsic, threading, porting, narrative, relational and
comparative discovery pipelines.

The defaults are untuned starting points from the design; experiments override them by name,
and the build stages use them as declared here. Results are written through a recorder
(backend.recording.Recorder), which enforces the data contract.
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import align, analogy, boundaries, calibration, contrast, entities, hierarchy, lexical, narrative, ranking, signals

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
    "discourse_weight": 0.0,         # persistence of tense, mood, speakers, addressees and opening connectives
    "discourse_scales": [2, 4],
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

# Machine translation of originals with no aligned English edition (backend/translation.py).
TRANSLATE = {
    "generator": "haiku-5.5",
    "block_chars": 3000,             # consecutive passages of one section translated together
}

# Narrative chains counted from extracted events (narrative.py).
NARRATIVE = {
    "roles": ["subj", "obj", "iobj"],  # argument roles that make protagonist slots
    "document": "section",           # section | edition: the span within which slots pair
    "window": 8,                     # later slots of the same protagonist paired with each slot
    "min_count": 5,                  # a seed slot's count
    "min_pair": 2,                   # co-occurrences a slot needs with every chain member to join
    "min_score": 0.5,                # mean PMI a new slot adds per chain member
    "max_size": 8,
    "min_size": 3,
    "max_seeds": 500,
    "overlap": 0.5,                  # chains sharing more of their slots (Jaccard) than this collapse
    "min_matched": 3,                # distinct chain slots a protagonist fills for an instance
}

# Structure-mapping alignment of event sequences (analogy.py).
ANALOGY = {
    "similarity": "distributional",  # distributional (learned from the counts) | exact (lemma identity)
    "role_weight": 0.5,              # role agreement under the participant mapping beside predicate similarity
    "threshold": 0.4,                # pair score an aligned pair must exceed
    "gap_open": 0.5,
    "gap_extend": 0.2,
    "iterations": 5,                 # order/mapping alternations at most
    "min_events": 3,                 # events each side needs
}

# Cross-edition relations between compositions whose event sequences align.
RELATIONS = {
    "origins": ["segment", "thread"],  # compositions compared (origin prefix)
    "max_events": 300,               # longer compositions are not compared; the count is reported
    "k": 5,                          # candidate compositions in other editions per composition
    "max_df": 0.2,                   # predicates in more of the compositions than this do not retrieve
    "min_pairs": 3,                  # aligned events in a reported relation
    "shuffles": 20,                  # order-destroyed nulls per relation
    "fdr": 0.05,
    "seed": 0,
}

# Differences of the events on the two sides of each discovered parallel.
CONTRAST = {
    "max_events": 300,               # longer sides are not compared; the count is reported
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


def intrinsic(seq, segment=SEGMENT, compose=COMPOSE, resume=RESUME, participants=None, discourse=None):
    """Segments, hierarchy and resumptions of one sequence. Participants (entities.Participants
    over seq.units) add participant persistence to the boundary evidence and serve as continuity
    wherever a stage asks for entities; without them, continuity is rare-token overlap. Discourse
    marks (events.marks indexed the same way) add their persistence to the boundary evidence."""
    vocab = lexical.Vocabulary(seq.texts) if (segment.get("lexical_weight") or segment.get("persistence_weight")
                                             or compose.get("continuity_weight") or resume.get("enabled")) else None

    def continuity(params):
        if params.get("continuity", "lexical") == "entities" and participants is not None:
            return participants
        return lexical.RareTokens(vocab or lexical.Vocabulary(seq.texts), params["rare_share"])

    score, components = signals.evidence(seq, segment, vocab, participants, discourse)
    if segment["method"] == "pelt":
        cuts, cut_evidence = boundaries.pelt(seq, segment["penalty"], segment["min_size"])
    else:
        cuts, cut_evidence = boundaries.peaks(score, segment["min_prominence"], segment["min_distance"],
                                              segment["min_size"])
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
    return Intrinsic(score, components, cuts, cut_evidence, segs, nodes, tops, found, used)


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


def documents(events, section_of, how):
    """One edition's events grouped into the documents narrative counts pair within: per source
    section (section_of maps unit -> section) or the whole edition."""
    if how == "edition":
        return [events] if events else []
    groups = defaultdict(list)
    for e in events:
        groups[section_of[e["unit"]]].append(e)
    return [g for _, g in sorted(groups.items(), key=lambda kv: kv[1][0]["id"])]


def similarity(model, params=ANALOGY):
    """The predicate similarity an alignment uses: learned from narrative counts, or identity."""
    return model.similarity() if params["similarity"] == "distributional" and model is not None else narrative.exact


def compare(left, right, similar, params=ANALOGY):
    """Structure-mapping alignment of two event sequences with its differences, or None."""
    found = analogy.align(left, right, similar, params)
    if found is None:
        return None
    found.pop("matrix")
    return {**found, "aligned": contrast.aligned(left, right, found),
            "differences": contrast.differences(left, right, found)}


def retrieve(subjects, params=RELATIONS):
    """Candidate pairs of subjects (key, edition, events) in different editions: each subject's
    k nearest by tf-idf cosine over predicate lemmas, through an inverted index; lemmas in more
    than max_df of the subjects do not retrieve. Returns {(i, j): cosine} with i < j."""
    bags = [Counter(e["lemma"] for e in events) for _, _, events in subjects]
    df = Counter(lemma for bag in bags for lemma in bag)
    n = len(subjects)
    idf = {lemma: math.log(n / d) for lemma, d in df.items() if d <= params["max_df"] * n}
    vectors = []
    for bag in bags:
        v = {lemma: (1 + math.log(c)) * idf[lemma] for lemma, c in bag.items() if lemma in idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vectors.append({lemma: x / norm for lemma, x in v.items()})
    postings = defaultdict(list)
    for i, v in enumerate(vectors):
        for lemma, x in v.items():
            postings[lemma].append((i, x))
    found = {}
    for i, v in enumerate(vectors):
        scores = Counter()
        for lemma, x in v.items():
            for j, y in postings[lemma]:
                if subjects[j][1] != subjects[i][1]:
                    scores[j] += x * y
        for j, s in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: params["k"]]:
            found[(min(i, j), max(i, j))] = round(s, 6)
    return found


def relational(subjects, similar, params=RELATIONS, align_params=ANALOGY):
    """Pairs of subjects (key, edition, events) in different editions whose event sequences
    align: retrieved candidates are aligned (analogy.align); each alignment's score is compared
    with the same events in shuffled order, p from the extreme-value tail fitted to that null
    (calibration.gumbel; the empirical p where the null has no spread), and Benjamini–Hochberg
    holds the false-discovery rate across all of them. Returns dicts of left, right, retrieval cosine,
    the alignment, its differences, the null, p and discovery, best per-pair score first."""
    rng = np.random.default_rng(params["seed"])
    found = []
    for (i, j), cosine in sorted(retrieve(subjects, params).items()):
        left, right = subjects[i][2], subjects[j][2]
        result = analogy.align(left, right, similar, align_params)
        if result is None or len(result["pairs"]) < params["min_pairs"]:
            continue
        matrix = result.pop("matrix")
        scores = analogy.shuffled_scores(matrix, align_params, rng, params["shuffles"])
        null = {**calibration.empirical(result["score"], scores), "gumbel": calibration.gumbel(result["score"], scores)}
        # The extreme-value tail where the null has spread; otherwise the empirical p.
        p = null["gumbel"]["p"] if null["gumbel"]["p"] is not None else null["p"]
        found.append({"left": subjects[i][0], "right": subjects[j][0], "retrieval": cosine, **result,
                      "aligned": contrast.aligned(left, right, result),
                      "differences": contrast.differences(left, right, result), "shuffled": null, "p": p})
    keep = calibration.benjamini_hochberg([f["p"] if f["p"] is not None else 1.0 for f in found], params["fdr"])
    for f, k in zip(found, keep):
        f["discovery"] = bool(k)
    return sorted(found, key=lambda f: (-f["normalized"], f["left"], f["right"]))


def record_schemas(recorder, model, chains, events, texted, params=NARRATIVE):
    """Write the narrative statistics and induced chains, and each chain's instances as
    compositions of origin `schema`: the units of a protagonist's events that fill the chain's
    slots, with skipped passages as gaps. events: {edition: [events]}; texted: {edition: unit
    ids with text in order}. Returns the number of instances."""
    slots, pairs = model.rows()
    recorder.narrative(slots, pairs, chains)
    count = 0
    for edition in sorted(events):
        position = {u: n for n, u in enumerate(texted[edition])}
        for chain in chains:
            for protagonist, hits in narrative.instances(chain["slots"], events[edition], params["roles"],
                                                         params["min_matched"]):
                units = sorted({events[edition][n]["unit"] for n in hits}, key=position.__getitem__)
                gaps = [{"schema": chain["id"], "units": position[b] - position[a] - 1}
                        for a, b in zip(units, units[1:]) if position[b] - position[a] > 1]
                recorder.composition(edition, units, "schema", scale="schema", gap_evidence=gaps, evidence={
                    "schema": chain["id"], "slots": chain["slots"], "protagonist": protagonist,
                    "events": [events[edition][n]["id"] for n in hits]})
                count += 1
    return count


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
