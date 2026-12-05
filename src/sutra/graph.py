"""Local, typed adjacency indexed in both directions.

Edges are built per scope so one source can change without rebuilding the graph:
  structure  per edition   work → edition, containment, reading order, window membership
  align     per group     aligned witnesses of the same text sharing a native reference
  neighbors  per kind      the closest passages in other traditions and works
  parallels  per edition pair  calibrated local alignments between computed compositions
"""

from collections import defaultdict

import numpy as np

from .compositions import label as composition_label

NEIGHBORS = 3
# float32 cosines of unit vectors err by well under 1e-5; candidates this close to the k-th are rescored exactly.
MARGIN = 1e-5
EVIDENCE = "Edition-text cosine across different traditions and works. Multipart units use a length-weighted mean."


def structure_edges(db, edition):
    ed = db.execute("SELECT * FROM editions WHERE id=?", (edition,)).fetchone()
    edges = [("work/" + ed["work"], "edition/" + edition, "edition", ed["edition"], None, "corpus-v2")]
    prior = None
    for r in db.execute("SELECT id,section FROM units WHERE edition_id=? ORDER BY pos", (edition,)):
        edges.append(("edition/" + edition, r["id"], "contains", r["section"], None, "corpus-v2"))
        if prior and prior["section"] == r["section"]:
            edges.append((prior["id"], r["id"], "next", "Consecutive native units in this section", None, "corpus-v2"))
        prior = r
    for r in db.execute("SELECT id,kind,title FROM spans WHERE edition_id=?", (edition,)):
        edges.append(("edition/" + edition, r["id"], "includes " + r["kind"], r["title"], None, "corpus-v2"))
    for r in db.execute(
        "SELECT m.span,m.unit,m.pos FROM members m JOIN spans s ON s.id=m.span WHERE s.edition_id=?",
        (edition,),
    ):
        edges.append((r["span"], r["unit"], "has member", f"Position {r['pos'] + 1}", None, "corpus-v2"))
    return edges


def alignment_edges(db, editions):
    by_ref = defaultdict(list)
    edges = []
    for edition in sorted(editions):
        for r in db.execute("SELECT id,ref FROM units WHERE edition_id=? ORDER BY pos", (edition,)):
            for prev in by_ref[r["ref"]]:
                edges.append((prev, r["id"], "aligned edition", "Same work and native reference: " + r["ref"], None, "corpus-v2"))
            by_ref[r["ref"]].append(r["id"])
    return edges


def aligned_units(db, source, target):
    """Units of edition `source` mapped to the units of edition `target` that share their native
    reference ('aligned edition' edges, stored in one direction), in target order."""
    mapping = defaultdict(list)
    for a, b in db.execute("""SELECT e.src,e.dst FROM edges e JOIN units s ON s.id=e.src JOIN units d ON d.id=e.dst
            WHERE e.kind='aligned edition' AND s.edition_id=? AND d.edition_id=? ORDER BY d.pos""", (source, target)):
        mapping[a].append(b)
    for b, a in db.execute("""SELECT e.src,e.dst FROM edges e JOIN units s ON s.id=e.src JOIN units d ON d.id=e.dst
            WHERE e.kind='aligned edition' AND s.edition_id=? AND d.edition_id=? ORDER BY s.pos""", (target, source)):
        mapping[a].append(b)
    return dict(mapping)


def counterparts(db):
    """Edition pairs joined by 'aligned edition' edges, as {edition: {other editions}}."""
    pairs = defaultdict(set)
    for a, b in db.execute("""SELECT DISTINCT s.edition_id,d.edition_id FROM edges e JOIN units s ON s.id=e.src
            JOIN units d ON d.id=e.dst WHERE e.kind='aligned edition'"""):
        if a != b:
            pairs[a].add(b)
            pairs[b].add(a)
    return pairs


def candidates(db, index, kind):
    """Indexed entities of one kind with their edition, work and tradition."""
    if kind == "unit":
        rows = db.execute("""SELECT u.id,e.id AS edition,e.work,e.tradition FROM units u
            JOIN editions e ON e.id=u.edition_id ORDER BY u.edition_id,u.pos""")
    else:
        rows = db.execute(
            """SELECT s.id,e.id AS edition,e.work,e.tradition FROM spans s
            JOIN editions e ON e.id=s.edition_id WHERE s.kind=? ORDER BY s.id""",
            (kind,),
        )
    return [tuple(r) for r in rows if r[1] in index.editions and r[0] in index.vectors]


class Space:
    """Item vectors with tradition and work codes for eligibility masks."""

    def __init__(self, index, items):
        self.ids = [i[0] for i in items]
        self.position = {key: n for n, key in enumerate(self.ids)}
        self.edition = {i[0]: i[1] for i in items}
        self.matrix = np.stack([index.vectors[i[0]] for i in items]) if items else np.zeros((0, 768), "<f4")
        _, self.works = np.unique([i[2] for i in items], return_inverse=True)
        _, self.traditions = np.unique([i[3] for i in items], return_inverse=True)

    def best(self, queries, targets):
        """Top neighbors of each query among targets of another tradition and another work.

        float32 products differ in the last bits with the shape of the target matrix, so the
        float32 pass only gathers candidates within MARGIN of the k-th score. Those are rescored in
        float64 and ranked by (score, target id), so a partial recomputation selects and scores the
        same neighbors as a full one."""
        queries, targets = np.asarray(queries, int), np.asarray(targets, int)
        result = {}
        if not len(targets):
            return {int(q): [] for q in queries}
        target_matrix = self.matrix[targets].T
        k = min(NEIGHBORS, len(targets))
        for start in range(0, len(queries), 256):
            block = queries[start : start + 256]
            scores = self.matrix[block] @ target_matrix
            scores[
                (self.traditions[block, None] == self.traditions[targets])
                | (self.works[block, None] == self.works[targets])
            ] = -np.inf
            top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            kth = scores[np.arange(len(block))[:, None], top].min(axis=1)
            for row, q in enumerate(block):
                pool = np.flatnonzero(np.isfinite(scores[row]) & (scores[row] >= kth[row] - MARGIN))
                exact = self.matrix[targets[pool]].astype(np.float64) @ self.matrix[q].astype(np.float64)
                chosen = sorted(range(len(pool)), key=lambda t: (-exact[t], self.ids[targets[pool[t]]]))[:k]
                result[int(q)] = [(self.ids[targets[pool[t]]], round(float(exact[t]), 9)) for t in chosen]
        return result


def neighbor_edges(space, picks, method):
    edges = []
    for q, hits in picks.items():
        for target, score in hits:
            edges.append((space.ids[q], target, "semantic neighbor", EVIDENCE, score, method))
    return edges


def merge(old, new):
    """Combine two ranked neighbor lists under the same ordering as Space.best."""
    return sorted({t: s for t, s in old + new}.items(), key=lambda h: (-h[1], h[0]))[:NEIGHBORS]


def update_neighbors(db, index, kind, changed, previous):
    """Neighbor edges for one entity kind.

    `previous` maps query id to its stored (target, score) list, or is None for a full build.
    `changed` names editions whose indexed vectors changed since `previous` was computed.
    Returns (edges for every current query, statistics)."""
    space = Space(index, candidates(db, index, kind))
    everything = np.arange(len(space.ids))
    if previous is None:
        picks = space.best(everything, everything)
        return neighbor_edges(space, picks, index.space), {"recomputed": len(picks), "merged": 0}
    moved = [n for n, key in enumerate(space.ids) if space.edition[key] in changed]
    recompute, merged = set(moved), []
    for n, key in enumerate(space.ids):
        if n in recompute:
            continue
        hits = previous.get(key)
        # A query is recomputed when it is new or one of its neighbors changed or disappeared.
        if hits is None or any(t not in space.position or space.edition[t] in changed for t, _ in hits):
            recompute.add(n)
        else:
            merged.append(n)
    picks = space.best(sorted(recompute), everything)
    if moved and merged:
        fresh = space.best(merged, moved)
        for q in merged:
            picks[q] = merge(previous[space.ids[q]], fresh[q])
    else:
        for q in merged:
            picks[q] = previous[space.ids[q]]
    return neighbor_edges(space, picks, index.space), {"recomputed": len(recompute), "merged": len(merged)}


def neighborhood(db, key, offset=0):
    rows = db.execute(
        """SELECT *, CASE WHEN src=:id THEN dst ELSE src END AS target FROM edges
        WHERE src=:id OR dst=:id ORDER BY CASE kind WHEN 'aligned edition' THEN 0 WHEN 'computed parallel' THEN 1
        WHEN 'has member' THEN 2 WHEN 'semantic neighbor' THEN 3 ELSE 4 END, score DESC, src,dst LIMIT 51 OFFSET :offset""",
        {"id": key, "offset": offset},
    ).fetchall()
    edges = []
    for r in rows[:50]:
        target = r["target"]
        label = db.execute(
            """SELECT e.work||' '||u.ref||' · '||e.edition FROM units u
            JOIN editions e ON e.id=u.edition_id WHERE u.id=?
            UNION ALL SELECT s.title||' · '||e.work FROM spans s JOIN editions e ON e.id=s.edition_id WHERE s.id=?""",
            (target, target),
        ).fetchone()
        if not label and target.startswith("composition/"):
            label = (composition_label(db, target),)
        edges.append({**dict(r), "label": label[0] if label and label[0] else target})
    return {"edges": edges, "more": len(rows) > 50}
