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
from .neighbors import NEIGHBORS, Space, update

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


def space_of(index, items):
    """The indexed vectors of (id, edition, work, tradition) items as a neighbor search space."""
    matrix = np.stack([index.vectors[i[0]] for i in items]) if items else np.zeros((0, 768), "<f4")
    return Space([i[0] for i in items], [i[1] for i in items], [i[2] for i in items], [i[3] for i in items], matrix)


def neighbor_edges(space, picks, method):
    edges = []
    for q, hits in picks.items():
        for target, score in hits:
            edges.append((space.ids[q], target, "semantic neighbor", EVIDENCE, score, method))
    return edges


def update_neighbors(db, index, kind, changed, previous):
    """Neighbor edges for one entity kind.

    `previous` maps query id to its stored (target, score) list, or is None for a full build.
    `changed` names editions whose indexed vectors changed since `previous` was computed.
    Returns (edges for every current query, statistics)."""
    space = space_of(index, candidates(db, index, kind))
    picks, stats = update(space, changed, previous, NEIGHBORS)
    return neighbor_edges(space, picks, index.space), stats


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
