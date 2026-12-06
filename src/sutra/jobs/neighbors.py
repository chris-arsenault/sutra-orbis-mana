"""Exact top-k neighbors across traditions and works for every embedded unit (gold.neighbors).

Over the whole initial set (sutra/initial.py), whatever editions the run selects: a changed
edition can change any unit's neighbors. Only queries whose edition's vectors changed, or whose stored neighbors did, are
recomputed (sutra/neighbors.py). With nothing changed, nothing is written.
"""

from collections import defaultdict

import numpy as np

from .. import lake
from ..embedder import MODEL
from ..initial import INITIAL
from ..neighbors import NEIGHBORS, Space, update
from .common import arguments, spark


def vectors(session, catalog):
    """(unit ids, editions, works, traditions, input shas, matrix) of the embedded units with text."""
    table = session.sql(f"""
        SELECT u.id, u.edition_id, e.work, e.tradition, u.input_sha, v.vector
        FROM {catalog}.silver.units u
        JOIN {catalog}.silver.editions e ON e.id = u.edition_id
        JOIN {catalog}.enrichment.embeddings v ON v.input_sha = u.input_sha AND v.model = '{MODEL}'
        WHERE u.edition_id IN ({lake.quoted(sorted(INITIAL))})
        ORDER BY u.edition_id, u.pos""").toArrow()
    vector = table.column("vector").combine_chunks()
    dimensions = len(vector[0]) if len(vector) else 0
    matrix = (vector.flatten().to_numpy(zero_copy_only=False).reshape(len(vector), dimensions).astype("<f4")
              if len(vector) else np.zeros((0, 0), "<f4"))
    return [table.column(c).to_pylist() for c in ("id", "edition_id", "work", "tradition", "input_sha")] + [matrix]


def stored(session, catalog):
    """{unit: [(target, cosine)] in rank order} and {unit: the input sha its neighbors were computed for}."""
    previous, shas = defaultdict(list), {}
    for r in session.sql(f"""SELECT unit_id, query_sha, rank, target_id, cosine FROM {catalog}.gold.neighbors
                             WHERE model = '{MODEL}' ORDER BY unit_id, rank""").collect():
        previous[r.unit_id].append((r.target_id, r.cosine))
        shas[r.unit_id] = r.query_sha
    return dict(previous), shas


def main():
    args = arguments(("--k", {"type": int, "default": NEIGHBORS}))
    session = spark()
    ids, editions, works, traditions, shas, matrix = vectors(session, args.catalog)
    previous, previous_shas = stored(session, args.catalog)
    edition_of = dict(zip(ids, editions))
    current = dict(zip(ids, shas))
    changed = {edition_of[u] for u, sha in current.items() if previous_shas.get(u) != sha}
    changed |= {u.split("/", 1)[0] for u in previous_shas if u not in current}
    if previous and not changed:
        print(f"neighbors are current for {len(ids)} units", flush=True)
        return

    space = Space(ids, editions, works, traditions, matrix)
    picks, stats = update(space, changed, previous or None, args.k)
    rows = [{"model": MODEL, "unit_id": ids[q], "edition_id": editions[q], "query_sha": shas[q], "rank": rank,
             "target_id": target, "target_edition_id": edition_of[target], "cosine": cosine,
             "job_run_id": args.job_run_id}
            for q, hits in picks.items() for rank, (target, cosine) in enumerate(hits, 1)]
    lake.replace(session, args.catalog, "gold.neighbors", rows, "model", [MODEL])
    print(f"neighbors of {len(ids)} units: {stats['recomputed']} recomputed, {stats['merged']} kept; "
          f"{len(changed)} editions changed", flush=True)


if __name__ == "__main__":
    main()
