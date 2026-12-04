"""Embedding-space controls that need no curated cases: recovery of the same native reference
across translations of one work, and an optional original-language probe."""

import json
import statistics

import numpy as np

from .embedding import Index, PREFIX, normalize, request


def ranks(left, right):
    scores = left @ right.T
    diagonal = np.diag(scores)
    return 1 + np.sum(scores > diagonal[:, None], axis=1)


def rank_summary(label, positions):
    print(
        f"{label}: {len(positions)} queries, top 1 {sum(r == 1 for r in positions)}, "
        f"top 5 {sum(r <= 5 for r in positions)}, median rank {statistics.median(positions):g}"
    )


def parallel_rows(db, a, b):
    return db.execute(
        """SELECT a.id aid,b.id bid,a.text atext,b.text btext,a.ref FROM units a
        JOIN units b ON a.ref=b.ref WHERE a.edition_id=? AND b.edition_id=?
        AND length(trim(a.text))>0 AND length(trim(b.text))>0 ORDER BY a.pos""",
        (a, b),
    ).fetchall()


def evaluate(db, language_probe=False):
    ix = Index(db)
    for a, b in [("q-pick", "q-rod"), ("gen-jps", "gen-drc")]:
        rows = [r for r in parallel_rows(db, a, b) if r["aid"] in ix.vectors and r["bid"] in ix.vectors]
        if not rows:
            print(f"{a} against {b}: not embedded")
            continue
        rank_summary(
            f"{a} against {b}, same-reference recovery within that edition",
            ranks(
                np.stack([ix.vectors[r["aid"]] for r in rows]),
                np.stack([ix.vectors[r["bid"]] for r in rows]),
            ),
        )
    if language_probe:
        descriptor = json.loads(ix.space)
        info = request("/info")
        if any(
            info[key] != descriptor[key]
            for key in ("model_id", "model_sha", "version", "model_dtype", "model_type")
        ):
            raise ValueError(
                "Probe model differs from the indexed model. Rebuild before comparing."
            )
        rows = parallel_rows(db, "mn-en", "mn-pli")[4::17][:20]
        vectors = request(
            "/embed", {"inputs": [PREFIX + r["btext"] for r in rows], "truncate": False}
        )
        rank_summary(
            "Pāli → English same-reference probe, 20 aligned MN 26 segments",
            ranks(
                np.stack([normalize(np.array(v)) for v in vectors]),
                np.stack([ix.vectors[r["aid"]] for r in rows]),
            ),
        )
