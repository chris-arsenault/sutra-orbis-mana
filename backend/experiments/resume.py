"""COMP-02: can interrupted compositions be recovered without topical overjoining?

Resumption candidates between non-adjacent segments, each requiring embedding similarity above
every intervening segment and continuity independent of the embedding: shared participants
where they were extracted (resume["continuity"] = "entities"), else shared rare tokens. Records each as a
discontinuous composition with its gap evidence; reports counts and gap sizes."""

import numpy as np

from ..discovery import recipe
from . import common

EXPERIMENT = "COMP-02"
PARAMS = {"space": "qwen3-8b-1024", "segment": recipe.SEGMENT, "resume": recipe.RESUME}
SPACE_PARAMS = ("space",)


def run(ctx):
    for edition, seq in common.sequences(ctx).items():
        result = recipe.intrinsic(seq, ctx.params["segment"], {**recipe.COMPOSE, "stop": 0.0}, ctx.params["resume"],
                                  participants=ctx.participants(edition, seq.units))
        for r in result.resumptions:
            (a, b), (c, d) = result.segments[r["first"]], result.segments[r["second"]]
            ctx.composition(edition, seq.units[a:b] + seq.units[c:d], "resumption", scale="resumption",
                            gap_evidence=[{k: v for k, v in r.items() if k not in ("first", "second")}], evidence=r)
        gaps = [r["gap_units"] for r in result.resumptions]
        ctx.metric(edition, {"segments": len(result.segments), "resumptions": len(gaps),
                             "gap_units_median": float(np.median(gaps)) if gaps else None})
