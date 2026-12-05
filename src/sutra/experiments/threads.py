"""COMP-03: do participant threads computed on a translation give coherent spans of the original?

For each slice edition with extracted participants, threads follow one participant through the
edition. Each thread is ported onto every slice edition in another language aligned with it by
native reference, and, when a space is given, the ported span is vectorized in the original by
pooling its unit vectors. Agreement is the cosine between the translation thread's pooled vector
and the ported span's, against random contiguous spans of the same size in the original."""

import numpy as np

from ..discovery import recipe
from ..discovery.entities import members_of, threads
from ..discovery.port import port
from . import common

EXPERIMENT = "COMP-03"
PARAMS = {"threads": recipe.THREADS, "port": recipe.PORT, "space": None, "controls": 20, "seed": 0}
SPACE_PARAMS = ("space",)


def run(ctx):
    for t in ctx.editions:
        participants = ctx.participants(t)
        if participants is None:
            continue
        found = threads(participants, ctx.params["threads"])
        ids = recipe.record_threads(ctx, t, participants.units, found)
        ctx.metric(t, {"participants": len(participants.where), "threads": len(found),
                       "sizes": common.lengths([(0, sum(b - a for a, b in f["runs"])) for f in found])})
        for o in ctx.editions:
            if o == t or ctx.language(o) == ctx.language(t):
                continue
            mapping = ctx.aligned(t, o)
            if mapping:
                ctx.metric(f"{t}>{o}", ported(ctx, t, o, participants.units, found, ids, mapping))


def ported(ctx, t, o, units, found, ids, mapping):
    aligned = {u for targets in mapping.values() for u in targets}
    texted = [(u["pos"], u["id"]) for u in ctx.units(o) if u["text"].strip()]
    results = []
    for thread, cid in zip(found, ids):
        members, gaps = members_of(thread, units)
        result = port(members, gaps, mapping, aligned, texted, ctx.params["port"]["min_coverage"])
        if result:
            recipe.record_port(ctx, o, ctx.key(cid), t, ["thread"], result)
            results.append((members, result))
    summary = {"threads": len(found), "ported": len(results),
               "coverage_median": float(np.median([r["coverage"] for _, r in results])) if results else None,
               "with_inversions": sum(1 for _, r in results if r["inversions"]),
               "filled_units": sum(len(r["filled"]) for _, r in results)}
    if ctx.params["space"] and results:
        summary["agreement"] = agreement(ctx, t, o, results)
    return summary


def agreement(ctx, t, o, results):
    """Translation-to-original cosine of pooled spans against same-size random original spans."""
    left, right = ctx.sequence(t, ctx.params["space"]), ctx.sequence(o, ctx.params["space"])
    li, ri = ({u: i for i, u in enumerate(s.units)} for s in (left, right))
    observed, control = [], []
    for members, result in results:
        a = left.pooled_members([li[u] for u in members])
        b = right.pooled_members([ri[u] for u in result["units"]])
        observed.append(float(a @ b))
        size = min(len(result["units"]), len(right))
        starts = ctx.rng.integers(0, len(right) - size + 1, ctx.params["controls"])
        control.append(float(np.mean([a @ right.pooled(s, s + size) for s in starts])))
    observed, control = np.array(observed), np.array(control)
    return {"median": round(float(np.median(observed)), 4), "control_median": round(float(np.median(control)), 4),
            "above_control": round(float(np.mean(observed > control)), 4), "spans": len(observed)}
