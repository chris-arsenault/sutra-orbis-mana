"""SEG-01: can context discontinuity recover coherent variable-length units?

Multiscale boundary evidence and boundary choice (peaks or penalized partitioning) per edition.
Records each segment as a composition and reports length distributions and agreement with the
source's own divisions beside the mechanical-window and adjacent-cosine baselines' agreement.
"""

from ..discovery import boundaries, recipe, signals
from . import common

EXPERIMENT = "SEG-01"
PARAMS = {"space": "qwen3-8b-1024", "tolerance": 1, **recipe.SEGMENT}
SPACE_PARAMS = ("space",)


def segment(ctx, params):
    for edition, seq in common.sequences(ctx).items():
        score, components = signals.evidence(seq, params, participants=ctx.participants(edition, seq.units),
                                             discourse=common.discourse(ctx, edition, seq.units))
        if params["method"] == "pelt":
            cuts, details = boundaries.pelt(seq, params["penalty"], params["min_size"])
        else:
            cuts, details = boundaries.peaks(score, params["min_prominence"], params["min_distance"], params["min_size"])
        spans = boundaries.segments(cuts, len(seq))
        for a, b in spans:
            ctx.composition(edition, seq.units[a:b], f"segment:{params['method']}:{params['signal']}", scale="segment",
                            evidence={"start": details.get(a - 1), "end": details.get(b - 1)})
        adjacent = signals.standardize(signals.adjacent(seq))
        baseline, _ = boundaries.peaks(adjacent, params["min_prominence"], params["min_distance"], params["min_size"])
        windows = [len(units) for _, units in ctx.windows(edition)]
        ctx.metric(edition, {
            "units": len(seq), "segments": common.lengths(spans),
            "against_sections": common.against_sections(seq, cuts, params["tolerance"]),
            "baseline_adjacent": common.against_sections(seq, baseline, params["tolerance"]),
            "baseline_window_units": windows[0] if windows else None,
            "signals": sorted(components),
        })


def run(ctx):
    segment(ctx, ctx.params)
