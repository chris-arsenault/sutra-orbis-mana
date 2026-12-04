"""SEG-03 (bounded model reading): does reading the gaps near the cut threshold improve segments?

Each slice edition is segmented with the recipe defaults, then again with a generator reading the
gaps whose prominence lies within `band` of the threshold: join removes a cut, split adds one,
uncertain leaves it. Reported beside each other: agreement with the source's own divisions
before and after, the decisions given, and how many changed the cuts. The read segments are
recorded with each reading in their boundary evidence."""

from collections import Counter

from ..discovery import recipe
from . import common

EXPERIMENT = "SEG-03"
PARAMS = {"space": "qwen3-8b-1024", "tolerance": 1, **{k: v for k, v in recipe.ADJUDICATE.items() if k != "enabled"}}
SPACE_PARAMS = ("space",)
GENERATOR_PARAMS = ("generator",)


def run(ctx):
    settings = {k: ctx.params[k] for k in ("band", "max_gaps", "width")}
    for edition, seq in common.sequences(ctx).items():
        participants = ctx.participants(edition, seq.units)
        plain = recipe.intrinsic(seq, participants=participants)
        read = recipe.intrinsic(seq, participants=participants, adjudicate=settings,
                                adjudicator=lambda tasks: ctx.generate(ctx.params["generator"], tasks))
        for a, b in read.segments:
            ctx.composition(edition, seq.units[a:b], "segment:adjudicated", scale="segment",
                            evidence={"start": read.cut_evidence.get(a - 1), "end": read.cut_evidence.get(b - 1)})
        ctx.metric(edition, {
            "units": len(seq), "read_gaps": len(read.readings),
            "decisions": dict(Counter(r["decision"] for r in read.readings.values())),
            "applied": sum(r["applied"] for r in read.readings.values()),
            "segments": [len(plain.segments), len(read.segments)],
            "against_sections": {"before": common.against_sections(seq, plain.cuts, ctx.params["tolerance"]),
                                 "after": common.against_sections(seq, read.cuts, ctx.params["tolerance"])},
        })
