"""DIFF-01: can a reading say what two spans share and where they differ, consistently and with
evidence from both sides?

For each pair of slice editions aligned by native reference, segments and their counterparts
(the other edition's segment holding most of their aligned units) are the paired condition;
each segment against a randomly drawn non-counterpart segment of the other edition is the
control. Every pair is read in both orders. Reported per condition: the relations given, how
often the two orders agree, how often the reading abstains, and the points dropped for citing
nothing on one side. Readings are recorded per pair."""

from collections import Counter
from itertools import permutations

from ..discovery import readings, recipe
from . import common

EXPERIMENT = "DIFF-01"
PARAMS = {"space": "qwen3-8b-1024", "generator": recipe.CONTRAST["generator"],
          "max_units": recipe.CONTRAST["max_units"], "pairs": 20, "seed": 0}
SPACE_PARAMS = ("space",)
GENERATOR_PARAMS = ("generator",)


def run(ctx):
    seqs = common.sequences(ctx)
    spans = {e: [s for s in common.segments(ctx, e, seq) if s[1] - s[0] <= ctx.params["max_units"]]
             for e, seq in seqs.items()}
    for left, right in permutations(sorted(seqs), 2):
        if left > right:
            continue
        truth = common.counterparts(ctx, seqs[left], seqs[right], spans[left], spans[right])
        if not truth:
            continue
        chosen = sorted(truth)
        if len(chosen) > ctx.params["pairs"]:
            chosen = [chosen[i] for i in sorted(ctx.rng.choice(len(chosen), ctx.params["pairs"], replace=False))]
        conditions = {"counterpart": [(s, truth[s]) for s in chosen], "control": []}
        for s in chosen:
            others = [t for t in spans[right] if t != truth[s]]
            if others:
                conditions["control"].append((s, others[int(ctx.rng.integers(len(others)))]))
        summary = {}
        for condition, pairs in conditions.items():
            sides = [(texts(seqs[left], a), texts(seqs[right], b)) for a, b in pairs]
            answers = ctx.generate(ctx.params["generator"], [t for l_, r_ in sides for t in readings.contrast_tasks(l_, r_)])
            combined = [readings.combine(answers[2 * n], answers[2 * n + 1]) for n in range(len(sides))]
            for (a, b), reading in zip(pairs, combined):
                keys = [ctx.key(ctx.composition(e, seqs[e].units[x:y], f"contrast:{condition}", scale="segment"))
                        for e, (x, y) in ((left, a), (right, b))]
                ctx.reading("~".join(keys), "contrast", reading)
            summary[condition] = {"pairs": len(combined),
                                  "relations": dict(Counter(c["relation"] for c in combined)),
                                  "orders_agree": round(sum(c["agree"] for c in combined) / len(combined), 4) if combined else None,
                                  "abstained": sum(c["relation"] == "uncertain" for c in combined),
                                  "dropped_points": sum(c["dropped"] for c in combined)}
        ctx.metric(f"{left}~{right}", summary)


def texts(seq, span):
    a, b = span
    return list(zip(seq.units[a:b], seq.texts[a:b]))
