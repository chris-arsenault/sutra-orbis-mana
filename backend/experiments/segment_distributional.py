"""SEG-02: does distributional context improve boundary detection over centroids?

The SEG-01 procedure with the signal set to energy distance; set signal to pairwise or mmd to
compare the others on the same slice and scales."""

from . import segment

EXPERIMENT = "SEG-02"
PARAMS = {**segment.PARAMS, "signal": "energy"}
SPACE_PARAMS = ("space",)


def run(ctx):
    segment.segment(ctx, ctx.params)
