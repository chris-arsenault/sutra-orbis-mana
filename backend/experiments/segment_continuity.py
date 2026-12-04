"""SEG-03: which automatic continuity signals improve segmentation?

The SEG-01 procedure with lexical cohesion, rare-token persistence, participant (entity and
coreference chain) persistence and discourse-mark persistence (tense, mood, speakers and
addressees of reporting events, sentence-opening connectives) where events were extracted, and
source divisions as a soft prior, added to the vector evidence. Set any weight to 0 for the
ablation."""

from . import segment

EXPERIMENT = "SEG-03"
PARAMS = {**segment.PARAMS, "lexical_weight": 0.5, "persistence_weight": 0.5, "entity_weight": 0.5,
          "discourse_weight": 0.5, "section_weight": 0.25}
SPACE_PARAMS = ("space",)


def run(ctx):
    segment.segment(ctx, ctx.params)
