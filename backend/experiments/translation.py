"""COMP-04: do participant threads read from a machine translation agree with threads read from a
published translation of the same original?

For each slice edition outside the extractor's languages with a slice edition in them aligned by
native reference (its published translation), the original is translated by a generator, the
local extractor reads the machine translation, and threads follow its participants. Each machine
thread is carried through the reference alignment onto the published translation and scored by
its best unit Jaccard with that edition's own threads (from its materialized participants).
With a space, each machine-translated unit is compared with its published counterpart against
random published units."""

import numpy as np

from ..discovery import recipe
from ..discovery.entities import Participants, members_of, threads
from ..entities import Stanza, blocks, read as extract
from ..translation import translate as translation_task

EXPERIMENT = "COMP-04"
PARAMS = {"generator": recipe.TRANSLATE["generator"], "block_chars": recipe.TRANSLATE["block_chars"],
          "entities": recipe.ENTITIES, "threads": recipe.THREADS, "space": None, "controls": 20, "seed": 0}
SPACE_PARAMS = ("space",)
GENERATOR_PARAMS = ("generator",)


def run(ctx):
    extractor = Stanza()
    ctx.metric("extractor", extractor.descriptor())
    for original in ctx.editions:
        if ctx.language(original) in extractor.languages:
            continue
        for published in ctx.editions:
            if ctx.language(published) not in extractor.languages or not ctx.aligned(original, published):
                continue
            ctx.metric(f"{original}>{published}", compare(ctx, extractor, original, published))


def translate(ctx, original):
    """{unit: English} for the original's units with text. Requests identical to the translate
    stage's share its cached answers."""
    work = ctx._db.execute("SELECT work FROM editions WHERE id=?", (original,)).fetchone()[0]
    tasks = [translation_task([(u, t) for u, _, t in block], ctx.language(original), work)
             for block in blocks(ctx.units(original), ctx.params["block_chars"])]
    return dict(row for answer in ctx.generate(ctx.params["generator"], tasks) for row in answer)


def compare(ctx, extractor, original, published):
    texts = translate(ctx, original)
    units = [{**u, "text": texts.get(u["id"], "")} for u in ctx.units(original)]
    chains, mentions, _, stats = extract(units, extractor, ctx.params["entities"]["block_chars"])
    texted = [u["id"] for u in units if u["text"].strip()]
    machine = threads(Participants(texted, [(m[0], m[3]) for m in mentions], {c["id"]: c["label"] for c in chains}),
                      ctx.params["threads"])
    human = ctx.participants(published)
    summary = {"units": len(texted), "chains": stats["chains"], "machine_threads": len(machine)}
    if human is not None:
        reference = [set(members_of(t, human.units)[0]) for t in threads(human, ctx.params["threads"])]
        mapping = ctx.aligned(original, published)
        best = []
        for t in machine:
            carried = {v for u in members_of(t, texted)[0] for v in mapping.get(u, ())}
            best.append(max((len(carried & r) / len(carried | r) for r in reference), default=0.0) if carried else 0.0)
        summary.update(published_threads=len(reference),
                       jaccard_median=round(float(np.median(best)), 4) if best else None,
                       jaccard_above_half=sum(b > 0.5 for b in best))
    if ctx.params["space"]:
        summary["unit_agreement"] = agreement(ctx, original, published, texts)
    return summary


def agreement(ctx, original, published, texts):
    """Cosine of each machine-translated unit with its published counterparts' text, against
    random published units."""
    mapping = ctx.aligned(original, published)
    target = {u["id"]: u["text"] for u in ctx.units(published) if u["text"].strip()}
    pairs = [(texts[u], " ".join(target[v] for v in vs if v in target)) for u, vs in mapping.items()
             if u in texts and any(v in target for v in vs)]
    if not pairs:
        return None
    pool = list(target.values())
    controls = [pool[int(i)] for i in ctx.rng.integers(0, len(pool), ctx.params["controls"])]
    distinct = sorted({t for pair in pairs for t in pair} | set(controls))
    vectors = dict(zip(distinct, ctx.text_vectors(distinct, ctx.params["space"], "en")))
    observed = np.array([vectors[a] @ vectors[b] for a, b in pairs])
    control = np.array([np.mean([vectors[a] @ vectors[c] for c in controls]) for a, _ in pairs])
    return {"pairs": len(pairs), "median": round(float(np.median(observed)), 4),
            "control_median": round(float(np.median(control)), 4),
            "above_control": round(float(np.mean(observed > control)), 4)}
