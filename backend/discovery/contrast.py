"""Contrast as the structural differences of an event alignment (analogy.align).

Nothing here decides whether two texts agree or contradict each other. Each difference is a
fact about the alignment, cited on both sides by the events it rests on:
  - polarity: aligned events, one negated and the other not;
  - modality: aligned events whose mood or non-tense auxiliaries differ (told as fact on one
    side, commanded, wished or made conditional on the other);
  - reversal: aligned events in which the participants the mapping pairs fill exchanged roles;
  - substitution: aligned events whose role is filled by participants the mapping pairs with
    others;
  - unmatched argument: a core role filled by a participant on one side only;
  - omission: events inside the aligned stretch that one side tells and the other skips;
  - continuation: events after the last aligned pair on either side, where the tellings go on
    differently (or one stops).
"""

from .analogy import CORE, fillers


def cite(event):
    return {"event": event["id"], "unit": event["unit"], "start": event["start"], "stop": event["stop"],
            "text": event["text"], "lemma": event["lemma"]}


def _modality(event):
    f = event["features"]
    return (f.get("mood"), tuple(f.get("modal") or ()))


def differences(left, right, result):
    """Differences of an alignment of `left` and `right` event sequences, in alignment order."""
    mapping = {l: r for l, r, _ in result["mapping"]}
    inverse = {r: l for l, r in mapping.items()}
    out = []
    for i, j, _ in result["pairs"]:
        a, b = left[i], right[j]
        both = {"left": [cite(a)], "right": [cite(b)]}
        if a["features"]["polarity"] != b["features"]["polarity"]:
            out.append({"kind": "polarity", "values": [a["features"]["polarity"], b["features"]["polarity"]], **both})
        if _modality(a) != _modality(b):
            out.append({"kind": "modality", "values": [list(_modality(a)), list(_modality(b))], **both})
        fa, fb = fillers(a), fillers(b)
        # A mapped participant that fills role x on the left fills a different role y on the right.
        moved = sorted((x, y) for x in fa for y in fb if x != y and mapping.get(fa[x]) == fb[y])
        if moved:
            out.append({"kind": "reversal", "roles": [list(m) for m in moved], **both})
        involved = {r for m in moved for r in m}
        for role in CORE:
            x, y = fa.get(role), fb.get(role)
            if x is not None and y is not None:
                if mapping.get(x) != y and (x in mapping or y in inverse) and role not in involved:
                    out.append({"kind": "substitution", "role": role, "chains": [x, y],
                                "mapped_to": [mapping.get(x), inverse.get(y)], **both})
            elif (x is None) != (y is None):
                out.append({"kind": "unmatched argument", "role": role, "side": "left" if x is not None else "right",
                            "chain": x if x is not None else y, **both})
    for gap in result["gaps"]:
        side = left if gap["side"] == "left" else right
        skipped = side[gap["start"]:gap["start"] + gap["length"]]
        out.append({"kind": "omission", "side": gap["side"], "left": [cite(e) for e in skipped] if gap["side"] == "left"
                    else [], "right": [cite(e) for e in skipped] if gap["side"] == "right" else []})
    if result["pairs"]:
        i, j, _ = result["pairs"][-1]
        tails = left[i + 1:], right[j + 1:]
        if tails[0] or tails[1]:
            out.append({"kind": "continuation", "left": [cite(e) for e in tails[0]],
                        "right": [cite(e) for e in tails[1]]})
    return out


def aligned(left, right, result):
    """The aligned event pairs with their citations, in order."""
    return [{"left": cite(left[i]), "right": cite(right[j]), "score": s} for i, j, s in result["pairs"]]


def chains(result, differences_):
    """The participant chains an alignment and its differences name, per side."""
    sides = (set(), set())
    for l, r, _ in result["mapping"]:
        sides[0].add(l)
        sides[1].add(r)
    for d in differences_:
        if d["kind"] == "substitution":
            sides[0].update(c for c in (d["chains"][0], d["mapped_to"][1]) if c is not None)
            sides[1].update(c for c in (d["chains"][1], d["mapped_to"][0]) if c is not None)
        elif d["kind"] == "unmatched argument":
            sides[0 if d["side"] == "left" else 1].add(d["chain"])
    return sides


def summary(found):
    """Counts of differences by kind."""
    counts = {}
    for d in found:
        counts[d["kind"]] = counts.get(d["kind"], 0) + 1
    return counts
