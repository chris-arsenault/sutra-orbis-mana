"""Model readings of source passages: translation, accounts, contrast and boundary adjudication.

Each function builds a Task: the messages, a strict JSON schema, an output budget and a check that
validates the answer. Passages are shown as "[unit id] text" and every claim in an answer cites the
unit ids it rests on; the check keeps only citations of units the model was shown and drops items
that cite none, counting them, so a reading never rests on text outside its subject. Readings use
the passages alone: no genre, motif or story labels, and nothing supplied from other versions of
a text. Generation (backend/generation.py) asks the model and caches the answers.
"""

from dataclasses import dataclass, replace

import numpy as np

from . import boundaries

SOURCE_ONLY = ("Use only the passages given. Do not add events, names or details from other versions of "
               "the text, from commentary or from what the text is known to say elsewhere. Do not classify "
               "the passages by genre, motif or story type.")


@dataclass(frozen=True)
class Task:
    name: str
    version: str
    messages: list
    schema: dict
    max_tokens: int
    check: object

    def validate(self, answer):
        return self.check(answer)

    def amended(self, content, error):
        """The same request with the rejected answer and the reason, for a second attempt."""
        return replace(self, messages=self.messages + [
            {"role": "assistant", "content": content},
            {"role": "user", "content": f"That answer was rejected: {error}. Answer again, following the instructions."}])


def _passages(units):
    return "\n".join(f"[{u}] {t}" for u, t in units)


def _object(properties, required=None):
    return {"type": "object", "properties": properties, "required": required or list(properties),
            "additionalProperties": False}


_CITED = {"type": "array", "items": {"type": "string"}}
_TEXT = {"type": "string"}


def _cite(ids, allowed):
    return [i for i in dict.fromkeys(ids) if i in allowed]


# -- translation -----------------------------------------------------------------------------

def translate(units, language, work):
    """Translate consecutive passages into English, one translation per passage, in order."""
    ids = [u for u, _ in units]
    chars = sum(len(t) for _, t in units)

    def check(answer):
        rows = [[r["unit"], r["text"].strip()] for r in answer["translations"]]
        if [u for u, _ in rows] != ids:
            raise ValueError(f"translate each of the {len(ids)} passages once, in the order given, by its id")
        if any(not t for _, t in rows):
            raise ValueError("every passage needs a non-empty translation")
        return rows

    return Task("translate", "1", [
        {"role": "system", "content": (
            "You translate historical religious texts into English for comparative research. Translate each "
            "passage faithfully and completely, in its own words, keeping proper names in a standard "
            "transliteration. Keep lacunae and editorial marks such as [...] where the source has them; do not "
            "restore missing text. Add no commentary. " + SOURCE_ONLY)},
        {"role": "user", "content": f"Source language code: {language}. Work: {work}.\n\n{_passages(units)}"}],
        _object({"translations": {"type": "array", "items": _object({"unit": _TEXT, "text": _TEXT})}}),
        min(32000, int(chars * 0.8) + 400), check)


# -- accounts --------------------------------------------------------------------------------

def account(units):
    """A source-grounded account of a span: participants and their roles, events in narrated
    order, claims and outcomes, each citing the passages it rests on."""
    allowed = {u for u, _ in units}
    item = lambda **fields: _object({**fields, "units": _CITED})  # noqa: E731

    def check(answer):
        out, dropped = {}, 0
        for field in ("participants", "events", "claims", "outcomes"):
            kept = []
            for entry in answer[field]:
                cited = _cite(entry["units"], allowed)
                if cited:
                    kept.append({**entry, "units": cited})
                else:
                    dropped += 1
            out[field] = kept
        out["dropped"] = dropped
        return out

    return Task("account", "1", [
        {"role": "system", "content": (
            "You give a source-grounded account of a span of a historical text. List the participants (people, "
            "beings, groups, places that act or are acted on) with their role in this span in the text's own terms; "
            "the events in the order the text narrates them, each as agent, action and the one acted on; the claims "
            "or teachings it states; and the outcomes it reports. Every entry cites the ids of the passages that "
            "state it. A span without narrative may have no events. Write the account in English; keep names in "
            "the text's own form. " + SOURCE_ONLY)},
        {"role": "user", "content": _passages(units)}],
        _object({"participants": {"type": "array", "items": item(name=_TEXT, role=_TEXT)},
                 "events": {"type": "array", "items": item(agent=_TEXT, action=_TEXT, patient=_TEXT)},
                 "claims": {"type": "array", "items": item(statement=_TEXT)},
                 "outcomes": {"type": "array", "items": item(statement=_TEXT)}}),
        4000, check)


# -- contrast --------------------------------------------------------------------------------

RELATIONS = ["shared", "different", "contradictory", "unrelated", "uncertain"]
POINTS = ["shared", "different", "contradictory"]


def contrast(left, right):
    """What two spans share, where they differ and where they contradict each other, each point
    citing passages of both sides, and one overall relation."""
    sides = {"left": {u for u, _ in left}, "right": {u for u, _ in right}}

    def check(answer):
        if answer["relation"] not in RELATIONS:
            raise ValueError(f"relation must be one of {RELATIONS}")
        points, dropped = [], 0
        for p in answer["points"]:
            if p["kind"] not in POINTS:
                raise ValueError(f"point kinds are {POINTS}")
            cited = {side: _cite(p[side], allowed) for side, allowed in sides.items()}
            if cited["left"] and cited["right"]:
                points.append({**p, **cited})
            else:
                dropped += 1
        return {"relation": answer["relation"], "points": points, "dropped": dropped}

    return Task("contrast", "1", [
        {"role": "system", "content": (
            "You compare two spans of historical texts, LEFT and RIGHT. State what they share, where they differ and "
            "where one asserts what the other denies. A different outcome is a difference, not a contradiction; a "
            "contradiction is incompatible claims about the same matter. Each point cites passages of both sides. "
            "Then give one relation: shared (they mainly share content), different (related but mainly differ), "
            "contradictory (they make incompatible claims), unrelated, or uncertain when the passages do not "
            "settle it. Similar wording is not agreement. Write in English. " + SOURCE_ONLY)},
        {"role": "user", "content": f"LEFT\n{_passages(left)}\n\nRIGHT\n{_passages(right)}"}],
        _object({"relation": {"type": "string", "enum": RELATIONS},
                 "points": {"type": "array", "items": _object({"kind": {"type": "string", "enum": POINTS},
                                                               "statement": _TEXT, "left": _CITED, "right": _CITED})}}),
        3000, check)


def contrast_tasks(left, right):
    """The comparison asked both ways, so the order of presentation cannot decide it."""
    return [contrast(left, right), contrast(right, left)]


def combine(forward, backward):
    """One contrast from both orders. The backward answer's sides are swapped back; the relation
    stands only when both orders give it, otherwise the reading abstains as uncertain."""
    swapped = [{**p, "left": p["right"], "right": p["left"]} for p in backward["points"]]
    agree = forward["relation"] == backward["relation"]
    return {"relation": forward["relation"] if agree else "uncertain", "agree": agree,
            "relations": [forward["relation"], backward["relation"]],
            "points": forward["points"], "points_swapped": swapped,
            "dropped": forward["dropped"] + backward["dropped"]}


# -- boundary adjudication -------------------------------------------------------------------

DECISIONS = ["join", "split", "uncertain"]


def adjudication(before, after):
    """Whether the passages after a gap continue those before it."""
    allowed = {u for u, _ in before + after}

    def check(answer):
        if answer["decision"] not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        return {"decision": answer["decision"], "units": _cite(answer["units"], allowed), "reason": answer["reason"]}

    return Task("adjudicate", "1", [
        {"role": "system", "content": (
            "You decide whether a historical text continues the same passage across a point or begins a new one. "
            "Answer join when the passages after the point continue the same participants, action, argument or "
            "address; split when they begin something new; uncertain when the text does not settle it. Cite the "
            "passages that decide it and say why in one English sentence, without naming the story or its type. "
            + SOURCE_ONLY)},
        {"role": "user", "content": f"BEFORE THE POINT\n{_passages(before)}\n\nAFTER THE POINT\n{_passages(after)}"}],
        _object({"decision": {"type": "string", "enum": DECISIONS}, "units": _CITED, "reason": _TEXT}),
        400, check)


def ambiguous(score, min_prominence, band, max_gaps):
    """Gaps worth a reading: peaks of the gap score (as boundaries.peaks finds them) whose
    prominence lies within `band` of the prominence a cut needs, cut or not, nearest that
    threshold first, at most `max_gaps`. Returns {gap: prominence}."""
    values = np.where(np.isfinite(score), score, -np.inf)
    found = {}
    for k in range(len(values)):
        if not np.isfinite(values[k]):
            continue
        left = values[k - 1] if k else -np.inf
        right = values[k + 1] if k + 1 < len(values) else -np.inf
        if values[k] >= left and values[k] > right:
            p = boundaries.prominence(values, k)
            if abs(p - min_prominence) <= band:
                found[k] = round(float(p), 4)
    order = sorted(found, key=lambda k: (abs(found[k] - min_prominence), k))[:max_gaps]
    return {k: found[k] for k in sorted(order)}


def context(seq, gap, width, texts=None):
    """The `width` units before and after gap k (between units k and k + 1) as (id, text)."""
    texts = texts or dict(zip(seq.units, seq.texts))
    before = [(u, texts[u]) for u in seq.units[max(0, gap + 1 - width):gap + 1]]
    after = [(u, texts[u]) for u in seq.units[gap + 1:gap + 1 + width]]
    return before, after


def adjudicate(cuts, gaps, decisions, n, min_size):
    """Cuts after the readings: split adds a cut, join removes one, uncertain leaves it. A change
    that would leave a segment shorter than min_size is not made. Returns (cuts, evidence by gap)."""
    result, evidence = set(cuts), {}
    for gap, decision in zip(gaps, decisions):
        trial = set(result)
        if decision["decision"] == "split":
            trial.add(gap)
        elif decision["decision"] == "join":
            trial.discard(gap)
        bounds = [-1, *sorted(trial), n - 1]
        applied = trial != result and all(b - a >= min_size for a, b in zip(bounds, bounds[1:]))
        if applied:
            result = trial
        evidence[gap] = {**decision, "applied": applied, "was_cut": gap in cuts}
    return sorted(result), evidence
