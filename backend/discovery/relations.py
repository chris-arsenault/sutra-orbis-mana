"""Relational views of accounts (readings.account): rendered text and ordered event matching.

An account renders as text for embedding, either as the text names its participants or with each
participant replaced by a role token in order of first appearance, so two spans that tell the same
sequence about differently named participants can meet. Event sequences of two spans align with
the same affine-gap local alignment the comparative discovery uses, over event-vector similarity;
role consistency asks whether the aligned events map the participants one to one.
"""

from collections import Counter, defaultdict

import numpy as np

from . import align


def roles(account):
    """Participant name -> role token P1, P2, ... in order of first appearance."""
    names = [p["name"] for p in account["participants"]]
    for e in account["events"]:
        names += [e["agent"], e["patient"]]
    tokens = {}
    for name in names:
        key = name.strip().lower()
        if key and key not in tokens:
            tokens[key] = f"P{len(tokens) + 1}"
    return tokens


def _name(text, tokens):
    return tokens.get(text.strip().lower(), text) if tokens else text


def events(account, anonymize=False):
    """Each event as 'agent action patient', named or with role tokens."""
    tokens = roles(account) if anonymize else None
    return [" ".join(x for x in (_name(e["agent"], tokens), e["action"], _name(e["patient"], tokens)) if x.strip())
            for e in account["events"]]


def render(account, anonymize=False):
    """The account as one text: participants with roles, events in order, claims and outcomes."""
    tokens = roles(account) if anonymize else None
    lines = [f"{_name(p['name'], tokens)}: {p['role']}" for p in account["participants"]]
    lines += events(account, anonymize)
    lines += [c["statement"] for c in account["claims"]] + [o["statement"] for o in account["outcomes"]]
    return "\n".join(lines)


def match(left, right, left_vectors, right_vectors, params):
    """Align two accounts' event sequences. left/right are accounts; the vectors embed their
    events (one row per event, unit length). Returns None when either side has too few events,
    else the aligned event pairs, raw and per-pair scores, coverage of each side and role
    consistency."""
    if len(left["events"]) < params["min_events"] or len(right["events"]) < params["min_events"]:
        return None
    similarity = np.asarray(left_vectors) @ np.asarray(right_vectors).T
    local = align.smith_waterman(similarity, params["threshold"], params["gap_open"], params["gap_extend"])
    if not local or not local["pairs"]:
        return {"pairs": [], "score": 0.0, "normalized": 0.0, "coverage": [0.0, 0.0], "role_consistency": None}
    pairs = local["pairs"]
    mapping = defaultdict(Counter)
    for i, j in pairs:
        for a, b in (("agent", "agent"), ("patient", "patient")):
            x, y = left["events"][i][a].strip().lower(), right["events"][j][b].strip().lower()
            if x and y:
                mapping[x][y] += 1
    total = sum(sum(c.values()) for c in mapping.values())
    consistent = sum(c.most_common(1)[0][1] for c in mapping.values())
    return {"pairs": [[int(i), int(j), round(float(similarity[i, j]), 6)] for i, j in pairs],
            "score": round(float(local["score"]), 6), "normalized": round(float(local["score"]) / len(pairs), 6),
            "coverage": [round(len({i for i, _ in pairs}) / len(left["events"]), 4),
                         round(len({j for _, j in pairs}) / len(right["events"]), 4)],
            "role_consistency": round(consistent / total, 4) if total else None}
