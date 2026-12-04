"""Participant continuity and threads from extracted entity and coreference chains.

Participants index an edition's chains by the position of each unit with text, the same
positions a discovery sequence uses. They offer the continuity methods lexical.RareTokens offers
(types, at, overlap, persistence, describe), so boundary evidence, merging and resumption can use
either. A chain's weight is its inverse document frequency over units: a participant present in
nearly every unit says little about where one passage ends, and one in a single unit cannot
persist across a gap.

A thread follows one participant through the edition: the units that mention it, with short
absences bridged and longer ones kept as gaps, split where the participant is absent too long.
"""

import math
from collections import defaultdict

import numpy as np

from .lexical import _windows


class Participants:
    def __init__(self, units, mentions, labels, name="entities"):
        """units: unit ids with text in source order; mentions: (unit, chain) pairs; labels:
        chain -> label. Mentions of units outside `units` are ignored. Any per-unit marks (the
        discourse marks of events.marks, for instance) index the same way under another name."""
        self.name = name
        self.units = list(units)
        index = {u: i for i, u in enumerate(self.units)}
        self.labels = dict(labels)
        self.chains_at = [set() for _ in self.units]
        self.mentions = defaultdict(int)
        self.where = defaultdict(set)
        for unit, chain in mentions:
            i = index.get(unit)
            if i is None:
                continue
            self.chains_at[i].add(chain)
            self.mentions[chain] += 1
            self.where[chain].add(i)
        n = len(self.units)
        self.weight = {c: math.log((n + 1) / (len(w) + 1)) for c, w in self.where.items()}

    def __len__(self):
        return len(self.units)

    def types(self, start, stop):
        return set().union(*self.chains_at[start:stop]) if stop > start else set()

    def at(self, indices):
        return set().union(*(self.chains_at[i] for i in indices)) if len(indices) else set()

    def overlap(self, a, b):
        """Weighted Jaccard overlap of two chain sets."""
        union = sum(self.weight[c] for c in a | b)
        return sum(self.weight[c] for c in a & b) / union if union > 0 else 0.0

    def persistence(self, w):
        """1 - weighted overlap of the chains in the w units left and right of each gap; nan where
        neither side mentions a participant."""
        out = np.full(max(0, len(self) - 1), np.nan)
        for g, lo, hi in _windows(len(self), w):
            a, b = self.types(lo, g), self.types(g, hi)
            if a or b:
                out[g - 1] = 1.0 - self.overlap(a, b)
        return out

    def describe(self, shared, top=12):
        return [self.labels.get(c, str(c)) for c in sorted(shared, key=lambda c: (-self.weight[c], c))[:top]]


def members_of(thread, units):
    """A thread's member ids and {index of the member before a gap: that gap's evidence}."""
    members, gaps = [], {}
    for k, (a, b) in enumerate(thread["runs"]):
        if k:
            gaps[len(members) - 1] = thread["gaps"][k - 1]
        members += units[a:b]
    return members, gaps


def threads(participants, params):
    """Threads of participants with enough presence. Returns dicts with the unit index runs
    [start, stop), the chains that produce exactly these runs, and the evidence for each gap.

    For each chain mentioned at least params["min_mentions"] times in at least
    params["min_units"] units, and in at most params["max_share"] of all units:
      - consecutive mentioning units at most params["bridge"] units apart join one run;
      - runs at most params["max_gap"] units apart continue one thread, with a gap between;
      - a thread keeps at least params["min_size"] units.
    Chains whose threads have identical runs are reported together."""
    n = len(participants)
    found = {}
    for chain in sorted(participants.where):
        where = sorted(participants.where[chain])
        if (participants.mentions[chain] < params["min_mentions"] or len(where) < params["min_units"]
                or len(where) > params["max_share"] * n):
            continue
        runs = []
        for i in where:
            if runs and i - runs[-1][1] <= params["bridge"]:
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1])
        thread = [runs[0]]
        for run in runs[1:] + [None]:
            if run is not None and run[0] - thread[-1][1] <= params["max_gap"]:
                thread.append(run)
                continue
            if sum(b - a for a, b in thread) >= params["min_size"]:
                key = tuple(tuple(r) for r in thread)
                found.setdefault(key, []).append(chain)
            thread = [run] if run is not None else []
    out = []
    for runs, chains in sorted(found.items()):
        labels = [participants.labels.get(c, str(c)) for c in chains]
        out.append({
            "runs": [list(r) for r in runs], "chains": chains, "labels": labels,
            "mentioning_units": {participants.labels.get(c, str(c)): sum(
                1 for a, b in runs for i in range(a, b) if c in participants.chains_at[i]) for c in chains},
            "gaps": [{"absent": labels, "units": b[0] - a[1]} for a, b in zip(runs, runs[1:])],
        })
    return out
