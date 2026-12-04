"""Narrative chains learned from the corpus's own events (Chambers & Jurafsky 2008, 2009).

A protagonist is a participant chain; its slots are the (predicate lemma, role) pairs of the
events it fills, in the order the text tells them. Counting is unsupervised:
  - a slot's count is how many times a protagonist fills it;
  - a pair's count is how many times one protagonist fills both slots in different events of one
    document within `window` events of each other along that protagonist's sequence (skip
    pairs, as in Jans et al. 2012), and `before` how many of those times the pair's first slot
    (in sorted order) came first in the text.

From the counts:
  - pmi(a, b): pointwise mutual information of a pair against the pair marginals, multiplied by
    the Pantel & Ravichandran (2004) discount, which shrinks rare pairs;
  - precedes(a, b): the smoothed share of co-occurrences in which a came first;
  - induce: narrative chains grown greedily, each step adding the slot whose summed PMI with the
    chain is highest (C&J 2008), kept above a mean-PMI floor and deduplicated by overlap; each
    chain's slots are put in the order the counts most often give;
  - cloze: ranking of candidate slots for a protagonist given its other slots (the narrative
    cloze, C&J 2008), the label-free test of whether the counts predict held-out events;
  - Similarity: predicates are similar when they keep the same narrative company, the cosine of
    their positive-PMI context vectors (second-order co-occurrence), so two verbs that never
    appear together but precede and follow the same events meet. Identical lemmas are 1.

No list of verbs, roles or scripts is supplied; everything is counted from extracted events.
"""

import math
from collections import Counter, defaultdict

from .events import slots as event_slots


def protagonists(events, roles):
    """{chain: [(slot, event position)]} in text order for one document's events."""
    out = defaultdict(list)
    for n, e in enumerate(events):
        for chain, slot in event_slots(e, roles):
            out[chain].append((slot, n))
    return out


class Model:
    def __init__(self, slots, pairs):
        """slots: {(lemma, role): count}; pairs: {(a, b): [count, before]} with a < b."""
        self.slots = dict(slots)
        self.pairs = {k: tuple(v) for k, v in pairs.items()}
        self.total = sum(c for c, _ in self.pairs.values())
        self.marginal = Counter()
        self.neighbors = defaultdict(set)
        for (a, b), (c, _) in self.pairs.items():
            self.marginal[a] += c
            self.marginal[b] += c
            self.neighbors[a].add(b)
            self.neighbors[b].add(a)
        self._similarity = None

    @classmethod
    def count(cls, documents, roles, window):
        """Counts over documents, each a list of events in text order."""
        slots, pairs = Counter(), defaultdict(lambda: [0, 0])
        for events in documents:
            for sequence in protagonists(events, roles).values():
                for x, (a, i) in enumerate(sequence):
                    slots[a] += 1
                    for b, j in sequence[x + 1:x + 1 + window]:
                        if i == j or a == b:
                            continue
                        key = (a, b) if a < b else (b, a)
                        pairs[key][0] += 1
                        pairs[key][1] += key[0] == a
        return cls(slots, pairs)

    @classmethod
    def from_rows(cls, slots, pairs):
        """From recorded rows: (lemma, role, count) and (a lemma, a role, b lemma, b role, count, before)."""
        return cls({(lemma, role): c for lemma, role, c in slots},
                   {((al, ar), (bl, br)): (c, before) for al, ar, bl, br, c, before in pairs})

    def rows(self):
        """(slot rows, pair rows) in the recorder's form, sorted."""
        return (sorted((lemma, role, c) for (lemma, role), c in self.slots.items()),
                sorted((*a, *b, c, before) for (a, b), (c, before) in self.pairs.items()))

    def count_of(self, a, b):
        return self.pairs.get((a, b) if a < b else (b, a), (0, 0))[0]

    def pmi(self, a, b):
        """Discounted PMI of a slot pair; 0 when the pair was never counted."""
        c = self.count_of(a, b)
        if not c or a == b:
            return 0.0
        ma, mb = self.marginal[a], self.marginal[b]
        value = math.log(c * self.total / (ma * mb))
        m = min(ma, mb)
        return value * (c / (c + 1)) * (m / (m + 1))

    def precedes(self, a, b):
        """Smoothed share of the pair's co-occurrences in which a came first."""
        key = (a, b) if a < b else (b, a)
        c, before = self.pairs.get(key, (0, 0))
        first = before if key[0] == a else c - before
        return (first + 1) / (c + 2)

    def cloze(self, context, exclude=(), top=None):
        """Candidate slots ranked by summed PMI with the context slots: [(slot, score)]. Only
        slots that co-occur with some context slot are candidates."""
        candidates = set().union(*(self.neighbors[s] for s in context)) - set(context) - set(exclude) \
            if context else set()
        ranked = sorted(((c, sum(self.pmi(s, c) for s in context)) for c in candidates), key=lambda x: (-x[1], x[0]))
        return ranked[:top] if top else ranked

    def induce(self, params):
        """Narrative chains, best first: dicts of id, slots (in narrated order), score (mean
        pairwise PMI) and evidence (seed, the weakest pair count)."""
        seeds = sorted((s for s, c in self.slots.items() if c >= params["min_count"]),
                       key=lambda s: (-self.slots[s], s))[: params["max_seeds"]]
        found = []
        for seed in seeds:
            chain = [seed]
            while len(chain) < params["max_size"]:
                ranked = [(c, v) for c, v in self.cloze(chain)
                          if all(self.count_of(c, s) >= params["min_pair"] for s in chain)]
                if not ranked or ranked[0][1] / len(chain) < params["min_score"]:
                    break
                chain.append(ranked[0][0])
            if len(chain) >= params["min_size"]:
                found.append(chain)
        scored = sorted(((self.coherence(c), c) for c in found), key=lambda x: (-x[0], x[1]))
        kept = []
        for score, chain in scored:
            members = set(chain)
            if all(len(members & set(k)) / len(members | set(k)) < params["overlap"] for _, k in kept):
                kept.append((score, chain))
        return [{"id": n, "slots": [list(s) for s in self.order(chain)], "score": round(score, 6),
                 "evidence": {"seed": list(chain[0]),
                              "weakest_pair": min(self.count_of(a, b) for a in chain for b in chain if a < b)}}
                for n, (score, chain) in enumerate(kept, 1)]

    def coherence(self, chain):
        """Mean discounted PMI over a chain's slot pairs."""
        pairs = [(a, b) for x, a in enumerate(chain) for b in chain[x + 1:]]
        return sum(self.pmi(a, b) for a, b in pairs) / len(pairs) if pairs else 0.0

    def order(self, chain):
        """A chain's slots by how often each comes before the others."""
        return sorted(chain, key=lambda s: (-sum(self.precedes(s, t) for t in chain if t != s), s))

    def similarity(self):
        if self._similarity is None:
            self._similarity = Similarity(self)
        return self._similarity


class Similarity:
    """Second-order predicate similarity: cosine of positive-PMI context vectors per lemma, the
    contexts being the slots the lemma's own slots co-occur with."""

    def __init__(self, model):
        vectors = defaultdict(Counter)
        for (a, b) in model.pairs:
            value = model.pmi(a, b)
            if value > 0:
                vectors[a[0]][b] += value
                vectors[b[0]][a] += value
        self.vectors = {lemma: (v, math.sqrt(sum(x * x for x in v.values()))) for lemma, v in vectors.items()}
        self._cache = {}

    def __call__(self, a, b):
        if a == b:
            return 1.0
        key = (a, b) if a < b else (b, a)
        if key not in self._cache:
            va, vb = self.vectors.get(a), self.vectors.get(b)
            if not va or not vb or not va[1] or not vb[1]:
                self._cache[key] = 0.0
            else:
                small, large = sorted((va[0], vb[0]), key=len)
                self._cache[key] = sum(x * large.get(k, 0.0) for k, x in small.items()) / (va[1] * vb[1])
        return self._cache[key]

    def nearest(self, lemma, top=10):
        """The lemmas most similar to one lemma: [(lemma, cosine)]."""
        if lemma not in self.vectors:
            return []
        ranked = sorted(((other, self(lemma, other)) for other in self.vectors if other != lemma),
                        key=lambda x: (-x[1], x[0]))
        return [r for r in ranked[:top] if r[1] > 0]


def exact(a, b):
    """Lemma identity: the similarity without learned statistics."""
    return 1.0 if a == b else 0.0


def cloze_ranks(model, documents, roles, window):
    """Narrative cloze over held-out documents: for each protagonist sequence and each of its
    slots, the rank of that slot among the model's candidates given the protagonist's other slots
    within `window` events (None when the model never saw it in that company)."""
    ranks = []
    for events in documents:
        for sequence in protagonists(events, roles).values():
            for x, (slot, _) in enumerate(sequence):
                context = [s for s, _ in sequence[max(0, x - window):x] + sequence[x + 1:x + 1 + window] if s != slot]
                if not context:
                    continue
                ranked = [c for c, _ in model.cloze(context)]
                ranks.append(ranked.index(slot) + 1 if slot in ranked else None)
    return ranks


def instances(chain, events, roles, min_matched):
    """Where a protagonist's events instantiate a chain: [(protagonist chain id, [event
    positions])] for protagonists filling at least min_matched distinct chain slots."""
    wanted = {tuple(s) for s in chain}
    out = []
    for protagonist, sequence in sorted(protagonists(events, roles).items()):
        hits = [(slot, n) for slot, n in sequence if slot in wanted]
        if len({slot for slot, _ in hits}) >= min_matched:
            out.append((protagonist, sorted({n for _, n in hits})))
    return out
