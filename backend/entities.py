"""Participant extraction: named entities and coreference chains over an edition's ordered units.

An annotator reads blocks of consecutive units of one source section and returns, per block,
character ranges for named entities, coreference chains and proper-noun words. Chains are local
to a block; chains of different blocks join when they share a proper name (the lower-cased
proper-noun words of one of their mentions), and named entities that no chain covers become
chains of their own. The result is one edition's participants as recorded by
Recorder.participants: chains with a label, a type and the evidence that linked them, and every
mention as a character range of one unit.

The annotator runs locally. Stanza is the default; its models live under the data directory.
"""

import os
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version

from .corpus import DATA

# Entity types that name a participant, place, group or thing rather than a quantity or time.
QUANTITIES = {"DATE", "TIME", "CARDINAL", "ORDINAL", "QUANTITY", "PERCENT", "MONEY"}
SEPARATOR = "\n\n"


def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


class Stanza:
    """English entity recognition, part-of-speech tags and coreference with Stanza on the CPU."""

    name = "stanza"
    languages = {"en"}
    processors = "tokenize,mwt,pos,lemma,ner,coref"

    def __init__(self, model_dir=None):
        self.model_dir = model_dir or DATA / "models" / "stanza"
        self._pipeline = None

    def descriptor(self):
        """What determines the extractor's output; computed without loading any model."""
        return {"extractor": self.name, "stanza": _version("stanza"), "transformers": _version("transformers"),
                "torch": _version("torch"), "processors": self.processors, "package": "default"}

    def _load(self):
        if self._pipeline is None:
            # Keep the transformer weights the coreference model downloads beside the other local data.
            os.environ.setdefault("HF_HOME", str(DATA / "models" / "huggingface"))
            import stanza

            stanza.download("en", processors=self.processors, model_dir=str(self.model_dir), verbose=False)
            self._pipeline = stanza.Pipeline("en", processors=self.processors, dir=str(self.model_dir),
                                             verbose=False, use_gpu=False)
        return self._pipeline

    def annotate(self, texts):
        """Per text: {"entities": [(start, stop, type)], "chains": [[(start, stop), ...]],
        "proper": [(start, stop)]} with character offsets into that text."""
        out = []
        pipeline = self._load()
        # One call per block: bulk_process leaves Document.coref empty in Stanza 1.15.
        for doc in (pipeline(text) for text in texts):
            words = [[_span(w) for w in s.words] for s in doc.sentences]
            proper = [span for s, spans in zip(doc.sentences, words)
                      for w, span in zip(s.words, spans) if w.upos == "PROPN" and span]
            chains = []
            for chain in doc.coref:
                mentions = []
                for m in chain.mentions:
                    spans = words[m.sentence][m.start_word:m.end_word]
                    if spans and spans[0] and spans[-1]:
                        mentions.append((spans[0][0], spans[-1][1]))
                if mentions:
                    chains.append(mentions)
            out.append({"entities": [(e.start_char, e.end_char, e.type) for e in doc.ents],
                        "chains": chains, "proper": proper})
        return out


def _span(word):
    """A word's character range; a word inside a multi-word token takes the token's range."""
    start, end = getattr(word, "start_char", None), getattr(word, "end_char", None)
    if start is None and getattr(word, "parent", None) is not None:
        start, end = word.parent.start_char, word.parent.end_char
    return (start, end) if start is not None else None


def blocks(units, max_chars):
    """Consecutive units with text, grouped within one section up to max_chars, as lists of
    (unit id, offset of the unit in the block, text). A longer unit is a block of its own."""
    out, current, size, section = [], [], 0, None
    for unit in units:
        text = unit["text"]
        if not text.strip():
            continue
        if current and (unit["section"] != section or size + len(SEPARATOR) + len(text) > max_chars):
            out.append(current)
            current, size = [], 0
        offset = size + (len(SEPARATOR) if current else 0)
        current.append((unit["id"], offset, text))
        size, section = offset + len(text), unit["section"]
    if current:
        out.append(current)
    return out


def _locate(block, start, stop):
    """(unit, start, stop) in unit coordinates, or None when the range crosses units."""
    for unit, offset, text in block:
        if offset <= start and stop <= offset + len(text):
            return unit, start - offset, stop - offset
    return None


def _names(start, stop, proper, text):
    """The lower-cased proper-noun words inside [start, stop), or '' when there are none."""
    return " ".join(text[a:b].lower() for a, b in proper if start <= a and b <= stop)


def participants(units, annotator, max_chars):
    """One edition's chains and mentions (see Recorder.participants), and statistics."""
    parts = blocks(units, max_chars)
    texts = [SEPARATOR.join(t for _, _, t in block) for block in parts]
    local = []  # (index, mentions as (unit, start, stop, text, type), proper names, entity types)
    crossing = 0
    for block, text, found in zip(parts, texts, annotator.annotate(texts)):
        covered = set()
        groups = [sorted(set(chain)) for chain in found["chains"]]
        for chain in groups:
            covered.update(chain)
        entity_types = {(a, b): t for a, b, t in found["entities"]}
        # A named entity no chain mentions is a participant with one mention.
        groups += [[(a, b)] for (a, b), t in entity_types.items() if t not in QUANTITIES
                   and not any(a <= c and d <= b or c <= a and b <= d for c, d in covered)]
        for chain in groups:
            mentions, names, types = [], Counter(), Counter()
            for a, b in chain:
                where = _locate(block, a, b)
                if not where:
                    crossing += 1
                    continue
                unit, s, e = where
                # A mention's type is that of the named entity it contains, where there is one.
                kind = next((t for (c, d), t in entity_types.items() if t not in QUANTITIES and a <= c and d <= b), None)
                mentions.append((unit, s, e, text[a:b], kind))
                if key := _names(a, b, found["proper"], text):
                    names[key] += 1
                if kind:
                    types[kind] += 1
            if mentions:
                local.append((len(local), mentions, names, types))
    # Chains of different blocks that share a proper name are one participant.
    parent = list(range(len(local)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_name, linked = {}, defaultdict(set)
    for i, _, names, _ in local:
        for name in names:
            if name in by_name:
                a, b = find(i), find(by_name[name])
                if a != b:
                    parent[a] = b
                linked[name].add(i)
                linked[name].add(by_name[name])
            else:
                by_name[name] = i
    groups = defaultdict(list)
    for i, *_ in local:
        groups[find(i)].append(i)
    chains, mentions = [], []
    order = sorted(groups.values(), key=lambda g: min(g))
    for cid, members in enumerate(order, 1):
        names, types, texts_ = Counter(), Counter(), Counter()
        for i in members:
            _, ms, n, t = local[i]
            names.update(n)
            types.update(t)
            texts_.update(m[3] for m in ms)
            mentions.extend((u, s, e, cid, text, kind) for u, s, e, text, kind in ms)
        label = _label(names, texts_)
        chains.append({"id": cid, "label": label, "type": types.most_common(1)[0][0] if types else None,
                       "evidence": {"block_chains": len(members), "names": sorted(names),
                                    "linked_by": sorted(n for n in names if len(linked.get(n, ())) > 1)}})
    return chains, mentions, {"blocks": len(parts), "chains": len(chains), "mentions": len(mentions),
                              "crossing units": crossing}


def load(db, run, edition, units):
    """The participants a run recorded for an edition, indexed by `units` (ids with text in order)."""
    from .discovery.entities import Participants

    labels = dict(db.execute("SELECT id,label FROM chains WHERE run=? AND edition_id=?", (run, edition)))
    mentions = db.execute("SELECT unit,chain FROM mentions WHERE run=? AND edition_id=?", (run, edition))
    return Participants(units, mentions, labels)


def _label(names, texts):
    """The most frequent mention text that spells the chain's most frequent proper name, else the
    most frequent mention text."""
    if names:
        name = names.most_common(1)[0][0]
        spelled = Counter({t: n for t, n in texts.items() if name in t.lower()})
        if spelled:
            return spelled.most_common(1)[0][0]
    return texts.most_common(1)[0][0]
