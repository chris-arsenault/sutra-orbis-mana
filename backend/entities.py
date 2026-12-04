"""Participant and event extraction over an edition's ordered units.

An annotator reads blocks of consecutive units of one source section and returns, per block,
character ranges for named entities, coreference chains and proper-noun words, and the block's
dependency parse. Chains are local to a block; chains of different blocks join when they share a
proper name (the lower-cased proper-noun words of one of their mentions), and named entities that
no chain covers become chains of their own. Events (discovery/events.py) are read from the parse,
each argument linked to the chain whose mention contains its head word. The result is one
edition's participants and events as recorded by Recorder.participants and Recorder.events:
chains with a label, a type and the evidence that linked them; every mention, predicate and
argument a character range of one unit.

The annotator runs locally. Stanza is the default; its models live under the data directory.
"""

import json
import os
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version

from .corpus import DATA
from .discovery.events import extract as extract_events

# Entity types that name a participant, place, group or thing rather than a quantity or time.
QUANTITIES = {"DATE", "TIME", "CARDINAL", "ORDINAL", "QUANTITY", "PERCENT", "MONEY"}
SEPARATOR = "\n\n"


def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


class Stanza:
    """English entity recognition, part-of-speech tags, lemmas, dependency parses and coreference
    with Stanza on the CPU."""

    name = "stanza"
    languages = {"en"}
    processors = "tokenize,mwt,pos,lemma,depparse,ner,coref"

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
        "proper": [(start, stop)], "sentences": [[word, ...], ...]} with character offsets into
        that text; a word is a dict of id, text, lemma, upos, feats, head, deprel, start, end."""
        out = []
        pipeline = self._load()
        # One call per block: bulk_process leaves Document.coref empty in Stanza 1.15.
        for doc in (pipeline(text) for text in texts):
            words = [[_span(w) for w in s.words] for s in doc.sentences]
            proper = [span for s, spans in zip(doc.sentences, words)
                      for w, span in zip(s.words, spans) if w.upos == "PROPN" and span]
            sentences = [[{"id": w.id, "text": w.text, "lemma": w.lemma or w.text, "upos": w.upos, "feats": w.feats,
                           "head": w.head, "deprel": w.deprel, "start": span[0], "end": span[1]}
                          for w, span in zip(s.words, spans) if span]
                         for s, spans in zip(doc.sentences, words)]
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
                        "chains": chains, "proper": proper, "sentences": sentences})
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


def read(units, annotator, max_chars):
    """One edition's chains, mentions (see Recorder.participants), events (see Recorder.events)
    and statistics."""
    parts = blocks(units, max_chars)
    texts = [SEPARATOR.join(t for _, _, t in block) for block in parts]
    local = []  # (index, mentions as (unit, start, stop, text, type), proper names, entity types)
    spans = []  # per local chain: (block, [(start, stop) in block coordinates])
    crossing = 0
    annotations = annotator.annotate(texts)
    for b, (block, text, found) in enumerate(zip(parts, texts, annotations)):
        covered = set()
        groups = [sorted(set(chain)) for chain in found["chains"]]
        for chain in groups:
            covered.update(chain)
        entity_types = {(a, b): t for a, b, t in found["entities"]}
        # A named entity no chain mentions is a participant with one mention.
        groups += [[(a, b)] for (a, b), t in entity_types.items() if t not in QUANTITIES
                   and not any(a <= c and d <= b or c <= a and b <= d for c, d in covered)]
        for chain in groups:
            mentions, names, types, located = [], Counter(), Counter(), []
            for a, z in chain:
                where = _locate(block, a, z)
                if not where:
                    crossing += 1
                    continue
                unit, s, e = where
                # A mention's type is that of the named entity it contains, where there is one.
                kind = next((t for (c, d), t in entity_types.items() if t not in QUANTITIES and a <= c and d <= z), None)
                mentions.append((unit, s, e, text[a:z], kind))
                located.append((a, z))
                if key := _names(a, z, found["proper"], text):
                    names[key] += 1
                if kind:
                    types[kind] += 1
            if mentions:
                local.append((len(local), mentions, names, types))
                spans.append((b, located))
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
    in_block = defaultdict(list)  # block -> [(start, stop, chain id)]
    order = sorted(groups.values(), key=lambda g: min(g))
    for cid, members in enumerate(order, 1):
        names, types, texts_ = Counter(), Counter(), Counter()
        for i in members:
            _, ms, n, t = local[i]
            names.update(n)
            types.update(t)
            texts_.update(m[3] for m in ms)
            mentions.extend((u, s, e, cid, text, kind) for u, s, e, text, kind in ms)
            block, located = spans[i]
            in_block[block] += [(a, z, cid) for a, z in located]
        label = _label(names, texts_)
        chains.append({"id": cid, "label": label, "type": types.most_common(1)[0][0] if types else None,
                       "evidence": {"block_chains": len(members), "names": sorted(names),
                                    "linked_by": sorted(n for n in names if len(linked.get(n, ())) > 1)}})
    events, unplaced = [], 0
    for b, (block, found) in enumerate(zip(parts, annotations)):
        placed, unplaced_here = _events(block, found.get("sentences") or [], in_block[b], len(events) + 1)
        events += placed
        unplaced += unplaced_here
    return chains, mentions, events, {"blocks": len(parts), "chains": len(chains), "mentions": len(mentions),
                                      "events": len(events), "crossing units": crossing,
                                      "events crossing units": unplaced}


def _events(block, sentences, located, first_id):
    """A block's events in unit coordinates, numbered from first_id. An argument names the
    smallest mention containing its head word; an event whose predicate or an argument crosses
    units is left out and counted."""
    def chain_at(start, stop):
        holding = [(z - a, cid) for a, z, cid in located if a <= start and stop <= z]
        return min(holding)[1] if holding else None

    found = extract_events(sentences, chain_at)
    kept, ids = [], {}
    for n, e in enumerate(found):
        where = _locate(block, e["start"], e["end"])
        args = [(a, _locate(block, a["start"], a["end"])) for a in e["args"]]
        if not where or any(w is None for _, w in args):
            continue
        ids[n] = first_id + len(kept)
        unit, s, z = where
        kept.append({"id": ids[n], "unit": unit, "start": s, "stop": z, "lemma": e["lemma"], "text": e["text"],
                     "features": e["features"], "links": e["links"],
                     "args": [{"role": a["role"], "lemma": a["lemma"], "text": a["text"], "chain": a["chain"],
                               "inherited": a["inherited"], "unit": w[0], "start": w[1], "stop": w[2]}
                              for a, w in args]})
    for e in kept:
        e["links"] = [{**link, "to": ids[link["to"]]} for link in e["links"] if link["to"] in ids]
    return kept, len(found) - len(kept)


def load(db, run, edition, units):
    """The participants a run recorded for an edition, indexed by `units` (ids with text in order)."""
    from .discovery.entities import Participants

    labels = dict(db.execute("SELECT id,label FROM chains WHERE run=? AND edition_id=?", (run, edition)))
    mentions = db.execute("SELECT unit,chain FROM mentions WHERE run=? AND edition_id=?", (run, edition))
    return Participants(units, mentions, labels)


def load_events(db, run, edition):
    """The events a run recorded for an edition, in order (see Recorder.events)."""
    return [{"id": r[0], "unit": r[1], "start": r[2], "stop": r[3], "lemma": r[4], "text": r[5],
             "features": json.loads(r[6]), "args": json.loads(r[7]), "links": json.loads(r[8])}
            for r in db.execute("SELECT id,unit,start,stop,lemma,text,features,args,links FROM events "
                                "WHERE run=? AND edition_id=? ORDER BY id", (run, edition))]


def _label(names, texts):
    """The most frequent mention text that spells the chain's most frequent proper name, else the
    most frequent mention text."""
    if names:
        name = names.most_common(1)[0][0]
        spelled = Counter({t: n for t, n in texts.items() if name in t.lower()})
        if spelled:
            return spelled.most_common(1)[0][0]
    return texts.most_common(1)[0][0]
