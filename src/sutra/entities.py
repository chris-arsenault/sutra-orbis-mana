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


def _span_words(start, stop, sentences):
    """Words of the sentence covering [start, stop), or []."""
    for s in sentences:
        if s and s[0]["start"] <= start and stop <= s[-1]["end"]:
            return [w for w in s if start <= w["start"] and w["end"] <= stop]
    return []


def _mention_summary(start, stop, sentences):
    """Syntactic summary of [start, stop) from UD parse: (upos, head_lemma, compact_phrase).

    Collapses relative clauses, prepositional modifiers, and possessives down to a short head
    noun phrase (e.g. 'a tower with tile and stone, which...' -> 'tower', 'their pride' -> 'pride')
    and flags pronoun/determiner heads ('themselves', 'he who was foremost') as 'PRON'.
    """
    ws = _span_words(start, stop, sentences)
    if not ws:
        return None, "", ""
    ids = {w["id"] for w in ws}
    roots = [w for w in ws if w["head"] not in ids]
    head = roots[0] if roots else ws[-1]
    upos = head["upos"]
    lemma = (head.get("lemma") or head["text"]).lower()

    if upos in ("PRON", "DET"):
        return "PRON", lemma, ""

    if upos == "PROPN":
        part_ids = {head["id"]}
        changed = True
        while changed:
            changed = False
            for w in ws:
                if (
                    w["id"] not in part_ids
                    and w["head"] in part_ids
                    and w["upos"] == "PROPN"
                    and w["deprel"] in ("flat", "compound", "fixed")
                ):
                    part_ids.add(w["id"])
                    changed = True
        phrase = " ".join(w["text"] for w in ws if w["id"] in part_ids)
        return "PROPN", lemma, phrase

    if upos == "NOUN":
        part_ids = {head["id"]}
        # Keep tight nominal compounds (e.g. 'Blood River', 'sea-fowl') and at most 1 pre-head amod.
        for w in ws:
            if w["head"] == head["id"] and w["deprel"] in ("compound", "flat", "fixed") and w["upos"] in ("NOUN", "PROPN"):
                part_ids.add(w["id"])
        amods = [
            w for w in ws
            if w["head"] == head["id"] and w["deprel"] == "amod" and w["id"] < head["id"] and w["upos"] == "ADJ"
        ]
        if amods:
            part_ids.add(amods[-1]["id"])
        phrase = " ".join(w["text"] for w in ws if w["id"] in part_ids)
        return "NOUN", lemma, phrase

    return upos, lemma, ""


def _mention_head(start, stop, sentences):
    """Syntactic head word of [start, stop) from the UD parse, plus its proper compound/flat tokens."""
    ws = _span_words(start, stop, sentences)
    if not ws:
        return None, []
    ids = {w["id"] for w in ws}
    roots = [w for w in ws if w["head"] not in ids]
    head = roots[0] if roots else ws[-1]
    if head["upos"] == "PROPN":
        # Collect head plus direct compound/flat PROPN dependents (e.g. "Āḷāra Kālāma", "Mount Nimuš")
        part_ids = {head["id"]}
        changed = True
        while changed:
            changed = False
            for w in ws:
                if w["id"] not in part_ids and w["head"] in part_ids and w["upos"] == "PROPN" and w["deprel"] in ("flat", "compound", "fixed"):
                    part_ids.add(w["id"])
                    changed = True
        parts = [w for w in ws if w["id"] in part_ids]
        return head, parts
    return head, []


_PROPN_STOP = frozenset({
    "i", "me", "my", "mine", "myself", "we", "us", "our", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their", "you", "your", "ye",
    "thou", "thee", "thy", "thine", "who", "whom", "whose", "which", "that",
    "this", "these", "those", "all", "one", "son", "sons", "daughter", "daughters",
    "father", "mother", "brother", "brothers", "king", "prince", "queen", "chief",
    "hero", "saint", "man", "men", "away", "driver", "guru", "slayer", "reposeful",
})


def _names(start, stop, proper, text, sentences=None):
    """Canonical proper-noun head key of [start, stop), or '' when the mention's head is not PROPN.

    Using the syntactic head prevents nested modifiers like 'the sons of God' or 'the mountains of
    Ararat' from inheriting 'god' or 'ararat' and falsely merging with those entities.
    """
    if sentences:
        head, parts = _mention_head(start, stop, sentences)
        if head is not None:
            if head["upos"] != "PROPN":
                return ""
            key = " ".join(w["text"].lower() for w in parts)
            return "" if key in _PROPN_STOP else key
    key = " ".join(text[a:b].lower() for a, b in proper if start <= a and b <= stop)
    return "" if key in _PROPN_STOP else key


_COMMON_STOP = frozenset({
    "day", "days", "time", "times", "year", "years", "month", "months", "way", "ways",
    "thing", "things", "place", "places", "one", "ones", "man", "men", "woman", "women",
    "people", "person", "hand", "hands", "face", "heart", "mouth", "eye", "eyes", "foot",
    "feet", "head", "word", "words", "name", "names", "voice", "side", "end", "part",
    "son", "sons", "daughter", "daughters", "child", "children", "father", "mother",
    "brother", "brothers", "wife", "wives", "servant", "kind", "sort", "rest", "good",
})


def _common_key(start, stop, text, sentences):
    """Definite common-noun head key (e.g. 'the ark' -> 'ark') for cross-block linking of recurring objects."""
    if not sentences:
        return ""
    span_txt = text[start:stop].strip().lower()
    if not span_txt.startswith("the "):
        return ""
    head, _ = _mention_head(start, stop, sentences)
    if head is None or head["upos"] != "NOUN":
        return ""
    lemma = (head.get("lemma") or head["text"]).lower()
    if len(lemma) < 3 or lemma in _COMMON_STOP:
        return ""
    return lemma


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
            mentions, names, types, located, commons = [], Counter(), Counter(), [], Counter()
            head_phrases, head_lemmas, head_upos = Counter(), Counter(), Counter()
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
                m_upos, m_lemma, m_phrase = _mention_summary(a, z, found.get("sentences") or [])
                if m_upos:
                    head_upos[m_upos] += 1
                if m_phrase:
                    head_phrases[m_phrase] += 1
                if m_upos in ("PROPN", "NOUN") and m_lemma:
                    head_lemmas[m_lemma] += 1
                if key := _names(a, z, found["proper"], text, found.get("sentences")):
                    names[key] += 1
                elif ckey := _common_key(a, z, text, found.get("sentences")):
                    commons[ckey] += 1
                if kind:
                    types[kind] += 1
            if mentions:
                local.append((len(local), mentions, names, types, commons, b, head_phrases, head_lemmas, head_upos))
                spans.append((b, located))
    # Chains of different blocks that share a canonical proper-noun head are one participant.
    # Recurring definite common-noun objects (e.g. 'the ark', 'the earth', >=2 mentions in a block)
    # also link across blocks of the same edition when they carry no proper name.
    parent = list(range(len(local)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_name, by_common, linked = {}, {}, defaultdict(set)
    for i, _, names, _, commons, blk, *_ in local:
        if names:
            # Link cross-block ONLY on the chain's dominant proper name (>= 50% of its proper-head
            # mentions) so a single noisy coref attachment inside one block cannot transitively
            # snowball distinct characters (e.g. Arjuna + Krishna, or Gilgamesh + Enkidu).
            total_n = sum(names.values())
            top_name, top_cnt = names.most_common(1)[0]
            if top_cnt / total_n >= 0.5:
                if top_name in by_name:
                    a, b = find(i), find(by_name[top_name])
                    if a != b:
                        parent[a] = b
                    linked[top_name].add(i)
                    linked[top_name].add(by_name[top_name])
                else:
                    by_name[top_name] = i
        elif commons:
            top_c, top_n = commons.most_common(1)[0]
            if top_n >= 2:
                ck = f"the {top_c}"
                if ck in by_common and by_common[ck][1] != blk:
                    a, b = find(i), find(by_common[ck][0])
                    if a != b:
                        parent[a] = b
                    linked[ck].add(i)
                    linked[ck].add(by_common[ck][0])
                elif ck not in by_common:
                    by_common[ck] = (i, blk)
    groups = defaultdict(list)
    for i, *_ in local:
        groups[find(i)].append(i)
    chains, mentions = [], []
    in_block = defaultdict(list)  # block -> [(start, stop, chain id)]
    order = sorted(groups.values(), key=lambda g: min(g))
    for cid, members in enumerate(order, 1):
        names, types, texts_ = Counter(), Counter(), Counter()
        phrases, lemmas, upos_counts = Counter(), Counter(), Counter()
        for i in members:
            _, ms, n, t, _, _, hp, hl, hu = local[i]
            names.update(n)
            types.update(t)
            phrases.update(hp)
            lemmas.update(hl)
            upos_counts.update(hu)
            texts_.update(m[3] for m in ms)
            mentions.extend((u, s, e, cid, text, kind) for u, s, e, text, kind in ms)
            block, located = spans[i]
            in_block[block] += [(a, z, cid) for a, z in located]
        label = _label(names, texts_, phrases)
        dominant_upos = (
            "PROPN" if upos_counts["PROPN"] > 0
            else "NOUN" if upos_counts["NOUN"] > 0
            else "PRON" if upos_counts["PRON"] > 0
            else None
        )
        chains.append({"id": cid, "label": label, "type": types.most_common(1)[0][0] if types else None,
                       "evidence": {"block_chains": len(members), "names": sorted(names),
                                    "linked_by": sorted(n for n in names if len(linked.get(n, ())) > 1),
                                    "head_phrases": [p for p, _ in phrases.most_common(6)],
                                    "head_lemmas": [lm for lm, _ in lemmas.most_common(6)],
                                    "head_upos": dominant_upos,
                                    "non_pronoun_mentions": upos_counts["PROPN"] + upos_counts["NOUN"]}})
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


def _label(names, texts, head_phrases=None):
    """Compact label for a chain: prefers proper-noun head, else most frequent compact nominal head,
    falling back to raw mention text only when no parse head is available."""
    head_phrases = head_phrases or Counter()
    if names:
        name = names.most_common(1)[0][0]
        spelled_hp = Counter({t: n for t, n in head_phrases.items() if name in t.lower()})
        if spelled_hp:
            return spelled_hp.most_common(1)[0][0]
        spelled = Counter({t: n for t, n in texts.items() if name in t.lower()})
        if spelled:
            return spelled.most_common(1)[0][0]
    if head_phrases:
        return head_phrases.most_common(1)[0][0]
    return texts.most_common(1)[0][0]
