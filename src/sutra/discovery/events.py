"""Events: open predicate-argument structures read from Universal Dependencies parses.

A parse is a list of sentences, each a list of words with id (1-based within the sentence),
text, lemma, upos, feats (the UD feature string), head (0 for the root), deprel and the word's
character range in the parsed text. Extraction follows the dependency-based open information
extraction used for narrative event chains (Chambers & Jurafsky 2008): every verb, and every
nominal or adjectival predicate with a copula, is an event; its arguments are its dependents in
core and oblique relations, each linked to the coreference chain whose mention contains the
argument's head word.

  - Roles are grammatical, not semantic: subj, obj, iobj, and obl:<preposition> with the
    preposition's own lemma. A passive subject is an obj and a by-agent a subj, so active and
    passive tellings meet.
  - A conjoined or controlled verb without a subject of its own takes its head's subject (for
    control, the head's object when it has one); such arguments are marked inherited.
  - Coordinated argument heads are arguments in the same role.
  - Features record what the text says about the event's status: negation (a negating dependent
    of the predicate or of its object's determiner), voice, tense and mood from the morphology,
    the non-tense auxiliaries (modals) by lemma, copula, and the lemma of a connective that opens
    the sentence when the event is its root.
  - Links connect an event to the event whose clause governs it (advcl, ccomp, xcomp,
    parataxis, acl, conj), with the lemmas of the clause's markers (if, when, because, that ...)
    as written. Nothing interprets a marker; it is kept as evidence.

Lexical lists below are closed grammatical classes (negators, tense auxiliaries), not content.
"""

from collections import defaultdict

CORE = {"nsubj": "subj", "csubj": "subj", "nsubj:pass": "obj", "csubj:pass": "obj", "obl:agent": "subj",
        "obj": "obj", "iobj": "iobj"}
NEGATORS = {"not", "n't", "never", "no", "nor", "neither", "none", "nothing", "nobody", "naught", "nought"}
TENSE_AUX = {"be", "have", "do"}
CLAUSE_LINKS = ("advcl", "ccomp", "xcomp", "parataxis", "acl", "acl:relcl", "conj")
NOMINAL = {"NOUN", "PROPN", "PRON", "NUM", "X", "SYM", "ADJ", "DET"}
CONNECTIVE_RELS = {"cc", "advmod", "mark", "discourse"}


def features(feats):
    """The UD feature string as a dict."""
    return dict(f.split("=", 1) for f in (feats or "").split("|") if "=" in f)


def _base(deprel):
    return deprel.split(":")[0]


def _negates(word):
    return word["lemma"].lower() in NEGATORS or features(word.get("feats")).get("Polarity") == "Neg"


def sentence_events(words, chain_at=None):
    """Events of one parsed sentence, in word order. chain_at(start, end) returns the chain
    whose mention contains a character range, or None."""
    by_id = {w["id"]: w for w in words}
    children = defaultdict(list)
    for w in words:
        children[w["head"]].append(w)
    predicates = [w for w in words if w["upos"] == "VERB"
                  or (w["upos"] != "AUX" and any(c["deprel"] == "cop" for c in children[w["id"]]))]
    index = {w["id"]: n for n, w in enumerate(predicates)}

    def argument(word, role, inherited=False):
        return {"role": role, "lemma": word["lemma"], "text": word["text"], "start": word["start"],
                "end": word["end"], "chain": chain_at(word["start"], word["end"]) if chain_at else None,
                "inherited": inherited}

    def with_conjuncts(word):
        return [word] + [c for c in children[word["id"]] if c["deprel"] == "conj" and c["upos"] in NOMINAL]

    events = []
    for p in predicates:
        kids = children[p["id"]]
        args = []
        for c in kids:
            role = CORE.get(c["deprel"])
            if role is None and _base(c["deprel"]) == "obl":
                case = sorted((k for k in children[c["id"]] if k["deprel"] == "case"), key=lambda k: k["id"])
                role = "obl:" + "_".join(k["lemma"].lower() for k in case) if case else "obl"
            if role:
                args += [argument(w, role) for w in with_conjuncts(c)]
        aux = [c for c in kids if _base(c["deprel"]) == "aux"]
        own = features(p.get("feats"))
        tense = own.get("Tense") or next((features(a.get("feats")).get("Tense") for a in aux
                                          if features(a.get("feats")).get("Tense")), None)
        objects = [c for c in kids if c["deprel"] == "obj"]
        negative = any(_negates(c) for c in kids if _base(c["deprel"]) in ("advmod", "det", "cc", "neg")) or any(
            _negates(d) for o in objects for d in children[o["id"]] if d["deprel"] == "det")
        lead = None
        if p["head"] == 0:
            first = min(words, key=lambda w: w["id"])
            if first["head"] == p["id"] and first["deprel"] in CONNECTIVE_RELS:
                lead = first["lemma"].lower()
        links = []
        if p["head"] in index and p["deprel"] in CLAUSE_LINKS:
            marks = sorted((c for c in kids if c["deprel"] in ("mark", "cc")), key=lambda c: c["id"])
            links.append({"rel": p["deprel"], "to": index[p["head"]], "mark": [m["lemma"].lower() for m in marks]})
        events.append({
            "lemma": p["lemma"].lower(), "text": p["text"], "start": p["start"], "end": p["end"],
            "features": {
                "polarity": "negative" if negative else "positive",
                "voice": "passive" if any(c["deprel"] in ("nsubj:pass", "csubj:pass", "aux:pass") for c in kids)
                else "active",
                "tense": tense, "mood": own.get("Mood"), "verb_form": own.get("VerbForm"),
                "modal": [a["lemma"].lower() for a in sorted(aux, key=lambda a: a["id"])
                          if a["lemma"].lower() not in TENSE_AUX],
                "copula": p["upos"] != "VERB", "lead": lead},
            "args": args, "links": links, "_word": p["id"], "_head": p["head"], "_deprel": p["deprel"]})
    # A conjoined or controlled predicate without a subject takes its governor's subject; for
    # control (xcomp) the governor's object when it has one. Governors come first in this order.
    for e in sorted(events, key=lambda e: _depth(e["_word"], by_id)):
        if e["_deprel"] not in ("conj", "xcomp") or e["_head"] not in index:
            continue
        if any(a["role"] == "subj" for a in e["args"]):
            continue
        head = events[index[e["_head"]]]
        source = "obj" if e["_deprel"] == "xcomp" and any(a["role"] == "obj" for a in head["args"]) else "subj"
        e["args"] = [{**a, "role": "subj", "inherited": True} for a in head["args"] if a["role"] == source] + e["args"]
    for e in events:
        for key in ("_word", "_head", "_deprel"):
            e.pop(key)
    return events


def _depth(word_id, by_id):
    depth = 0
    while word_id in by_id and by_id[word_id]["head"]:
        word_id, depth = by_id[word_id]["head"], depth + 1
    return depth


def extract(sentences, chain_at=None):
    """Events of a parsed text in order; links index this list."""
    out = []
    for words in sentences:
        found = sentence_events(words, chain_at)
        base = len(out)
        for e in found:
            e["links"] = [{**link, "to": link["to"] + base} for link in e["links"]]
        out += found
    return out


def is_epithet_verb(event):
    """True when a predicate looks like a Title-Cased verb embedded inside a mythic epithet
    (e.g. 'Borne' in 'She Who Has Borne Children' or 'Begotten' in 'He Who Has Begotten Sons')."""
    txt = event.get("text") or ""
    if not txt or not txt[0].isupper():
        return False
    # Sentence-initial capitalized verbs are normal imperatives/starts; embedded title-case verbs
    # have a non-zero offset and a Title-Cased subject or object like 'She Who Has Borne Children'.
    if event.get("start", 0) == 0:
        return False
    return event["features"].get("verb_form") == "Part" or any(
        a.get("text", "")[:1].isupper() and a["role"] in ("subj", "obj") for a in event.get("args", ())
    )


def actions(events):
    """Non-copula verbal action events, filtering out Title-Cased verbs inside mythic epithets."""
    return [e for e in events if not e["features"].get("copula") and not is_epithet_verb(e)]


def states(events):
    """Descriptive copular state predicates (e.g. 'Noah was righteous', 'the earth was corrupt')."""
    return [e for e in events if e["features"].get("copula")]


def slots(event, roles):
    """(chain, (lemma, role)) for each argument in `roles` linked to a participant chain: the
    protagonist slots narrative chains count."""
    return [(a["chain"], (event["lemma"], a["role"])) for a in event["args"]
            if a["role"] in roles and a["chain"] is not None]


def render(events, labels, anonymize=False):
    """The events as text, one line each: subject, predicate lemma, then the other arguments by
    role, negation and modals as the text marks them. Participants appear by label (labels:
    chain -> label) or, anonymized, as role tokens P1, P2 ... in order of first appearance;
    arguments without a chain keep their own lemma."""
    tokens = {}

    def name(a):
        if a["chain"] is None:
            return a["lemma"]
        if anonymize:
            return tokens.setdefault(a["chain"], f"P{len(tokens) + 1}")
        return labels.get(a["chain"], a["lemma"])

    lines = []
    for e in events:
        f = e["features"]
        subject = [name(a) for a in e["args"] if a["role"] == "subj"]
        rest = [f"{a['role'].split(':', 1)[-1] if ':' in a['role'] else ''} {name(a)}".strip()
                for a in e["args"] if a["role"] != "subj"]
        verb = " ".join(f.get("modal") or []) + (" not " if f["polarity"] == "negative" else " ") + e["lemma"]
        lines.append(" ".join(x for x in (" and ".join(subject), verb.strip(), *rest) if x))
    return "\n".join(lines)


def marks(events):
    """(unit, mark) discourse continuity marks per unit: tense and mood of its events, the
    speaker and addressee chains of reporting events (an event that governs a ccomp or
    parataxis clause), and the connective that opens a sentence. Marks are the text's own
    morphology, chains and words, prefixed by kind."""
    reporting = {link["to"] for e in events for link in e["links"] if link["rel"] in ("ccomp", "parataxis")}
    out = set()
    for e in events:
        f = e["features"]
        if f.get("tense"):
            out.add((e["unit"], f"tense:{f['tense']}"))
        if f.get("mood"):
            out.add((e["unit"], f"mood:{f['mood']}"))
        if f.get("lead"):
            out.add((e["unit"], f"lead:{f['lead']}"))
        if e["id"] in reporting:
            for a in e["args"]:
                if a["chain"] is not None and a["role"] == "subj":
                    out.add((e["unit"], f"speaker:{a['chain']}"))
                elif a["chain"] is not None and a["role"] in ("iobj", "obl:to"):
                    out.add((e["unit"], f"addressee:{a['chain']}"))
    return sorted(out)
