"""Within-tradition discrete actor discovery and structured span comparison.

Builds persistent discrete actors across blocks and editions of one tradition from local Stanza
parses—using syntactic proper-noun heads and appositions rather than brittle substring matching—and
extracts structured actor/action/mechanism/state profiles for comparing two aligned passages beyond
raw cosine similarity.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from . import discourse
from . import events as evmod

_HONORIFICS = frozenset({
    "lord", "king", "prince", "queen", "saint", "st", "st.", "master", "rabbi",
    "reverend", "venerable", "god", "goddess", "prophet", "great", "holy", "blessed",
    "mount", "mt", "mt.", "sir", "father", "mother", "elder", "monk", "bhikkhu",
})


def canonical_name(name: str) -> str:
    """Normalize a proper-noun head phrase (lowercase, collapsed spaces, stripped possessives)."""
    s = re.sub(r"['’]s\b", "", name.strip().lower())
    return re.sub(r"\s+", " ", s).strip(" ,.;:!?\"'“”‘’()")


def core_name(name: str) -> str:
    """Strip leading honorifics when a proper name remains (e.g. 'prince ea' -> 'ea')."""
    toks = canonical_name(name).split()
    while len(toks) > 1 and toks[0] in _HONORIFICS:
        toks = toks[1:]
    return " ".join(toks)


_CONCEPT_STOP = frozenset({
    "man", "men", "woman", "people", "person", "thing", "things", "time", "times", "day", "days",
    "year", "years", "month", "way", "ways", "place", "part", "side", "end", "hand", "face",
    "word", "words", "name", "names", "son", "sons", "daughter", "father", "mother", "brother",
    "one", "other", "same", "such", "own", "many", "much", "more", "most", "great", "good",
    "little", "long", "old", "new", "whole", "first", "second", "third", "fourth", "fifth",
    "sixth", "seventh", "last", "next", "certain", "like", "kind", "sort", "manner", "number",
    "rest", "line", "page", "verse", "chapter", "book", "account", "say", "said", "make", "made",
})


def extract_concepts(sentences: list[list[dict[str, Any]]]) -> list[tuple[str, int]]:
    """Extract salient nominal and adjectival concept lemmas from UD parses."""
    counts: Counter[str] = Counter()
    for words in sentences:
        for w in words:
            if w.get("upos") not in ("NOUN", "ADJ"):
                continue
            lemma = (w.get("lemma") or w.get("text") or "").lower().strip()
            if len(lemma) < 3 or not lemma.isalpha() or lemma in _CONCEPT_STOP:
                continue
            counts[lemma] += 1
    return counts.most_common(20)


def _subtree_text(root_id: int, by_id: dict[int, dict[str, Any]], children: dict[int, list[dict[str, Any]]]) -> str:
    stack, ids = [root_id], set()
    while stack:
        cur = stack.pop()
        if cur in ids:
            continue
        ids.add(cur)
        for c in children[cur]:
            if c["deprel"] not in ("appos", "punct", "acl", "acl:relcl"):
                stack.append(c["id"])
    return " ".join(by_id[i]["text"] for i in sorted(ids))


def extract_appositions(sentences: list[list[dict[str, Any]]]) -> list[tuple[str, str]]:
    """Extract (head_phrase, appositive_phrase) pairs from UD 'appos' dependencies."""
    out: list[tuple[str, str]] = []
    for words in sentences:
        by_id = {w["id"]: w for w in words}
        children = defaultdict(list)
        for w in words:
            children[w["head"]].append(w)

        for w in words:
            if w["deprel"] == "appos" and w["head"] in by_id:
                gov = by_id[w["head"]]
                if gov["upos"] in ("PROPN", "NOUN") and w["upos"] in ("PROPN", "NOUN"):
                    left = _subtree_text(gov["id"], by_id, children)
                    right = _subtree_text(w["id"], by_id, children)
                    if left and right and left.lower() != right.lower() and len(right.split()) <= 6:
                        out.append((left, right))
    return out


def build_actors(editions_parsed: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[tuple[str, int], int]]:
    """Resolve local chains across one or more editions of a tradition into discrete actors.

    Each item in `editions_parsed` has:
      edition_id: str
      chains: list[dict]   (output of entities.read)
      mentions: list[tuple] (unit, start, stop, cid, text, kind)
      events: list[dict]   (output of entities.read)
      appositions: optional list[(head_phrase, appositive_phrase)]

    Returns (actors, chain_to_actor) where chain_to_actor maps (edition_id, local_cid) -> actor_id.
    """
    nodes: list[dict[str, Any]] = []
    for ed in editions_parsed:
        ed_id = ed["edition_id"]
        mentions_by_cid = defaultdict(list)
        for m in ed["mentions"]:
            mentions_by_cid[m[3]].append(m)
        for ch in ed["chains"]:
            cid = ch["id"]
            ev = ch.get("evidence") or {}
            # Link across editions using only the chain's primary label name (avoiding snowball
            # merges from stray secondary names inside a noisy local coreference cluster).
            primary = canonical_name(ch["label"])
            raw_names = [canonical_name(n) for n in ev.get("names", []) if canonical_name(n)]
            link_names = {primary} if primary in raw_names else ({raw_names[0]} if len(raw_names) == 1 else set())
            cores = {core_name(n) for n in link_names if core_name(n)}
            nodes.append({
                "edition_id": ed_id,
                "local_cid": cid,
                "label": ch["label"],
                "type": ch.get("type"),
                "names": link_names,
                "all_names": set(raw_names),
                "cores": cores,
                "mentions": mentions_by_cid[cid],
            })

    parent = list(range(len(nodes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Link across editions/chains ONLY by exact canonical proper head or unambiguous core name.
    by_exact: dict[str, int] = {}
    by_core: dict[str, list[int]] = defaultdict(list)
    for i, node in enumerate(nodes):
        for n in node["names"]:
            if n in by_exact:
                union(i, by_exact[n])
            else:
                by_exact[n] = i
        for c in node["cores"]:
            by_core[c].append(i)

    # Core-name linking (e.g. "prince ea" <-> "ea", "reverend kālāma" <-> "kālāma") only when the
    # core name is not a bare honorific and maps to <= 3 distinct surface forms.
    for core, idxs in by_core.items():
        if core in _HONORIFICS or len(core) < 2 or len(idxs) < 2:
            continue
        distinct_full = {n for i in idxs for n in nodes[i]["names"] if core in n}
        if len(distinct_full) <= 3:
            for i in idxs[1:]:
                union(idxs[0], i)

    groups = defaultdict(list)
    for i in range(len(nodes)):
        groups[find(i)].append(i)

    # Collect appositions across editions for epithet attachment
    appos_by_key: dict[str, Counter[str]] = defaultdict(Counter)
    for ed in editions_parsed:
        for left, right in ed.get("appositions") or []:
            lk = core_name(left)
            if lk:
                appos_by_key[lk][right] += 1

    # Assign actor IDs sorted by total mention count descending
    ordered = sorted(groups.values(), key=lambda g: -sum(len(nodes[i]["mentions"]) for i in g))
    chain_to_actor: dict[tuple[str, int], int] = {}
    actors: list[dict[str, Any]] = []

    for aid, idxs in enumerate(ordered, 1):
        mention_texts: Counter[str] = Counter()
        names: set[str] = set()
        types: Counter[str] = Counter()
        editions_seen: set[str] = set()
        epithets: Counter[str] = Counter()
        total_mentions = 0
        for i in idxs:
            nd = nodes[i]
            chain_to_actor[(nd["edition_id"], nd["local_cid"])] = aid
            editions_seen.add(nd["edition_id"])
            names.update(nd["names"])
            if nd["type"]:
                types[nd["type"]] += 1
            for m in nd["mentions"]:
                mention_texts[m[4]] += 1
                total_mentions += 1
            for c in nd["cores"]:
                epithets.update(appos_by_key.get(c, ()))

        # Pick canonical display label: prefer most frequent proper name, else most frequent non-pronoun mention
        pronouns = {"i", "me", "my", "he", "him", "his", "she", "her", "it", "its", "they", "them", "their", "you", "your", "we", "us", "our", "thou", "thee", "thy"}
        proper_counts = Counter({m: c for m, c in mention_texts.items() if canonical_name(m) in names or core_name(m) in {core_name(x) for x in names}})
        non_pron = Counter({m: c for m, c in mention_texts.items() if m.lower() not in pronouns})
        if proper_counts:
            label = proper_counts.most_common(1)[0][0]
        elif non_pron:
            label = non_pron.most_common(1)[0][0]
        else:
            label = mention_texts.most_common(1)[0][0] if mention_texts else nodes[idxs[0]]["label"]

        actors.append({
            "actor_id": aid,
            "label": label,
            "type": types.most_common(1)[0][0] if types else None,
            "mentions": total_mentions,
            "editions": sorted(editions_seen),
            "names": sorted(names),
            "epithets": [e for e, _ in epithets.most_common(6)],
            "agent_verbs": Counter(),
            "patient_verbs": Counter(),
            "states": Counter(),
        })

    # Attach actions and states to actors from events
    actor_by_id = {a["actor_id"]: a for a in actors}
    for ed in editions_parsed:
        ed_id = ed["edition_id"]
        for e in evmod.actions(ed["events"]):
            for arg in e["args"]:
                if arg["chain"] is None:
                    continue
                aid = chain_to_actor.get((ed_id, arg["chain"]))
                if aid is None:
                    continue
                if arg["role"] == "subj":
                    actor_by_id[aid]["agent_verbs"][e["lemma"]] += 1
                elif arg["role"] in ("obj", "iobj"):
                    actor_by_id[aid]["patient_verbs"][e["lemma"]] += 1
        for e in evmod.states(ed["events"]):
            for arg in e["args"]:
                if arg["chain"] is None or arg["role"] != "subj":
                    continue
                aid = chain_to_actor.get((ed_id, arg["chain"]))
                if aid is not None:
                    actor_by_id[aid]["states"][e["lemma"]] += 1

    # Convert Counters to clean sorted lists for serialization/inspection
    for a in actors:
        a["agent_verbs"] = a["agent_verbs"].most_common(10)
        a["patient_verbs"] = a["patient_verbs"].most_common(10)
        a["states"] = a["states"].most_common(8)

    return actors, chain_to_actor


def span_signature(label: str, units: list[dict[str, Any]], parsed: dict[str, Any]) -> dict[str, Any]:
    """Build a structured feature signature for one cleaned, parsed span."""
    actors, c2a = build_actors([parsed])
    actor_lbl = {a["actor_id"]: a["label"] for a in actors}
    acts = evmod.actions(parsed["events"])
    sts = evmod.states(parsed["events"])

    # Discourse profile over the span
    sp = discourse.profile_spans(units, window=len(units), stride=max(1, len(units)))
    mode = sp[0]["mode"] if sp else "empty"
    d_feats = sp[0]["features"] if sp else {}

    verb_counts = Counter(e["lemma"] for e in acts)
    state_counts = Counter(e["lemma"] for e in sts)

    # Extract concrete mechanisms: (verb, obl:<prep>, target_lemma_or_actor)
    mechanisms: Counter[tuple[str, str, str]] = Counter()
    ed_id = parsed["edition_id"]
    for e in acts:
        for arg in e["args"]:
            if arg["role"].startswith("obl:"):
                prep = arg["role"].split(":", 1)[1]
                target = actor_lbl[c2a[(ed_id, arg["chain"])]] if (arg["chain"] and (ed_id, arg["chain"]) in c2a) else arg["lemma"]
                mechanisms[(e["lemma"], prep, target)] += 1

    top_actors = [
        {
            "label": a["label"],
            "mentions": a["mentions"],
            "epithets": a["epithets"][:3],
            "does": [v for v, _ in a["agent_verbs"][:5]],
            "undergoes": [v for v, _ in a["patient_verbs"][:4]],
            "states": [s for s, _ in a["states"][:4]],
        }
        for a in actors[:8]
        if a["mentions"] >= 2
    ]

    top_concepts = list(parsed.get("concepts") or [])[:15]

    return {
        "label": label,
        "discourse_mode": mode,
        "discourse_features": d_feats,
        "action_count": len(acts),
        "state_count": len(sts),
        "top_actors": top_actors,
        "top_verbs": verb_counts.most_common(12),
        "top_states": state_counts.most_common(8),
        "top_concepts": top_concepts,
        "top_mechanisms": [f"{v} {p} {t}" for (v, p, t), _ in mechanisms.most_common(10)],
    }


def compare_structured(left_sig: dict[str, Any], right_sig: dict[str, Any]) -> dict[str, Any]:
    """Compare two structured span signatures to surface shared actions, concepts, and divergences."""
    lv = {v for v, _ in left_sig["top_verbs"]}
    rv = {v for v, _ in right_sig["top_verbs"]}
    ls = {s for s, _ in left_sig["top_states"]}
    rs = {s for s, _ in right_sig["top_states"]}
    lc = {c for c, _ in left_sig.get("top_concepts", ())}
    rc = {c for c, _ in right_sig.get("top_concepts", ())}
    return {
        "left": left_sig["label"],
        "right": right_sig["label"],
        "discourse_modes": (left_sig["discourse_mode"], right_sig["discourse_mode"]),
        "shared_action_verbs": sorted(lv & rv),
        "left_only_verbs": sorted(lv - rv),
        "right_only_verbs": sorted(rv - lv),
        "shared_concepts": sorted(lc & rc),
        "left_only_concepts": sorted(lc - rc),
        "right_only_concepts": sorted(rc - lc),
        "shared_states": sorted(ls & rs),
        "left_states": [s for s, _ in left_sig["top_states"][:6]],
        "right_states": [s for s, _ in right_sig["top_states"][:6]],
        "left_actors": left_sig["top_actors"],
        "right_actors": right_sig["top_actors"],
        "left_mechanisms": left_sig["top_mechanisms"],
        "right_mechanisms": right_sig["top_mechanisms"],
    }
