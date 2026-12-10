"""Three-lens cross-tradition discovery, multi-tradition archetype clustering, and tradition maps.

Empirically validated in R2 (docs/design/research.md) over 11 DEVELOPMENT traditions:
  Lens 1 — Theme & Moral Lesson:
    * Implicit narrative morals via Moral-Instruction Qwen3-8B (`score_moral_vectors`)
    * Explicit ethical prescriptions & contrasts via UD normative frames (`score_ethical_frames`)
  Lens 2 — Plot & Event Sequence:
    * Beat-by-beat ordered local alignment against shuffled null (`score_ordered_plot`)
    * Symbolic action-class & causal/conditional graph with single-verb dominance cap (`score_action_causal`)
  Lens 3 — Concrete Motif Cluster:
    * Multi-object physical motif clusters requiring >=3 distinct non-generic objects (`score_concrete_motifs`)

Beyond pairwise matches:
  * `cluster_archetypes_nmf`: Symmetric NMF on cross-tradition-only affinity matrices (dense lenses)
    to uncover fundamental multi-tradition components (>=3 independent traditions) while eliminating
    single-pair surface traps.
  * `cluster_graph_cores`: Cross-tradition-only mutual-kNN + deterministic weighted Louvain +
    2-core pruning (sparse symbolic lenses).
  * `build_tradition_map`: Tradition-by-archetype structural profiles per lens, hierarchical
    tradition groupings, and cross-lens divergences.

All analysis here is 100% algorithmic and zero-LLM; any human-readable cluster title assigned later
for UI presentation is strictly post-processing display-only and never fed back into this module.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from . import actors, dossier
from . import align as alignmod
from . import events as evmod

MORAL_INSTRUCTION = (
    "Represent the moral lesson, ethical principle, hubris or virtue dynamic, "
    "or cautionary warning of this passage, ignoring specific characters, places, and physical objects."
)

CAUSAL_MARKS = frozenset({"because", "therefore", "for", "since", "so", "lest", "wherefore", "thus", "hence"})
CONDITIONAL_MARKS = frozenset({"if", "unless", "whenever", "wherever", "whoever", "whosoever", "whatsoever"})
CONTRAST_MARKS = frozenset({
    "but", "yet", "though", "although", "whereas", "while", "rather", "instead", "nevertheless", "however",
})
DEONTIC_MODALS = frozenset({"shall", "must", "ought", "should"})
EVALUATIVE_LEMMAS = frozenset({
    "righteous", "wicked", "wise", "foolish", "pure", "impure", "clean", "unclean", "harmless",
    "innocent", "guilty", "proud", "humble", "meek", "blessed", "cursed", "good", "evil", "bad",
    "true", "false", "free", "bound", "happy", "unhappy", "peaceful", "wrathful", "angry",
    "holy", "sinful", "just", "unjust", "merciful", "cruel", "greedy", "generous", "patient",
    "gentle", "fierce", "faithful", "unfaithful", "honest", "deceitful", "noble", "base",
    "virtuous", "vicious", "calm", "tranquil", "mindful", "heedless", "diligent", "lazy",
    "selfish", "compassionate", "jealous", "arrogant", "modest", "obedient", "rebellious",
})

CONVERSATIONAL_IMPERATIVES = frozenset({
    "say", "tell", "speak", "ask", "answer", "call", "hear", "listen", "see", "look",
    "behold", "watch", "come", "go", "sit", "stand", "stay", "arise", "rise", "get",
    "let", "wait", "turn", "bring", "take", "send", "enter", "depart", "follow", "leave",
})
PRONOUN_OBJS = frozenset({
    "you", "ye", "thee", "thou", "me", "him", "her", "us", "them", "they", "it",
    "this", "that", "one", "who", "whom", "what", "which", "there", "here", "all",
    "nothing", "something",
})
GENERIC_OBJECTS = frozenset({
    "world", "earth", "land", "place", "way", "thing", "day", "time", "year",
    "life", "name", "hand", "eye", "head", "mouth", "word",
})
TRIVIAL_VERBS = frozenset({
    "say", "be", "do", "have", "come", "go", "make", "give", "take", "see", "know", "tell", "hear", "call",
})
QUANTITY_NER = frozenset({"DATE", "TIME", "CARDINAL", "ORDINAL", "QUANTITY", "PERCENT", "MONEY"})

# Corpus-independent Levin/FrameNet-style coarse semantic action classes.
ACTION_CLASSES: dict[str, str] = {}
for _cls, _verbs in {
    "CREATE_BUILD": (
        "make", "build", "create", "form", "fashion", "craft", "smithy", "shape", "found",
        "establish", "plant", "beget", "bear", "produce", "generate", "construct", "erect", "weave",
    ),
    "DESTROY_HARM": (
        "destroy", "kill", "slay", "smite", "strike", "break", "burn", "consume", "devour",
        "ruin", "perish", "die", "wound", "hurt", "harm", "crush", "cut", "tear", "drown",
        "overthrow", "punish", "afflict", "suffer",
    ),
    "DISPERSE_MOVE": (
        "go", "come", "walk", "run", "flee", "scatter", "disperse", "drive", "cast", "throw",
        "send", "lead", "follow", "enter", "depart", "leave", "return", "descend", "ascend",
        "rise", "fall", "cross", "wander", "bring", "carry",
    ),
    "SPEAK_DIRECT": (
        "say", "speak", "tell", "answer", "ask", "call", "cry", "shout", "command", "order",
        "bid", "charge", "forbid", "warn", "teach", "preach", "declare", "proclaim", "curse",
        "bless", "swear", "promise", "counsel", "advise", "praise", "blame", "reprove",
        "confess", "pray", "sing",
    ),
    "PERCEIVE_KNOW": (
        "see", "look", "behold", "watch", "hear", "listen", "know", "understand", "learn",
        "remember", "forget", "think", "consider", "believe", "doubt", "recognize", "discover",
        "find", "seek", "search", "judge", "discern", "measure", "weigh",
    ),
    "GIVE_TAKE": (
        "give", "grant", "bestow", "offer", "present", "receive", "take", "seize", "grab",
        "hold", "keep", "steal", "rob", "buy", "sell", "pay", "owe", "share", "divide",
        "possess", "own", "lose", "gain", "win", "conquer",
    ),
    "REFRAIN_CONTROL": (
        "refrain", "abstain", "cease", "stop", "restrain", "control", "guard", "protect",
        "save", "deliver", "spare", "forgive", "endure", "bear", "abandon", "renounce",
        "forsake", "reject", "avoid", "shun", "yield", "submit", "obey", "serve",
    ),
    "WORSHIP_RITUAL": (
        "worship", "sacrifice", "anoint", "purify", "cleanse", "wash", "bathe", "fast",
        "bow", "kneel", "honor", "revere", "venerate", "hallow", "consecrate", "meditate",
    ),
    "FEEL_DESIRE": (
        "love", "hate", "fear", "dread", "rejoice", "weep", "mourn", "laugh", "desire",
        "covet", "lust", "crave", "wish", "hope", "trust", "envy", "pity", "grieve",
        "anger", "please", "delight", "tremble",
    ),
    "EAT_GROW": (
        "eat", "drink", "feed", "feast", "hunger", "thirst", "grow", "wax", "flourish",
        "wither", "bloom", "ripen", "sow", "reap", "harvest", "sleep", "wake", "live", "breathe",
    ),
}.items():
    for _v in _verbs:
        ACTION_CLASSES[_v] = _cls


def valid_cross_tradition_pair(
    a: dict[str, Any],
    b: dict[str, Any],
    *,
    exclude_abrahamic_internal: bool = True,
) -> bool:
    """True when two stories belong to distinct independent traditions."""
    ta, tb = a["tradition"], b["tradition"]
    if ta == tb:
        return False
    return not (exclude_abrahamic_internal and ta in dossier.ABRAHAMIC and tb in dossier.ABRAHAMIC)


# ---------------------------------------------------------------------------
# Fast UD+NER story feature extraction (no neural coreference required)
# ---------------------------------------------------------------------------

def extract_normative_frames(
    sentences: list[list[dict[str, Any]]],
    evs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Extract grammatical moral/normative frames from UD sentences and extracted events."""
    deontic: list[dict[str, Any]] = []
    causal: list[dict[str, Any]] = []
    conditional: list[dict[str, Any]] = []
    contrastive: list[dict[str, Any]] = []
    evaluative: list[dict[str, Any]] = []
    ev_by_idx = {i: e for i, e in enumerate(evs)}

    for e in evs:
        feats = e["features"]
        lemma = e["lemma"].lower()
        pol = feats.get("polarity", "positive")
        modals = {m.lower() for m in (feats.get("modal") or [])}
        mood = feats.get("mood")
        obj_lemmas = [
            a["lemma"].lower()
            for a in e["args"]
            if a["role"] in ("obj", "iobj", "xcomp", "ccomp") or a["role"].startswith("obl:")
        ]
        subj_lemmas = [a["lemma"].lower() for a in e["args"] if a["role"] == "subj"]

        if not feats.get("copula") and (mood == "Imp" or bool(modals & DEONTIC_MODALS)):
            deontic.append({
                "kind": "forbid" if pol == "negative" else "command",
                "verb": lemma,
                "action_class": ACTION_CLASSES.get(lemma, lemma),
                "objs": obj_lemmas[:3],
            })

        if feats.get("copula") and lemma in EVALUATIVE_LEMMAS:
            evaluative.append({"polarity": pol, "quality": lemma, "subjs": subj_lemmas[:2]})

        for link in e.get("links") or []:
            marks = {m.lower() for m in (link.get("mark") or [])}
            tgt = ev_by_idx.get(link.get("to"))
            if not tgt:
                continue
            t_lemma = tgt["lemma"].lower()
            t_pol = tgt["features"].get("polarity", "positive")
            pair = {
                "head_verb": t_lemma,
                "head_class": ACTION_CLASSES.get(t_lemma, t_lemma),
                "head_pol": t_pol,
                "dep_verb": lemma,
                "dep_class": ACTION_CLASSES.get(lemma, lemma),
                "dep_pol": pol,
                "marks": sorted(marks),
            }
            if marks & CAUSAL_MARKS:
                causal.append(pair)
            if marks & CONDITIONAL_MARKS:
                conditional.append(pair)
            if (marks & CONTRAST_MARKS) or (link.get("rel") == "conj" and pol != t_pol):
                contrastive.append(pair)

    eval_words: Counter[str] = Counter()
    for words in sentences:
        by_id = {w["id"]: w for w in words}
        for w in words:
            lm = (w.get("lemma") or w["text"]).lower()
            if lm in EVALUATIVE_LEMMAS and w["upos"] in ("ADJ", "NOUN"):
                eval_words[lm] += 1
            if lm in ("whoever", "whosoever"):
                head = by_id.get(w["head"])
                if head:
                    hl = (head.get("lemma") or head["text"]).lower()
                    conditional.append({
                        "head_verb": hl,
                        "head_class": ACTION_CLASSES.get(hl, hl),
                        "head_pol": "positive",
                        "dep_verb": lm,
                        "dep_class": "UNIVERSAL_AGENT",
                        "dep_pol": "positive",
                        "marks": [lm],
                    })
            if w["deprel"] == "cc" and lm in ("but", "yet") and w["head"] in by_id:
                head = by_id[w["head"]]
                gov = by_id.get(head["head"])
                if gov and head["upos"] in ("VERB", "ADJ", "NOUN") and gov["upos"] in ("VERB", "ADJ", "NOUN"):
                    gl = (gov.get("lemma") or gov["text"]).lower()
                    hl = (head.get("lemma") or head["text"]).lower()
                    contrastive.append({
                        "head_verb": gl,
                        "head_class": ACTION_CLASSES.get(gl, gl),
                        "head_pol": "positive",
                        "dep_verb": hl,
                        "dep_class": ACTION_CLASSES.get(hl, hl),
                        "dep_pol": "positive",
                        "marks": [lm],
                    })

    return {
        "deontic": deontic,
        "causal": causal,
        "conditional": conditional,
        "contrastive": contrastive,
        "evaluative": evaluative,
        "eval_lexicon": eval_words.most_common(12),
    }


def extract_story_features(
    sentences: list[list[dict[str, Any]]],
    doc_ents: list[tuple[int, int, str]] = (),
) -> dict[str, Any]:
    """Extract structured 3-lens features from one story's UD sentences and NER spans."""
    ent_type_by_span = {(a, b): t for a, b, t in doc_ents if t not in QUANTITY_NER}
    head_to_cid: dict[str, int] = {}
    cid_meta: dict[int, dict[str, Any]] = {}
    span_to_cid: list[tuple[int, int, int]] = []

    for words in sentences:
        for w in words:
            if w["upos"] not in ("PROPN", "NOUN") or w["deprel"] in ("compound", "flat", "fixed"):
                continue
            ner_t = next((t for (a, b), t in ent_type_by_span.items() if a <= w["start"] and w["end"] <= b), None)
            lemma = (w.get("lemma") or w["text"]).lower()
            if w["upos"] == "PROPN":
                parts = [
                    x["text"]
                    for x in words
                    if x["id"] == w["id"]
                    or (x["head"] == w["id"] and x["upos"] == "PROPN" and x["deprel"] in ("flat", "compound", "fixed"))
                ]
                label = " ".join(parts)
                key = actors.core_name(label) or lemma
                if not key or key in actors._PRONOUNS:
                    continue
            else:
                label = lemma
                key = f"n:{lemma}"
            cat = actors._classify_entity(label, ner_t, w["upos"], [lemma], 1, {key} if w["upos"] == "PROPN" else set())
            if cat in ("pronoun", "abstract_or_part"):
                continue
            if key not in head_to_cid:
                cid = len(head_to_cid) + 1
                head_to_cid[key] = cid
                cid_meta[cid] = {"id": cid, "label": label, "lemma": lemma, "category": cat, "ner": ner_t, "count": 0}
            cid = head_to_cid[key]
            cid_meta[cid]["count"] += 1
            span_to_cid.append((w["start"], w["end"], cid))

    def _chain_at(start: int, stop: int) -> int | None:
        hits = [(b - a, cid) for a, b, cid in span_to_cid if a <= start and stop <= b]
        return min(hits)[1] if hits else None

    raw_evs = evmod.extract(sentences, _chain_at)
    action_evs = evmod.actions(raw_evs)
    normative = extract_normative_frames(sentences, raw_evs)
    concepts = actors.extract_concepts(sentences)

    obj_actions: Counter[str] = Counter()
    action_seq: list[dict[str, Any]] = []
    for idx_e, e in enumerate(action_evs):
        v = e["lemma"].lower()
        vcls = ACTION_CLASSES.get(v, v)
        arg_cats = []
        for a in e["args"]:
            cid = a["chain"]
            if cid and cid in cid_meta:
                meta = cid_meta[cid]
                arg_cats.append((a["role"], cid, meta["category"], meta["lemma"]))
                if meta["category"] == "place_or_object":
                    obj_actions[f"{meta['lemma']}:{vcls}"] += 1
        action_seq.append({
            "id": idx_e,
            "lemma": v,
            "cls": vcls,
            "pol": e["features"].get("polarity", "positive"),
            "args": [{"role": r, "chain": c, "cat": cat, "lemma": lm} for r, c, cat, lm in arg_cats],
            "links": e["links"],
        })

    agents = sorted(
        [m for m in cid_meta.values() if m["category"] == "agent" and m["count"] >= 2],
        key=lambda x: -x["count"],
    )[:12]
    places_objs = sorted(
        [m for m in cid_meta.values() if m["category"] == "place_or_object" and m["count"] >= 2],
        key=lambda x: -x["count"],
    )[:12]

    return {
        "agents": agents,
        "places_objects": places_objs,
        "concepts": concepts,
        "action_seq": action_seq,
        "normative": normative,
        "object_actions": obj_actions.most_common(25),
    }


# ---------------------------------------------------------------------------
# Sparse TF-IDF + CSLS helper
# ---------------------------------------------------------------------------

def _tfidf_csls_pairs(
    stories: list[dict[str, Any]],
    feature_bags: list[Counter[str]],
    *,
    min_features: int = 3,
    min_shared: int = 2,
    max_df_share: float = 0.35,
    max_single_feature_share: float | None = None,
    single_feature_prefix: str = "",
    exclude_abrahamic_internal: bool = True,
    max_per_trad_pair: int = 1,
    limit: int = 20,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], tuple[float, list[str]]]]:
    """Compute cross-tradition TF-IDF cosine + CSLS over sparse symbolic feature bags."""
    n = len(stories)
    df: Counter[str] = Counter()
    for bag in feature_bags:
        for k in bag:
            df[k] += 1
    idf = {k: math.log((n + 1) / (d + 1)) + 1.0 for k, d in df.items() if d >= 2 and d <= max_df_share * n}

    vecs: list[dict[str, float]] = []
    active: list[bool] = []
    for bag in feature_bags:
        v = {k: (1.0 + math.log(c)) * idf[k] for k, c in bag.items() if k in idf}
        norm = math.sqrt(sum(x * x for x in v.values()))
        if norm > 0 and len(v) >= min_features:
            vecs.append({k: x / norm for k, x in v.items()})
            active.append(True)
        else:
            vecs.append({})
            active.append(False)

    sim = np.zeros((n, n), dtype=np.float32)
    shared_map: dict[tuple[int, int], list[str]] = {}
    for i in range(n):
        if not active[i]:
            continue
        vi = vecs[i]
        for j in range(i + 1, n):
            if not active[j] or not valid_cross_tradition_pair(
                stories[i], stories[j], exclude_abrahamic_internal=exclude_abrahamic_internal
            ):
                continue
            vj = vecs[j]
            common = [k for k in vi if k in vj]
            if len(common) < min_shared:
                continue
            contribs = [(vi[k] * vj[k], k) for k in common]
            total = sum(c for c, _ in contribs)
            if total <= 0:
                continue
            # Single-verb dominance cap: prevent one repeated lexical verb from carrying the match.
            if max_single_feature_share is not None:
                pref_max = max((c for c, k in contribs if k.startswith(single_feature_prefix)), default=0.0)
                if pref_max / total > max_single_feature_share:
                    continue
            sim[i, j] = sim[j, i] = total
            contribs.sort(reverse=True)
            top_c = [k for _, k in contribs[:8]]
            shared_map[(i, j)] = shared_map[(j, i)] = top_c

    rk = np.zeros(n, dtype=np.float32)
    for i in range(n):
        row = sim[i]
        pos = row[row > 0]
        if len(pos):
            k_eff = min(10, len(pos))
            rk[i] = float(np.partition(pos, -k_eff)[-k_eff:].mean())

    scored_all: dict[tuple[int, int], tuple[float, list[str]]] = {}
    cand_list: list[tuple[float, float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] > 0:
                csls = float(2.0 * sim[i, j] - rk[i] - rk[j])
                scored_all[(i, j)] = scored_all[(j, i)] = (csls, shared_map[(i, j)])
                cand_list.append((csls, float(sim[i, j]), i, j))

    cand_list.sort(reverse=True)
    seen_tp: Counter[tuple[str, str]] = Counter()
    hits: list[dict[str, Any]] = []
    for csls, cos, i, j in cand_list:
        tp = tuple(sorted((stories[i]["tradition"], stories[j]["tradition"])))
        if seen_tp[tp] >= max_per_trad_pair:
            continue
        seen_tp[tp] += 1
        hits.append({
            "i": i,
            "j": j,
            "score": round(csls, 3),
            "cos": round(cos, 3),
            "evidence": shared_map[(i, j)],
        })
        if len(hits) >= limit:
            break
    return hits, scored_all


# ---------------------------------------------------------------------------
# Lens 1 — Theme & Moral Lesson (M8 implicit vector + M4b explicit symbolic)
# ---------------------------------------------------------------------------

def score_moral_vectors(
    stories: list[dict[str, Any]],
    vectors: np.ndarray | list[np.ndarray],
    *,
    min_csls: float = 0.25,
    k_csls: int = 10,
    exclude_abrahamic_internal: bool = True,
    max_per_trad_pair: int = 1,
    limit: int = 20,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], float]]:
    """Lens 1A (M8): Per-work centered Moral-Instruction Qwen3-8B vectors + cross-tradition CSLS."""
    V = np.stack(vectors).astype(np.float32) if not isinstance(vectors, np.ndarray) else vectors.astype(np.float32)
    by_work: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(stories):
        by_work[s["work_key"]].append(idx)
    C = np.zeros_like(V)
    for idxs in by_work.values():
        C[idxs] = dossier.center_rows(V[idxs])

    sim = C @ C.T
    n = len(stories)
    bad = np.ones((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if valid_cross_tradition_pair(stories[i], stories[j], exclude_abrahamic_internal=exclude_abrahamic_internal):
                bad[i, j] = False

    sim_m = np.where(bad, -1e9, sim)
    rk = np.zeros(n, dtype=np.float32)
    for i in range(n):
        valid_vals = sim_m[i][~bad[i]]
        if len(valid_vals):
            k_eff = min(k_csls, len(valid_vals))
            rk[i] = float(np.partition(valid_vals, -k_eff)[-k_eff:].mean())
    csls = 2.0 * sim - rk[:, None] - rk[None, :]
    csls[bad] = -1e9

    pair_scores: dict[tuple[int, int], float] = {}
    cand: list[tuple[float, float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if not bad[i, j]:
                val = float(csls[i, j])
                pair_scores[(i, j)] = pair_scores[(j, i)] = val
                if val >= min_csls:
                    cand.append((val, float(sim[i, j]), i, j))
    cand.sort(reverse=True)

    seen_tp: Counter[tuple[str, str]] = Counter()
    hits: list[dict[str, Any]] = []
    for val, cos, i, j in cand:
        tp = tuple(sorted((stories[i]["tradition"], stories[j]["tradition"])))
        if seen_tp[tp] >= max_per_trad_pair:
            continue
        seen_tp[tp] += 1
        hits.append({
            "lens": "moral_implicit",
            "i": i,
            "j": j,
            "score": round(val, 3),
            "cos": round(cos, 3),
            "evidence": [f"CSLS={val:.3f}", f"cos={cos:.3f}"],
        })
        if len(hits) >= limit:
            break
    return hits, pair_scores


def score_ethical_frames(
    stories: list[dict[str, Any]],
    *,
    min_eth_count: int = 5,
    min_features: int = 4,
    min_shared: int = 3,
    max_df_share: float = 0.35,
    exclude_abrahamic_internal: bool = True,
    max_per_trad_pair: int = 1,
    limit: int = 20,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], tuple[float, list[str]]]]:
    """Lens 1B (M4b): Non-conversational normative, evaluative, conditional, and contrastive frames."""
    bags: list[Counter[str]] = []
    for s in stories:
        norm = s["normative"]
        bag: Counter[str] = Counter()
        eth_count = 0
        for d in norm["deontic"]:
            if d["verb"] in CONVERSATIONAL_IMPERATIVES and d["kind"] == "command":
                continue
            if d["verb"] == "let" and d["kind"] == "forbid":
                continue
            if d["action_class"] != d["verb"]:
                bag[f"{d['kind'].upper()}:{d['action_class']}"] += 2
            if d["verb"] not in CONVERSATIONAL_IMPERATIVES:
                bag[f"{d['kind'].upper()}_V:{d['verb']}"] += 2
            for o in d["objs"]:
                if len(o) >= 3 and o not in PRONOUN_OBJS:
                    bag[f"{d['kind'].upper()}_OBJ:{o}"] += 2
            eth_count += 1
        for ev in norm["evaluative"]:
            bag[f"EVAL:{ev['polarity']}:{ev['quality']}"] += 3
            eth_count += 1
        for q, cnt in norm["eval_lexicon"]:
            bag[f"MORAL_QUAL:{q}"] += cnt
            eth_count += cnt
        for c in norm["conditional"]:
            bag[f"RULE:{c['dep_class']}->{c['head_class']}"] += 2
            eth_count += 1
        for c in norm["contrastive"]:
            if c["head_class"] != c["dep_class"]:
                bag[f"CONTRAST:{c['head_class']}<->{c['dep_class']}"] += 2
                eth_count += 1
        bags.append(bag if eth_count >= min_eth_count else Counter())

    hits, all_scores = _tfidf_csls_pairs(
        stories,
        bags,
        min_features=min_features,
        min_shared=min_shared,
        max_df_share=max_df_share,
        max_single_feature_share=0.45,
        single_feature_prefix="COMMAND_V:",
        exclude_abrahamic_internal=exclude_abrahamic_internal,
        max_per_trad_pair=max_per_trad_pair,
        limit=limit,
    )
    for h in hits:
        h["lens"] = "moral_explicit"
    return hits, all_scores


# ---------------------------------------------------------------------------
# Lens 2 — Plot & Event Sequence (M2 ordered SW + M3 symbolic action/causal)
# ---------------------------------------------------------------------------

def score_ordered_plot(
    stories: list[dict[str, Any]],
    story_unit_vecs: list[np.ndarray],
    candidate_pairs: list[tuple[int, int]],
    *,
    threshold: float = 0.22,
    gap_open: float = 0.15,
    gap_extend: float = 0.05,
    min_pairs: int = 4,
    shuffles: int = 25,
    min_ratio: float = 1.35,
    max_p: float = 0.04,
    max_per_trad_pair: int = 1,
    limit: int = 20,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], tuple[float, int, float]]]:
    """Lens 2A (M2): Per-unit centered Smith-Waterman beat alignment verified against shuffled null."""
    rng = np.random.default_rng(seed)
    scored: dict[tuple[int, int], tuple[float, int, float]] = {}
    hits: list[dict[str, Any]] = []

    for i, j in candidate_pairs:
        va, vb = story_unit_vecs[i], story_unit_vecs[j]
        if len(va) < min_pairs or len(vb) < min_pairs:
            continue
        mat = va @ vb.T
        sw = alignmod.smith_waterman(mat, threshold=threshold, gap_open=gap_open, gap_extend=gap_extend)
        if not sw or len(sw["pairs"]) < min_pairs:
            continue
        nulls = []
        for _ in range(shuffles):
            perm = rng.permutation(mat.shape[1])
            nr = alignmod.smith_waterman(mat[:, perm], threshold=threshold, gap_open=gap_open, gap_extend=gap_extend)
            nulls.append(nr["score"] if nr else 0.0)
        mean_null = max(float(np.mean(nulls)), 1e-6)
        ratio = sw["score"] / mean_null
        p_val = sum(1 for x in nulls if x >= sw["score"]) / len(nulls)
        scored[(i, j)] = scored[(j, i)] = (ratio, len(sw["pairs"]), sw["score"])
        if ratio >= min_ratio and p_val <= max_p:
            hits.append({
                "lens": "plot_ordered",
                "i": i,
                "j": j,
                "score": round(ratio, 2),
                "sw_score": round(sw["score"], 2),
                "n_pairs": len(sw["pairs"]),
                "p": round(p_val, 3),
                "evidence": [f"ratio={ratio:.2f}x", f"pairs={len(sw['pairs'])}", f"sw={sw['score']:.2f}", f"p={p_val:.3f}"],
            })

    hits.sort(key=lambda x: (-x["score"], -x["sw_score"]))
    seen_tp: Counter[tuple[str, str]] = Counter()
    dedup: list[dict[str, Any]] = []
    for h in hits:
        tp = tuple(sorted((stories[h["i"]]["tradition"], stories[h["j"]]["tradition"])))
        if seen_tp[tp] >= max_per_trad_pair:
            continue
        seen_tp[tp] += 1
        dedup.append(h)
        if len(dedup) >= limit:
            break
    return dedup, scored


def score_action_causal(
    stories: list[dict[str, Any]],
    *,
    min_features: int = 6,
    min_shared: int = 4,
    max_df_share: float = 0.40,
    max_single_verb_share: float = 0.35,
    min_sw_ratio: float = 1.15,
    shuffles: int = 15,
    exclude_abrahamic_internal: bool = True,
    max_per_trad_pair: int = 1,
    limit: int = 20,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], tuple[float, list[str]]]]:
    """Lens 2B (M3): Symbolic action-class bigrams + UD causal/conditional edges + single-verb cap + SW check."""
    trivial = {"say", "be", "do", "have", "come", "go", "make"}
    bags: list[Counter[str]] = []
    for s in stories:
        bag: Counter[str] = Counter()
        seq = s["action_seq"]
        cls_seq = [f"{'NEG_' if e['pol'] == 'negative' else ''}{e['cls']}" for e in seq]
        for a, b in pairwise(cls_seq):
            if a != b:
                bag[f"SEQ:{a}->{b}"] += 1
        for e in seq:
            if e["lemma"] not in trivial:
                bag[f"V:{e['lemma']}"] += 1
        norm = s["normative"]
        for c in norm["causal"]:
            bag[f"CAUSE:{c['dep_class']}->{c['head_class']}"] += 2
            bag[f"CAUSE_V:{c['dep_verb']}->{c['head_verb']}"] += 1
        for c in norm["conditional"]:
            bag[f"COND:{c['dep_class']}->{c['head_class']}"] += 2
        bags.append(bag)

    raw_hits, all_scores = _tfidf_csls_pairs(
        stories,
        bags,
        min_features=min_features,
        min_shared=min_shared,
        max_df_share=max_df_share,
        max_single_feature_share=max_single_verb_share,
        single_feature_prefix="V:",
        exclude_abrahamic_internal=exclude_abrahamic_internal,
        max_per_trad_pair=max(2, max_per_trad_pair),
        limit=max(40, limit * 2),
    )

    rng = np.random.default_rng(seed)
    verified: list[dict[str, Any]] = []
    for h in raw_hits:
        sa, sb = stories[h["i"]]["action_seq"], stories[h["j"]]["action_seq"]
        if len(sa) < 6 or len(sb) < 6:
            continue
        la, lb = [e["lemma"] for e in sa[:60]], [e["lemma"] for e in sb[:60]]
        ca, cb = [e["cls"] for e in sa[:60]], [e["cls"] for e in sb[:60]]
        mat = np.zeros((len(la), len(lb)), dtype=np.float32)
        for ii in range(len(la)):
            for jj in range(len(lb)):
                if la[ii] == lb[jj]:
                    mat[ii, jj] = 1.0
                elif ca[ii] == cb[jj]:
                    mat[ii, jj] = 0.45
        sw = alignmod.smith_waterman(mat, threshold=0.35, gap_open=0.3, gap_extend=0.1)
        if not sw or len(sw["pairs"]) < 4:
            continue
        nulls = []
        for _ in range(shuffles):
            perm = rng.permutation(mat.shape[1])
            nr = alignmod.smith_waterman(mat[:, perm], threshold=0.35, gap_open=0.3, gap_extend=0.1)
            nulls.append(nr["score"] if nr else 0.0)
        ratio = sw["score"] / max(float(np.mean(nulls)), 1e-6)
        if ratio < min_sw_ratio:
            continue
        verified.append({
            **h,
            "lens": "plot_action",
            "sw_ratio": round(ratio, 2),
            "sw_pairs": len(sw["pairs"]),
            "evidence": [f"sw={ratio:.2f}x ({len(sw['pairs'])}p)"] + h["evidence"][:5],
        })

    verified.sort(key=lambda x: -(x["score"] + 0.15 * x["sw_ratio"]))
    seen_tp: Counter[tuple[str, str]] = Counter()
    dedup: list[dict[str, Any]] = []
    for h in verified:
        tp = tuple(sorted((stories[h["i"]]["tradition"], stories[h["j"]]["tradition"])))
        if seen_tp[tp] >= max_per_trad_pair:
            continue
        seen_tp[tp] += 1
        dedup.append(h)
        if len(dedup) >= limit:
            break
    return dedup, all_scores


# ---------------------------------------------------------------------------
# Lens 3 — Concrete Multi-Object Motif Cluster (M6b)
# ---------------------------------------------------------------------------

def score_concrete_motifs(
    stories: list[dict[str, Any]],
    *,
    min_distinct_objects: int = 3,
    min_features: int = 3,
    min_shared: int = 3,
    max_df_share: float = 0.22,
    exclude_abrahamic_internal: bool = True,
    max_per_trad_pair: int = 1,
    limit: int = 20,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], tuple[float, list[str]]]]:
    """Lens 3 (M6b): Multi-object physical motif clusters requiring >=3 distinct non-generic objects."""
    bags: list[Counter[str]] = []
    obj_sets: list[set[str]] = []
    for s in stories:
        bag: Counter[str] = Counter()
        oset: set[str] = set()
        for po in s["places_objects"]:
            lem = po["lemma"]
            if lem in GENERIC_OBJECTS:
                continue
            bag[f"OBJ:{lem}"] += po["count"]
            oset.add(lem)
        for oa, cnt in s["object_actions"]:
            obj_lem = oa.split(":", 1)[0]
            if obj_lem in GENERIC_OBJECTS:
                continue
            bag[f"OA:{oa}"] += cnt
            oset.add(obj_lem)
        bags.append(bag)
        obj_sets.append(oset)

    raw_hits, raw_all = _tfidf_csls_pairs(
        stories,
        bags,
        min_features=min_features,
        min_shared=min_shared,
        max_df_share=max_df_share,
        exclude_abrahamic_internal=exclude_abrahamic_internal,
        max_per_trad_pair=max(3, max_per_trad_pair),
        limit=max(120, limit * 4),
    )

    filtered_all: dict[tuple[int, int], tuple[float, list[str]]] = {}
    for (i, j), val in raw_all.items():
        if i >= j:
            continue
        shared_objs = sorted(obj_sets[i] & obj_sets[j])
        if len(shared_objs) >= min_distinct_objects:
            ev = [f"OBJS({len(shared_objs)}):{','.join(shared_objs[:6])}"] + val[1][:4]
            filtered_all[(i, j)] = filtered_all[(j, i)] = (val[0], ev)

    seen_tp: Counter[tuple[str, str]] = Counter()
    hits: list[dict[str, Any]] = []
    for h in raw_hits:
        p = (min(h["i"], h["j"]), max(h["i"], h["j"]))
        if p not in filtered_all:
            continue
        tp = tuple(sorted((stories[h["i"]]["tradition"], stories[h["j"]]["tradition"])))
        if seen_tp[tp] >= max_per_trad_pair:
            continue
        seen_tp[tp] += 1
        hits.append({**h, "lens": "motif_concrete", "evidence": filtered_all[p][1]})
        if len(hits) >= limit:
            break
    return hits, filtered_all


# ---------------------------------------------------------------------------
# Multi-Tradition Archetype Clustering (Symmetric NMF & 2-Core Graph Communities)
# ---------------------------------------------------------------------------

def _pair_float_map(scores: dict[tuple[int, int], Any]) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    for (i, j), val in scores.items():
        if i < j:
            v = float(val[0]) if isinstance(val, tuple) else float(val)
            out[(i, j)] = out[(j, i)] = v
    return out


def cluster_signature(nodes: set[int] | list[int], stories: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Compute 100% algorithmic shared-core features across distinct traditions in a cluster."""
    moral_trads: dict[str, set[str]] = defaultdict(set)
    action_trads: dict[str, set[str]] = defaultdict(set)
    obj_trads: dict[str, set[str]] = defaultdict(set)
    concept_trads: dict[str, set[str]] = defaultdict(set)

    for u in nodes:
        s = stories[u]
        t = s["tradition"]
        norm = s["normative"]
        for q, _ in norm["eval_lexicon"]:
            moral_trads[f"qual:{q}"].add(t)
        for ev in norm["evaluative"]:
            moral_trads[f"eval:{ev['polarity']}:{ev['quality']}"].add(t)
        for c in norm["contrastive"]:
            if c["head_class"] != c["dep_class"]:
                moral_trads[f"contrast:{c['head_class']}<->{c['dep_class']}"].add(t)
        for c in norm["causal"]:
            action_trads[f"cause:{c['dep_class']}->{c['head_class']}"].add(t)
        for e in s["action_seq"]:
            if e["lemma"] not in TRIVIAL_VERBS and len(e["lemma"]) >= 3:
                action_trads[f"v:{e['lemma']}"].add(t)
        for po in s["places_objects"]:
            if po["lemma"] not in GENERIC_OBJECTS:
                obj_trads[po["lemma"]].add(t)
        for c, _ in s["concepts"]:
            if c not in GENERIC_OBJECTS and len(c) >= 3:
                concept_trads[c].add(t)

    n_trads = len({stories[u]["tradition"] for u in nodes})
    min_t = min(3, max(2, n_trads // 2 + 1))

    def _top(d: dict[str, set[str]], k: int, floor: int) -> list[str]:
        items = [(len(ts), feat) for feat, ts in d.items() if len(ts) >= floor]
        items.sort(key=lambda x: (-x[0], x[1]))
        return [f"{feat}({cnt}T)" for cnt, feat in items[:k]]

    return {
        "shared_moral": _top(moral_trads, 5, floor=2),
        "shared_actions": _top(action_trads, 6, floor=min_t),
        "shared_objects": _top(obj_trads, 6, floor=min_t),
        "shared_concepts": _top(concept_trads, 6, floor=min_t),
    }


def _member_record(u: int, stories: list[dict[str, Any]], weight: float) -> dict[str, Any]:
    s = stories[u]
    return {
        "story_idx": u,
        "id": s.get("id", f"{s['work_key']}:{u}"),
        "tradition": s["tradition"],
        "work_key": s["work_key"],
        "ref_span": s["ref_span"],
        "mode": s["mode"],
        "weight": round(float(weight), 3),
        "agents": [a["label"] for a in s["agents"][:4]],
        "places_objects": [p["label"] for p in s["places_objects"][:4]],
        "preview": s.get("preview", "")[:140],
    }


def symmetric_nmf(A: np.ndarray, k: int, *, n_iter: int = 250, seed: int = 42) -> np.ndarray:
    """Symmetric Non-Negative Matrix Factorization: A ~ H @ H.T (H >= 0), deterministic."""
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    k_eff = min(k, max(1, n))
    H = rng.uniform(0.05, 0.5, size=(n, k_eff)).astype(np.float64)
    A64 = np.maximum(A.astype(np.float64), 0.0)
    eps = 1e-10
    for _ in range(n_iter):
        num = A64 @ H
        den = H @ (H.T @ H) + eps
        H *= 0.5 + 0.5 * (num / den)
    return H


def cluster_archetypes_nmf(
    stories: list[dict[str, Any]],
    pair_scores: dict[tuple[int, int], Any],
    *,
    k: int = 12,
    min_edge: float = 0.05,
    min_loading: float = 0.30,
    min_traditions: int = 3,
    balance_traditions: bool = True,
    n_iter: int = 250,
    exclude_abrahamic_internal: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Soft overlapping multi-tradition archetypes via Symmetric NMF on cross-tradition affinity.

    When `balance_traditions=True` (default), edge weights are scaled by `mean_count / sqrt(n_ti * n_tj)`
    so large canons (e.g. 140-story books) do not absorb all NMF components at the expense of smaller
    8-to-12-story traditions.
    """
    fscores = _pair_float_map(pair_scores)
    n = len(stories)
    t_counts = Counter(s["tradition"] for s in stories)
    mean_c = (sum(t_counts.values()) / max(len(t_counts), 1)) if t_counts else 1.0

    A = np.zeros((n, n), dtype=np.float32)
    for (i, j), v in fscores.items():
        if v > min_edge and valid_cross_tradition_pair(
            stories[i], stories[j], exclude_abrahamic_internal=exclude_abrahamic_internal
        ):
            w = v
            if balance_traditions:
                w = v * (mean_c / math.sqrt(t_counts[stories[i]["tradition"]] * t_counts[stories[j]["tradition"]]))
            A[i, j] = w

    if float(A.max()) <= 0.0 or n < min_traditions:
        return {"clusters": [], "loadings": np.zeros((n, 0), dtype=np.float64)}

    H = symmetric_nmf(A, k=k, n_iter=n_iter, seed=seed)
    H_col = H / np.maximum(H.max(axis=0, keepdims=True), 1e-12)

    clusters: list[dict[str, Any]] = []
    kept_cols: list[int] = []
    for comp in range(H_col.shape[1]):
        weights = H_col[:, comp]
        best_by_trad: dict[str, tuple[float, int]] = {}
        all_members: list[tuple[float, int]] = []
        for idx, w in enumerate(weights):
            if w < min_loading:
                continue
            all_members.append((float(w), idx))
            t = stories[idx]["tradition"]
            if t not in best_by_trad or w > best_by_trad[t][0]:
                best_by_trad[t] = (float(w), idx)
        if len(best_by_trad) < min_traditions:
            continue
        kept_cols.append(comp)
        ranked_lead = sorted(best_by_trad.values(), reverse=True)
        lead_nodes = [idx for _, idx in ranked_lead]
        all_members.sort(reverse=True)
        clusters.append({
            "component": comp + 1,
            "method": "symmetric_nmf",
            "n_traditions": len(best_by_trad),
            "traditions": sorted(best_by_trad),
            "n_stories": len(all_members),
            "signature": cluster_signature(lead_nodes, stories),
            "lead_members": [_member_record(idx, stories, w) for w, idx in ranked_lead],
            "member_indices": [idx for _, idx in all_members],
        })

    clusters.sort(key=lambda c: (-c["n_traditions"], -len(c["member_indices"]), c["component"]))
    # Drop near-duplicate components (Jaccard >= 0.70 over member stories) that arise when k > true rank.
    dedup_clusters: list[dict[str, Any]] = []
    dedup_cols: list[int] = []
    col_by_comp = {comp + 1: comp for comp in kept_cols}
    for cl in clusters:
        s_cur = set(cl["member_indices"])
        is_dup = False
        for prev in dedup_clusters:
            s_prev = set(prev["member_indices"])
            jacc = len(s_cur & s_prev) / max(len(s_cur | s_prev), 1)
            if jacc >= 0.70:
                is_dup = True
                break
        if not is_dup:
            dedup_clusters.append(cl)
            dedup_cols.append(col_by_comp[cl["component"]])

    return {
        "clusters": dedup_clusters,
        "loadings": H_col[:, dedup_cols] if dedup_cols else np.zeros((n, 0), dtype=np.float64),
    }


def _louvain_partition(
    adj: dict[int, dict[int, float]],
    *,
    resolution: float = 1.20,
    seed: int = 42,
) -> list[set[int]]:
    """Pure-Python deterministic weighted Louvain modularity community detection (zero networkx dep)."""
    nodes = sorted(adj)
    if not nodes:
        return []
    m2 = sum(w for nbrs in adj.values() for w in nbrs.values())
    if m2 <= 0:
        return [{u} for u in nodes]

    rng = np.random.default_rng(seed)
    # Track original node membership per super-node as graph coarsens
    super_members: dict[int, set[int]] = {u: {u} for u in nodes}
    cur_adj: dict[int, dict[int, float]] = {u: dict(nbrs) for u, nbrs in adj.items()}

    for _ in range(15):
        cur_nodes = sorted(cur_adj)
        comm = {u: u for u in cur_nodes}
        deg = {u: sum(cur_adj[u].values()) for u in cur_nodes}
        comm_tot = dict(deg)
        moved_any = False

        for _pass in range(25):
            improved = False
            order = list(cur_nodes)
            rng.shuffle(order)
            for u in order:
                c_old = comm[u]
                k_u = deg[u]
                self_w = cur_adj[u].get(u, 0.0)
                c_weights: dict[int, float] = defaultdict(float)
                for v, w in cur_adj[u].items():
                    if v != u:
                        c_weights[comm[v]] += w

                comm_tot[c_old] -= k_u
                remove_gain = c_weights.get(c_old, 0.0) - resolution * (comm_tot[c_old] * k_u) / m2
                best_c = c_old
                best_delta = 0.0

                for c_cand, k_in in c_weights.items():
                    if c_cand == c_old:
                        continue
                    delta = (k_in - resolution * (comm_tot[c_cand] * k_u) / m2) - remove_gain
                    if delta > best_delta + 1e-12:
                        best_delta = delta
                        best_c = c_cand

                comm[u] = best_c
                comm_tot[best_c] += k_u
                if best_c != c_old:
                    improved = True
                    moved_any = True
                # Keep self-loop accounted cleanly through deg/comm_tot
                _ = self_w
            if not improved:
                break

        if not moved_any:
            break

        # Coarsen graph by community
        groups: dict[int, list[int]] = defaultdict(list)
        for u, c in comm.items():
            groups[c].append(u)
        if len(groups) == len(cur_nodes):
            break
        new_id = {c: idx for idx, c in enumerate(sorted(groups))}
        new_members: dict[int, set[int]] = {}
        for c, us in groups.items():
            nid = new_id[c]
            merged: set[int] = set()
            for u in us:
                merged |= super_members[u]
            new_members[nid] = merged

        new_adj: dict[int, dict[int, float]] = {nid: defaultdict(float) for nid in new_members}
        for u, nbrs in cur_adj.items():
            cu = new_id[comm[u]]
            for v, w in nbrs.items():
                cv = new_id[comm[v]]
                new_adj[cu][cv] += w
        super_members = new_members
        cur_adj = {u: dict(nbrs) for u, nbrs in new_adj.items()}

    return list(super_members.values())


def cluster_graph_cores(
    stories: list[dict[str, Any]],
    pair_scores: dict[tuple[int, int], Any],
    *,
    k_mutual: int = 8,
    min_score: float = 0.02,
    max_per_other_trad: int = 2,
    resolution: float = 1.20,
    min_other_trads: int = 2,
    min_traditions: int = 3,
    exclude_abrahamic_internal: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Cross-tradition-only mutual-kNN graph + weighted Louvain + tradition 2-core pruning."""
    fscores = _pair_float_map(pair_scores)
    n = len(stories)
    top_nb: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        cands = []
        for j in range(n):
            if i == j or (i, j) not in fscores:
                continue
            v = fscores[(i, j)]
            if v >= min_score and valid_cross_tradition_pair(
                stories[i], stories[j], exclude_abrahamic_internal=exclude_abrahamic_internal
            ):
                cands.append((v, j))
        cands.sort(reverse=True)
        seen_t: Counter[str] = Counter()
        for _, j in cands:
            t = stories[j]["tradition"]
            if seen_t[t] >= max_per_other_trad:
                continue
            seen_t[t] += 1
            top_nb[i].add(j)
            if len(top_nb[i]) >= k_mutual:
                break

    adj: dict[int, dict[int, float]] = defaultdict(dict)
    for i in range(n):
        for j in top_nb[i]:
            if i < j and i in top_nb[j]:
                w = float(fscores[(i, j)])
                adj[i][j] = w
                adj[j][i] = w

    if not adj:
        return []

    raw_comms = _louvain_partition(adj, resolution=resolution, seed=seed)
    cores: list[dict[str, Any]] = []
    for comm in raw_comms:
        cur = set(comm)
        changed = True
        while changed:
            changed = False
            drop = set()
            for u in cur:
                u_trad = stories[u]["tradition"]
                other_trads = {
                    stories[v]["tradition"]
                    for v in adj[u]
                    if v in cur and stories[v]["tradition"] != u_trad
                }
                if len(other_trads) < min_other_trads:
                    drop.add(u)
            if drop:
                cur -= drop
                changed = True

        trads = sorted({stories[u]["tradition"] for u in cur})
        if len(trads) < min_traditions:
            continue

        deg = {u: sum(w for v, w in adj[u].items() if v in cur) for u in cur}
        ordered = sorted(cur, key=lambda u: -deg[u])
        edges = [(u, v, w) for u in cur for v, w in adj[u].items() if v in cur and u < v]
        possible = sum(
            1 for a in cur for b in cur
            if a < b and valid_cross_tradition_pair(
                stories[a], stories[b], exclude_abrahamic_internal=exclude_abrahamic_internal
            )
        )
        density = len(edges) / max(possible, 1)
        mean_w = float(np.mean([w for _, _, w in edges])) if edges else 0.0

        lead_members: list[dict[str, Any]] = []
        seen_t_lead: set[str] = set()
        for u in ordered:
            t = stories[u]["tradition"]
            if t not in seen_t_lead:
                seen_t_lead.add(t)
                lead_members.append(_member_record(u, stories, deg[u]))

        cores.append({
            "method": "graph_2core",
            "n_traditions": len(trads),
            "traditions": trads,
            "n_stories": len(cur),
            "edges": len(edges),
            "density": round(density, 2),
            "mean_weight": round(mean_w, 3),
            "signature": cluster_signature(ordered, stories),
            "lead_members": lead_members,
            "member_indices": ordered,
        })

    cores.sort(key=lambda c: (-c["n_traditions"], -c["mean_weight"], -c["density"]))
    return cores


# ---------------------------------------------------------------------------
# Tradition-Level Structural Maps (derived from archetype/cluster profiles)
# ---------------------------------------------------------------------------

def build_tradition_map(
    stories: list[dict[str, Any]],
    *,
    clusters_by_lens: dict[str, list[dict[str, Any]]],
    nmf_loadings_by_lens: dict[str, np.ndarray] | None = None,
    n_groups: int = 4,
    exclude_abrahamic_internal: bool = True,
) -> dict[str, Any]:
    """Build tradition-by-archetype profiles, cosine affinities, and cross-lens divergences.

    Uses cluster/component co-participation rather than raw top-k pair means so single noisy
    outlier pairs cannot distort tradition-level structural maps.
    """
    nmf_loadings_by_lens = nmf_loadings_by_lens or {}
    trads = sorted({s["tradition"] for s in stories})
    t_idx = {t: i for i, t in enumerate(trads)}
    nt = len(trads)

    per_lens: dict[str, dict[str, Any]] = {}
    rank_maps: dict[str, dict[tuple[str, str], int]] = {}

    for lname, clusters in clusters_by_lens.items():
        if lname in nmf_loadings_by_lens and nmf_loadings_by_lens[lname].shape[1] > 0:
            H = nmf_loadings_by_lens[lname]
            # Per-tradition max loading on each discovered multi-tradition archetype
            prof = np.zeros((nt, H.shape[1]), dtype=np.float64)
            for idx, s in enumerate(stories):
                ti = t_idx[s["tradition"]]
                prof[ti] = np.maximum(prof[ti], H[idx])
        else:
            nc = len(clusters)
            prof = np.zeros((nt, nc), dtype=np.float64)
            for ci, cl in enumerate(clusters):
                for m in cl["lead_members"]:
                    prof[t_idx[m["tradition"]], ci] = max(prof[t_idx[m["tradition"]], ci], float(m["weight"]))

        norms = np.linalg.norm(prof, axis=1, keepdims=True)
        normed = np.where(norms > 1e-12, prof / np.maximum(norms, 1e-12), 0.0)
        sim = normed @ normed.T
        np.fill_diagonal(sim, 1.0)

        # Pair rankings (excluding Abrahamic-internal if configured)
        pairs: list[tuple[float, str, str]] = []
        for a in range(nt):
            for b in range(a + 1, nt):
                if exclude_abrahamic_internal and trads[a] in dossier.ABRAHAMIC and trads[b] in dossier.ABRAHAMIC:
                    continue
                pairs.append((float(sim[a, b]), trads[a], trads[b]))
        pairs.sort(reverse=True)
        rank_maps[lname] = {(ta, tb): rk for rk, (_, ta, tb) in enumerate(pairs, 1)}

        # Hierarchical clustering of traditions when >= 3 traditions have nonzero profiles
        groups: dict[int, list[str]] = {}
        if nt >= 3 and prof.shape[1] > 0:
            D = np.clip(1.0 - sim, 0.0, 1.0)
            np.fill_diagonal(D, 0.0)
            if exclude_abrahamic_internal:
                med_d = float(np.median(D[np.triu_indices(nt, 1)]))
                for a in range(nt):
                    for b in range(a + 1, nt):
                        if trads[a] in dossier.ABRAHAMIC and trads[b] in dossier.ABRAHAMIC:
                            D[a, b] = D[b, a] = med_d
            Z = linkage(squareform(D), method="average")
            k_g = min(n_groups, nt)
            lbls = fcluster(Z, t=k_g, criterion="maxclust")
            tmp_g: dict[int, list[str]] = defaultdict(list)
            for t, g in zip(trads, lbls):
                tmp_g[int(g)].append(t)
            groups = {g: sorted(ts) for g, ts in sorted(tmp_g.items())}

        per_lens[lname] = {
            "n_components": int(prof.shape[1]),
            "top_tradition_pairs": [(ta, tb, round(v, 3)) for v, ta, tb in pairs[:8]],
            "tradition_groups": groups,
            "affinity_matrix": [[round(float(sim[a, b]), 3) for b in range(nt)] for a in range(nt)],
        }

    # Cross-lens divergences across lenses that have >= 1 component
    active_lenses = [ln for ln, info in per_lens.items() if info["n_components"] > 0]
    divergences: list[dict[str, Any]] = []
    if len(active_lenses) >= 2:
        all_tp = list(rank_maps[active_lenses[0]].keys())
        for tp in all_tp:
            ranks = {ln: rank_maps[ln][tp] for ln in active_lenses}
            spread = max(ranks.values()) - min(ranks.values())
            divergences.append({"traditions": list(tp), "spread": spread, "ranks": ranks})
        divergences.sort(key=lambda d: (-d["spread"], d["traditions"]))

    return {
        "traditions": trads,
        "lenses": per_lens,
        "cross_lens_divergences": divergences[:10],
    }
