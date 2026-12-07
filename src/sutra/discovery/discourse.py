"""Generic linguistic discourse-mode profiling for cleaned analytical units and spans.

Computes transparent, label-free structural features (no hand-labeled religious themes) to
distinguish narrative progression, direct dialogue, catalogues/genealogies, injunctions/laws,
gnomic aphorisms, and first-person invocations/autobiography. Used to route comparisons (e.g.,
ordered alignment for narrative vs. unordered/thematic matching for aphorism/hymn) and prevent
catalogues or genealogies from swamping narrative matches.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from typing import Any

_WORD = re.compile(r"[A-Za-z][A-Za-z'’]*")
_QUOTE_SPAN = re.compile(r"""(?:“[^”]+”|"[^"]+"|‘[^’]{12,}’|'[^']{12,}')""")
_REPORTING = frozenset({
    "said", "say", "says", "saying", "spoke", "speak", "spake", "replied", "reply",
    "answered", "answer", "asked", "ask", "declared", "declare", "cried", "called",
    "told", "tell", "commanded", "addressed", "uttered", "whispered",
})
_IRREGULAR_PAST = frozenset({
    "went", "came", "saw", "took", "made", "gave", "found", "sent", "brought", "built",
    "fell", "fled", "rose", "sat", "stood", "bore", "begat", "begot", "began", "knew",
    "heard", "kept", "left", "led", "met", "put", "ran", "set", "slew", "smote", "ate",
    "drank", "slept", "woke", "died", "hid", "held", "cast", "cut", "drew", "drove",
    "flew", "grew", "hung", "laid", "lay", "paid", "read", "rode", "sang", "sank",
    "shook", "shone", "shot", "shut", "struck", "swore", "taught", "thought", "threw",
    "understood", "won", "wrote", "wrought", "spake", "brake",
})
_PAST_EXCLUDE = frozenset({
    "wicked", "blessed", "beloved", "sacred", "naked", "aged", "learned", "crooked",
    "hundred", "red", "bed", "seed", "need", "deed", "feed", "reed", "indeed", "speed",
    "heed", "steed", "creed", "greed", "weed", "shed", "fled", "bred", "led", "fed",
})
_FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"})
_SECOND_PERSON = frozenset({"you", "your", "yours", "yourself", "thou", "thee", "thy", "thine", "thyself", "ye"})
_OBLIGATION = frozenset({"shall", "shalt", "must", "ought", "should", "forbid", "beware"})
_NUM_ENUM = frozenset({
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "hundred", "thousand", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "cubit", "cubits", "years", "months", "days", "begat", "begot", "generations", "sons", "daughters",
    "reigned", "stead", "successor", "dynasty", "families", "clans", "tribes",
})
_GNOMIC_RE = re.compile(
    r"\b(?:he who|she who|one who|they who|those who|whoever|whosoever|someone who|"
    r"a man who|the wise|the sage|the fool|better is|it is better|is liable to)\b",
    re.IGNORECASE,
)
_IMPERATIVE_RE = re.compile(
    r"\b(?:thou shalt|ye shall|you shall|do not|don't|shall not|shalt not|must not|"
    r"never\s+[a-z]+|let not|let us|beware of)\b",
    re.IGNORECASE,
)
_VOCATIVE_RE = re.compile(r"\bO\s+[A-Z][a-z]+")


def _is_past_verb(token: str) -> bool:
    t = token.lower()
    return t in _IRREGULAR_PAST or (len(t) > 4 and t.endswith("ed") and t not in _PAST_EXCLUDE)


def profile_unit(text: str) -> dict[str, float]:
    """Compute linguistic discourse features for a single cleaned text unit."""
    words = _WORD.findall(text)
    n = len(words)
    if n == 0:
        return {k: 0.0 for k in (
            "narrative_past", "speech", "injunction", "catalogue_lex", "first_person", "aphorism", "proper_density"
        )}
    low = [w.lower() for w in words]

    # Direct speech: quoted character share + reporting verb signal
    q_chars = sum(len(m.group(0)) for m in _QUOTE_SPAN.finditer(text))
    quote_share = min(1.0, q_chars / max(len(text), 1))
    rep_rate = sum(1 for w in low if w in _REPORTING) / n
    speech = min(1.0, quote_share * 0.8 + min(1.0, rep_rate * 12.0) * 0.4)

    # Narrative past-tense verb density (normalized per 100 words, scaled to ~[0, 1])
    past_cnt = sum(1 for w in low if _is_past_verb(w))
    narrative_past = min(1.0, (past_cnt / n) * 10.0)

    # Injunction / prescriptive density (modals + imperative phrases + 2nd-person directives)
    ob_cnt = sum(1 for w in low if w in _OBLIGATION)
    imp_hits = len(_IMPERATIVE_RE.findall(text))
    sec_cnt = sum(1 for w in low if w in _SECOND_PERSON)
    injunction = min(1.0, ((ob_cnt + 2 * imp_hits) / n) * 14.0 + min(0.25, (sec_cnt / n) * 3.0))

    # Catalogue / genealogy lexical density (numbers, ordinals, begat/years/cubits)
    begat_cnt = sum(1 for w in low if w in {"begat", "begot"})
    num_cnt = sum(1 for w in low if w in _NUM_ENUM) + len(re.findall(r"\b\d+\b", text)) + 2 * begat_cnt
    catalogue_lex = min(1.0, (num_cnt / n) * 9.0)

    # First-person / invocation density
    fp_cnt = sum(1 for w in low if w in _FIRST_PERSON)
    voc_cnt = len(_VOCATIVE_RE.findall(text))
    first_person = min(1.0, (fp_cnt / n) * 9.0 + min(0.3, voc_cnt * 0.15))

    # Gnomic / aphoristic pattern density (universal present subjects + low past tense)
    gnomic_hits = len(_GNOMIC_RE.findall(text))
    present_cop = sum(1 for w in low if w in {"is", "are", "does", "do", "cannot", "never"})
    aphorism = min(1.0, ((gnomic_hits * 3.5) / max(n / 20.0, 1.0)) * 0.5 + (present_cop / n) * 4.0)
    if narrative_past > 0.5:
        aphorism *= 0.4

    # Non-sentence-initial capitalized words as lightweight proper-noun density
    prop_cnt = 0
    for m in re.finditer(r"(?<=[a-z,;:]\s)[A-Z][a-z]{2,}", text):
        if m.group(0).lower() not in {"the", "and", "but", "for", "nor", "yet", "not", "all"}:
            prop_cnt += 1
    proper_density = min(1.0, (prop_cnt / n) * 10.0)

    return {
        "narrative_past": round(narrative_past, 3),
        "speech": round(speech, 3),
        "injunction": round(injunction, 3),
        "catalogue_lex": round(catalogue_lex, 3),
        "first_person": round(first_person, 3),
        "aphorism": round(aphorism, 3),
        "proper_density": round(proper_density, 3),
    }


def span_repetition(texts: list[str]) -> float:
    """Measure structural/formulaic repetition across consecutive units in a span via shared 3-grams."""
    if len(texts) < 2:
        return 0.0
    unit_trigrams = []
    for t in texts:
        ws = [w.lower() for w in _WORD.findall(t)]
        tgs = set(zip(ws, ws[1:], ws[2:])) if len(ws) >= 3 else set()
        unit_trigrams.append(tgs)
    counts: Counter[tuple[str, str, str]] = Counter()
    for tgs in unit_trigrams:
        counts.update(tgs)
    total_unique = len(counts)
    if total_unique == 0:
        return 0.0
    repeated = sum(1 for _, c in counts.items() if c >= 2)
    # Also compute mean pairwise Jaccard of 3-grams for adjacent units
    adj = []
    for a, b in itertools.pairwise(unit_trigrams):
        if a or b:
            adj.append(len(a & b) / max(len(a | b), 1))
    adj_mean = sum(adj) / len(adj) if adj else 0.0
    # Also detect king-list / succession skeletons ("X died, and Y reigned in his stead")
    # where proper names change every line but short boilerplate bigrams/trigrams repeat heavily.
    unit_bigrams = []
    for t in texts:
        ws = [w.lower() for w in _WORD.findall(t)]
        bgs = set(itertools.pairwise(ws)) if len(ws) >= 2 else set()
        unit_bigrams.append(bgs)
    bg_counts: Counter[tuple[str, str]] = Counter()
    for bgs in unit_bigrams:
        bg_counts.update(bgs)
    # Count unigrams of genealogy markers ("begat"/"begot") and bigrams appearing in >= 60% of units
    thresh = max(3, int(len(texts) * 0.6))
    frame_bgs = sum(1 for _, c in bg_counts.items() if c >= thresh)
    begat_units = sum(1 for t in texts if re.search(r"\b(?:begat|begot)\b", t, re.IGNORECASE))
    begat_bonus = 0.45 if begat_units >= max(2, int(len(texts) * 0.5)) else 0.0
    frame_bonus = min(0.45, frame_bgs * 0.09) + begat_bonus
    return round(min(1.0, (repeated / total_unique) * 1.4 + adj_mean * 1.5 + frame_bonus), 3)


def classify_mode(features: dict[str, float]) -> str:
    """Assign a primary discourse mode label from continuous structural features."""
    cat = features["catalogue"]
    nar = features["narrative_past"]
    inj = features["injunction"]
    aph = features["aphorism"]
    sp = features["speech"]
    fp = features["first_person"]

    if cat >= 0.48 and cat >= nar * 0.9:
        return "catalogue"
    if inj >= 0.48 and inj > nar and inj > aph:
        return "injunction"
    if aph >= 0.42 and nar < 0.35:
        return "aphorism"
    if nar >= 0.35:
        return "dialogue_narrative" if sp >= 0.45 else "narrative"
    if sp >= 0.45:
        return "dialogue"
    if fp >= 0.45:
        return "invocation"
    return "exposition"


def profile_spans(units: list[dict[str, Any]], window: int = 5, stride: int = 3) -> list[dict[str, Any]]:
    """Profile sliding windows of cleaned analytical units within each edition."""
    unit_feats = [profile_unit(u["text"]) for u in units]
    out: list[dict[str, Any]] = []
    n = len(units)
    for start in range(0, max(1, n - window + 1), stride):
        chunk = units[start : start + window]
        if not chunk:
            continue
        feats_slice = unit_feats[start : start + len(chunk)]
        avg = {k: round(sum(f[k] for f in feats_slice) / len(feats_slice), 3) for k in feats_slice[0]}
        rep = span_repetition([c["text"] for c in chunk])
        # Combine lexical enumeration + cross-unit structural repetition into catalogue score
        avg["repetition"] = rep
        avg["catalogue"] = round(min(1.0, avg["catalogue_lex"] * 0.65 + rep * 0.75), 3)
        mode = classify_mode(avg)
        out.append({
            "edition_id": chunk[0].get("edition_id", ""),
            "ref_span": f"{chunk[0]['ref_span']}..{chunk[-1]['ref_span']}" if len(chunk) > 1 else chunk[0]["ref_span"],
            "mode": mode,
            "features": avg,
            "preview": " ".join(c["text"] for c in chunk)[:160],
        })
    return out
