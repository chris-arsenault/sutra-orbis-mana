"""Generic analytical text cleaning and unit-granularity normalization.

Preserves silver.units untouched as the source of truth for citations and rights, while deriving a
clean, granularity-normalized sequence of analytical units mapped back to native unit IDs.

Design:
  1. Triage non-body units (empty, lacuna-only, editorial headings, bare "Note." stubs) into an
     explicit quarantined list with reasons rather than letting them pollute similarity or parsing.
  2. Produce cleaned analytical text (strip editorial lacuna ellipses/brackets while retaining
     reconstructed words, remove inline footnote superscripts glued to punctuation, normalize
     whitespace and orthographic censorship like "G-d").
  3. Normalize granularity automatically from each edition's median word count:
     - Coarse editions (median >= 75w, e.g., raw PDF/OCR pages) and long outlier units (>= 120w)
       are split on paragraph/sentence boundaries into ~35-75 word discourse units.
     - Fine editions (median <= 12w, e.g., poetic lines or short clause segments) are merged within
       a section to sentence-terminal punctuation (targeting ~20-55 words).
     - Verse-scale editions keep native boundaries (splitting only >= 120w outliers).
"""

from __future__ import annotations

import re
import statistics
from typing import Any

# Sentence-ending punctuation, optionally followed by closing quotes/parens/brackets.
_SENT_END = re.compile(r"""[.!?。！？;]["'”’)\]]*\s*$""")
# Sentence split boundary (keeps punctuation attached to the preceding sentence).
_SENT_SPLIT = re.compile(r"""(?<=[.!?。！？])(?:["'”’)\]]+)?\s+(?=[A-Z“"‘'‘(\[]|\d+\.)""")
# Inline numbered verse/paragraph markers in OCR editions like "(21) "
_OCR_VERSE_MARK = re.compile(r"""(\(\d{1,3}\))\s+""")
# Inline footnote markers attached to words or punctuation: "husband.50" or "(2)Words"
_INLINE_FOOTNOTE = re.compile(r"""([.!?,"'”’])(\d{1,3})(?=\s|$)""")
_INLINE_PAREN_NOTE = re.compile(r"""\(\d{1,3}\)(?=[A-Za-z])|(?<=[.,;:!?])\(\d{1,3}\)""")
# Hyphenated line wraps from PDF/OCR extraction: "insubor-\ndinate" or "insubor- dinate"
_HYPHEN_WRAP = re.compile(r"""([a-z]{2,})-\s+([a-z]{2,})""")
# Editorial stubs / section headings that are not primary text.
_STUB_NOTE = re.compile(r"""^(?:notes?|footnotes?|commentary|appendix|index|chapter\s+[ivxlcdm\d]+)\.?\s*$""", re.IGNORECASE)
# Suspicious OCR artifacts (e.g., ";;2", "6^", "//^", stray carets/pipes inside words).
_OCR_ARTIFACT = re.compile(r""";;\d|\d\^[A-Za-z]|//\^|[A-Za-z]\^[A-Za-z]|\|[A-Za-z]""")


def alpha_words(text: str) -> list[str]:
    return [w for w in text.split() if any(c.isalpha() for c in w)]


def ocr_noise_rate(text: str) -> float:
    """Fraction of whitespace tokens containing likely OCR corruption artifacts."""
    tokens = text.split()
    if not tokens:
        return 0.0
    bad = sum(1 for t in tokens if _OCR_ARTIFACT.search(t))
    return bad / len(tokens)


def clean_text(text: str) -> str:
    """Clean analytical copy of a unit's text while keeping all primary words intact."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove explicit lacuna ellipses inside or outside brackets: "[…]", "[...]", "…"
    s = re.sub(r"\[\s*(?:…|\.{2,3})\s*\]", " ", s)
    s = re.sub(r"(?:…|\.{3,})", " ", s)
    # Unwrap scholarly reconstruction brackets/parentheses around words: "[I]" -> "I", "(but)" -> "but"
    # Keep numbered verse markers like "(21)" intact until splitting.
    s = re.sub(r"\[([^\[\]]+)\]", r"\1", s)
    s = re.sub(r"\(([A-Za-z][^()]{0,40})\)", r"\1", s)
    # Rejoin hyphenated line wraps from PDF/OCR ("insubor-\ndinate" -> "insubordinate")
    s = _HYPHEN_WRAP.sub(r"\1\2", s)
    # Strip inline footnote superscripts glued to punctuation ("husband.50") or before words ("(2)Words")
    s = _INLINE_FOOTNOTE.sub(r"\1", s)
    s = _INLINE_PAREN_NOTE.sub("", s)
    # Strip poetic caesura vertical bars (e.g. Poetic Edda "The land is holy | that lies hard by")
    s = re.sub(r"\s*\|\s*", " ", s)
    # Normalize orthographic censorship ("G-d" -> "God", "L-rd" -> "Lord") so parsers don't split them
    s = re.sub(r"\bG-d\b", "God", s)
    s = re.sub(r"\bL-rd\b", "Lord", s)
    s = re.sub(r"\bL-RD\b", "LORD", s)
    # Collapse spaces within each paragraph, preserving double-newline paragraph breaks
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n+", s)]
    return "\n\n".join(p for p in paras if p)


def classify_unit(raw_text: str, cleaned: str) -> str:
    """Classify a raw unit as 'body' or a quarantine reason ('empty', 'lacuna_only', 'heading')."""
    stripped = (raw_text or "").strip()
    if not stripped:
        return "empty"
    words = alpha_words(cleaned)
    if not words:
        return "lacuna_only"
    if _STUB_NOTE.match(stripped):
        return "heading"
    # Short ALL-CAPS lines (no lowercase letters, <= 12 words, no sentence period) are editorial headings
    if len(words) <= 12 and stripped.isupper() and not stripped.endswith("."):
        return "heading"
    # Lacuna-only fragment: had brackets/ellipses and <= 2 words left
    if len(words) <= 2 and ("[" in stripped or "…" in stripped or "..." in stripped):
        return "lacuna_only"
    return "body"


def _split_sentences(text: str) -> list[str]:
    """Split a long block into sentence-like segments, respecting paragraph breaks and OCR markers."""
    segs: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        # First split on OCR numbered verse endings like "(21) " if present
        chunks = _OCR_VERSE_MARK.sub(r"\1\n", para).split("\n")
        for chunk in chunks:
            parts = _SENT_SPLIT.split(chunk.strip())
            for p in parts:
                p = p.strip()
                if p:
                    segs.append(p)
    return segs


def _pack_segments(segments: list[str], target_min: int = 35, target_max: int = 75) -> list[str]:
    """Greedily pack consecutive sentences into discourse chunks targeting [target_min, target_max] words."""
    out: list[str] = []
    buf: list[str] = []
    buf_w = 0
    for seg in segments:
        w = len(alpha_words(seg))
        if buf and buf_w >= target_min and buf_w + w > target_max:
            out.append(" ".join(buf))
            buf, buf_w = [seg], w
        else:
            buf.append(seg)
            buf_w += w
            if buf_w >= target_max:
                out.append(" ".join(buf))
                buf, buf_w = [], 0
    if buf:
        # Merge tiny trailing remainder (< 15 words) into previous chunk when it fits reasonably
        if out and buf_w < 15 and len(alpha_words(out[-1])) + buf_w <= target_max + 20:
            out[-1] = out[-1] + " " + " ".join(buf)
        else:
            out.append(" ".join(buf))
    return out


def _ref_span(refs: list[str]) -> str:
    return refs[0] if len(refs) == 1 else f"{refs[0]}..{refs[-1]}"


def normalize_edition(
    edition_id: str,
    units: list[dict[str, Any]],
    *,
    fine_median: int = 10,
    coarse_median: int = 75,
    outlier_split_words: int = 120,
    merge_min_words: int = 18,
    merge_max_words: int = 55,
    split_min_words: int = 35,
    split_max_words: int = 75,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Clean and granularity-normalize one edition's ordered units.

    Each input unit must provide: id, pos, section, ref, text.
    Returns (analysis_units, quarantined, stats).
    """
    body: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    for u in units:
        raw = u.get("text") or ""
        cleaned = clean_text(raw)
        kind = classify_unit(raw, cleaned)
        if kind != "body":
            quarantined.append({"unit_id": u["id"], "ref": u.get("ref", ""), "reason": kind, "raw": raw[:120]})
            continue
        body.append({
            "id": u["id"],
            "pos": u.get("pos", 0),
            "section": u.get("section") or "",
            "ref": u.get("ref") or "",
            "text": cleaned,
            "words": len(alpha_words(cleaned)),
            "ocr_noise": ocr_noise_rate(cleaned),
        })

    if not body:
        return [], quarantined, {"mode": "empty", "raw_units": len(units), "quarantined": len(quarantined), "analysis_units": 0}

    med = statistics.median(u["words"] for u in body)
    if med <= fine_median:
        mode = "merge_fine"
    elif med >= coarse_median:
        mode = "split_coarse"
    else:
        mode = "keep_verse"

    out: list[dict[str, Any]] = []

    def emit(section: str, refs: list[str], src_ids: list[str], text: str, sub_idx: int | None = None):
        flat = re.sub(r"\s+", " ", text).strip()
        if not flat:
            return
        suffix = f"#{sub_idx}" if sub_idx is not None else ""
        ref_label = _ref_span(refs) + suffix
        out.append({
            "id": f"{edition_id}::a{len(out) + 1}",
            "edition_id": edition_id,
            "pos": len(out),
            "section": section,
            "ref_span": ref_label,
            "source_unit_ids": list(src_ids),
            "text": flat,
            "words": len(alpha_words(flat)),
            "ocr_noise": round(ocr_noise_rate(flat), 4),
        })

    if mode == "merge_fine":
        buf: list[dict[str, Any]] = []
        buf_w = 0

        def flush():
            nonlocal buf, buf_w
            if not buf:
                return
            emit(
                buf[0]["section"],
                [x["ref"] for x in buf],
                [x["id"] for x in buf],
                " ".join(x["text"] for x in buf),
            )
            buf, buf_w = [], 0

        for u in body:
            if buf and u["section"] != buf[0]["section"]:
                flush()
            if buf and buf_w + u["words"] > merge_max_words:
                flush()
            buf.append(u)
            buf_w += u["words"]
            if (buf_w >= merge_min_words and _SENT_END.search(u["text"])) or buf_w >= merge_max_words:
                flush()
        flush()
    else:
        for u in body:
            should_split = (mode == "split_coarse" and u["words"] > split_max_words) or (u["words"] >= outlier_split_words)
            if should_split:
                segs = _split_sentences(u["text"])
                chunks = _pack_segments(segs, target_min=split_min_words, target_max=split_max_words)
                if len(chunks) > 1:
                    for idx, ch in enumerate(chunks, 1):
                        emit(u["section"], [u["ref"]], [u["id"]], ch, sub_idx=idx)
                else:
                    emit(u["section"], [u["ref"]], [u["id"]], u["text"])
            else:
                emit(u["section"], [u["ref"]], [u["id"]], u["text"])

    out_words = [x["words"] for x in out]
    stats = {
        "mode": mode,
        "raw_units": len(units),
        "quarantined": len(quarantined),
        "analysis_units": len(out),
        "raw_median_words": round(med, 1),
        "out_median_words": round(statistics.median(out_words), 1) if out_words else 0.0,
        "out_p90_words": int(sorted(out_words)[int(0.9 * (len(out_words) - 1))]) if out_words else 0,
        "ocr_flagged_units": sum(1 for x in out if x["ocr_noise"] > 0.02),
    }
    return out, quarantined, stats
