"""Four-level corpus hierarchy: Tradition -> Text -> Version -> Source.

Pure-stdlib module (safe to import inside the slim AWS Lambda runtime without bs4 or sutra.sources).
Maps every ingested `edition_id` (`Source`) cleanly into:
  1. Tradition      — historical/cultural lineage (plus lineage group such as `Abrahamic`)
  2. Text           — canonical work or scripture (e.g. Christian Bible, Epic of Gilgamesh)
  3. Version        — coherent translation, recension, or original-language witness of a Text
  4. Source         — raw acquirable file / URL / SHA-256 / parser target (`= silver_editions.id`)

Overlap invariant:
  Each Source declares a `canonical_part` (e.g. `bible:genesis`, `gilgamesh:tablet-xi`,
  `poetic-edda:*`, `poetic-edda:voluspa`). Two sources overlap whenever their `canonical_part`
  keys match or one is a whole-text wildcard (`<prefix>:*`) covering the other (`<prefix>:<part>`).
  In cross-tradition discovery and clustering, each `canonical_part` enters at most once via its
  designated primary analysis version — preventing KJV vs. Douay-Rheims vs. JPS vs. Greek from
  matching each other or double-counting a tradition.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

ABRAHAMIC_TRADITIONS = frozenset({"Judaism", "Christianity", "Islam"})

_ROMAN_ORDER = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6,
    "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12,
    "SCHØYEN": 4,
}

_BIBLE_ORDER = {
    name: idx
    for idx, name in enumerate(
        (
            "genesis", "exodus", "leviticus", "numbers", "deuteronomy", "joshua", "judges", "ruth",
            "i-samuel", "ii-samuel", "i-kings", "ii-kings", "i-chronicles", "ii-chronicles",
            "ezra", "nehemiah", "esther", "job", "psalms", "proverbs", "ecclesiastes",
            "song-of-solomon", "isaiah", "jeremiah", "lamentations", "ezekiel", "daniel",
            "hosea", "joel", "amos", "obadiah", "jonah", "micah", "nahum", "habakkuk",
            "zephaniah", "haggai", "zechariah", "malachi",
            "tobit", "judith", "additions-to-esther", "wisdom", "sirach", "baruch",
            "letter-of-jeremiah", "prayer-of-azariah", "susanna", "bel-and-the-dragon",
            "prayer-of-manasses", "i-maccabees", "ii-maccabees", "i-esdras", "ii-esdras",
            "additional-psalm", "laodiceans",
            "matthew", "mark", "luke", "john", "acts", "romans", "i-corinthians",
            "ii-corinthians", "galatians", "ephesians", "philippians", "colossians",
            "i-thessalonians", "ii-thessalonians", "i-timothy", "ii-timothy", "titus",
            "philemon", "hebrews", "james", "i-peter", "ii-peter", "i-john", "ii-john",
            "iii-john", "jude", "revelation",
        ),
        1,
    )
}

# Primary English analysis versions when multiple overlapping versions exist for a canonical part.
PRIMARY_ANALYSIS_VERSIONS = frozenset({
    "tanakh:jps",
    "christian-bible:drc",
    "epic-of-gilgamesh:ebl-en",
    "enuma-elish:ebl-en",
    "atrahasis:ebl-en",
    "pali-canon:sujato-en",
    "pali-canon:muller-en",
    "homeric-hymns:evelyn-white-en",
    "hesiod-theogony:evelyn-white-en",
    "hesiod-works-and-days:evelyn-white-en",
    "avesta-yasna:mills-en",
    "nihon-shoki:aston-en",
    "poetic-edda:bellows-en",
    "mahabharata:gita-arnold",
    "islam-quran:q-pick",
    "mesoamerican-popol-vuh:popol",
    "mandaeism-mandaean-book-of-john:john-mandaean",
    "jainism-uttarajjhaya:uttara-jacobi",
    "confucianism-analects:analects-legge",
    "sikhism-guru-granth-sahib:sggs-en",
})

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_EBL_RE = re.compile(r"^ebl-(1|2|4)-([^-]+)-(en|akk-Latn)$")
_PALI_DN_RE = re.compile(r"^dn(\d+)-(en|pli)$")
_AVESTAN_Y_RE = re.compile(r"^avestan-y(\d+)(?:to(\d+))?$")
_HYMN_RE = re.compile(r"^hymn-(\d+)$")


@dataclass(frozen=True)
class SourceMeta:
    """Normalized 4-level placement of one raw ingested Source (`edition_id`)."""

    source_id: str
    tradition: str
    lineage: str
    text_id: str
    text_title: str
    version_id: str
    version_label: str
    language: str
    canonical_part: str
    part_label: str
    part_order: int
    is_primary_analysis: bool


def slug(value: str) -> str:
    """Stable ASCII slug for IDs and canonical part keys."""
    s = (value or "").lower()
    replacements = {
        "ā": "a", "ī": "i", "ū": "u", "ṛ": "r", "ṅ": "n", "ñ": "n", "ṭ": "t", "ḍ": "d",
        "ṇ": "n", "ś": "s", "ṣ": "s", "ḥ": "h", "ṃ": "m", "ö": "o", "ø": "o", "á": "a",
        "é": "e", "í": "i", "ó": "o", "ú": "u", "ē": "e", "ō": "o", "’": "", "'": "",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return _NON_ALNUM_RE.sub("-", s).strip("-") or "unknown"


def _field(row: Any, name: str, default: str = "") -> str:
    if isinstance(row, dict):
        val = row.get(name, default)
        return "" if val is None else str(val)
    val = getattr(row, name, default)
    return "" if val is None else str(val)


def _lineage_for(tradition: str) -> str:
    return "Abrahamic" if tradition in ABRAHAMIC_TRADITIONS else tradition


def _classify_bible(eid: str, trad: str, fam: str, work: str, ed: str, lang: str) -> SourceMeta | None:
    if trad == "Judaism" and (fam in ("Tanakh", "Torah") or eid == "gen-jps" or eid.startswith(("jps-", "wlc-"))):
        book_slug = slug(work)
        if eid == "gen-jps" or eid.startswith("jps-"):
            vid, vlbl = "tanakh:jps", "Jewish Publication Society (1917)"
        elif eid.startswith("wlc-"):
            vid, vlbl = "tanakh:wlc", "Westminster Leningrad Codex"
        else:
            vid, vlbl = f"tanakh:{eid}", ed
        return SourceMeta(
            eid, trad, "Abrahamic", "tanakh", "Hebrew Bible (Tanakh)", vid, vlbl, lang,
            f"bible:{book_slug}", work, _BIBLE_ORDER.get(book_slug, 99),
            vid in PRIMARY_ANALYSIS_VERSIONS,
        )

    if trad == "Christianity" and fam in ("Old Testament", "New Testament", "Apocrypha"):
        book_slug = slug(work)
        if eid.startswith("kjva-"):
            vid, vlbl = "christian-bible:kjva", "King James Version with Apocrypha"
        elif eid.startswith("drc-") or eid in ("gen-drc", "mark", "matt"):
            vid, vlbl = "christian-bible:drc", "Douay-Rheims (Challoner)"
        elif eid.startswith("tr-"):
            vid, vlbl = "christian-bible:tr", "Textus Receptus (Greek)"
        else:
            vid, vlbl = f"christian-bible:{eid}", ed
        # Old Testament books inside Christian Bible stay secondary to Judaism's JPS Tanakh for canonical_part dedup.
        is_primary = vid in PRIMARY_ANALYSIS_VERSIONS and fam == "New Testament"
        return SourceMeta(
            eid, trad, "Abrahamic", "christian-bible", "Christian Bible", vid, vlbl, lang,
            f"bible:{book_slug}", work, _BIBLE_ORDER.get(book_slug, 99),
            is_primary,
        )
    return None


def _classify_ebl(eid: str, trad: str, lang: str) -> SourceMeta | None:
    m = _EBL_RE.match(eid)
    if not m:
        return None
    code, tab, elang = m.groups()
    work_map = {
        "1": ("atrahasis", "Atrahasis", "Old Babylonian"),
        "2": ("enuma-elish", "Enūma Eliš", "Standard Babylonian"),
        "4": ("epic-of-gilgamesh", "Epic of Gilgamesh", "Standard Babylonian"),
    }
    tid, ttitle, era = work_map[code]
    if elang == "en":
        vid, vlbl = f"{tid}:ebl-en", f"eBL {era} (English)"
    else:
        vid, vlbl = f"{tid}:ebl-akk", f"eBL {era} (Akkadian)"
    order = _ROMAN_ORDER.get(tab.upper(), 99)
    return SourceMeta(
        eid, trad, trad, tid, ttitle, vid, vlbl, lang,
        f"{tid}:tablet-{slug(tab)}", f"Tablet {tab}", order,
        vid in PRIMARY_ANALYSIS_VERSIONS,
    )


def _classify_pali_and_greek(eid: str, trad: str, fam: str, work: str, ed: str, lang: str) -> SourceMeta | None:
    if trad == "Buddhism" and fam == "Pali Canon":
        m = _PALI_DN_RE.match(eid)
        if m:
            num, plang = int(m.group(1)), m.group(2)
            vid, vlbl = (
                ("pali-canon:sujato-en", "Bhikkhu Sujato (SuttaCentral)")
                if plang == "en"
                else ("pali-canon:mahasangiti-pli", "Mahāsaṅgīti (Pāli)")
            )
            return SourceMeta(
                eid, trad, trad, "pali-canon", "Pāli Canon", vid, vlbl, lang,
                f"pali:dn{num}", work, num, vid in PRIMARY_ANALYSIS_VERSIONS,
            )
        if eid in ("mn-en", "mn-pli"):
            vid, vlbl = (
                ("pali-canon:sujato-en", "Bhikkhu Sujato (SuttaCentral)")
                if eid == "mn-en"
                else ("pali-canon:mahasangiti-pli", "Mahāsaṅgīti (Pāli)")
            )
            return SourceMeta(
                eid, trad, trad, "pali-canon", "Pāli Canon", vid, vlbl, lang,
                "pali:mn26", work, 126, vid in PRIMARY_ANALYSIS_VERSIONS,
            )
        if eid == "dhammapada":
            return SourceMeta(
                eid, trad, trad, "pali-canon", "Pāli Canon", "pali-canon:muller-en",
                "F. Max Müller (Dhammapada)", lang, "pali:dhammapada", work, 200, True,
            )

    if trad == "Greek and Roman" and fam == "Homeric hymns":
        mh = _HYMN_RE.match(eid)
        order = int(mh.group(1)) if mh else 33
        return SourceMeta(
            eid, trad, trad, "homeric-hymns", "Homeric Hymns", "homeric-hymns:evelyn-white-en",
            "Hugh G. Evelyn-White (1914)", lang, f"homeric-hymns:{eid}", work, order, True,
        )

    if eid.startswith(("tlg001-hesiod-", "tlg002-hesiod-")):
        is_theo = eid.startswith("tlg001")
        tid = "hesiod-theogony" if is_theo else "hesiod-works-and-days"
        ttitle = "Theogony" if is_theo else "Works and Days"
        is_en = eid.endswith("-en")
        vid = f"{tid}:evelyn-white-en" if is_en else f"{tid}:evelyn-white-grc"
        vlbl = "Hugh G. Evelyn-White (1914, English)" if is_en else "Hugh G. Evelyn-White (1914, Greek)"
        return SourceMeta(
            eid, trad, trad, tid, ttitle, vid, vlbl, lang,
            f"{tid}:*", ttitle, 1, is_en,
        )
    return None


def _classify_special_collections(eid: str, trad: str, fam: str, work: str, ed: str, lang: str) -> SourceMeta | None:
    if trad == "Zoroastrianism" and fam == "Avesta":
        if eid == "yasna":
            return SourceMeta(
                eid, trad, trad, "avesta-yasna", "Avesta: Yasna", "avesta-yasna:mills-en",
                "Mills / Peterson Digital Edition", lang, "avesta-yasna:*", "Yasna (complete)", 1, True,
            )
        ma = _AVESTAN_Y_RE.match(eid)
        if ma:
            start_ch = int(ma.group(1))
            end_ch = ma.group(2)
            lbl = f"Yasna {start_ch}–{end_ch}" if end_ch else f"Yasna {start_ch}"
            return SourceMeta(
                eid, trad, trad, "avesta-yasna", "Avesta: Yasna", "avesta-yasna:geldner-ae",
                "Geldner Avestan (Peterson)", lang, f"avesta-yasna:y{start_ch}", lbl, start_ch + 1, False,
            )

    if eid in ("nihongi1", "nihongi2"):
        vol = 1 if eid == "nihongi1" else 2
        return SourceMeta(
            eid, trad, trad, "nihon-shoki", "Nihon Shoki", "nihon-shoki:aston-en",
            "W. G. Aston (1896)", lang, f"nihon-shoki:vol-{vol}", f"Volume {'I' if vol == 1 else 'II'}", vol, True,
        )

    if trad == "Norse" and fam == "Poetic Edda":
        if eid == "poetic-edda":
            return SourceMeta(
                eid, trad, trad, "poetic-edda", "Poetic Edda", "poetic-edda:bellows-en",
                "Henry Adams Bellows (1923)", lang, "poetic-edda:*", "Complete", 1, True,
            )
        vlbl = "Hauksbók Recension (Old Norse)" if "hauksbok" in eid else "Guðni Jónsson (Old Norse)"
        return SourceMeta(
            eid, trad, trad, "poetic-edda", "Poetic Edda", f"poetic-edda:{eid}",
            vlbl, lang, "poetic-edda:voluspa", "Völuspá", 2, False,
        )

    if trad == "Hinduism" and fam == "Mahabharata":
        if eid == "mahabharata":
            return SourceMeta(
                eid, trad, trad, "mahabharata", "Mahābhārata", "mahabharata:tokunaga-sa",
                "Muneo Tokunaga (GRETIL Sanskrit)", lang, "mahabharata:*", "Books 1–18", 1, False,
            )
        is_en = eid == "gita-arnold"
        return SourceMeta(
            eid, trad, trad, "mahabharata", "Mahābhārata", f"mahabharata:{eid}",
            ed, lang, "mahabharata:bhagavad-gita", "Bhagavad Gītā", 6, is_en,
        )

    if trad == "Egyptian" and fam == "Pyramid Texts":
        split_name = eid.removeprefix("pyramid-")
        order = {"train": 1, "dev": 2, "test": 3}.get(split_name, 9)
        return SourceMeta(
            eid, trad, trad, "pyramid-texts", "Pyramid Texts", "pyramid-texts:ujaen-egy",
            "UJaen Treebank (Transliterated Egyptian)", lang, f"pyramid-texts:{split_name}",
            f"Split: {split_name}", order, False,
        )

    if trad == "Egyptian" and fam == "Coffin Texts":
        return SourceMeta(
            eid, trad, trad, "coffin-texts", "Coffin Texts", "coffin-texts:hierojax-egy",
            "Serge Rosmorduc (HieroJax)", lang, f"coffin-texts:{slug(eid)}", work, 1 if "160" in eid else 2, False,
        )
    return None


def classify_edition(row: Any) -> SourceMeta:
    """Classify any registered Edition or silver_editions row into Tradition -> Text -> Version -> Source."""
    eid = _field(row, "id")
    trad = _field(row, "tradition")
    fam = _field(row, "family")
    work = _field(row, "work") or eid
    ed = _field(row, "edition") or eid
    lang = _field(row, "language")

    for fn in (
        lambda: _classify_bible(eid, trad, fam, work, ed, lang),
        lambda: _classify_ebl(eid, trad, lang),
        lambda: _classify_pali_and_greek(eid, trad, fam, work, ed, lang),
        lambda: _classify_special_collections(eid, trad, fam, work, ed, lang),
    ):
        found = fn()
        if found is not None:
            return found

    # Default clean mapping for standalone texts and multi-witness works sharing (tradition, work)
    # e.g. Qur'an (q-ar, q-pick, q-rod), Popol Vuh (popol, popol-kiche), Analects, Uttarajjhāyā, Kojiki, SGGS.
    trad_slug = slug(trad)
    work_slug = slug(work)
    tid = f"{trad_slug}-{work_slug}"
    vid = f"{tid}:{eid}"
    is_en = lang.lower() in ("en", "english")
    # If this text has an explicitly named primary version, honor it; else English standalone defaults primary.
    has_explicit_primary = any(p.startswith(f"{tid}:") for p in PRIMARY_ANALYSIS_VERSIONS)
    is_primary = (vid in PRIMARY_ANALYSIS_VERSIONS) if has_explicit_primary else is_en
    return SourceMeta(
        eid, trad, _lineage_for(trad), tid, work, vid, ed, lang,
        f"{tid}:*", work, 1, is_primary,
    )


def parts_overlap(part_a: str, part_b: str) -> bool:
    """True if two canonical_part keys cover overlapping underlying verses/chapters/poems."""
    if not part_a or not part_b:
        return False
    if part_a == part_b:
        return True
    if part_a.endswith(":*"):
        return part_b.startswith(part_a[:-1])
    if part_b.endswith(":*"):
        return part_a.startswith(part_b[:-1])
    return False


def select_primary_sources(rows: list[Any]) -> list[tuple[Any, SourceMeta]]:
    """Select at most one source per canonical_part for analysis, preventing duplicate-translation overlap."""
    annotated = [(r, classify_edition(r)) for r in rows]
    # Primary analysis versions first, then English, then deterministic ID order
    annotated.sort(
        key=lambda item: (
            not item[1].is_primary_analysis,
            item[1].language.lower() not in ("en", "english"),
            item[1].part_order,
            item[1].source_id,
        )
    )
    chosen: list[tuple[Any, SourceMeta]] = []
    covered_parts: list[str] = []
    for row, meta in annotated:
        if any(parts_overlap(meta.canonical_part, cp) for cp in covered_parts):
            continue
        chosen.append((row, meta))
        covered_parts.append(meta.canonical_part)
    return chosen


def build_hierarchy(
    edition_dtos: list[dict[str, Any]],
    roster: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Group flat edition DTOs into a clean `Tradition -> Text -> Version -> Source` tree."""
    roster_by_trad = {r["tradition"]: r for r in (roster or [])}
    trad_texts: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for dto in edition_dtos:
        meta = classify_edition(dto)
        texts_map = trad_texts[meta.tradition]
        if meta.text_id not in texts_map:
            texts_map[meta.text_id] = {
                "id": meta.text_id,
                "title": meta.text_title,
                "tradition": meta.tradition,
                "lineage": meta.lineage,
                "versions": {},
            }
        text_node = texts_map[meta.text_id]
        if meta.version_id not in text_node["versions"]:
            text_node["versions"][meta.version_id] = {
                "id": meta.version_id,
                "label": meta.version_label,
                "language": dto.get("language") or meta.language,
                "is_primary_analysis": meta.is_primary_analysis,
                "sources": [],
            }
        v_node = text_node["versions"][meta.version_id]
        v_node["is_primary_analysis"] = v_node["is_primary_analysis"] or meta.is_primary_analysis
        v_node["sources"].append({
            **dto,
            "meta": asdict(meta),
            "part_label": meta.part_label,
            "part_order": meta.part_order,
            "canonical_part": meta.canonical_part,
        })

    # Ordered traditions: roster order first, then any extra traditions alphabetically
    trad_order = [r["tradition"] for r in (roster or [])]
    for t in sorted(trad_texts):
        if t not in trad_order:
            trad_order.append(t)

    out: list[dict[str, Any]] = []
    for trad in trad_order:
        texts_list = []
        for tnode in sorted(trad_texts.get(trad, {}).values(), key=lambda x: x["title"].lower()):
            versions_list = []
            all_parts: set[str] = set()
            for vnode in tnode["versions"].values():
                srcs = sorted(vnode["sources"], key=lambda s: (s["part_order"], s["part_label"].lower(), s["id"]))
                parts = [s["canonical_part"] for s in srcs]
                all_parts.update(parts)
                versions_list.append({
                    "id": vnode["id"],
                    "label": vnode["label"],
                    "language": vnode["language"],
                    "is_primary_analysis": vnode["is_primary_analysis"],
                    "source_count": len(srcs),
                    "readable": sum(int(s.get("readable") or 0) for s in srcs),
                    "indexed": sum(int(s.get("indexed") or 0) for s in srcs),
                    "splits": sorted({s["split"] for s in srcs if s.get("split")}),
                    "canonical_parts": parts,
                    "sources": srcs,
                })
            versions_list.sort(key=lambda v: (not v["is_primary_analysis"], v["language"] != "English", v["label"].lower()))
            texts_list.append({
                "id": tnode["id"],
                "title": tnode["title"],
                "tradition": trad,
                "lineage": tnode["lineage"],
                "version_count": len(versions_list),
                "source_count": sum(v["source_count"] for v in versions_list),
                "readable": sum(v["readable"] for v in versions_list),
                "indexed": sum(v["indexed"] for v in versions_list),
                "languages": sorted({v["language"] for v in versions_list}),
                "has_overlapping_versions": len(versions_list) > 1,
                "versions": versions_list,
            })
        rinfo = roster_by_trad.get(trad, {})
        out.append({
            "tradition": trad,
            "lineage": _lineage_for(trad),
            "notes": rinfo.get("notes", ""),
            "structure": rinfo.get("structure", ""),
            "text_count": len(texts_list),
            "version_count": sum(t["version_count"] for t in texts_list),
            "source_count": sum(t["source_count"] for t in texts_list),
            "readable": sum(t["readable"] for t in texts_list),
            "texts": texts_list,
        })
    return out
