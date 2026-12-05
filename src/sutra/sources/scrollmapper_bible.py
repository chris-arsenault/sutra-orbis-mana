"""Scrollmapper bible_databases: JPS 1917, Douay-Rheims (Challoner), KJV with Apocrypha,
Westminster Leningrad Codex and Textus Receptus, one edition per book."""

import json
from collections import Counter
from functools import lru_cache

from ..parsers.counts import exact
from ..source import Edition

BIBLE = "https://raw.githubusercontent.com/scrollmapper/bible_databases/59b18c5af5845728c275d5b7178ad0d024172b1f/formats/json/"
PD = "Historical edition, public domain in the US."
DRC = "Douay-Rheims, Challoner revision"

HEBREW_BOOKS = "Genesis|Exodus|Leviticus|Numbers|Deuteronomy|Joshua|Judges|Ruth|I Samuel|II Samuel|I Kings|II Kings|I Chronicles|II Chronicles|Ezra|Nehemiah|Esther|Job|Psalms|Proverbs|Ecclesiastes|Song of Solomon|Isaiah|Jeremiah|Lamentations|Ezekiel|Daniel|Hosea|Joel|Amos|Obadiah|Jonah|Micah|Nahum|Habakkuk|Zephaniah|Haggai|Zechariah|Malachi".split(
    "|"
)
NT_BOOKS = "Matthew|Mark|Luke|John|Acts|Romans|I Corinthians|II Corinthians|Galatians|Ephesians|Philippians|Colossians|I Thessalonians|II Thessalonians|I Timothy|II Timothy|Titus|Philemon|Hebrews|James|I Peter|II Peter|I John|II John|III John|Jude|Revelation of John".split(
    "|"
)
DEUTERO = "Tobit|Judith|Wisdom|Sirach|Baruch|I Maccabees|II Maccabees".split("|")
APPENDIX = "I Esdras|II Esdras|Prayer of Manasses".split("|")

# Book inventory of each distribution file. The TR file carries empty Old Testament
# scaffolding; its published text is the New Testament.
COLLECTIONS = {
    "JPS": HEBREW_BOOKS,
    "DRC": HEBREW_BOOKS + DEUTERO + NT_BOOKS + APPENDIX + ["Additional Psalm", "Laodiceans"],
    "KJVA": HEBREW_BOOKS
    + NT_BOOKS
    + DEUTERO
    + APPENDIX
    + ["Additions to Esther", "Prayer of Azariah", "Susanna", "Bel and the Dragon"],
    "WLC": HEBREW_BOOKS,
    "TR": HEBREW_BOOKS + NT_BOOKS,
}
TITLES = {
    "JPS": "Jewish Publication Society, 1917",
    "DRC": DRC,
    "KJVA": "King James Version with Apocrypha",
}
CHECKSUMS = {
    "WLC": "9e126b91beee6feb87378b7bb84092093c2f76752cf0f043f3c81b611a3473fa",
    "TR": "dd3e5782f2b2b0b00013d3e85ca164e891a066f439c90dc2e4ba619410c068a4",
}
# Editions cited before the full collections were added keep their identifiers.
NAMED = {
    ("JPS", "Genesis"): ("gen-jps", "Torah"),
    ("DRC", "Genesis"): ("gen-drc", "Catholic Old Testament"),
    ("DRC", "Mark"): ("mark", "Canonical Gospel"),
    ("DRC", "Matthew"): ("matt", "Canonical Gospel"),
    ("DRC", "Tobit"): ("tobit", "Deuterocanonical in Catholic usage"),
    ("KJVA", "Prayer of Manasses"): (
        "manasses",
        "Apocrypha in this edition; one continuous prayer",
    ),
}


def family(tradition, work):
    if tradition == "Judaism":
        return "Tanakh"
    if work in NT_BOOKS:
        return "New Testament"
    return "Old Testament" if work in HEBREW_BOOKS else "Apocrypha"


def translated(collection, work):
    key, status = NAMED.get((collection, work), (None, None))
    tradition = "Judaism" if collection == "JPS" else "Christianity"
    if not status:
        if collection == "JPS":
            status = "Tanakh"
        elif work in NT_BOOKS:
            status = "New Testament"
        elif work in HEBREW_BOOKS:
            status = "Old Testament"
        elif collection == "DRC" and work in DEUTERO:
            status = "Catholic deuterocanon"
        else:
            status = (
                "Appendix in source" if collection == "DRC" else "Apocrypha in this edition"
            )
    return Edition(
        key or collection.lower() + "-" + work.lower().replace(" ", "-"),
        work,
        tradition,
        family(tradition, work),
        TITLES[collection],
        "en",
        status,
        PD,
        BIBLE + collection + ".json",
    )


def original(collection, work):
    tradition, language, title, fam = {
        "WLC": ("Judaism", "hbo", "Westminster Leningrad Codex", "Tanakh"),
        "TR": ("Christianity", "grc", "Textus Receptus, 1550/1894", "New Testament"),
    }[collection]
    return Edition(
        collection.lower() + "-" + work.lower().replace(" ", "-"),
        work,
        tradition,
        fam,
        title,
        language,
        fam,
        "Historical biblical text, Scrollmapper distribution. Source notice accompanies the artifact.",
        BIBLE + collection + ".json",
        CHECKSUMS[collection],
    )


EDITIONS = [
    *(translated(c, w) for c in ("JPS", "DRC", "KJVA") for w in COLLECTIONS[c]),
    *(original("WLC", w) for w in HEBREW_BOOKS),
    *(original("TR", w) for w in NT_BOOKS),
]
BLANK_OK = True
GAPS = ["Blank references supplied by an edition remain visible as source gaps."]


@lru_cache(maxsize=2)
def books(raw):
    return json.loads(raw)["books"]


def units(edition, raw):
    book = next(b for b in books(raw) if b["name"] == edition.work)
    for chapter in book["chapters"]:
        n = chapter["chapter"]
        for row in chapter["verses"]:
            yield str(n), f"{n}:{row['verse']}", row["text"]


def inventory(edition, raw, rows):
    collection = edition.url.rsplit("/", 1)[1].split(".")[0]
    if Counter(b["name"] for b in books(raw)) != Counter(COLLECTIONS[collection]):
        raise ValueError(f"{collection} book inventory differs from the source")
    book = next(b for b in books(raw) if b["name"] == edition.work)
    return exact(
        edition,
        [
            (f"{chapter['chapter']}:{v['verse']}", v["text"])
            for chapter in book["chapters"]
            for v in chapter["verses"]
        ],
        rows,
    )


def ALIGN(edition):
    return "Genesis" if edition.id in ("gen-jps", "gen-drc") else None

