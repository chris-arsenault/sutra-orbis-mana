"""BhagavadGita.io (gita/gita): the Sanskrit verse text."""

import json

from ..parsers.counts import exact
from ..source import Edition

EDITIONS = [
    Edition(
        "gita",
        "Bhagavad Gītā",
        "Hinduism",
        "Mahabharata",
        "BhagavadGita.io, Sanskrit verse text",
        "sa",
        "Mahābhārata, smṛti",
        "Ancient Sanskrit text; gita/gita distributed under Unlicense.",
        "https://raw.githubusercontent.com/gita/gita/c6fce39595445768876ddbb8d1268a9c935e1d2b/data/verse.json",
    )
]


def units(edition, raw):
    for r in json.loads(raw):
        chapter, verse = r["chapter_number"], r["verse_number"]
        yield str(chapter), f"{chapter}:{verse}", r["text"]


def inventory(edition, raw, rows):
    return exact(
        edition,
        [(f"{v['chapter_number']}:{v['verse_number']}", v["text"]) for v in json.loads(raw)],
        rows,
    )
