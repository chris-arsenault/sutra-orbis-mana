"""Coptic SCRIPTORIUM: the Gospel of Thomas, Nag Hammadi Codex II,2, by saying."""

import re

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        "thomas",
        "Gospel of Thomas",
        "Christianity",
        "Nag Hammadi texts",
        "Paul Dilley and Coptic SCRIPTORIUM, NH II,2",
        "cop",
        "Nag Hammadi Codex II, tractate 2",
        "Coptic SCRIPTORIUM, CC BY. Paul Dilley, Lydia Bremer-McCollum, Caroline T. Schroeder and Amir Zeldes.",
        "https://raw.githubusercontent.com/CopticScriptorium/corpora/6fb51458e7156dd5387c2b2dca207aac1692e4d0/thomas-gospel/thomas.gospel_TT/thomas_gospel.tt",
    )
]


def units(edition, raw):
    chapter = None
    words = []
    for line in raw.decode().splitlines():
        if m := re.match(r'<chapter_n chapter_n="(\d+)">', line):
            if words:
                yield edition.work, chapter, " ".join(words)
            chapter = m[1]
            words = []
        if m := re.match(r'<orig_group orig_group="([^"]*)">', line):
            words.append(m[1])
    if words:
        yield edition.work, chapter, " ".join(words)


def inventory(edition, raw, rows):
    return counted(edition, len(re.findall(rb'<chapter_n chapter_n="\d+">', raw)), rows)
