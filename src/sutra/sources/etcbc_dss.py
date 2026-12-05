"""CACCHT / ETCBC Dead Sea Scrolls: Martin Abegg's transcriptions in ETCBC transliteration,
tokens grouped by manuscript line."""

import itertools

from ..parsers.counts import exact
from ..source import Edition

BASE = "https://raw.githubusercontent.com/ETCBC/dss/0b7774a72b6d0e91712aa2156d2a1d354f1f5e6d/import/"
RIGHTS = "CC BY-NC 4.0, CACCHT / ETCBC and Martin Abegg. Tokens grouped by manuscript line."
EDITOR = "CACCHT / ETCBC, Abegg transcription, ETCBC transliteration"

EDITIONS = [
    Edition(
        "pesher",
        "Habakkuk Pesher (1QpHab)",
        "Judaism",
        "Dead Sea Scrolls",
        EDITOR,
        "he-Latn",
        "Qumran commentary, non-biblical Dead Sea Scroll",
        RIGHTS,
        BASE + "1QpHab/dss_out",
    ),
    Edition(
        "1qisaa",
        "Great Isaiah Scroll (1QIsaᵃ)",
        "Judaism",
        "Dead Sea Scrolls",
        EDITOR,
        "he-Latn",
        "Qumran biblical manuscript",
        RIGHTS,
        BASE + "1Qisaa/dss_out",
    ),
]
GAPS = [
    "1QpHab is a transliterated manuscript witness. The registry has no English edition of this scroll."
]


def lines(raw):
    rows = (row.split("\t") for row in raw.decode().splitlines() if row.strip())
    for ref, tokens in itertools.groupby(rows, key=lambda row: row[1]):
        yield ref, " ".join(row[2] for row in tokens)


def units(edition, raw):
    for ref, text in lines(raw):
        yield "Column " + ref.split()[1], ref, text


def inventory(edition, raw, rows):
    return exact(edition, list(lines(raw)), rows)
