"""Kanseki Repository KR5c0001: Scripture of Constant Clarity and Stillness, Zhengtong Daozang DZ 620."""

import re
from collections import Counter

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        "qingjing",
        "Scripture of Constant Clarity and Stillness",
        "Taoism",
        "Selected Daozang texts",
        "Kanripo KR5c0001, HFL",
        "lzh",
        "Zhengtong Daozang, DZ 620",
        "Historical text, Kanripo, Kyoto University.",
        "https://raw.githubusercontent.com/Kanripo/KR5c0001/cf731b3a131bb5c39c68ca940c050578d564410a/KR5c0001_000.txt",
    )
]


def units(edition, raw):
    folio = None
    count = Counter()
    for line in raw.decode().splitlines():
        if m := re.match(r"<pb:([^>]+)>", line):
            folio = m[1]
        elif folio and (value := line.removesuffix("¶").strip()):
            count[folio] += 1
            yield folio, f"{folio}.{count[folio]}", value


def inventory(edition, raw, rows):
    return counted(edition, 44, rows)
