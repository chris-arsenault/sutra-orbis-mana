"""Claud Field, The Confessions of Al Ghazzali (Deliverance from Error), 1909, Project Gutenberg 58977."""

import re

from ..parsers.counts import counted
from ..parsers.gutenberg import MIRROR
from ..source import Edition

EDITIONS = [
    Edition(
        "ghazali",
        "Deliverance from Error",
        "Islam",
        "Classical theological texts",
        "Claud Field, The Confessions of Al Ghazzali, 1909",
        "en",
        "Theological autobiography",
        "Historical edition, public domain in the US.",
        MIRROR + "5/8/9/7/58977/58977-0.txt",
        "807ce1ee163e40c201fa97880ac8e2080815465b4c510ba685eafbd17bb13e3b",
    )
]


def units(edition, raw):
    body = (
        raw.decode("utf-8-sig")
        .replace("\r\n", "\n")
        .split("\nGHAZZALI’S SEARCH FOR TRUTH\n", 1)[1]
        .split("\nFOOTNOTES\n")[0]
    )
    title = "GHAZZALI’S SEARCH FOR TRUTH"
    n = 0
    for p in re.split(r"\n\s*\n", body.strip()):
        if p.isupper():
            title = " ".join(p.split())
            n = 0
        else:
            n += 1
            yield title, f"{title} ¶{n}", p


def inventory(edition, raw, rows):
    return counted(edition, 107, rows)
