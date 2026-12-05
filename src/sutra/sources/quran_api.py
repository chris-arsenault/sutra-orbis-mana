"""Quran API (fawazahmed0): Pickthall and Rodwell translations and the Uthmani Arabic text."""

import json

from ..parsers.counts import exact
from ..source import Edition

QURAN = "https://raw.githubusercontent.com/fawazahmed0/quran-api/93e6f64925ae76273520d636fcaaf061129f2316/editions/"
PD = "Historical edition, public domain in the US."


def quran(key, label, language, status, rights, filename):
    return Edition(
        key, "Qur’an", "Islam", "Quran", label, language, status, rights, QURAN + filename + ".json"
    )


EDITIONS = [
    quran(
        "q-pick",
        "Marmaduke Pickthall, 1930",
        "en",
        "Translation of the Qur’an",
        PD,
        "eng-mohammedmarmadu",
    ),
    quran(
        "q-rod",
        "J. M. Rodwell, 1861",
        "en",
        "Translation of the Qur’an",
        PD,
        "eng-johnmedowsrodwe",
    ),
    quran(
        "q-ar",
        "Uthmani, Hafs",
        "ar",
        "Arabic Quran",
        "Historical Arabic text, Quran API edition.",
        "ara-quranuthmanihaf",
    ),
]


def units(edition, raw):
    for r in json.loads(raw)["quran"]:
        yield str(r["chapter"]), f"{r['chapter']}:{r['verse']}", r["text"]


def inventory(edition, raw, rows):
    return exact(
        edition,
        [(f"{v['chapter']}:{v['verse']}", v["text"]) for v in json.loads(raw)["quran"]],
        rows,
    )


def ALIGN(edition):
    return "Qur’an"
