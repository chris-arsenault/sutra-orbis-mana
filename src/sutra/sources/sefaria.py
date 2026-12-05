"""Sefaria export: Talmud Bavli Berakhot (Wikisource) and Bereshit Rabbah in Hebrew and Aramaic."""

import json
from urllib.parse import quote

from bs4 import BeautifulSoup

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        key,
        work,
        "Judaism",
        family,
        version,
        "he-arc",
        family,
        f"{rights}, {version}, via the Sefaria export.",
        "https://storage.googleapis.com/sefaria-export/json/" + quote(path + "/Hebrew/" + version + ".json"),
        checksum,
    )
    for key, work, version, path, checksum, rights, family in [
        ("berakhot", "Berakhot", "Wikisource Talmud Bavli", "Talmud/Bavli/Seder Zeraim/Berakhot", "1cf2687dcc296e236305adc4d4529f380eec14437fe2d373b390250bbe11880f", "CC BY-SA", "Talmud"),
        ("bereshit-rabbah", "Bereshit Rabbah", "Midrash Rabbah -- TE", "Midrash/Aggadah/Midrash Rabbah/Bereshit Rabbah", "6323916c3f30fe8d11ba96a6750f04f41b97150c0ac653a83b17fbf3c9584656", "CC BY-NC", "Midrash"),
    ]
]


def units(edition, raw):
    for i, section in enumerate(json.loads(raw)["text"]):
        # Talmud sections are folio sides: 2a, 2b, ... ; midrash sections are numbered parashot.
        label = f"{i // 2 + 1}{'ab'[i % 2]}" if edition.family == "Talmud" else str(i + 1)
        for n, value in enumerate(section, 1):
            yield label, f"{label}:{n}", BeautifulSoup(value, "html.parser").get_text()


def inventory(edition, raw, rows):
    return counted(edition, sum(map(len, json.loads(raw)["text"])), rows)
