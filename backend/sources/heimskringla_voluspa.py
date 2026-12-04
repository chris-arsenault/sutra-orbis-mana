"""Heimskringla.no: Völuspá in Old Norse, the Codex Regius text (Guðni Jónsson, Eddukvæði) and the
Hauksbók recension, each with its witness-specific stanza numbering."""

import re

from bs4 import BeautifulSoup

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        key,
        "Völuspá",
        "Norse",
        "Poetic Edda",
        editor,
        "non",
        "Poetic Edda, witness-specific stanza numbering",
        "Old Norse primary text. Heimskringla digital edition, local reference use.",
        "https://heimskringla.no/wiki/" + path,
        checksum,
    )
    for key, path, editor, checksum in [
        ("voluspa-on", "V%C3%B6lusp%C3%A1", "Guðni Jónsson, Eddukvæði, Heimskringla revision 60154", "1341b7671d1d5bd73cc806189b26741bee517cf4c3d91db80334f23cc297de83"),
        ("voluspa-hauksbok", "V%C3%B6lusp%C3%A1_%28Hauksb%C3%B3k%29", "Hauksbók recension, Heimskringla revision 62576", "37df0986bd92c8896fe516f580c733d1eddcfcd89300623250059871e65d8f75"),
    ]
]
STANZAS = {"voluspa-on": 66, "voluspa-hauksbok": 56}


def units(edition, raw):
    page = BeautifulSoup(raw, "html5lib").select_one(".mw-parser-output")
    for note in page.select("sup.reference"):
        note.decompose()
    ref = None
    lines = []
    for dd in page.select("dl dd"):
        if dd.find("dl"):
            continue
        value = dd.get_text(strip=True)
        if re.fullmatch(r"\d+[a-z]?\.", value):
            if ref:
                yield "Völuspá", ref, "\n".join(lines)
            ref = value[:-1]
            lines = []
        elif ref and value:
            lines.append(value)
    if ref:
        yield "Völuspá", ref, "\n".join(lines)


def inventory(edition, raw, rows):
    return counted(edition, STANZAS[edition.id], rows)
