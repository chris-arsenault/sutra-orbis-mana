"""HieroJax (Mark-Jan Nederhof): Serge Rosmorduc's JSesh transcriptions of two Coffin Text
witnesses, converted to Unicode hieroglyphs with layout controls."""

from bs4 import BeautifulSoup

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        key,
        "Coffin Text " + key[2:5] + ", " + key[5:].upper(),
        "Egyptian",
        "Coffin Texts",
        "Serge Rosmorduc, HieroJax",
        "egy-Egyp",
        "Coffin witness, encoded with Unicode layout controls",
        "CC BY, Serge Rosmorduc. JSesh transcription, converted to Unicode by HieroJax.",
        f"https://raw.githubusercontent.com/nederhof/hierojax/0f755073966c161acd25351ed5b77c9b96569cc7/docs/texts/{key}.html",
    )
    for key in ("CT160s2p", "CT404b5c")
]


def units(edition, raw):
    for n, node in enumerate(BeautifulSoup(raw, "html.parser").select("span.hierojax"), 1):
        yield edition.work, f"{edition.id}.{n}", node.get_text(strip=True)


def inventory(edition, raw, rows):
    return counted(edition, 1, rows)
