"""Perseus Digital Library: Ovid's Fasti, Latin text in J. G. Frazer's edition, by book and line."""

from ..parsers.counts import counted
from ..parsers.tei import body_lines, book_lines
from ..source import Edition

EDITIONS = [
    Edition(
        "fasti",
        "Fasti",
        "Greek and Roman",
        "Roman religious calendar",
        "J. G. Frazer, Perseus",
        "la",
        "Roman religious calendar in six books",
        "Perseus Digital Library, CC BY-SA 4.0. https://www.perseus.tufts.edu/",
        "https://raw.githubusercontent.com/PerseusDL/canonical-latinLit/73723c273e0a3da6189d0fe09c0e6d724d87376b/data/phi0959/phi007/phi0959.phi007.perseus-lat2.xml",
    )
]


def units(edition, raw):
    return book_lines(edition, raw)


def inventory(edition, raw, rows):
    return counted(edition, len(body_lines(raw)), rows)
