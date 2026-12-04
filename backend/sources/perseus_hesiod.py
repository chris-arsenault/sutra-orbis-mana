"""Perseus Digital Library: Hesiod's Theogony and Works and Days in Greek and in Hugh G.
Evelyn-White's 1914 translation."""

from ..parsers.counts import counted
from ..parsers.tei import body_lines, book_lines
from ..source import Edition

PERSEUS = "https://raw.githubusercontent.com/PerseusDL/canonical-greekLit/cc8a039fd0cecbf2d03738b8bf013f0335595303/data/"

EDITIONS = [
    Edition(
        code + "-hesiod-" + lang,
        title,
        "Greek and Roman",
        "Hesiod",
        "Hugh G. Evelyn-White, 1914, Perseus",
        lang,
        "Hesiod",
        "Perseus Digital Library, CC BY-SA 4.0. https://www.perseus.tufts.edu/",
        PERSEUS + f"tlg0020/{code}/tlg0020.{code}.perseus-{version}.xml",
    )
    for code, title in [("tlg001", "Theogony"), ("tlg002", "Works and Days")]
    for lang, version in [("en", "eng2"), ("grc", "grc2")]
]


def units(edition, raw):
    return book_lines(edition, raw)


def inventory(edition, raw, rows):
    return counted(edition, len(body_lines(raw)), rows)
