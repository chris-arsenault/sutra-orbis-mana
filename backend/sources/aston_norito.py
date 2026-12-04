"""W. G. Aston, Shinto (The Way of the Gods), 1905, Project Gutenberg 46038: the Great
Purification norito (Engishiki, norito 10)."""

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        "oharae",
        "Great Purification (Ōharae)",
        "Shinto",
        "Norito",
        "W. G. Aston, Shinto (The Way of the Gods), 1905",
        "en",
        "Engishiki, norito 10",
        "Historical translation, public domain in the US.",
        "https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/4/6/0/3/46038/46038-0.txt",
        "28b85ec29c13c1446c2c13ab27fc10f191b66e10ab6682c2393196d1f4c6e720",
    )
]


def units(edition, raw):
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    start = text.index("is as follows:--", text.index("The _norito_ (No. 10")) + len("is as follows:--")
    body = text[start : text.index("In addition to the Oho-harahi", start)].strip()
    for n, p in enumerate(body.split("\n\n"), 1):
        yield "Norito 10", f"10 ¶{n}", p


def inventory(edition, raw, rows):
    return counted(edition, 15, rows)
