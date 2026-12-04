"""Electronic Text Corpus of Sumerian Literature 1.7.4: The Flood story, English translation."""

from bs4 import BeautifulSoup

from ..parsers.counts import references
from ..source import Edition

EDITIONS = [
    Edition(
        "sumer",
        "The Flood story",
        "Mesopotamian",
        "Sumerian Flood story",
        "ETCSL 1.7.4, Oxford",
        "en",
        "Literary composition preserved in fragments",
        "Local scholarly use. © J. A. Black, G. Cunningham, E. Flückiger-Hawker, E. Robson, J. Taylor and G. Zólyomi, ETCSL, Oxford 1998–2001.",
        "https://etcsl.orinst.ox.ac.uk/section1/tr174.htm",
        "909b33e79569b07ec84da068d52cde6f0cb1368ac846e10e6ab8e25ab6af7c36",
    )
]


def units(edition, raw):
    # ETCSL uses literal &X; markers for unidentified signs.
    page = BeautifulSoup(raw.replace(b"&X;", b"&amp;X;"), "html.parser")
    for anchor in page.select("p a[name^=para]"):
        section = anchor.find_previous("h3").get_text(strip=True)[-1]
        ref = anchor.get_text(strip=True)
        container = anchor.parent
        anchor.extract()
        yield section, f"{section} {ref}", container.get_text()


def inventory(edition, raw, rows):
    page = BeautifulSoup(raw, "html.parser")
    return references(
        edition,
        [
            anchor.find_previous("h3").get_text(strip=True)[-1]
            + " "
            + anchor.get_text(strip=True)
            for anchor in page.select("p a[name^=para]")
        ],
        rows,
    )
