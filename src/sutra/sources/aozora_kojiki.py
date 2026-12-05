"""Aozora Bunko: Takeda Yūkichi's annotated Kojiki text and modern Japanese translation."""

from bs4 import BeautifulSoup, Comment, NavigableString

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        key,
        "Kojiki",
        "Shinto",
        "Kojiki",
        "Takeda Yūkichi, " + edition,
        language,
        "Japanese chronicle, Aozora Bunko edition",
        "Aozora Bunko historical edition. Source colophon credits editors and transcribers.",
        "https://www.aozora.gr.jp/cards/001518/files/" + path + ".html",
        checksum,
    )
    for key, path, language, edition, checksum in [
        ("kojiki", "51731_50813", "ojp", "Annotated text", "86b44edcd827e27a7fade778e35730333fd63aa4c32dfbcd136f346fce5029bf"),
        ("kojiki-ja", "51732_44768", "ja", "Modern Japanese translation", "147f016fbf936ceea00d2eddc9f183d79ff8e429446157f5368605d2f840e716"),
    ]
]


def units(edition, raw):
    doc = BeautifulSoup(raw.decode("cp932"), "html.parser").select_one(".main_text")
    # Ruby glosses, superscript note markers and notes are apparatus.
    for node in doc.select("rt,rp,sup,.notes"):
        node.decompose()
    for image in doc.select("img"):
        image.replace_with(image.get("alt", ""))
    section = ref = None
    parts = []
    for node in doc.descendants:
        if getattr(node, "name", None) == "a" and "midashi_anchor" in node.get("class", []):
            if parts and ref:
                yield section, ref, "".join(parts).strip()
            section = node.get_text(strip=True)
            ref = node["id"]
            parts = []
        elif (
            isinstance(node, NavigableString)
            and not isinstance(node, Comment)
            and not node.find_parent(["h3", "h4", "h5"])
        ):
            if node.strip():
                parts.append(str(node))
        elif getattr(node, "name", None) == "br" and parts:
            parts.append("\n")
    if parts and ref:
        yield section, ref, "".join(parts).strip()


def inventory(edition, raw, rows):
    return counted(edition, 112, rows)
