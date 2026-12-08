"""Rasmus B. Anderson, The Younger Edda (Prose Edda), Project Gutenberg 18947."""

from ..parsers.counts import counted
from ..parsers.gutenberg import html_url, page
from ..source import Edition

EDITIONS = [
    Edition(
        "prose-edda",
        "Prose Edda",
        "Norse",
        "Prose Edda",
        "Rasmus B. Anderson, The Younger Edda",
        "en",
        "Prose Edda",
        "Historical edition, public domain in the US. Project Gutenberg.",
        html_url(18947),
        "e0f3bf75f0bde2548c96aaa5c9ec960e724891c7dc1abe338848fa9621464270",
    )
]


def _section_label(anchor_name: str, heading_text: str) -> str:
    """Turn Project Gutenberg's anchor slug into a readable section title."""
    if anchor_name == "foreword":
        return "Foreword"
    if anchor_name == "gylfe_after":
        return "Afterword to the Fooling of Gylfe"
    if anchor_name == "brage_after":
        return "Afterword to Brage's Talk"
    if anchor_name.startswith("gylfe_"):
        return f"The Fooling of Gylfe {anchor_name[6:]}"
    if anchor_name.startswith("brage_"):
        return f"Brage's Talk {anchor_name[6:]}"
    if anchor_name.startswith("poet_"):
        cleaned = " ".join(heading_text.split()).strip(" .")
        return f"Poetic Diction: {cleaned}" if cleaned else f"Poetic Diction: {anchor_name[5:].title()}"
    return " ".join(heading_text.split()) or anchor_name


def units(edition, raw):
    section = None
    ordinal = 0
    for node in page(raw).find_all(["h2", "h3", "h4", "h5", "p", "span"]):
        if node.name in ("h3", "h4", "h5"):
            anchor = node.find("a", attrs={"name": True})
            if anchor:
                name = anchor["name"]
                if name == "notes":
                    break
                # Sections begin at the foreword; earlier anchors are front matter.
                if name == "foreword" or section:
                    section = _section_label(name, node.get_text(" ", strip=True))
                    ordinal = 0
        if section and node.name == "p":
            val = node.get_text().strip()
            if val:
                ordinal += 1
                yield section, f"{section} ¶{ordinal}", val


def inventory(edition, raw, rows):
    return counted(edition, 294, rows)
