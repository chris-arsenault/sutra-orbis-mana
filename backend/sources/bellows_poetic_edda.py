"""Henry Adams Bellows, The Poetic Edda, 1923, Project Gutenberg 73533."""

from ..parsers.counts import counted
from ..parsers.gutenberg import html_url, page
from ..source import Edition

EDITIONS = [
    Edition(
        "poetic-edda",
        "Poetic Edda",
        "Norse",
        "Poetic Edda",
        "Henry Adams Bellows, 1923",
        "en",
        "Poetic Edda",
        "Historical edition, public domain in the US. Project Gutenberg.",
        html_url(73533),
        "942078b203759b45288479fa48942b243cf9e827d8e9831f800ee2d4cb5406cc",
    )
]


def units(edition, raw):
    for poem in page(raw).select("div.div1[id^=ch]"):
        title = poem.select_one("h2").get_text(strip=True)
        ordinal = 0
        for block in poem.select("div.div2.section"):
            # Bellows' introductions and notes are commentary, not the poem.
            if {"introNote", "endNotes"}.intersection(block.get("class", [])):
                continue
            heading = block.select_one("h2,h3")
            if heading and "NOTES" in heading.get_text().upper():
                continue
            for node in block.select("div.lgouter, p"):
                if node.find_parent(class_="lgouter") or node.find_parent(class_="footnotes"):
                    continue
                value = node.get_text().strip()
                if value:
                    ordinal += 1
                    yield title, node.get("id") or f"{poem['id']} ¶{ordinal}", value


def inventory(edition, raw, rows):
    return counted(edition, 2267, rows)
