"""P. Le Page Renouf and Édouard Naville, The Egyptian Book of the Dead, Project Gutenberg 69566."""

import re

from ..parsers.counts import counted
from ..parsers.gutenberg import html_url, page
from ..source import Edition

EDITIONS = [
    Edition(
        "dead",
        "Book of the Dead",
        "Egyptian",
        "Book of the Dead",
        "P. Le Page Renouf and Édouard Naville",
        "en",
        "Book of the Dead",
        "Historical edition, public domain in the US. Project Gutenberg.",
        html_url(69566),
        "a8e97c3838065eb0beacc532e665113e0785cefd22f13ef0ee43d31aa26186f0",
    )
]


def units(edition, raw):
    section = None
    ordinal = 0
    for node in page(raw).find_all(["h2", "h3", "h4", "h5", "p", "span"]):
        if node.name == "h2":
            # Chapter headings carry ids ch1, ch2, ...; other h2 headings end the chapter text.
            section = node["id"][2:] if re.match(r"ch\d", node.get("id", "")) else None
            ordinal = 0
        if node.name == "span" and node.get_text(strip=True).lower().strip(".") == "notes":
            section = None
        if section and node.name == "p":
            val = node.get_text().strip()
            if val:
                ordinal += 1
                yield section, f"{section} ¶{ordinal}", val


def inventory(edition, raw, rows):
    return counted(edition, 1822, rows)
