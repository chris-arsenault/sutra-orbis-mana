"""Herbert A. Giles, Chuang Tzŭ (Zhuangzi), Project Gutenberg 59709."""

import re

from ..parsers.counts import counted
from ..parsers.gutenberg import html_url, page
from ..source import Edition

EDITIONS = [
    Edition(
        "zhuangzi",
        "Zhuangzi",
        "Taoism",
        "Zhuangzi",
        "Herbert A. Giles",
        "en",
        "Zhuangzi",
        "Historical edition, public domain in the US. Project Gutenberg.",
        html_url(59709),
        "f181500cd4580b49ce801a83f3dc195504eebba9b33c33ab250e67fdd1fec035",
    )
]


def units(edition, raw):
    section = None
    ordinal = 0
    for node in page(raw).find_all(["h2", "h3", "h4", "h5", "p", "span"]):
        if node.name == "h2":
            title = node.get_text(" ", strip=True)
            section = title if re.fullmatch(r"CHAPTER [IVXL]+\.", title) else None
            ordinal = 0
        if section and node.name == "p":
            # Block quotations and the translator's chapter summaries are not the text.
            if node.find_parent(class_="blockquot") or "ph3" in node.get("class", []):
                continue
            val = node.get_text().strip()
            if val:
                ordinal += 1
                yield section, f"{section} ¶{ordinal}", val


def inventory(edition, raw, rows):
    return counted(edition, 2408, rows)
