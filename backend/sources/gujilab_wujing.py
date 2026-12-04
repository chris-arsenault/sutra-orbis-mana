"""Gujilab Chinese Classical Corpus: the Book of Changes, Book of Rites, Book of Documents and the
Spring and Autumn Annals with the Zuo Commentary."""

import json

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        key,
        title,
        "Confucianism",
        "Five Classics",
        "Gujilab, Chinese Classical Corpus",
        "lzh",
        "Received text with transmitted commentary where present",
        "Ancient Chinese text, Gujilab CC0.",
        f"https://raw.githubusercontent.com/gujilab/chinese-classical-corpus/09a6873e46760f20027e20bf48814f5c5cc05d66/output/wujing/{key}.json",
    )
    for key, title in [
        ("zhouyi", "Book of Changes"),
        ("liji", "Book of Rites"),
        ("shangshu", "Book of Documents"),
        ("zuozhuan", "Spring and Autumn Annals with the Zuo Commentary"),
    ]
]
GAPS = ["The Confucian Book of Changes and Zuo Commentary include transmitted commentarial layers."]


def units(edition, raw):
    for r in json.loads(raw):
        yield r["chapter"], r["id"], r["content"]


def inventory(edition, raw, rows):
    return counted(edition, len(json.loads(raw)), rows)
