"""F. Max Müller's Dhammapada, Project Gutenberg 2017."""

import re

from ..parsers.counts import references
from ..source import Edition

EDITIONS = [
    Edition(
        "dhammapada",
        "Dhammapada",
        "Buddhism",
        "Pali Canon",
        "F. Max Müller, Gutenberg 2017",
        "en",
        "Khuddaka Nikāya, Pāli canon",
        "Historical edition, public domain in the US.",
        "https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/2/0/1/2017/2017.txt",
        "17381b5451bcb359fd00f0fd0cfa8b9353a6286ae32181c4f50a61e8bdf8e011",
    )
]
GAPS = [
    "Gutenberg 2017 omits Dhammapada reference 128. The translation preserves its printed verse groups."
]


def units(edition, raw):
    text = raw.decode().split("End of the Project Gutenberg EBook")[0]
    headings = list(re.finditer(r"(?m)^Chapter ([IVXL]+)\. [^\r\n]+", text))
    for i, heading in enumerate(headings):
        body = text[heading.end() : headings[i + 1].start() if i + 1 < len(headings) else len(text)]
        verses = list(re.finditer(r"(?m)^(\d+(?:[-, ]+\d+)*)\. ", body))
        for j, verse in enumerate(verses):
            end = verses[j + 1].start() if j + 1 < len(verses) else len(body)
            yield heading[0], verse[1], body[verse.end() : end].strip()


def inventory(edition, raw, rows):
    body = raw.decode().split("End of the Project Gutenberg EBook")[0]
    return references(edition, re.findall(r"(?m)^(\d+(?:, \d+)?)\. ", body), rows)
