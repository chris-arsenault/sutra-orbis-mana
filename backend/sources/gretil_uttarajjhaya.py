"""GRETIL: the Prakrit Uttarajjhāyā (Uttarādhyayana Sūtra), Charpentier's edition."""

import re

from bs4 import BeautifulSoup

from ..source import Edition

EDITIONS = [
    Edition(
        "uttarajjhaya",
        "Uttarajjhāyā",
        "Jainism",
        "Agamas",
        "M. Yamazaki and Y. Ousaka, Charpentier edition",
        "pra-Latn",
        "Śvetāmbara Uttarādhyayana Sūtra",
        "GRETIL reference use. Transcription by M. Yamazaki and Y. Ousaka (1997), based on Charpentier (1922).",
        "https://gretil.sub.uni-goettingen.de/gretil/2_prakrt/uttaraju.htm",
        "56a6513876805c0b34e4364cf18413177df9d87ff39925630b93ee29ef67af36",
    )
]


def units(edition, raw):
    text = BeautifulSoup(raw.decode(), "html.parser").get_text()
    headings = list(re.finditer(r"(?m)^\x15U/(\d+) ?[^\n]*", text))
    for i, heading in enumerate(headings):
        body = text[heading.end() : headings[i + 1].start() if i + 1 < len(headings) else len(text)]
        start = 0
        seen = set()
        for marker in re.finditer(r"\|\|(\*?\d+(?:\.\d+)?)\|\|[^\n]*", body):
            passage = body[start : marker.end()].strip()
            ref = f"{heading[1]}.{marker[1]}"
            if ref in seen:
                ref += f" ¶{len(seen) + 1}"
            yield heading[1], ref, passage
            seen.add(ref)
            start = marker.end()
        if body[start:].strip():
            yield heading[1], f"{heading[1]}.end", body[start:].strip()


def inventory(edition, raw, rows):
    # Independently counted: 36 lectures and 2,079 stanza markers.
    if list(dict.fromkeys(r[0] for r in rows)) != list(map(str, range(1, 37))) or len(rows) != 2079:
        raise ValueError(f"{edition.work} does not cover the pinned source inventory")
    return 2079
