"""James Legge, Confucian Analects (The Chinese Classics), Project Gutenberg 3330."""

import re
from collections import Counter

from ..parsers.counts import counted
from ..parsers.gutenberg import MIRROR
from ..source import Edition

EDITIONS = [
    Edition(
        "analects-legge",
        "Analects",
        "Confucianism",
        "Four Books",
        "James Legge, Confucian Analects",
        "en",
        "Four Books",
        "Historical edition, public domain in the US.",
        MIRROR + "3/3/3/3330/3330.txt",
        "e4cd1ada91758093d40f1452e2eb3f142ad22857f80b3aecbf0fd47ce922c02f",
    )
]


def units(edition, raw):
    text = (
        raw.decode("utf-8-sig")
        .replace("\r\n", "\n")
        .split("End of Project Gutenberg Etext THE CHINESE CLASSICS")[0]
    )
    books = list(re.finditer(r"(?m)^BOOK ([IVXL]+)\.([^\n]*)$", text))
    for i, b in enumerate(books):
        seen = Counter()
        body = text[b.end() : books[i + 1].start() if i + 1 < len(books) else len(text)]
        chapters = list(re.finditer(r"(?m)^\s*CHAP(?:TER)?\.? ([IVXL]+)\.", body))
        for j, m in enumerate(chapters):
            seen[m[1]] += 1
            ref = f"{b[1]}.{m[1]}"
            if seen[m[1]] > 1:
                ref += f" ({seen[m[1]]})"
            yield (
                b[1],
                ref,
                body[m.end() : chapters[j + 1].start() if j + 1 < len(chapters) else len(body)].strip(),
            )


def inventory(edition, raw, rows):
    return counted(edition, 498, rows)
