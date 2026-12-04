"""James Legge's Dao De Jing, Project Gutenberg 216 (GITenberg)."""

import re

from ..parsers.counts import references
from ..source import Edition

EDITIONS = [
    Edition(
        "dao",
        "Dao De Jing",
        "Taoism",
        "Tao Te Ching",
        "James Legge, Gutenberg 216",
        "en",
        "Daoist classic",
        "Historical edition, public domain in the US.",
        "https://raw.githubusercontent.com/GITenberg/The-Tao-Teh-King-or-the-Tao-and-its-Characteristics_216/90ca257f484ec6d3147d82e2defbc8f13b583037/216.txt",
    )
]


def body(raw):
    text = raw.decode()
    return text[text.index("Ch. 1. ") : text.index("End of the Project Gutenberg")]


def units(edition, raw):
    text = body(raw)
    starts = [0]
    for n in range(2, 82):
        match = re.search(rf"\r\n\r\n\r\n{n}\.\s", text[starts[-1] :])
        if not match:
            raise ValueError(f"Missing Dao De Jing chapter {n}")
        starts.append(
            text.index("PART II.") if n == 38 else starts[-1] + match.start() + 6
        )
    for n, (lo, hi) in enumerate(zip(starts, starts[1:] + [len(text)]), 1):
        yield "Part I" if n <= 37 else "Part II", str(n), text[lo:hi]


def inventory(edition, raw, rows):
    if "".join(r[2] for r in rows) != body(raw):
        raise ValueError("Dao De Jing chapter text does not reconstruct the source body")
    return references(edition, list(map(str, range(1, 82))), rows)
