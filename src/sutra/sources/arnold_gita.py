"""Edwin Arnold, The Song Celestial (Bhagavad Gītā), Project Gutenberg 2388 (GITenberg)."""

import re
from itertools import groupby

from ..source import Edition

EDITIONS = [
    Edition(
        "gita-arnold",
        "Bhagavad Gītā",
        "Hinduism",
        "Mahabharata",
        "Edwin Arnold, The Song Celestial",
        "en",
        "Mahābhārata, smṛti",
        "Historical edition, public domain in the US.",
        "https://raw.githubusercontent.com/GITenberg/The-Song-Celestial--Or-Bhagavad-G-t---from-the-Mah-bh-rata---13-Being-a-discourse-between-Arju__2388/0a55299d1adaa063477d24eeae56259691bac8f2/2388.txt",
    )
]


def units(edition, raw):
    text = raw.decode("utf-8-sig")
    chapters = list(re.finditer(r"(?m)^ *CHAPTER ([IVXL]+)\r?$", text))
    if len(chapters) != 18:
        raise ValueError("Expected all eighteen chapters of The Song Celestial")
    for n, head in enumerate(chapters, 1):
        chunk = text[head.end() : chapters[n].start() if n < len(chapters) else len(text)]
        chunk = re.split(
            r"(?m)^ *HERE END(?:ETH|S)(?: CHAPTER|, WITH CHAPTER)", chunk, maxsplit=1
        )[0].strip("\r\n")
        # Paragraphs follow the printed stanza breaks within each chapter.
        starts = [0] + [m.end() for m in re.finditer(r"(?:\r\n){2,}(?=[^\r\n])", chunk)]
        for i, (lo, hi) in enumerate(zip(starts, starts[1:] + [len(chunk)]), 1):
            yield str(n), f"{n} ¶{i}", chunk[lo:hi]


def inventory(edition, raw, rows):
    chapters = re.findall(
        r"(?ms)^ *CHAPTER [IVXL]+\r?\n(.*?)^ *HERE END(?:ETH|S)[, ]", raw.decode()
    )
    bodies = ["".join(r[2] for r in group).strip() for _, group in groupby(rows, lambda r: r[0])]
    if len(chapters) != 18 or bodies != [c.strip() for c in chapters]:
        raise ValueError("Arnold chapter text does not reconstruct all eighteen chapters")
    return len(rows)
