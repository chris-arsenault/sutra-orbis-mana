"""E. W. West's Sacred Books of the East translations of the Indian Bundahishn and Dēnkard
Book IX, in Joseph H. Peterson's avesta.org digital edition."""

import re
from collections import Counter

from bs4 import BeautifulSoup

from ..source import Edition

EDITIONS = [
    Edition(
        key,
        work,
        "Zoroastrianism",
        family,
        "E. W. West, Sacred Books of the East, Avesta.org",
        "en",
        "Middle Persian literature",
        "E. W. West translation. Joseph H. Peterson digital edition, personal scholarly use.",
        "https://www.avesta.org/" + path,
        checksum,
    )
    for key, work, path, family, checksum in [
        ("bundahishn", "Indian Bundahishn", "mp/bundahis.html", "Bundahishn", "1ce5ade2e96c9fa92fcdb4e724d1444b066d0756fd8806f43fcf13f07fb1a18b"),
        ("denkard9", "Dēnkard, Book IX", "denkard/dk9sbe.html", "Denkard", "cdd457a793635dabd4133912f911dc85bd5735980d2b4043ebd2a80b6f63d4de"),
    ]
]
CHAPTERS = {"bundahishn": 34, "denkard9": 69}


def units(edition, raw):
    text = raw.decode("latin1").split("<!-- small nav bar -->")[0]
    heads = list(re.finditer(r"<h[123]\s+id=chap(?:ter)?(\d+[a-z]?)\b[^>]*>.*?</h[123]>", text, re.I | re.S))
    for i, head in enumerate(heads):
        title = BeautifulSoup(head[0], "html.parser").get_text().strip()
        # West's printed chapter number, when given in parentheses, is the citation.
        printed = re.search(r"\((\d+)\)\s*$", title)
        section = printed[1] if printed else head[1]
        piece = text[head.end() : heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        if not printed and title.endswith("Nask"):
            sub = re.search(r"<h3>(.*?)</h3>", piece, re.I | re.S)
            if not sub:
                continue
            piece = piece[sub.end() :]
        piece = re.split(r'<div\s+id=["\']menu["\']', piece, flags=re.I)[0]
        piece = re.sub(r"<td\s+class=[\"']?note\b.*?(?=</td|</tr|$)", "", piece, flags=re.I | re.S)
        piece = re.split(r'<div[^>]*class=["\']?(?:navbar|navigation|smallnav)', piece, flags=re.I)[0]
        body = BeautifulSoup(piece, "html.parser").get_text().strip()
        matches = list(re.finditer(r"(?<!\S)(\d+)\.\s+", body))
        if not matches:
            if body:
                yield section, section + ".intro", body
            continue
        if lead := body[: matches[0].start()].strip():
            yield section, section + ".intro", lead
        seen = Counter()
        for j, m in enumerate(matches):
            seen[m[1]] += 1
            ref = f"{section}.{m[1]}"
            if seen[m[1]] > 1:
                ref += f" ({seen[m[1]]})"
            yield (
                section,
                ref,
                body[m.end() : matches[j + 1].start() if j + 1 < len(matches) else len(body)].strip(),
            )


def inventory(edition, raw, rows):
    expected = CHAPTERS[edition.id]
    if {int(re.match(r"\d+", r[0])[0]) for r in rows} != set(range(1, expected + 1)):
        raise ValueError(f"{edition.id} missing printed chapters")
    return len(rows)
