"""Avesta.org (Joseph H. Peterson): the Yasna in English translation and the romanized Avestan
text of Geldner's 1896 edition."""

import re
from collections import Counter

from bs4 import BeautifulSoup

from ..parsers.counts import counted
from ..source import Edition

AVESTAN_PARTS = [
    ("y0to8", "1351aaf98d9edcbaa91ae5fcb661a8e64b8921e724a925eb3fe7df9dc00a0c97"),
    ("y9to11", "2e386cfb97e67a80b59f8d8569119b10cddd08060768b26799c2a2ac0ab52b67"),
    ("y12", "64025dd5e766e3ba69f170f334c0ece93c871b806ab90903fa3c4f5e6506ab05"),
    ("y13to27", "4a3a67d45adfab22157611b46de462656e12ee0d16318d6db997aa9b5eb5d9c1"),
    ("y28to34", "5891baae4642732dbfc656fdc1c3b48b1dbb2cdf547a4e194e11f4625fc5e5de"),
    ("y35to42", "c12270e9e2e1b1d7212c368412839b0828292ea3e3c5daf07a36bc73a12270db"),
    ("y43to46", "40f2a8e9760ae4596bd39e2c25eb6026efc3b6f5b8d555fc82d91aa76049dd8d"),
    ("y47to50", "9c1b3628bdf4be066c0cd3fd90181c7122b05bfdbd2230a24d1547271f8d80a0"),
    ("y51", "469aea75330af4b0b4e327ebe8ae1d0a059a8ceaa77426c6575a2607ec115e37"),
    ("y52", "5eb4c8ed2b79bb984c367c8254d564eb02534b4bd7732fc7f872f5fed850fc25"),
    ("y53", "d91f09e655e5d696a019e69cd9ca7905b8331addaf05ea2a59cda158dd03520e"),
    ("y54to72", "a627535b6c9f1687db52aad6cad284b1a399b709dc5995a14127a947a9530ac0"),
]

EDITIONS = [
    Edition(
        "yasna",
        "Yasna",
        "Zoroastrianism",
        "Avesta",
        "J. H. Peterson digital edition; Mills, Bartholomae and contributors as credited",
        "en",
        "Yasna liturgy including the Gathas",
        "© Joseph H. Peterson 1995; avesta.org permits copying for personal scholarly use.",
        "https://www.avesta.org/yasna/yasna.htm",
        "b838065afaeedc9272844cf4822d2d6acf252847c2f1301f4589ee16f9835ed9",
    ),
    *(
        Edition(
            "avestan-" + part,
            "Yasna",
            "Zoroastrianism",
            "Avesta",
            "Geldner, Peterson electronic edition, " + part,
            "ae-Latn",
            "Avestan liturgy, romanized",
            "1896 edition. Joseph H. Peterson digital transcription, local scholarly use.",
            "https://www.avesta.org/yasna/" + part + ".htm",
            checksum,
        )
        for part, checksum in AVESTAN_PARTS
    ),
]


def translation(raw):
    html = raw.decode("latin-1").split("<!-- small nav bar -->", 1)[0]
    heads = list(re.finditer(r"<H2 id=y(\d+)>.*?</H2>", html, re.I | re.S))
    if [int(h[1]) for h in heads] != list(range(73)):
        raise ValueError("Yasna source must contain its introduction and chapters 1–72")
    for i, head in enumerate(heads):
        chapter = head[1]
        body = html[head.end() : heads[i + 1].start() if i + 1 < len(heads) else len(html)]
        body = re.sub(
            r"<TD\s+CLASS=[\"']?NOTE\b.*?(?=</TD|</TR|/TR>)", "", body, flags=re.I | re.S
        )
        body = re.sub(r"<H[234]\b.*?</H[234]>", "", body, flags=re.I | re.S)
        content = BeautifulSoup(body, "html.parser").get_text().strip()
        # Some verses begin within a printed paragraph. References inside prose
        # such as “Yasna 37.” do not introduce a new paragraph.
        starts = [
            m
            for m in re.finditer(r"(?<!\S)(\d+(?:[ \t]*[-–][ \t]*\d+)?)\.\s+", content)
            if not re.search(r"\bYasna\s+$", content[max(0, m.start() - 16) : m.start()], re.I)
        ]
        lead = content[: starts[0].start()].strip() if starts else content
        if lead:
            yield chapter, f"{chapter}.intro", lead
        seen = set()
        for j, m in enumerate(starts):
            ref = f"{chapter}.{m[1]}"
            if ref in seen:
                ref += f" ¶{j + 1}"
            seen.add(ref)
            yield (
                chapter,
                ref,
                content[m.end() : starts[j + 1].start() if j + 1 < len(starts) else len(content)],
            )


def avestan(raw):
    doc = BeautifulSoup(raw, "html5lib")
    section = label = None
    occurrence = Counter()
    pending = []
    for node in doc.select("h3,dt,dd"):
        val = node.get_text(" ", strip=True)
        if node.name == "h3":
            match = re.search(r"(?:chapter\s+)?(\d+)", val, re.I)
            section = match[1] if match else None
            label = None
        elif section and val and node.name == "dt":
            if re.fullmatch(r"\d+[a-z]?[.]?", val, re.I):
                label = val.rstrip(".")
            else:
                pending.append(val)
        elif section and val and node.name == "dd":
            ref = f"{section}.{label or 'intro'}"
            occurrence[ref] += 1
            if occurrence[ref] > 1:
                ref += f" ({occurrence[ref]})"
            yield section, ref, "\n".join([*pending, val])
            pending = []


def units(edition, raw):
    return translation(raw) if edition.id == "yasna" else avestan(raw)


def inventory(edition, raw, rows):
    if edition.id == "yasna":
        # Independently counted in this checksum-pinned edition.
        if list(dict.fromkeys(r[0] for r in rows)) != list(map(str, range(73))) or len(rows) != 762:
            raise ValueError(f"{edition.work} does not cover the pinned source inventory")
        return 762
    return counted(
        edition,
        len([v for v in BeautifulSoup(raw, "html5lib").select("dd") if v.get_text(strip=True)]),
        rows,
    )
