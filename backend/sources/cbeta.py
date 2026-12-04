"""CBETA Taishō XML P5a: the Heart and Lotus Sūtras and the three Manichaean texts of Taishō
volume 54, with Taishō line numbers as native references."""

import re
from xml.etree import ElementTree as ET

from ..parsers.counts import counted
from ..source import Edition

TEXTS = [
    ("T54n2140", "Manichaean Hymnscroll", "Surviving scriptures and fragments", 804),
    ("T54n2141A", "Compendium of the Teaching of Mani, Buddha of Light", "Surviving scriptures and fragments", 117),
    ("T54n2141B", "Manichaean Treatise", "Surviving scriptures and fragments", 448),
    ("T08n0251", "Heart Sūtra, Xuanzang", "Mahayana sutras", 80),
    ("T09n0262", "Lotus Sūtra, Kumārajīva", "Mahayana sutras", 5374),
]


def text(code, title, family):
    buddhist = family == "Mahayana sutras"
    return Edition(
        code,
        title,
        "Buddhism" if buddhist else "Manichaeism",
        family,
        "CBETA Taishō electronic edition, " + code,
        "lzh",
        "Chinese Buddhist canon" if buddhist else "Dunhuang manuscript tradition, Taishō vol. 54",
        "CBETA, non-commercial use with source header intact. Source XML retains apparatus and contributors.",
        f"https://raw.githubusercontent.com/cbeta-git/xml-p5a/b7d754af17433b54c487e9c5cd8a60126b9052ad/T/{code[:3]}/{code}.xml",
    )


EDITIONS = [text(code, title, family) for code, title, family, _ in TEXTS]


def units(edition, raw):
    root = ET.fromstring(raw)
    characters = {}
    for ch in root.findall(".//{*}charDecl/{*}char"):
        code = ch.get("{http://www.w3.org/XML/1998/namespace}id")
        mapping = ch.find("{*}mapping[@type='unicode']")
        if mapping is not None and re.fullmatch(r"U\+[0-9A-Fa-f]+", mapping.text or ""):
            characters["#" + code] = chr(int(mapping.text[2:], 16))
    ref = None
    words = []

    def walk(el):
        name = el.tag.split("}")[-1]
        # Apparatus, variant readings and CBETA front matter are not the Taishō text.
        if name in ("note", "rdg", "mulu", "docNumber", "headnote"):
            return
        if name == "lb" and el.get("ed") == "T":
            yield ("line", el.get("n"))
        if name == "g":
            yield ("text", characters.get(el.get("ref"), "[" + el.get("ref", "glyph") + "]"))
        elif el.text:
            yield ("text", el.text)
        for child in el:
            yield from walk(child)
            if child.tail:
                yield ("text", child.tail)

    for kind, value in walk(root.find(".//{*}body")):
        if kind == "line":
            if ref is not None:
                yield ref[:4], ref, "".join(words).strip()
            ref, words = value, []
        else:
            words.append(value.replace("\n", "").replace("\r", ""))
    if ref:
        yield ref[:4], ref, "".join(words).strip()


def inventory(edition, raw, rows):
    return counted(edition, next(n for code, _, _, n in TEXTS if code == edition.id), rows)
