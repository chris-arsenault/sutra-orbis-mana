"""Electronic Babylonian Library: Atraḫasīs, Enūma eliš and Gilgameš by tablet, as Akkadian
reconstruction and English translation."""

import json
from collections import Counter
from urllib.parse import quote

from ..parsers.counts import counted
from ..source import Edition

# (eBL text index, tablet, line count, artifact sha256)
TABLETS = [
    (1, "II", 0, "d0e7552db87cc71b48c06e61f218633bf29dcdb709e3be6c9683e7d2a8c9cfae"),
    (1, "III", 0, "f6917b3015013ef4d926d2dd13d40e3ae3a1d84be5eafc3c6083ab3c1ec5fa7d"),
    (1, "Schøyen", 0, "d780c3508528eaaf7ff3a429a18774a207a8ca7e6d58ba7b41b794aca87bfa68"),
    (1, "I", 321, "876186fa27d4cfeb54b7539bf11393f16572acc167bec3aa9a2b5cb53f7666fc"),
    (2, "II", 162, "3437affbdc96e422962ba7e86e193793d168517a035540df632ee15cd10342d6"),
    (2, "I", 162, "0278af8f7d07bd9c1594cb4f54f6bff060b9cb90d5add19865869124222ed622"),
    (2, "III", 138, "77dc43bc9dbda7194520827a4d947ebefaf14ba01bbebeb3ed2d2b6572c5a613"),
    (2, "IV", 146, "e68df97f400a979f836532bcbd279f514fcdb6f87ac8c7c97a00e3f715bbf1ab"),
    (2, "V", 158, "babd1b220d6e535301d45336c4379ecb351e730fd3646caa207019156d71ebf1"),
    (4, "I", 300, "3c57e6516f52babd95d8de62d37b8cdcd0d02828a4a34b63c2bd44c21f7d882c"),
    (2, "VI", 166, "e3b4f245719ebe649876d320623eb76d4b53bef916e67c5572a18af70b6fe2b1"),
    (4, "II", 187, "0187b5f2c243065a1caeac76e543f4edba214e595a2509976281374de2052cc6"),
    (2, "VII", 166, "8d7ec82cf26b5844df633e4ce727357bb30964b64b4e8c039c3c6306a2c5663b"),
    (4, "IV", 175, "6354b5f3a2341c530e5e90a6fc09e680b03df7165fe75bb17d6522a417058a27"),
    (4, "III", 209, "de53492165c36b22c2090ef402abdc865375006057e3bd1403cb4c47daf2fad4"),
    (4, "V", 274, "4d55b4cada9d070d5ee60b98e57ca7b36035b0ca8386e799718bbe42f155e6da"),
    (4, "VII", 219, "e8eaefb3720472dc5cf4320c00e00563e06b2f7e5d84bfb3e0265bba0be3d1dc"),
    (4, "VI", 183, "1f8320bf6bfc1e23c9eed868bb311a02115c49cda56ade8b7f9493478cbd501c"),
    (4, "VIII", 206, "4d1fee1e87b2d02c7a75bba0f0eb341c23832225527bc6bbbb3dda0f5176b5fd"),
    (4, "IX", 137, "4bf6fd154922dffd38f6cd9c95bc9976bdcce360c45b6fedf9ec7a2a20913250"),
    (4, "X", 325, "f44a58baee31bd07f81805dc7d701981531c4e90734186cf54aedba710d89c6a"),
    (4, "XI", 329, "8965a77a47ae7a372ee38006c50510aefca9050a8272825464b4eb75635632cf"),
    (4, "XII", 139, "b08e422e9430ad97e82bdd6b34711ad59a23f4660ffe274992ec9d05b064f9ab"),
]
WORKS = {1: "Atrahasis", 2: "Enuma Elish", 4: "Epic of Gilgamesh"}


def tablet(index, number, checksum, language):
    stage = "Old Babylonian" if index == 1 else "Standard Babylonian"
    return Edition(
        f"ebl-{index}-{number}-{language}",
        WORKS[index],
        "Mesopotamian",
        WORKS[index],
        f"eBL, {stage}, tablet {number}, "
        + ("English translation" if language == "en" else "Akkadian reconstruction"),
        language,
        f"{stage} edition, tablet {number}",
        "Electronic Babylonian Library, CC BY-NC-SA 4.0. Per-tablet editors, translators, sources and manuscript sigla in the local record.",
        f"https://www.ebl.lmu.de/api/texts/L/1/{index}/chapters/{quote(stage)}/{quote(number)}/display",
        checksum,
    )


EDITIONS = [
    tablet(index, number, checksum, language)
    for index, number, _, checksum in TABLETS
    for language in ("akk-Latn", "en")
]
EMPTY_OK = True
BLANK_OK = True
GAPS = [
    "eBL supplies a reconstructed Old Babylonian Atraḫasīs tablet I. Its tablet II, III and Schøyen records contain no reconstructed lines in this snapshot."
]


def label(n):
    """eBL line number as printed: prefix, number, prime and suffix, e.g. 133a or 12'."""
    return (
        str(n.get("prefixModifier") or "")
        + str(n["number"])
        + ("'" if n.get("hasPrime") else "")
        + str(n.get("suffixModifier") or "")
    )


def units(edition, raw):
    doc = json.loads(raw)
    seen = Counter()
    for line in doc["lines"]:
        n = line["number"]
        # A translation line can cover a range of reconstructed lines, e.g. 132–133a.
        ref = label(n) if n.get("type") == "LineNumber" else f"{label(n['start'])}–{label(n['end'])}"
        seen[ref] += 1
        if seen[ref] > 1:
            ref += f" ({seen[ref]})"
        if edition.language == "en":
            value = "\n".join(
                "".join(t.get("text", t.get("value", "")) for t in tr.get("parts", tr["content"]))
                for tr in line["translation"]
                if tr["language"] == "en"
            )
        else:
            value = "\n".join(
                " ".join(t["value"] for t in v["reconstruction"] if t["type"] != "LanguageShift")
                for v in line["variants"]
            )
        yield doc["id"]["name"], ref, value


def inventory(edition, raw, rows):
    _, index, number, _ = edition.id.split("-", 3)
    return counted(
        edition, next(n for i, t, n, _ in TABLETS if i == int(index) and t == number), rows
    )


def ALIGN(edition):
    """Akkadian reconstruction and translation of one tablet share line numbers."""
    return "-".join(edition.id.split("-", 3)[:3])
