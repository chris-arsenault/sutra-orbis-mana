"""Allen J. Christenson's Popol Vuh (Mesoweb, 2007): the English translation by printed page and
paragraph, and his transcription of the Kʼicheʼ manuscript by folio."""

import re
from io import BytesIO

from pypdf import PdfReader

from ..source import Edition

RIGHTS = "© Allen J. Christenson. Mesoweb electronic edition for local research."

EDITIONS = [
    Edition(
        "popol",
        "Popol Vuh",
        "Mesoamerican",
        "Popol Vuh",
        "Allen J. Christenson, Mesoweb, 2007",
        "en",
        "Kʼicheʼ Maya narrative",
        RIGHTS + " No redistribution permission asserted.",
        "https://www.mesoweb.com/publications/Christenson/PopolVuh.pdf",
        "dcbae065587f45de79c1c4b6c2b47a37c73ff9d2a127ea0b2242a28039ac3915",
    ),
    Edition(
        "popol-kiche",
        "Popol Vuh",
        "Mesoamerican",
        "Popol Vuh",
        "Allen J. Christenson, original manuscript transcription, 2007",
        "quc",
        "Kʼicheʼ, manuscript folio recto and verso",
        RIGHTS,
        "https://www.mesoweb.com/publications/Christenson/PV-Original.pdf",
        "93f3170aeced12f6ef218dd778db728d695e4b12ff996a215732f2b0b363ee5a",
    ),
]
TRANSLATION_PAGES = range(48, 286)


def translation(raw):
    reader = PdfReader(BytesIO(raw))
    section = "Preamble"
    for number in TRANSLATION_PAGES:
        lines = {}

        def visit(text, cm, tm, font, size):
            # Body text is set at 11.5pt or larger; footnotes, running heads and folios are not.
            if not text.strip() or tm[5] > 735 or abs(tm[3] * size) < 11.5:
                return
            lines.setdefault(round(tm[5], 1), []).append((tm[4], text.replace("\n", "")))

        reader.pages[number - 1].extract_text(visitor_text=visit)
        groups = []
        for y, pieces in lines.items():
            value = "".join(t for _, t in pieces)
            heading = value.strip().isupper() and len(value.strip()) > 4
            if heading:
                section = value.strip()
            # Wraps inside a paragraph stay together; an indent, heading or wide gap starts one.
            indent = pieces[0][0] > 110 or value.startswith(("   ", "\t"))
            if not groups or heading or indent or groups[-1][1] - y > 32:
                groups.append([section, y, [value.strip()]])
            else:
                groups[-1][1] = y
                groups[-1][2].append(value.strip())
        for i, (heading, _, words) in enumerate(groups, 1):
            yield heading, f"p. {number} ¶{i}", "\n".join(words)
        if not groups:
            yield section, f"p. {number} (notes only)", ""


def folios(raw):
    # This edition prints two manuscript columns per PDF page. Content-stream
    # order follows the columns. Sorting the page globally by y would interleave them.
    folio = None
    lines = []
    for page_n, page in enumerate(PdfReader(BytesIO(raw)).pages, 1):
        pieces = []
        last_y = None

        def visit(text, cm, tm, font, size):
            nonlocal last_y
            if round(abs(tm[3] * size)) == 41 and text.strip():
                if tm[4] > 2100 and text.strip() == str(page_n):
                    return
                if last_y != tm[5]:
                    pieces.append("\n")
                pieces.append(text)
                last_y = tm[5]

        page.extract_text(visitor_text=visit)
        body = re.sub(r"^\s*" + str(page_n) + r"\s*\n", "", "".join(pieces))
        for token in re.split(r"(Folio\s+\d+\s+(?:recto|verso))", body, flags=re.I):
            if re.fullmatch(r"Folio\s+\d+\s+(?:recto|verso)", token, re.I):
                if folio:
                    yield folio, folio, "".join(lines).strip()
                folio = " ".join(token.split())
                lines = []
            elif folio:
                lines.append(token)
    if folio:
        yield folio, folio, "".join(lines).strip()


def units(edition, raw):
    return translation(raw) if edition.id == "popol" else folios(raw)


def inventory(edition, raw, rows):
    if edition.id == "popol":
        pages = {int(re.match(r"p\. (\d+)", ref)[1]) for _, ref, _ in rows}
        if pages != set(TRANSLATION_PAGES):
            raise ValueError(
                f"popol primary-text pages differ from printed edition: {sorted(set(TRANSLATION_PAGES) ^ pages)}"
            )
        return len(rows)
    pairs = [f"Folio {n} {side}" for n in range(1, 57) for side in ("recto", "verso")]
    if pairs != [ref for _, ref, _ in rows]:
        raise ValueError("Kʼicheʼ manuscript folio order differs from transcription")
    return len(pairs)
