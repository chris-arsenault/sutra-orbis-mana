"""C. G. Häberl and J. F. McGrath, The Mandaean Book of John (De Gruyter, 2020): critical Mandaic
text and English translation on facing pages."""

import re
from io import BytesIO

from pypdf import PdfReader

from ..source import Edition

URL = "https://butler.elsevierpure.com/ws/portalfiles/portal/40125718/The%20Mandaean%20Book%20of%20John_%20Text%20and%20Translation.pdf"
SHA = "773ed57432fa40c00e780b1994da3f8467b3df73fe7578d2a3979d89a84636e3"
RIGHTS = "© 2020 Walter de Gruyter. Publisher permits noncommercial sharing of the source edition."

EDITIONS = [
    Edition(
        "john-mandaean",
        "Mandaean Book of John",
        "Mandaeism",
        "Book of John",
        "C. G. Häberl and J. F. McGrath, 2020",
        "en",
        "Teachings of the Kings",
        RIGHTS,
        URL,
        SHA,
    ),
    Edition(
        "john-mandaic",
        "Mandaean Book of John",
        "Mandaeism",
        "Book of John",
        "Häberl and McGrath, critical Mandaic text, 2020",
        "myz",
        "Teachings of the Kings",
        RIGHTS,
        URL,
        SHA,
    ),
]
# Translation on odd PDF pages 14–232, printed pages 3–221; Mandaic on the facing even pages.
TRANSLATION_PAGES = range(14, 233, 2)


def range_label(text):
    """The running head cites the chapter:verse range on the page."""
    match = re.match(r"(\d+:\d+\s*[–-]\s*\d+:\d+)", text)
    return match[1] if match else "Dedication and opening"


def translation(raw):
    reader = PdfReader(BytesIO(raw))
    for number in TRANSLATION_PAGES:
        lines = {}

        def visit(text, cm, tm, font, size):
            # Body text is 9.5pt; notes, heads and folios use other sizes.
            if not text.strip() or tm[5] > 735 or abs(abs(tm[3] * size) - 9.5) > 0.2:
                return
            lines.setdefault(round(tm[5], 1), []).append((tm[4], text.replace("\n", "")))

        section = range_label(reader.pages[number - 1].extract_text(visitor_text=visit))
        if lines:
            words = ["".join(t for _, t in pieces).strip() for pieces in lines.values()]
            yield section, f"p. {number - 11} ¶1", "\n".join(words)


def mandaic(raw):
    pdf = PdfReader(BytesIO(raw))
    for n in range(13, 232, 2):
        label = range_label(pdf.pages[n].extract_text())
        body = re.sub(r"^\s*\d+\s*\|\s*Text\s*", "", pdf.pages[n - 1].extract_text())
        yield label, f"p. {n - 11}", body.strip()


def units(edition, raw):
    return translation(raw) if edition.language == "en" else mandaic(raw)


def inventory(edition, raw, rows):
    if edition.language == "en":
        pages = {int(re.match(r"p\. (\d+)", ref)[1]) for _, ref, _ in rows}
        expected = set(range(3, 222, 2))
        if pages != expected:
            raise ValueError(
                f"{edition.id} primary-text pages differ from printed edition: {sorted(expected ^ pages)}"
            )
        return len(rows)
    if [r[1] for r in rows] != [f"p. {n}" for n in range(2, 221, 2)] or any(
        not re.search(r"[ࡀ-ࡘ]", r[2]) for r in rows
    ):
        raise ValueError("Mandaic facing-page text differs from the printed inventory")
    return 110
