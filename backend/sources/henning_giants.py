"""W. B. Henning, The Book of the Giants, BSOAS XI (1943): fragments of the Kawān."""

import re
from io import BytesIO

from pypdf import PdfReader

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        "giants",
        "Book of Giants",
        "Manichaeism",
        "Surviving scriptures and fragments",
        "W. B. Henning, BSOAS XI (1943), pp. 52–74",
        "en",
        "Fragments of the Kawān, distinguished from later quotations",
        "W. B. Henning. Local reference copy of historical translation, no redistribution license asserted.",
        "https://ia800905.us.archive.org/16/items/pdfy-lAu2dHR_UJIj-e_L/The%20Book%20Of%20The%20Giants.pdf",
        "d8d0b02f2472368635b3d8683379d61a44a2b58366b885bc3cf01c910f37b7c3",
    )
]


def units(edition, raw):
    pdf = PdfReader(BytesIO(raw))
    text = "\n".join(
        p.extract_text().split("The Book of the Giants 12/4/2013")[0] for p in pdf.pages[1:6]
    )
    # Only the Kawān fragments; later quotations and allusions are a different witness type.
    body = text.split("FRAGMENTS OF THE KAWĀN")[1].split("QUOTATIONS AND ALLUSIONS")[0]
    fragments = list(re.finditer(r"(?m)^([A-I])\. ([^\n]+)", body))
    for i, m in enumerate(fragments):
        yield (
            m[2],
            m[1],
            body[m.end() : fragments[i + 1].start() if i + 1 < len(fragments) else len(body)].strip(),
        )


def inventory(edition, raw, rows):
    return counted(edition, 9, rows)
