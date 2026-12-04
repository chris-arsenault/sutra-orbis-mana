"""World Digital Library facsimiles of the Dresden Codex and the Codex Colombino, one native unit
per digitized page. There is no glyph transcription, so the units are blank."""

from io import BytesIO

from pypdf import PdfReader

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        key,
        title,
        "Mesoamerican",
        "Selected surviving codices",
        editor + " · World Digital Library facsimile",
        "zxx",
        "Pictorial manuscript, digitization sequence",
        "World Digital Library, Library of Congress and " + editor + ". No known restrictions in WDL collection.",
        "https://tile.loc.gov/storage-services/service/gdc/gdcwdl/wd/l_/" + path + ".pdf",
        checksum,
    )
    for key, title, path, editor, checksum in [
        ("dresden", "Dresden Codex", "11/62/1/wdl_11621/wdl_11621", "Saxon State and University Library Dresden", "239de6327effd7a5ae17f6d7da65f189da7fc260f697fb1417a84d27556e4ed4"),
        ("colombino", "Codex Colombino", "03/24/5/wdl_03245/wdl_03245", "Instituto Nacional de Antropología e Historia", "a2ee052a3ac45c08b99893bb765cf6efdcdf6696b8952f627c56a407349da5c1"),
    ]
]
FACSIMILE = True
BLANK_OK = True
GAPS = ["Dresden and Colombino preserve the digitized manuscript pages without a glyph transcription. Their images have no text embeddings."]
PAGES = {"dresden": 78, "colombino": 24}


def units(edition, raw):
    for number in range(1, len(PdfReader(BytesIO(raw)).pages) + 1):
        yield edition.work, f"Scan {number}", ""


def inventory(edition, raw, rows):
    return counted(edition, PAGES[edition.id], rows)
