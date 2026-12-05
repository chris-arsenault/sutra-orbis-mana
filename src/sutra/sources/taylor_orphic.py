"""Thomas Taylor, The Mystical Hymns of Orpheus, second edition (1824), archival OCR by printed page."""

from ..parsers.archive_ocr import page_count, pages
from ..source import Edition

EDITIONS = [
    Edition(
        "orphic",
        "Orphic Hymns",
        "Greek and Roman",
        "Orphic texts",
        "Thomas Taylor, second edition, 1824 · archival OCR",
        "en",
        "Printed page transcription, including editorial notes and uncorrected OCR",
        "Historical edition, public domain in the US.",
        "https://archive.org/download/b29340548/b29340548_djvu.xml",
        "674947a2c8d1383125a2959ca299f05acf1da737383c859cbe25303d60f0858b",
        ((63, 223, 60, "Hymns"),),
    )
]
GAPS = ["Taylor's English uses uncorrected page OCR. Translator notes and print artifacts may affect literal and semantic matches."]
units = pages
inventory = page_count
