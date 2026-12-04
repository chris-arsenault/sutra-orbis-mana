"""Mark Lidzbarski, Ginza: der Schatz oder das große Buch der Mandäer (1925), German translation,
archival OCR by printed page."""

from ..parsers.archive_ocr import page_count, pages
from ..source import Edition

EDITIONS = [
    Edition(
        "ginza",
        "Ginza Rabba",
        "Mandaeism",
        "Ginza Rabba",
        "Mark Lidzbarski, 1925 · archival OCR",
        "de",
        "Printed page transcription, including editorial notes and uncorrected OCR",
        "Historical edition, public domain in the US.",
        "https://archive.org/download/ginza-der-schatz/Ginza%20der%20Schatz_djvu.xml",
        "b52b4cdebfc8092db717e853e2bba31ede30207c222fed8cc04c8e2b9e329236",
        ((24, 438, 19, "Right Ginza"), (442, 615, 19, "Left Ginza")),
    )
]
GAPS = ["The German Ginza uses uncorrected page OCR. Translator notes and print artifacts may affect literal and semantic matches."]
units = pages
inventory = page_count
