"""W. G. Aston, Nihongi: Chronicles of Japan (1896), volumes I and II, archival OCR by printed page."""

from ..parsers.archive_ocr import page_count, pages
from ..source import Edition

EDITIONS = [
    Edition(
        key,
        "Nihon Shoki",
        "Shinto",
        "Nihon Shoki",
        f"W. G. Aston, vol. {volume}, 1896 · archival OCR",
        "en",
        "Printed page transcription, including editorial notes and uncorrected OCR",
        "Historical edition, public domain in the US.",
        f"https://archive.org/download/{path}/{path}_djvu.xml",
        checksum,
        leaves,
    )
    for key, volume, path, leaves, checksum in [
        ("nihongi1", "I", "nihongi1asto", ((31, 437, 30, "Volume I"),), "a1a818486378dd815b0a7f6698f74a69beb2d43ea4de97d738fb3fe70a21a85c"),
        ("nihongi2", "II", "nihongi2asto", ((11, 433, 10, "Volume II"),), "130ba48a8a680c915af9ea9e1cee5d9fff8fe34eb8f2b7621809a8442436b399"),
    ]
]
GAPS = ["Aston's English uses uncorrected page OCR. Translator notes and print artifacts may affect literal and semantic matches."]
units = pages
inventory = page_count
