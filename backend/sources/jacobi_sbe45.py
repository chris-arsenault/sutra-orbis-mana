"""Hermann Jacobi, Gaina Sūtras part II, Sacred Books of the East 45 (1895): Uttarādhyayana and
Sūtrakṛtāṅga, archival OCR by printed page."""

from functools import partial

from ..parsers.archive_ocr import Notes, page_count, pages
from ..source import Edition

URL = "https://archive.org/download/gainastras02jaco/gainastras02jaco_djvu.xml"
SHA = "85251205aa6a207fa0157ce17c5878b03940019e666f8ebd896ae0b9d73d892f"
OCR = "Printed page body, uncorrected OCR; translator's notes and running heads kept with each page"
PD = "Historical edition, public domain in the US."
EDITOR = "Hermann Jacobi, Sacred Books of the East 45, 1895 · archival OCR"

EDITIONS = [
    Edition("uttara-jacobi", "Uttarajjhāyā", "Jainism", "Agamas", EDITOR, "en", OCR, PD, URL, SHA,
            ((49, 280, 48, "Uttarādhyayana"),)),
    Edition("sutrakritanga", "Sūtrakṛtāṅga", "Jainism", "Agamas", EDITOR, "en", OCR, PD, URL, SHA,
            ((283, 483, 48, "Sūtrakṛtāṅga"),)),
]
GAPS = ["Jacobi's English uses uncorrected page OCR. Print artifacts may affect literal and semantic matches."]
# Body lines here are about 48 px tall on a 78 px baseline pitch; Jacobi's notes are set at about
# 38 px on a 62 px pitch, under a gap of 65 px or more. Notes and running heads stay with each page
# as its locator, so semantic matching reads Jacobi's translation rather than his commentary.
# Checked over all 433 pages: 391 split, none at a lecture heading or numbered verse; about 14 short
# notes remain in the body.
NOTES = Notes(head_top=260, height=43, marked=47, pitch=70, gap=40)
units = partial(pages, notes=NOTES)
inventory = page_count
