"""84000: Translating the Words of the Buddha. The Heart of the Perfection of Wisdom, Degé
Kangyur Toh 21, English translation EPUB."""

from io import BytesIO
from zipfile import ZipFile

from bs4 import BeautifulSoup

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        "toh21",
        "Heart of the Perfection of Wisdom",
        "Buddhism",
        "Tibetan canon",
        "84000, Degé Kangyur Toh 21",
        "en",
        "Kangyur, Perfection of Wisdom, vol. 34, ff. 144b–146a",
        "© 84000: Translating the Words of the Buddha. CC BY-NC-ND 4.0. Original EPUB and imprint preserved.",
        "https://api.84000.co/storage/v1/object/public/assets/epub/toh21.epub",
        "9cfe7765f20bc93c89bbf463ea8b9e3b5a831091ab834aab978f6aedb25018c5",
    )
]
GAPS = ["The Tibetan selection is Toh 21."]


def units(edition, raw):
    with ZipFile(BytesIO(raw)) as book:
        page = BeautifulSoup(book.read("OEBPS/text/main.xhtml"), "html.parser")
    heading = next(h for h in page.select("h2,h3") if h.get_text(strip=True) == "The Translation")
    for node in heading.find_next_siblings():
        if node.name == "section":
            break
        if "passage" not in node.get("class", []):
            continue
        ref = node.select_one(".passage-label").get_text(strip=True)
        content = node.select_one(".passage-content")
        for note in content.select(".inline-label,.endnote-ref"):
            note.decompose()
        yield "Toh 21", ref, content.get_text().strip()


def inventory(edition, raw, rows):
    return counted(edition, 21, rows)
