"""Perseus TEI line extraction."""

from xml.etree import ElementTree as ET


def blank_apparatus(line):
    """Drop editorial footnotes, keep the text after them, and mark lost manuscript text."""
    for node in line.iter():
        if node.tag.rsplit("}", 1)[-1] in ("note", "gap"):
            tail = node.tail
            missing = node.tag.endswith("}gap")
            node.clear()
            node.text = "[…]" if missing else ""
            node.tail = tail


def body_lines(raw):
    """Every numbered line in the TEI body, in document order."""
    return ET.fromstring(raw).findall(".//{*}body//{*}l")


def book_lines(edition, raw):
    """Lines grouped by book division when the edition has books; references are book.line."""
    body = ET.fromstring(raw).find(".//{*}body")
    books = body.findall(".//{*}div[@subtype='book']") or [body]
    for book in books:
        section = book.get("n", edition.work)
        for n, line in enumerate(book.findall(".//{*}l"), 1):
            blank_apparatus(line)
            number = line.get("n", str(n))
            yield (
                section,
                (section + "." if book is not body else "") + number,
                "".join(line.itertext()).strip(),
            )
