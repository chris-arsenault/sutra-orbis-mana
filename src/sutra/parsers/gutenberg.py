"""Project Gutenberg HTML editions on the ibiblio mirror."""

from bs4 import BeautifulSoup

MIRROR = "https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/"


def html_url(number):
    return MIRROR + "/".join(str(number)[:-1]) + f"/{number}/{number}-h/{number}-h.htm"


def page(raw):
    """Parsed body without printed page numbers, verse numbers or footnote anchors."""
    doc = BeautifulSoup(raw.decode("utf-8-sig"), "html5lib")
    for node in doc.select(".pageNum,.pagenum,.pageno,.verseNum,.noteref,.fnanchor"):
        node.decompose()
    return doc
