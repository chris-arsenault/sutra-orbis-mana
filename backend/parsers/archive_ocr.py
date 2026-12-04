"""Internet Archive DjVu XML: printed pages as native units, with uncorrected OCR."""

import statistics
from dataclasses import dataclass
from xml.etree import ElementTree as ET

from .counts import counted


@dataclass(frozen=True)
class Notes:
    """Geometry of one scan's printed page furniture, in DjVu pixels.

    The running head is a first line above `head_top`. Notes are a trailing block after a vertical
    gap of more than `gap`, beginning with a note-sized line and containing no two consecutive
    body-sized lines. A line is note-sized when its median word height is under `height`, or under
    `marked` when it opens with a note marker, or when the next baseline is closer than `pitch`."""

    head_top: int
    height: int
    marked: int
    pitch: int
    gap: int


def lines(leaf):
    """(top, baseline, median word height, text) per OCR line."""
    out = []
    for line in leaf.iter("LINE"):
        words = line.findall("WORD")
        # DjVu word coordinates are left, bottom, right, top.
        boxes = [tuple(map(int, w.get("coords").split(",")[:4])) for w in words]
        text = " ".join((w.text or "").strip() for w in words).strip()
        if boxes and text:
            out.append((min(b[3] for b in boxes), max(b[1] for b in boxes), statistics.median(b[1] - b[3] for b in boxes), text))
    return out


def split_page(leaf, rule):
    """(running head, body, notes) of one printed page."""
    found = lines(leaf)
    head = found[0][3] if found and found[0][0] < rule.head_top else ""
    body = found[1:] if head else found

    def small(x):
        return x[2] < rule.height or (x[3][:2] in ("^ ", "* ", "' ") and x[2] < rule.marked)

    note_like = [
        small(x) or (k + 1 < len(body) and body[k + 1][1] - x[1] < rule.pitch) for k, x in enumerate(body)
    ]
    cut = len(body)
    for i in range(2, len(body)):
        rest = note_like[i:]
        if (
            body[i][0] - body[i - 1][1] > rule.gap
            and small(body[i])
            and sum(rest) >= 0.8 * len(rest)
            and not any(not a and not b for a, b in zip(rest, rest[1:]))
        ):
            cut = i
            break
    return head, "\n".join(x[3] for x in body[:cut]), "\n".join(x[3] for x in body[cut:])


def pages(edition, raw, notes=None):
    """`edition.params` lists (first leaf, last leaf, leaf-to-printed-page offset, division).

    With a `Notes` rule the unit text is the page body; the running head and notes stay with the
    unit as its locator."""
    leaves = ET.fromstring(raw).findall(".//OBJECT")
    for first, last, offset, division in edition.params:
        for n in range(first, last + 1):
            ref = f"{division} p. {n - offset}"
            if notes is None:
                text = (
                    " ".join((w.text or "").strip() for w in line.findall("WORD")).strip()
                    for line in leaves[n - 1].iter("LINE")
                )
                yield division, ref, "\n".join(x for x in text if x)
                continue
            head, body, page_notes = split_page(leaves[n - 1], notes)
            furniture = {k: v for k, v in (("running head", head), ("notes", page_notes)) if v}
            yield (division, ref, body, furniture) if furniture else (division, ref, body)


def page_count(edition, raw, rows):
    return counted(
        edition, sum(last - first + 1 for first, last, _, _ in edition.params), rows
    )
