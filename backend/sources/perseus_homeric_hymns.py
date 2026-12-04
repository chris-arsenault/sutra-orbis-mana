"""Perseus Digital Library: the Homeric Hymns in Hugh G. Evelyn-White's 1914 translation."""

from ..parsers.counts import references
from ..parsers.tei import blank_apparatus, body_lines
from ..source import Edition

PERSEUS = "https://raw.githubusercontent.com/PerseusDL/canonical-greekLit/cc8a039fd0cecbf2d03738b8bf013f0335595303/data/"
EDITOR = "Hugh G. Evelyn-White, 1914 (Perseus)"
SUBJECTS = "Dionysus|Demeter|Apollo|Hermes|Aphrodite|Aphrodite|Dionysus|Ares|Artemis|Aphrodite|Athena|Hera|Demeter|the Mother of the Gods|Heracles|Asclepius|the Dioscuri|Hermes|Pan|Hephaestus|Apollo|Poseidon|Zeus|Hestia|the Muses and Apollo|Dionysus|Artemis|Athena|Hestia|Earth|Helios|Selene".split(
    "|"
)


def url(number):
    code = f"tlg{number:03}"
    return f"{PERSEUS}tlg0013/{code}/tlg0013.{code}.perseus-eng2.xml"


EDITIONS = [
    Edition(
        "dioscuri",
        "Homeric Hymn to the Dioscuri",
        "Greek and Roman",
        "Homeric hymns",
        EDITOR,
        "en",
        "Hymnic collection",
        "Perseus TEI edition CC BY-SA 4.0. Native line groups retained.",
        url(33),
    ),
    *(
        Edition(
            f"hymn-{number}",
            f"Homeric Hymn {number} to {subject}",
            "Greek and Roman",
            "Homeric hymns",
            EDITOR,
            "en",
            "Homeric Hymns",
            "CC BY-SA 4.0, Perseus Digital Library, https://www.perseus.tufts.edu/. Source TEI line groups.",
            url(number),
        )
        for number, subject in enumerate(SUBJECTS, 1)
    ),
]
GAPS = [
    "The Greek collection includes the 33 Homeric Hymns in their surviving form. Manuscript lacunae remain."
]


def units(edition, raw):
    hymn = int(edition.url.split("/")[-2][3:])
    for line in body_lines(raw):
        blank_apparatus(line)
        yield f"Hymn {hymn}", line.attrib["n"], "".join(line.itertext())


def inventory(edition, raw, rows):
    return references(edition, [line.attrib["n"] for line in body_lines(raw)], rows)
