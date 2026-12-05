"""GRETIL Sanskrit TEI and legacy files: Ṛgveda, Rāmāyaṇa, Bhāgavata Purāṇa, two Upaniṣads and
Tokunaga's Mahābhārata."""

import html
import io
import re
import zipfile
from collections import Counter
from xml.etree import ElementTree as ET

from ..parsers.counts import counted
from ..source import Edition

GRETIL = "https://gretil.sub.uni-goettingen.de/gretil/"

EDITIONS = [
    *(
        Edition(
            key,
            work,
            "Hinduism",
            family,
            editor,
            "sa-Latn",
            family,
            "GRETIL, CC BY-NC-SA 4.0. Edition and contributors credited in the original TEI header.",
            GRETIL + "corpustei/sa_" + stem + ".xml",
            checksum,
        )
        for key, work, family, stem, editor, checksum in [
            ("rigveda", "Ṛgveda", "Vedas", "Rgveda-edAufrecht", "Theodor Aufrecht", "14197d9c1dcced64900ef971d9f4dc5b46aa8750780f5599453c9739d6a29edd"),
            ("ramayana", "Rāmāyaṇa", "Ramayana", "rAmAyaNa", "John Smith, electronic critical edition", "a569551e8a972935d540bc53e57effa919868367234ab3b5334d07a1e7f84901"),
            ("bhagavata", "Bhāgavata Purāṇa", "Puranas", "bhAgavatapurANa", "GRETIL electronic edition", "5b4271b0703cb1ad21c97142e7366a61de608988c6073464eef0749bcfa20d43"),
            ("brahmabindu", "Brahmabindu Upaniṣad", "Upanishads", "brahmabindUpaniSad", "Rāmamaya Tarkaratna, Calcutta, 1872", "42c44820f7275b0067c7735be28f2e08765c83b5d4a45e73a260e0abbaf65c35"),
            ("nadabindu", "Nādabindu Upaniṣad", "Upanishads", "nAdabindUpaniSad", "GRETIL electronic edition", "bc81b61a7ae22b915caf6c922ca1e9653d797e95c52cc6c504b6a246cf4c6b22"),
        ]
    ),
    Edition(
        "mahabharata",
        "Mahābhārata",
        "Hinduism",
        "Mahabharata",
        "Muneo Tokunaga, GRETIL, books 1–18",
        "sa-Latn",
        "Itihāsa, critical edition with variant lines",
        "GRETIL reference use. Muneo Tokunaga electronic text, terms of the source file.",
        GRETIL + "1_sanskr/2_epic/mbh/mbh1-18u.zip",
        "1662631fcd82b58786b9152d5e65aee732283ba2b1bc3b0d8982f1eb67725527",
    ),
]
GAPS = ["GRETIL sources retain variant readings. Identical printed locators receive occurrence suffixes where needed."]
# Record counts read independently from the printed verse markers of these files.
PINNED = {"bhagavata": 13308, "nadabindu": 20, "brahmabindu": 22}


def mahabharata_lines(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return archive.read("MBH1-18U.HTM")


def units(edition, raw):
    if edition.id == "mahabharata":
        seen = Counter()
        for line in mahabharata_lines(raw).decode().splitlines():
            if re.match(r"^\d{2},", line):
                record = re.sub(r"<br\s*/?>\s*$", "", line, flags=re.I).replace("<>", "\t", 1)
                fields = record.split(None, 1)
                key, value = fields[0], fields[1] if len(fields) > 1 else ""
                seen[key] += 1
                ref = key if seen[key] == 1 else f"{key} ({seen[key]})"
                yield key.split(".")[0], ref, html.unescape(re.sub("<[^>]*>", "", value)).strip()
        return
    body = ET.fromstring(raw).find(".//{*}body")
    if edition.id in ("rigveda", "ramayana"):
        for block in body.findall(".//{*}lg"):
            ref = block.get("{http://www.w3.org/XML/1998/namespace}id")
            yield ref.rsplit(".", 1)[0], ref, "".join(block.itertext()).strip()
        return
    pending = []
    seen = Counter()
    for node in body:
        value = "".join(node.itertext()).strip()
        if not value:
            continue
        pending.append(value)
        mark = re.search(r"(?:BhP|BrbUp|NbiUp)_([\d.]+[a-zA-Z*]*)\s*(?://)?\s*$", value)
        if mark:
            ref = mark[1]
            seen[ref] += 1
            section = ref.rsplit(".", 1)[0] if "." in ref else edition.work
            yield section, ref if seen[ref] == 1 else f"{ref} ({seen[ref]})", "\n".join(pending)
            pending = []
    if pending:
        yield edition.work, "Colophon", "\n".join(pending)


def inventory(edition, raw, rows):
    if edition.id == "mahabharata":
        expected = len(re.findall(rb"(?m)^\d\d,", mahabharata_lines(raw)))
    elif edition.id in ("rigveda", "ramayana"):
        expected = len(ET.fromstring(raw).findall(".//{*}body//{*}lg"))
    else:
        expected = PINNED[edition.id]
    return counted(edition, expected, rows)
