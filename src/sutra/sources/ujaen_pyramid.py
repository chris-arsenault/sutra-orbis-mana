"""Universal Dependencies UD_Egyptian-UJaen: Pyramid Text sentences with Sethe spell numbers and
pyramid witnesses, from the train, dev and test files."""

import re

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        "pyramid-" + split,
        "Pyramid Texts",
        "Egyptian",
        "Pyramid Texts",
        "UJaen treebank, " + split,
        "egy-Latn",
        "Attested pyramid witnesses, Sethe numbering",
        "University of Jaén, Universal Dependencies. CC BY-SA 4.0.",
        f"https://raw.githubusercontent.com/UniversalDependencies/UD_Egyptian-UJaen/1d3ac884bb91fbd227858e701b4225d5c62c534d/egy_pc-ud-{split}.conllu",
    )
    for split in ("train", "dev", "test")
]


def units(edition, raw):
    for para in re.split(r"\r?\n\s*\n", raw.decode()):
        meta = dict(re.findall(r"(?m)^# (\w+) = (.*)$", para))
        # The treebank also holds non-Pyramid sentences; keep the PT corpus only.
        if meta.get("title") == "PT":
            ref = meta["sent_id"]
            yield "Spell " + ref.split("_")[2], ref, meta["text"]


def inventory(edition, raw, rows):
    return counted(edition, len(re.findall(rb"(?m)^# title = PT\s*$", raw)), rows)
