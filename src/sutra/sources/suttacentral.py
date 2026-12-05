"""SuttaCentral bilara-data: Bhikkhu Sujato's English translations and the Mahāsaṅgīti Pāli root
text for the Majjhima Nikāya 26 and all 34 Dīgha Nikāya discourses."""

import json

from ..parsers.counts import exact
from ..source import Edition

BILARA = "https://raw.githubusercontent.com/suttacentral/bilara-data/f6d46478c00fe266557f4520d0ca6cf3af7a9f05/"
VERSIONS = {
    "en": (
        "Bhikkhu Sujato, SuttaCentral",
        "CC0, Bhikkhu Sujato.",
        "translation/en/sujato",
        "translation-en-sujato",
    ),
    "pli": (
        "Mahāsaṅgīti, SuttaCentral",
        "Public domain root text.",
        "root/pli/ms",
        "root-pli-ms",
    ),
}


def discourse(key, work, status, language, collection, number):
    label, rights, path, version = VERSIONS[language]
    return Edition(
        key,
        work,
        "Buddhism",
        "Pali Canon",
        label,
        language,
        status,
        rights,
        BILARA + f"{path}/sutta/{collection}/{collection}{number}_{version}.json",
    )


EDITIONS = [
    *(
        discourse(
            f"mn-{lang}",
            "The Noble Quest (MN 26)",
            "Majjhima Nikāya, Pāli canon",
            lang,
            "mn",
            26,
        )
        for lang in ("en", "pli")
    ),
    *(
        discourse(
            f"dn{n}-{lang}", f"Dīgha Nikāya {n}", "Dīgha Nikāya, Pāli canon", lang, "dn", n
        )
        for n in range(1, 35)
        for lang in ("en", "pli")
    ),
]
GAPS = ["The Pāli collection includes all 34 Dīgha Nikāya discourses."]


def units(edition, raw):
    for ref, value in json.loads(raw).items():
        yield ref.split(".")[0], ref, value


def inventory(edition, raw, rows):
    return exact(edition, list(json.loads(raw).items()), rows)


def ALIGN(edition):
    return edition.work
