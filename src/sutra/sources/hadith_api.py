"""Hadith API (fawazahmed0): Ṣaḥīḥ al-Bukhārī and Ṣaḥīḥ Muslim in Arabic, with book numbers,
in-book numbering and the edition's gradings."""

import json

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        key,
        work,
        "Islam",
        "Hadith collections",
        "Hadith API, Arabic edition",
        "ar",
        "Sunni hadith collection",
        "Historical Arabic text. Hadith API distribution under the Unlicense. Source JSON includes grades, book numbers and in-book numbering.",
        f"https://raw.githubusercontent.com/fawazahmed0/hadith-api/df57907be35291c91ad6a6691180e22ca9920784/editions/ara-{key}.json",
    )
    for key, work in [("bukhari", "Ṣaḥīḥ al-Bukhārī"), ("muslim", "Ṣaḥīḥ Muslim")]
]


def units(edition, raw):
    data = json.loads(raw)
    for item in data["hadiths"]:
        book = str(item["reference"]["book"])
        yield (
            f"{book}. " + data["metadata"]["sections"].get(book, ""),
            str(item["hadithnumber"]),
            item["text"],
            {
                "Book": item["reference"]["book"],
                "Hadith in book": item["reference"]["hadith"],
                "Grading in this edition": item.get("grades", []) or "No grading supplied",
            },
        )


def inventory(edition, raw, rows):
    return counted(edition, len(json.loads(raw)["hadiths"]), rows)
