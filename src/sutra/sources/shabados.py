"""Shabad OS database 5.0.0-next.0: the Guru Granth Sahib in Gurmukhi (SGPC Shabadaarth) with
Sant Singh Khalsa's line-aligned English translation, and the Vārāṅ of Bhāī Gurdās."""

import io
import sqlite3
import tarfile
from contextlib import closing

from ..parsers.counts import counted
from ..source import Edition

URL = "https://registry.npmjs.org/@shabados/database/-/database-5.0.0-next.0.tgz"
SHA = "839fa79860804550ca7e654f9ccdef3889451a7a95626e6c99466c6fc1b902b2"

EDITIONS = [
    Edition(
        "sggs",
        "Guru Granth Sahib",
        "Sikhism",
        "Guru Granth Sahib",
        "Shabadaarth, SGPC, 2009–2012, Shabad OS",
        "mul-Guru",
        "Guru Granth Sahib, Gurmukhi text",
        "Historical text, Shabad OS public domain mark for Gurbani. Shabadaarth, vols. 1–4, SGPC, Amritsar (2009–2012). Primary text and punctuation as transcribed.",
        URL,
        SHA,
    ),
    Edition(
        "sggs-en",
        "Guru Granth Sahib",
        "Sikhism",
        "Guru Granth Sahib",
        "Sant Singh Khalsa, Shabad OS, 2013",
        "en",
        "English translation aligned to Shabadaarth primary line IDs",
        "Translation by Sant Singh Khalsa, distributed in Shabad OS. Translation rights retained by the translator. Local research copy.",
        URL,
        SHA,
    ),
    Edition(
        "varan",
        "Vārāṅ Bhāī Gurdās",
        "Sikhism",
        "Vārāṅ Bhāī Gurdās",
        "Vārāṅ Giān Ratnāvalī, Ashok and Chakar, SGPC, 2011",
        "mul-Guru",
        "Interpretive Sikh poetry",
        "Historical Gurmukhi primary text, transcribed by Shabad OS from the SGPC 2011 edition.",
        URL,
        SHA,
    ),
]
GAPS = [
    "Śabad OS preserves ang, musical section, hymn and line. Sant Singh Khalsa's English translation aligns to the Gurmukhi line IDs."
]


def units(edition, raw):
    with (
        tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive,
        closing(sqlite3.connect(":memory:")) as db,
    ):
        with archive.extractfile("package/dist/master.sqlite") as content:
            db.deserialize(content.read())
        db.execute("PRAGMA query_only=ON")
        varan = edition.id == "varan"
        for page, line, key, value, title, group_n, line_n in db.execute(
            """
            SELECT json_extract(a.additional,'$.page'),json_extract(a.additional,'$.line'),l.id,
               CASE WHEN :translated THEN t.data ELSE a.data END,
               json_extract(s.name,'$.Latn'),g.section_order,l.line_group_order
            FROM asset_lines a JOIN lines l ON l.id=a.line_id
            JOIN line_groups g ON g.id=l.line_group_id JOIN sections s ON s.id=g.section_id
            LEFT JOIN asset_lines t ON :translated AND t.asset_id='DSSK' AND t.line_id=l.id AND t.type='translation'
            WHERE a.asset_id=:asset AND a.type='primary' AND s.source_id=:source
            ORDER BY s.source_order,g.section_order,l.line_group_order
        """,
            {
                "asset": "VGRG" if varan else "SSA2",
                "source": "VBGJ" if varan else "SGGS",
                "translated": edition.id == "sggs-en",
            },
        ):
            if varan:
                yield (
                    title,
                    f"{title}, pauri {group_n}, line {line_n} ({key})",
                    value,
                    {"Vār": title, "Pauri": group_n, "Line in pauri": line_n},
                )
            else:
                yield (
                    str(page),
                    f"Ang {page}, line {line} ({key})",
                    value,
                    {"Musical section": title, "Hymn": group_n, "Line in hymn": line_n},
                )


def inventory(edition, raw, rows):
    if edition.id == "varan":
        return counted(edition, 7585, rows)
    # The Gurmukhi source has 60,555 SSA2 primary line IDs across all 1,430 angs.
    if list(dict.fromkeys(r[0] for r in rows)) != list(map(str, range(1, 1431))) or len(rows) != 60555:
        raise ValueError(f"{edition.work} does not cover the pinned source inventory")
    return 60555


def ALIGN(edition):
    return "SGGS line" if edition.id in ("sggs", "sggs-en") else None
