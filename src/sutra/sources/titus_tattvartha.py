"""TITUS (Frankfurt): the Tattvārthasūtra with Śvetāmbara and Digambara readings."""

import re
from collections import Counter

from bs4 import BeautifulSoup

from ..parsers.counts import counted
from ..source import Edition

EDITIONS = [
    Edition(
        "tattvartha",
        "Tattvārthasūtra",
        "Jainism",
        "Tattvartha Sutra",
        "TITUS, Torino and Frankfurt, 2017",
        "sa-Latn",
        "Śvetāmbara and Digambara readings distinguished in the edition",
        "TITUS reference edition. Source header credits the electronic text and base edition.",
        "https://titus.uni-frankfurt.de/texte/etcs/ind/aind/jskt/tattvs/tattvt.htm",
        "17ee0b07e2ccc98a7f3747ffbff057b80de5e818d5d006befe8a0ecce06e8e10",
    )
]
GAPS = ["The Jain Tattvārthasūtra source retains variant readings, which receive occurrence suffixes."]


def units(edition, raw):
    page = BeautifulSoup(raw.decode(), "html5lib")
    seen = Counter()
    for locator in page.select("span#h4 a[name]"):
        ref = locator["name"].split("Tattv._")[1].replace("_", ".")
        value = locator.find_next("span", id="ioskpl16")
        seen[ref] += 1
        yield ref.split(".")[0], ref if seen[ref] == 1 else f"{ref} ({seen[ref]})", value.get_text().strip()


def inventory(edition, raw, rows):
    return counted(edition, len(re.findall(rb"<!Level 4>Sentence:", raw)), rows)
