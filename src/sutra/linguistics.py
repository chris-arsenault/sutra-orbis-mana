"""Participants and events of one edition's text, as the corpus job's linguistics task stores them.

The extractor (sutra/entities.py) reads English. An English edition is read in its own text; any
other edition is read through its Claude translation (enrichment.translations) where one exists.
An edition is reparsed only when its texts or the parser change: `texts_sha` covers every text in
order and `parser` covers the extractor's versions, its settings and the extraction code.
"""

import hashlib
import json
from pathlib import Path

from .discovery import recipe

CODE = ("entities.py", "discovery/events.py", "recording.py")


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def parser(extractor):
    """(parser id, descriptor) for an extractor under the current settings and code."""
    here = Path(__file__).parent
    code = hashlib.sha256()
    for name in CODE:
        code.update(name.encode() + b"\0" + (here / name).read_bytes())
    descriptor = {**extractor.descriptor(), "settings": recipe.ENTITIES, "code": code.hexdigest()}
    text = json.dumps(descriptor, sort_keys=True)
    return _sha(text), text


def layer(language, units, translations, languages):
    """("native", units) for a language the extractor reads, ("translation", units with their
    translation as text) when every unit with text has one, else None.

    translations maps unit_id to [(translated_on, translator, text)]; the latest is read, and of
    one day's, the first translator by name."""
    if language in languages:
        return "native", units
    chosen = {u: min(rows, key=lambda r: (-r[0].toordinal(), r[1]))[2] for u, rows in translations.items() if rows}
    with_text = [u for u in units if u["text"].strip()]
    if not with_text or any(u["id"] not in chosen for u in with_text):
        return None
    return "translation", [{**u, "text": chosen.get(u["id"], "")} for u in units]


def texts_sha(units):
    """sha256 over the ids and texts of the units the extractor reads, in order."""
    return _sha("\n".join(f"{u['id']}\t{_sha(u['text'])}" for u in units))
