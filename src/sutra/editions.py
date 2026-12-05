"""One edition's artifact bytes to the rows of the silver tables.

A pure function over the source registry: the corpus job writes what it returns, and unit tests run
it on fixtures. A violated inventory or structural check raises ValueError and nothing is written.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from itertools import groupby, pairwise

from .sources import EDITIONS, SOURCE_OF, SOURCES, alignment, code_digest, native_rows, windows
from .spans import window_rows


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


@dataclass
class Parsed:
    edition: dict
    units: list
    locators: list
    windows: list
    members: list


def parse(edition_id, raw):
    """Rows for one edition from its artifact bytes, checked against the source's inventory."""
    e = EDITIONS[edition_id]
    source = SOURCE_OF[edition_id]
    artifact = sha256(raw)
    if e.sha256 and artifact != e.sha256:
        raise ValueError(f"{e.id}: source bytes differ from the pinned edition checksum")
    rows = native_rows(e, raw)
    plain = [r[:3] for r in rows]
    expected = SOURCES[source].inventory(e, raw, plain)

    units = [
        {"id": f"{e.id}/{ref}", "edition_id": e.id, "pos": pos, "section": section, "ref": ref,
         "text": text, "input_sha": sha256(text)}
        for pos, (section, ref, text, _) in enumerate(rows)
    ]
    if len({u["id"] for u in units}) != len(units):
        raise ValueError(f"{e.id}: native references repeat")
    locators = [
        {"unit_id": f"{e.id}/{ref}", "edition_id": e.id, "locator": json.dumps(loc, ensure_ascii=False)}
        for _, ref, _, loc in rows if loc is not None
    ]

    rule = windows(e)
    spans, members = window_rows(e.id, [(u["id"], u["section"]) for u in units], rule)
    by_id = {u["id"]: u for u in units}
    member_rows = [{"window_id": w, "edition_id": e.id, "unit_id": u, "pos": p} for w, u, p in members]
    window_rows_ = []
    for window_id, group in groupby(member_rows, key=lambda m: m["window_id"]):
        group = [by_id[m["unit_id"]] for m in group]
        if any(b["pos"] != a["pos"] + 1 or b["section"] != a["section"] for a, b in pairwise(group)):
            raise ValueError(f"{window_id}: window skips native units or crosses a section")
        text = "\n".join(u["text"] for u in group)
        window_rows_.append({"id": window_id, "text": text, "input_sha": sha256(text)})
    described = {s[0]: s for s in spans}
    for w in window_rows_:
        _, _, title, kind, description = described[w["id"]]
        w.update({"edition_id": e.id, "title": title, "kind": kind, "description": description})

    edition = {
        **{k: v for k, v in asdict(e).items() if k not in ("params", "sha256")},
        "params": json.dumps(e.params, ensure_ascii=False, default=list),
        "pinned_sha256": e.sha256 or None,
        "artifact_sha256": artifact,
        "source": source,
        "source_code_sha": code_digest(source),
        "alignment_key": alignment(e),
        "window_size": rule.size,
        "window_stride": rule.stride,
        "inventory_records": expected,
        "units": len(units),
        "readable_units": sum(bool(u["text"].strip()) for u in units),
        "sections": len({u["section"] for u in units}),
        "gaps": json.dumps(getattr(SOURCES[source], "GAPS", []), ensure_ascii=False),
    }
    return Parsed(edition, units, locators, window_rows_, member_rows)
