"""Versioned embedding space: model identity, input recipe, cached vectors and the loaded index."""

import json
import os
from threading import Lock
from itertools import groupby
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import numpy as np

from .corpus import digest
from .spans import parts, span_text

URL = os.environ.get("SUTRA_EMBEDDER", "http://192.168.66.3:5361").rstrip("/")
PREFIX = "clustering: "


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        return json.load(response)


def normalize(values):
    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid embedding magnitude")
    return values / norm


def slices(text, limit):
    """UTF-8 byte count bounds WordPiece input conservatively. Verify longer inputs exactly."""
    start = 0
    while start < len(text):
        stop = len(text)
        if len((PREFIX + text[start:]).encode()) + 2 > limit:
            [tokens] = request(
                "/tokenize",
                {"inputs": PREFIX + text[start:], "add_special_tokens": True},
            )
            if len(tokens) > limit:
                # Bisect at a word boundary, then check the actual token count in the emitted part.
                stop = start + max(1, (len(text) - start) // 2)
                boundary = text.rfind(" ", start + 1, stop)
                if boundary > (start + stop) // 2:
                    stop = boundary + 1
                for lo, hi in slices(text[start:stop], limit):
                    yield start + lo, start + hi
                start = stop
                continue
        yield start, stop
        start = stop


# What enters the semantic index. Changing it changes every embed fingerprint.
RECIPE = {
    "languages": ["en"],
    "unit": "native unit text; blank units are not embedded",
    "span": "member unit texts in order, joined by a newline",
    "oversize": "split at word boundaries until each part fits the model input; parts are length-weighted",
}


def model():
    """The live embedder's identity. Its JSON form names the embedding space."""
    info = request("/info")
    descriptor = {
        k: info[k]
        for k in ("model_id", "model_sha", "model_type", "model_dtype", "version", "max_input_length")
    }
    if descriptor["model_id"] != "nomic-ai/nomic-embed-text-v1.5":
        raise ValueError("Inspect the new model's language coverage and input prefix before indexing.")
    descriptor["prefix"] = PREFIX
    return info, json.dumps(descriptor, sort_keys=True)


def entities(db, edition):
    yield from db.execute("SELECT id,text FROM units WHERE edition_id=? ORDER BY pos", (edition,))
    for (entity,) in db.execute("SELECT id FROM spans WHERE edition_id=? ORDER BY id", (edition,)):
        yield entity, span_text(parts(db, entity))


def embed_edition(db, edition, info, space):
    """Input rows for one edition's units and spans. Vectors missing from the cache are embedded."""
    known = {r[0] for r in db.execute("SELECT digest FROM vectors WHERE space=?", (space,))}
    inputs, missing = [], {}
    for entity, text in entities(db, edition):
        if not text.strip():
            continue
        for part, (lo, hi) in enumerate(slices(text, info["max_input_length"])):
            prepared = PREFIX + text[lo:hi]
            key = digest(prepared.encode())
            inputs.append((entity, part, lo, hi, key))
            if key not in known:
                missing[key] = prepared
    embed_missing(db, info, space, missing)
    return inputs


def embed_missing(db, info, space, missing):
    batch = info["max_client_batch_size"]
    workers = min(
        info["max_batch_requests"], max(1, info["max_concurrent_requests"] // batch)
    )
    pending = sorted(missing.items(), key=lambda item: len(item[1]))

    def embed(group):
        vecs = request("/embed", {"inputs": [t for _, t in group], "truncate": False})
        result = []
        for (key, _), vec in zip(group, vecs, strict=True):
            array = normalize(np.asarray(vec, dtype="<f4"))
            if array.shape != (768,):
                raise ValueError("Unexpected embedding dimensions")
            result.append((space, key, array.tobytes()))
        return result

    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(pending), batch * workers):
            groups = [
                pending[i : i + batch]
                for i in range(start, min(start + batch * workers, len(pending)), batch)
            ]
            for result in pool.map(embed, groups):
                with db:
                    db.executemany(
                        "INSERT OR IGNORE INTO vectors VALUES(?,?,?)", result
                    )
            if start and start % (batch * workers * 40) == 0:
                print(
                    f"  embedded {min(start + batch * workers, len(pending))}/{len(pending)}",
                    flush=True,
                )


class Index:
    def __init__(self, db):
        row = db.execute("SELECT value FROM settings WHERE key='space'").fetchone()
        if not row:
            raise ValueError(
                "Build the local embedding index with python -m backend build."
            )
        self.space = row[0]
        self.vectors = {}
        self.multipart = set()
        self.members = {}
        rows = db.execute(
            """SELECT i.entity,v.data,i.stop-i.start FROM inputs i
            JOIN vectors v USING(space,digest) WHERE i.space=? ORDER BY i.entity,i.part""",
            (self.space,),
        )
        for entity, parts_ in groupby(rows, lambda r: r[0]):
            group = [
                (np.frombuffer(data, dtype="<f4"), weight) for _, data, weight in parts_
            ]
            if len(group) == 1:
                self.vectors[entity] = group[0][0]
            else:
                self.multipart.add(entity)
                self.vectors[entity] = normalize(sum(v * w for v, w in group))
        memberships = db.execute("""SELECT m.span,m.unit FROM members m JOIN spans s ON s.id=m.span
            JOIN editions e ON e.id=s.edition_id WHERE e.language='en' ORDER BY m.span,m.pos""")
        for span, group in groupby(memberships, lambda item: item[0]):
            self.members[span] = tuple(unit for _, unit in group)


_index_lock = Lock()
_loaded_index = None
_loaded_revision = None


def current_index(db):
    global _loaded_revision, _loaded_index
    revision = db.execute("""SELECT value FROM settings WHERE key='index_revision'
        AND EXISTS (SELECT 1 FROM settings WHERE key='space')""").fetchone()
    if not revision:
        return Index(db)
    with _index_lock:
        if _loaded_revision != revision[0]:
            _loaded_index = Index(db)
            _loaded_revision = revision[0]
        return _loaded_index
