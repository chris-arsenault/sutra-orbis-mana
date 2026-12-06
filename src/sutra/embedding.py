"""Embedding spaces, the paid-spend guard, cached vectors and the loaded index.

A space is one model under fixed input settings. Its JSON descriptor keys `vectors` and
`inputs`, so spaces never mix, and switching back to a space reuses what it already embedded.
The pipeline builds the ACTIVE space over the editions in that space's languages.

Paid spaces call a metered API. Every paid call goes through a Budget: the command must pass an
explicit dollar limit, the day's recorded spend must stay under DAILY_LIMIT, and each call is
written to the `spend` table with its token count and cost.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import groupby
from threading import Lock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from .corpus import digest
from .spans import parts, span_text

# Edit to switch the space the pipeline builds. Everything embedded under other spaces stays cached.
ACTIVE = "qwen3-8b-1024"
# Ceiling on recorded paid model calls (embedding and generation) per UTC day, in USD, whatever
# limit a command passes.
DAILY_LIMIT = 5.0


class SpendRefused(Exception):
    pass


def normalize(values):
    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid embedding magnitude")
    return values / norm


class LocalTEI:
    """nomic-embed-text v1.5 on the LAN text-embeddings-inference server. Free, English only."""

    name = "nomic-v1.5"
    price = 0.0
    per_text = 0.0
    languages = ("en",)
    dimensions = 768
    prefix = "clustering: "

    def __init__(self, url=None):
        self.url = (url or os.environ.get("SUTRA_EMBEDDER", "http://192.168.66.3:5361")).rstrip("/")
        self._info = None

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=180) as response:
            return json.load(response)

    @property
    def info(self):
        if self._info is None:
            self._info = self.request("/info")
        return self._info

    def descriptor(self):
        keys = ("model_id", "model_sha", "model_type", "model_dtype", "version", "max_input_length")
        descriptor = {k: self.info[k] for k in keys}
        if descriptor["model_id"] != "nomic-ai/nomic-embed-text-v1.5":
            raise ValueError("Inspect the new model's language coverage and input prefix before indexing.")
        descriptor["prefix"] = self.prefix
        return descriptor

    def prepare(self, text):
        return self.prefix + text

    def too_long(self, text):
        """UTF-8 bytes bound WordPiece tokens; check the exact count only when the bound fails."""
        limit = self.info["max_input_length"]
        prepared = self.prepare(text)
        if len(prepared.encode()) + 2 <= limit:
            return False
        [tokens] = self.request("/tokenize", {"inputs": prepared, "add_special_tokens": True})
        return len(tokens) > limit

    @property
    def batch(self):
        return self.info["max_client_batch_size"]

    @property
    def workers(self):
        return min(self.info["max_batch_requests"], max(1, self.info["max_concurrent_requests"] // self.batch))

    def embed(self, texts):
        return [np.asarray(v, dtype="<f4") for v in self.request("/embed", {"inputs": texts, "truncate": False})], None


class OpenRouter:
    """An embedding model through OpenRouter, billed per input token from prepaid credit.

    Requests are restricted to HOSTS and to endpoints with zero data retention. The host is not
    part of the descriptor: each serves the same published weights."""

    URL = "https://openrouter.ai/api/v1/embeddings"
    HOSTS = ["deepinfra", "nebius"]
    batch = 64
    workers = 4
    per_text = 0.0

    def __init__(self, name, model, price, limit, dimensions, languages, instruction=None):
        self.name, self.model, self.price, self.limit = name, model, price, limit
        self.dimensions, self.languages, self.instruction = dimensions, tuple(languages), instruction

    def descriptor(self):
        return {"provider": "openrouter", "model": self.model, "dimensions": self.dimensions,
                "instruction": self.instruction}

    def prepare(self, text):
        # Qwen3-Embedding's instruction format; without one, the text goes in as it is.
        return f"Instruct: {self.instruction}\nQuery:{text}" if self.instruction else text

    def variant(self, dimensions=None, instruction=None):
        """The same model under other input settings: a different space."""
        changed = OpenRouter(self.name, self.model, self.price, self.limit, dimensions or self.dimensions,
                             self.languages, instruction)
        if space_key(changed) == space_key(self):
            return self
        changed.name = f"{self.name}:{digest(space_key(changed).encode())[:8]}"
        return changed

    def too_long(self, text):
        # No tokenizer endpoint. Two UTF-8 bytes per token is a floor for these languages, so
        # this splits early rather than late.
        return len(text.encode()) // 2 > self.limit

    def embed(self, texts, key=None):
        key = key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SpendRefused("OPENROUTER_API_KEY is not set. Run paid commands through with-cred --.")
        body = {"model": self.model, "input": texts, "dimensions": self.dimensions,
                "provider": {"only": self.HOSTS, "zdr": True}}
        request = Request(self.URL, data=json.dumps(body).encode(),
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        for attempt in range(6):
            try:
                with urlopen(request, timeout=300) as response:
                    data = json.load(response)
                break
            except HTTPError as error:
                # Rate limits and host errors are retried; anything else is a real failure.
                if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        rows = sorted(data["data"], key=lambda row: row["index"])
        return [np.asarray(row["embedding"], dtype="<f4") for row in rows], data["usage"]["prompt_tokens"]


SPACES = {
    s.name: s
    for s in (
        LocalTEI(),
        # $0.01 per 1M input tokens on OpenRouter, 2026-12-04; 32k-token context. Matryoshka
        # dimensions: on `evaluate`, 1024 recovered within 0.03 of the full 4096 on every pair.
        # Languages are those whose witnesses recover their English counterparts in `evaluate`
        # (Pāli partially). Transliterated Akkadian did not; untested languages wait for a test.
        OpenRouter("qwen3-8b-1024", "qwen/qwen3-embedding-8b", 0.01, 32_000, 1024,
                   ("en", "ar", "hbo", "grc", "pli")),
    )
}


def active():
    return SPACES[ACTIVE]


def space(spec):
    """A space from a registry name, or from {"base": name, "dimensions": n, "instruction": text}."""
    if isinstance(spec, str):
        return SPACES[spec]
    base = SPACES[spec["base"]]
    extra = set(spec) - {"base", "dimensions", "instruction"}
    if extra or not hasattr(base, "variant"):
        raise ValueError(f"Unsupported space settings: {sorted(extra) or spec['base']}")
    return base.variant(spec.get("dimensions"), spec.get("instruction"))


def space_key(space):
    """The space's name in the database: its descriptor as sorted JSON."""
    return json.dumps(space.descriptor(), sort_keys=True)


def estimate(text):
    """Upper-end token estimate for a budget check: a third of the UTF-8 bytes."""
    return len(text.encode()) // 3 + 1


def utc_day():
    return datetime.now(timezone.utc).date().isoformat()


class Budget:
    """Spend guard for paid spaces. Free spaces pass through."""

    def __init__(self, db, limit=None):
        self.db, self.limit, self.spent = db, limit, 0.0

    def cost(self, space, tokens, texts):
        return tokens * space.price / 1e6 + texts * space.per_text

    def today(self):
        return self.db.execute("SELECT coalesce(sum(usd),0) FROM spend WHERE at>=?", (utc_day(),)).fetchone()[0]

    def allow(self, space, tokens, texts, purpose):
        if not space.price:
            return
        cost = self.cost(space, tokens, texts)
        self.check(cost, f"{purpose}: about {tokens:,} tokens, ${cost:.4f} on {space.name}")

    def check(self, cost, need):
        """Refuse a paid call of about `cost` dollars beyond this command's or the day's limit."""
        if self.limit is None:
            raise SpendRefused(f"{need}. Paid model calls need --spend-limit USD.")
        if self.spent + cost > self.limit:
            raise SpendRefused(f"{need}; ${self.spent:.2f} of this command's ${self.limit:.2f} limit is spent.")
        if self.today() + cost > DAILY_LIMIT:
            raise SpendRefused(f"{need}; ${self.today():.2f} of the ${DAILY_LIMIT:.2f} daily limit is spent.")

    def record(self, space, language, texts, chars, tokens, purpose):
        if not space.price:
            return
        self.spend(space.name, language, texts, chars, tokens, self.cost(space, tokens, texts), purpose)

    def spend(self, name, language, texts, chars, tokens, usd, purpose):
        self.spent += usd
        with self.db:
            self.db.execute(
                "INSERT INTO spend VALUES(?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), name, language, texts, chars,
                 tokens, usd, purpose),
            )


def slices(space, text):
    """Character ranges of `text` that each fit one model input, split at word boundaries."""
    start = 0
    while start < len(text):
        stop = len(text)
        if space.too_long(text[start:]):
            stop = start + max(1, (len(text) - start) // 2)
            boundary = text.rfind(" ", start + 1, stop)
            if boundary > (start + stop) // 2:
                stop = boundary + 1
            for lo, hi in slices(space, text[start:stop]):
                yield start + lo, start + hi
            start = stop
            continue
        yield start, stop
        start = stop


# What enters the semantic index, besides the space. Changing it changes every embed fingerprint.
RECIPE = {
    "unit": "native unit text; blank units are not embedded",
    "span": "member unit texts in order, joined by a newline",
    "oversize": "split at word boundaries until each part fits the model input; parts are length-weighted",
}


def recipe(space):
    return {**RECIPE, "languages": list(space.languages)}


def entities(db, edition):
    yield from db.execute("SELECT id,text FROM units WHERE edition_id=? ORDER BY pos", (edition,))
    for (entity,) in db.execute("SELECT id FROM spans WHERE edition_id=? ORDER BY id", (edition,)):
        yield entity, span_text(parts(db, entity))


def edition_inputs(db, edition, space, key):
    """Input rows for one edition's units and spans, and the prepared texts not yet cached."""
    known = {r[0] for r in db.execute("SELECT digest FROM vectors WHERE space=?", (key,))}
    inputs, missing = [], {}
    for entity, text in entities(db, edition):
        if not text.strip():
            continue
        for part, (lo, hi) in enumerate(slices(space, text)):
            prepared = space.prepare(text[lo:hi])
            h = digest(prepared.encode())
            inputs.append((entity, part, lo, hi, h))
            if h not in known:
                missing[h] = prepared
    return inputs, missing


def groups(pending, size, max_bytes=1_500_000):
    group, total = [], 0
    for item in pending:
        n = len(item[1].encode())
        if group and (len(group) == size or total + n > max_bytes):
            yield group
            group, total = [], 0
        group.append(item)
        total += n
    if group:
        yield group


def embed_missing(db, space, key, missing, budget, language, purpose):
    """Embed and cache prepared texts. Paid spaces check the budget for the whole job, then
    before each round of requests against what has actually been spent."""
    if not missing:
        return
    pending = sorted(missing.items(), key=lambda item: len(item[1]))
    budget.allow(space, sum(estimate(t) for _, t in pending), len(pending), purpose)
    batches = list(groups(pending, space.batch))

    def embed(group):
        vectors, tokens = space.embed([t for _, t in group])
        rows = []
        for (h, _), vector in zip(group, vectors, strict=True):
            if vector.shape != (space.dimensions,):
                raise ValueError("Unexpected embedding dimensions")
            rows.append((key, h, normalize(vector).astype("<f4").tobytes()))
        return rows, tokens

    done = 0
    with ThreadPoolExecutor(space.workers) as pool:
        for start in range(0, len(batches), space.workers):
            round_ = batches[start : start + space.workers]
            texts = [t for group in round_ for _, t in group]
            budget.allow(space, sum(estimate(t) for t in texts), len(texts), purpose)
            for group, (rows, tokens) in zip(round_, pool.map(embed, round_)):
                with db:
                    db.executemany("INSERT OR IGNORE INTO vectors VALUES(?,?,?)", rows)
                chars = sum(len(t) for _, t in group)
                budget.record(space, language, len(group), chars,
                              tokens if tokens is not None else sum(estimate(t) for _, t in group), purpose)
                done += len(group)
            if len(pending) > 5000 and start % (space.workers * 40) == 0:
                print(f"  embedded {done}/{len(pending)}", flush=True)


def text_vectors(db, space, texts, budget, language, purpose):
    """Vectors for arbitrary texts in a space, through the shared cache."""
    key = space_key(space)
    prepared = {t: space.prepare(t) for t in texts}
    hashes = {t: digest(p.encode()) for t, p in prepared.items()}
    known = {r[0] for r in db.execute("SELECT digest FROM vectors WHERE space=?", (key,))}
    missing = {hashes[t]: prepared[t] for t in texts if hashes[t] not in known}
    embed_missing(db, space, key, missing, budget, language, purpose)
    stored = {}
    for h in set(hashes.values()):
        row = db.execute("SELECT data FROM vectors WHERE space=? AND digest=?", (key, h)).fetchone()
        stored[h] = np.frombuffer(row[0], dtype="<f4")
    return [stored[hashes[t]] for t in texts]


def assemble(rows):
    """Entity vectors from (entity, vector bytes, part length) rows ordered by entity and part.
    A split input is the length-weighted mean of its parts. Yields (entity, vector, multipart)."""
    for entity, parts_ in groupby(rows, lambda r: r[0]):
        group = [(np.frombuffer(data, dtype="<f4"), weight) for _, data, weight in parts_]
        if len(group) == 1:
            yield entity, group[0][0], False
        else:
            yield entity, normalize(sum(v * w for v, w in group)), True


def edition_vectors(db, space, edition, budget, purpose):
    """Unit and span vectors of one edition in any space, embedding only what the cache lacks."""
    key = space_key(space)
    inputs, missing = edition_inputs(db, edition, space, key)
    embed_missing(db, space, key, missing, budget, db.execute(
        "SELECT language FROM editions WHERE id=?", (edition,)).fetchone()[0], purpose)
    data = {}
    for h in {row[4] for row in inputs}:
        data[h] = db.execute("SELECT data FROM vectors WHERE space=? AND digest=?", (key, h)).fetchone()[0]
    rows = sorted(((entity, part, data[h], hi - lo) for entity, part, lo, hi, h in inputs), key=lambda r: r[:2])
    return {entity: vector for entity, vector, _ in assemble((e, d, w) for e, _, d, w in rows)}


class Index:
    def __init__(self, db):
        row = db.execute("SELECT value FROM settings WHERE key='space'").fetchone()
        if not row:
            raise ValueError("Build the local embedding index with python -m sutra build.")
        self.space = row[0]
        self.vectors = {}
        self.multipart = set()
        self.members = {}
        rows = db.execute(
            """SELECT i.entity,v.data,i.stop-i.start FROM inputs i
            JOIN vectors v USING(space,digest) WHERE i.space=? ORDER BY i.entity,i.part""",
            (self.space,),
        )
        for entity, vector, multipart in assemble(rows):
            self.vectors[entity] = vector
            if multipart:
                self.multipart.add(entity)
        self.editions = {
            r[0] for r in db.execute("SELECT DISTINCT edition_id FROM inputs WHERE space=?", (self.space,))
        }
        memberships = db.execute(
            """SELECT m.span,m.unit FROM members m JOIN spans s ON s.id=m.span
            WHERE s.edition_id IN (SELECT DISTINCT edition_id FROM inputs WHERE space=?)
            ORDER BY m.span,m.pos""",
            (self.space,),
        )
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
