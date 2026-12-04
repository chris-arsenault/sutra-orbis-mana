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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import groupby
from threading import Lock
from urllib.request import Request, urlopen

import numpy as np

from .corpus import digest
from .spans import parts, span_text

# Edit to switch the space the pipeline builds. Everything embedded under other spaces stays cached.
ACTIVE = "nomic-v1.5"
# Ceiling on recorded paid embedding per UTC day, in USD, whatever limit a command passes.
DAILY_LIMIT = 15.0
REGION = "us-east-1"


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


class BedrockCohere:
    """A Cohere embedding model on Amazon Bedrock, billed per input token."""

    batch = 96  # Cohere's limit on texts per request
    workers = 4

    def __init__(self, name, model_id, price, limit, dimensions, languages, per_text=0.0,
                 input_type="clustering", output_dimension=False):
        self.name, self.model_id, self.price, self.limit = name, model_id, price, limit
        self.dimensions, self.languages, self.per_text = dimensions, tuple(languages), per_text
        self.input_type, self.output_dimension = input_type, output_dimension
        self._client = None

    def descriptor(self):
        return {
            "provider": "bedrock", "model_id": self.model_id, "input_type": self.input_type,
            "embedding_type": "float", "dimensions": self.dimensions, "truncate": "NONE",
        }

    def prepare(self, text):
        return text

    def too_long(self, text):
        # No tokenizer endpoint. Two UTF-8 bytes per token is a floor for these languages, so
        # this splits early rather than late; truncate NONE rejects anything that still overflows.
        return len(text.encode()) // 2 > self.limit

    def client(self):
        if self._client is None:
            import boto3
            from botocore.config import Config

            self._client = boto3.client(
                "bedrock-runtime", region_name=REGION,
                config=Config(retries={"mode": "adaptive", "max_attempts": 12}, read_timeout=300),
            )
        return self._client

    def embed(self, texts):
        body = {"texts": texts, "input_type": self.input_type, "embedding_types": ["float"], "truncate": "NONE"}
        if self.output_dimension:
            body["output_dimension"] = self.dimensions
        response = self.client().invoke_model(
            modelId=self.model_id, body=json.dumps(body), contentType="application/json", accept="application/json"
        )
        data = json.loads(response["body"].read())
        tokens = response["ResponseMetadata"]["HTTPHeaders"].get("x-amzn-bedrock-input-token-count")
        return [np.asarray(v, dtype="<f4") for v in data["embeddings"]["float"]], (int(tokens) if tokens else None)


SPACES = {
    s.name: s
    for s in (
        LocalTEI(),
        # $0.12 per 1M input tokens and $0.02 per 1M embeddings, us-east-1 price list, 2026-12-04.
        BedrockCohere("cohere-v4", "cohere.embed-v4:0", 0.12, 128_000, 1536, ("en",),
                      per_text=0.02e-6, output_dimension=True),
        # $0.10 per 1M input tokens; 512-token inputs.
        BedrockCohere("cohere-multilingual-v3", "cohere.embed-multilingual-v3", 0.10, 512, 1024, ("en",)),
    )
}


def active():
    return SPACES[ACTIVE]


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
        need = f"{purpose}: about {tokens:,} tokens, ${cost:.2f} on {space.name}"
        if self.limit is None:
            raise SpendRefused(f"{need}. Paid embedding needs --spend-limit USD.")
        if self.spent + cost > self.limit:
            raise SpendRefused(f"{need}; ${self.spent:.2f} of this command's ${self.limit:.2f} limit is spent.")
        if self.today() + cost > DAILY_LIMIT:
            raise SpendRefused(f"{need}; ${self.today():.2f} of the ${DAILY_LIMIT:.2f} daily limit is spent.")

    def record(self, space, language, texts, chars, tokens, purpose):
        if not space.price:
            return
        usd = self.cost(space, tokens, texts)
        self.spent += usd
        with self.db:
            self.db.execute(
                "INSERT INTO spend VALUES(?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), space.name, language, texts, chars,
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


class Index:
    def __init__(self, db):
        row = db.execute("SELECT value FROM settings WHERE key='space'").fetchone()
        if not row:
            raise ValueError("Build the local embedding index with python -m backend build.")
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
            group = [(np.frombuffer(data, dtype="<f4"), weight) for _, data, weight in parts_]
            if len(group) == 1:
                self.vectors[entity] = group[0][0]
            else:
                self.multipart.add(entity)
                self.vectors[entity] = normalize(sum(v * w for v, w in group))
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
