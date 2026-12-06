"""Qwen3-Embedding-8B vectors for Databricks jobs, paid once per text and spent under a limit.

An embedding setting is the input instruction (none, or a task description in Qwen3's
`Instruct: ...\\nQuery:` format) and the number of dimensions read. Vectors are requested and stored
at the model's full 4096 dimensions, one row per text and instruction in enrichment.embeddings:
the `model` column is the setting's STORED name, `qwen3-8b` without an instruction and
`qwen3-8b:<digest>` with one. A setting with fewer dimensions reads the leading dimensions of the
stored vector, renormalized: Qwen3-Embedding is trained so leading dimensions form a shorter
embedding (Matryoshka representation learning), so comparing dimensions costs no extra requests.
Each setting is its own space; vectors of different settings are never compared with one another.
An asymmetric comparison is two settings, one per side, named by two parameters.

The corpus job's embed task embeds the default setting; the experiment job embeds whatever
settings its parameters name. A text's vector is stored under the text's SHA-256
(silver.units.input_sha for a passage), so a text is paid for once per instruction. Requests go to
OpenRouter directly (sutra/embedding.py, OpenRouter).

Spend: before any request the estimated cost of every missing text must fit the run's max_usd and
the UTC day's DAILY_LIMIT across everything already recorded; each round of requests is checked
again against what has actually been spent. Every stored vector records its tokens and dollars.
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .embedding import DAILY_LIMIT, SPACES, SpendRefused, estimate, groups, normalize, slices

MODEL = "qwen3-8b"
FULL = SPACES[MODEL].dimensions
# Qwen3-Embedding's smallest supported output dimension.
MIN_DIMENSIONS = 32
# The OpenRouter key: secret scope `sutra`, written by the operator, readable by the jobs identity.
SECRET = ("sutra", "openrouter-api-key")


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Setting:
    instruction: str | None = None
    dimensions: int = FULL

    @property
    def stored(self):
        """The enrichment.embeddings `model` of this setting's full-dimension vectors."""
        return MODEL if self.instruction is None else f"{MODEL}:{sha256(self.instruction)[:16]}"

    def prepare(self, text):
        return f"Instruct: {self.instruction}\nQuery:{text}" if self.instruction else text

    def read(self, vector):
        """The setting's vector from a stored full-dimension one."""
        vector = np.asarray(vector, "<f4")
        return vector if self.dimensions == len(vector) else normalize(vector[: self.dimensions])

    def describe(self):
        return {"model": MODEL, "instruction": self.instruction, "dimensions": self.dimensions}


DEFAULT = Setting()


def setting(spec):
    """The Setting an experiment parameter names: MODEL for the default (no instruction, full
    dimensions), or {"instruction": text or null, "dimensions": n}."""
    if spec == MODEL:
        return DEFAULT
    fields = set(spec) if isinstance(spec, dict) else None
    if fields is None:
        raise ValueError(f"Unknown embedding setting {spec!r}: name {MODEL!r} or give "
                         '{"instruction": ..., "dimensions": ...}')
    if extra := sorted(fields - {"instruction", "dimensions"}):
        raise ValueError(f"Unknown embedding setting fields {extra}")
    instruction, dimensions = spec.get("instruction"), spec.get("dimensions", FULL)
    if instruction is not None and (not isinstance(instruction, str) or not instruction.strip()):
        raise ValueError("An instruction is a non-empty string, or null for none")
    if isinstance(dimensions, bool) or not isinstance(dimensions, int) or not MIN_DIMENSIONS <= dimensions <= FULL:
        raise ValueError(f"Dimensions are an integer from {MIN_DIMENSIONS} to {FULL}")
    return Setting(instruction, dimensions)


class Budget:
    """A run's dollar limit plus the UTC day's limit over all recorded spend."""

    def __init__(self, limit, spent_today):
        self.limit, self.today, self.spent = limit, spent_today, 0.0

    def check(self, cost, need):
        if not self.limit:
            raise SpendRefused(f"{need}. Paid embedding needs a max_usd above zero.")
        if self.spent + cost > self.limit:
            raise SpendRefused(f"{need}; ${self.spent:.4f} of this run's ${self.limit:.2f} limit is spent.")
        if self.today + self.spent + cost > DAILY_LIMIT:
            raise SpendRefused(f"{need}; ${self.today + self.spent:.4f} of the ${DAILY_LIMIT:.2f} daily limit is spent.")


class Embedder:
    """Vectors of texts through a store: store.known(model, shas) -> {sha: vector}; store.put(rows)."""

    def __init__(self, store, budget, key, space=None):
        self.store, self.budget, self.key = store, budget, key
        self.space = space or SPACES[MODEL]

    def missing(self, texts, setting_=DEFAULT):
        """{sha: text} of the distinct non-blank texts without a stored vector for the setting's
        instruction, and their estimated cost."""
        wanted = {sha256(t): t for t in texts if t.strip()}
        known = self.store.known(setting_.stored, set(wanted))
        missing = {h: t for h, t in wanted.items() if h not in known}
        tokens = sum(estimate(setting_.prepare(t)) for t in missing.values())
        return missing, tokens * self.space.price / 1e6

    def vectors(self, texts, setting_=DEFAULT):
        """Unit vectors of `texts` in order under the setting; blank texts are refused."""
        if any(not t.strip() for t in texts):
            raise ValueError("Blank texts have no embedding")
        missing, cost = self.missing(texts, setting_)
        if missing:
            self.budget.check(cost, f"{len(missing)} texts, about ${cost:.4f} on {setting_.stored}")
            self.store.put(self._embed(missing, setting_))
        stored = self.store.known(setting_.stored, {sha256(t) for t in texts})
        return [setting_.read(stored[sha256(t)]) for t in texts]

    def _embed(self, missing, setting_):
        space = self.space
        parts = []  # (sha, part, prepared text, length)
        for h, text in missing.items():
            for n, (lo, hi) in enumerate(slices(space, text)):
                parts.append((h, n, setting_.prepare(text[lo:hi]), hi - lo))
        pending = sorted(((p[:2], p[2]) for p in parts), key=lambda item: len(item[1]))
        batches = list(groups(pending, space.batch))
        found, tokens = {}, {}

        def call(group):
            vectors, used = self.key_embed([t for _, t in group])
            return group, vectors, used

        with ThreadPoolExecutor(space.workers) as pool:
            for start in range(0, len(batches), space.workers):
                round_ = batches[start : start + space.workers]
                cost = sum(estimate(t) for g in round_ for _, t in g) * space.price / 1e6
                self.budget.check(cost, f"next {sum(map(len, round_))} inputs, about ${cost:.4f}")
                for group, vectors, used in pool.map(call, round_):
                    chars = sum(len(t) for _, t in group)
                    self.budget.spent += used * space.price / 1e6
                    for (key, text), vector in zip(group, vectors, strict=True):
                        if vector.shape != (space.dimensions,):
                            raise ValueError("Unexpected embedding dimensions")
                        found[key] = normalize(vector)
                        # A request reports its tokens in total; each input carries its share by length.
                        tokens[key] = used * len(text) / chars if chars else 0
        by_text = {}
        for p in parts:
            by_text.setdefault(p[0], []).append(p)
        rows = []
        for h in missing:
            mine = by_text[h]
            vector = (found[mine[0][:2]] if len(mine) == 1
                      else normalize(sum(found[p[:2]] * p[3] for p in mine)))
            used = round(sum(tokens[p[:2]] for p in mine))
            rows.append({"model": setting_.stored, "input_sha": h, "vector": vector.astype("<f4").tolist(),
                         "parts": len(mine), "tokens": used, "usd": used * space.price / 1e6})
        return rows

    def key_embed(self, texts):
        """(vectors, prompt tokens) for one request, with this embedder's key."""
        return self.space.embed(texts, key=self.key)


class TableStore:
    """enrichment.embeddings as an Embedder store, inside a Databricks job."""

    def __init__(self, spark, catalog, job_run_id):
        self.spark, self.catalog, self.job_run_id = spark, catalog, job_run_id
        self.table = f"{catalog}.enrichment.embeddings"

    def known(self, model, shas):
        if not shas:
            return {}
        wanted = self.spark.createDataFrame([(h,) for h in sorted(shas)], "input_sha STRING")
        rows = (self.spark.table(self.table).where(f"model = '{model}'").join(wanted, "input_sha")
                .select("input_sha", "vector").toArrow())
        vectors = rows.column("vector").combine_chunks()
        if not len(vectors):
            return {}
        matrix = vectors.flatten().to_numpy(zero_copy_only=False).reshape(len(vectors), -1).astype("<f4")
        return dict(zip(rows.column("input_sha").to_pylist(), matrix))

    def put(self, rows):
        from datetime import UTC, datetime

        from . import lake

        now = datetime.now(UTC)
        lake.insert_missing(self.spark, self.catalog, "enrichment.embeddings",
                            [{**r, "embedded_at": now, "job_run_id": self.job_run_id} for r in rows],
                            ("model", "input_sha"))

    def spent_today(self):
        row = self.spark.sql(f"SELECT coalesce(sum(usd), 0) AS usd FROM {self.table} "
                             "WHERE embedded_at >= date_trunc('DAY', current_timestamp())").first()
        return float(row.usd)


def open_embedder(spark, catalog, max_usd, job_run_id):
    """An Embedder over enrichment.embeddings with the OpenRouter key from the secret scope. The
    key is read only when a text is missing, so a run with everything embedded needs no key."""
    store = TableStore(spark, catalog, job_run_id)

    class Lazy(Embedder):
        def key_embed(self, texts):
            if self.key is None:
                from databricks.sdk import WorkspaceClient

                self.key = WorkspaceClient().dbutils.secrets.get(*SECRET)
            return super().key_embed(texts)

    return Lazy(store, Budget(max_usd, store.spent_today()), None)
