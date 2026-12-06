"""Qwen3-Embedding-8B vectors for Databricks jobs, paid once per text and spent under a limit.

The corpus job's embed task and the experiment job embed through an Embedder. A text's vector is
stored in enrichment.embeddings under the model and the text's SHA-256 (silver.units.input_sha for
a passage), so a text is paid for once. Requests go to OpenRouter directly, restricted per request
to zero-data-retention hosts, at 1024 dimensions (sutra/embedding.py, OpenRouter).

Spend: before any request the estimated cost of every missing text must fit the run's max_usd and
the UTC day's DAILY_LIMIT across everything already recorded; each round of requests is checked
again against what has actually been spent. Every stored vector records its tokens and dollars.
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor

from .embedding import DAILY_LIMIT, SPACES, SpendRefused, estimate, groups, normalize, slices

MODEL = "qwen3-8b-1024"
# The OpenRouter key: secret scope `sutra`, written by the operator, readable by the jobs identity.
SECRET = ("sutra", "openrouter-api-key")


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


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
    """Vectors of texts through a store: store.known(shas) -> {sha: vector}; store.put(rows)."""

    def __init__(self, store, budget, key, space=None):
        self.store, self.budget, self.key = store, budget, key
        self.space = space or SPACES[MODEL]

    def missing(self, texts):
        """{sha: text} of the distinct non-blank texts without a stored vector, and their estimated cost."""
        wanted = {sha256(t): t for t in texts if t.strip()}
        known = self.store.known(set(wanted))
        missing = {h: t for h, t in wanted.items() if h not in known}
        tokens = sum(estimate(self.space.prepare(t)) for t in missing.values())
        return missing, tokens * self.space.price / 1e6

    def vectors(self, texts):
        """Unit vectors of `texts` in order; blank texts are refused."""
        if any(not t.strip() for t in texts):
            raise ValueError("Blank texts have no embedding")
        missing, cost = self.missing(texts)
        if missing:
            self.budget.check(cost, f"{len(missing)} texts, about ${cost:.4f} on {MODEL}")
            self.store.put(self._embed(missing))
        stored = self.store.known({sha256(t) for t in texts})
        return [stored[sha256(t)] for t in texts]

    def _embed(self, missing):
        space = self.space
        parts = []  # (sha, part, prepared text, length)
        for h, text in missing.items():
            for n, (lo, hi) in enumerate(slices(space, text)):
                parts.append((h, n, space.prepare(text[lo:hi]), hi - lo))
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
            rows.append({"model": MODEL, "input_sha": h, "vector": vector.astype("<f4").tolist(), "parts": len(mine),
                         "tokens": used, "usd": used * space.price / 1e6})
        return rows

    def key_embed(self, texts):
        """(vectors, prompt tokens) for one request, with this embedder's key."""
        return self.space.embed(texts, key=self.key)


class TableStore:
    """enrichment.embeddings of one model as an Embedder store, inside a Databricks job."""

    def __init__(self, spark, catalog, job_run_id):
        self.spark, self.catalog, self.job_run_id = spark, catalog, job_run_id
        self.table = f"{catalog}.enrichment.embeddings"

    def known(self, shas):
        if not shas:
            return {}
        wanted = self.spark.createDataFrame([(h,) for h in sorted(shas)], "input_sha STRING")
        rows = (self.spark.table(self.table).where(f"model = '{MODEL}'").join(wanted, "input_sha")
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
