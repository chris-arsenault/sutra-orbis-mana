"""Read-only Unity Catalog DuckDB cache, S3 saved comparisons, and R1 discovery snapshot store.

Zero Databricks read compute:
- In AWS Lambda (`AWS_LAMBDA_FUNCTION_NAME` set), exchanges an AWS outbound federation OIDC
  token (`sts:GetWebIdentityToken`, audience `databricks`) for a short-lived Databricks token
  as the `sutra-reader` service principal.
- Locally, authenticates through `databricks.sdk.WorkspaceClient()` (operator credentials via
  `with-cred --`).
- Small immutable-between-batches tables (`silver.editions`, `silver.units`, `silver.locators`,
  `enrichment.translations`, `gold.witness_alignments`, `gold.neighbors`) are cached locally in
  DuckDB (`/tmp/sutra-reader-cache.duckdb` in Lambda or `.local/reader-cache.duckdb` locally)
  so warm requests answer in milliseconds without repeated cross-region S3 transfer.
- Vectors from `enrichment.embeddings` are fetched on demand by `input_sha` and cached locally.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import duckdb
import numpy as np

from sutra.uc import CATALOG, REGION

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_CACHE = ROOT / ".local" / "reader-cache.duckdb"
DEFAULT_LOCAL_DISCOVERIES = ROOT / ".local" / "discoveries.json"
DEFAULT_BUNDLED_DISCOVERIES = Path(__file__).resolve().parent / "data" / "discoveries.json.gz"
DEFAULT_LOCAL_COMPARISONS = ROOT / ".local" / "comparisons"
DEFAULT_ROSTER_PATH = ROOT / "docs" / "corpus" / "traditions.dataset.json"

CACHED_TABLES = (
    ("silver_editions", "silver.editions"),
    ("silver_units", "silver.units"),
    ("silver_locators", "silver.locators"),
    ("enrichment_translations", "enrichment.translations"),
    ("gold_witness_alignments", "gold.witness_alignments"),
    ("gold_neighbors", "gold.neighbors"),
)


def _fetch_databricks_oidc_token(host: str, client_id: str) -> tuple[str, float]:
    """Exchange an AWS STS outbound federation JWT for a Databricks OAuth access token."""
    import boto3

    sts = boto3.client("sts")
    web_id = sts.get_web_identity_token(
        Audience=["databricks"],
        SigningAlgorithm="RS256",
        DurationSeconds=3600,
    )["WebIdentityToken"]

    body = urlencode({
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "subject_token": web_id,
        "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
        "scope": "all-apis",
        "client_id": client_id,
    }).encode()
    req = Request(
        f"{host.rstrip('/')}/oidc/v1/token",
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urlopen(req, timeout=15) as resp:
        payload = json.loads(resp.read().decode())
    expires_in = int(payload.get("expires_in", 3600))
    return payload["access_token"], time.monotonic() + max(60, expires_in - 120)


def _acquire_uc_credentials() -> tuple[str, str, float]:
    """Return `(host, bearer_token, expires_at_monotonic)` for Unity Catalog REST."""
    host = os.environ.get("DATABRICKS_HOST", "").rstrip("/")
    client_id = os.environ.get("DATABRICKS_CLIENT_ID", "")
    if os.environ.get("AWS_LAMBDA_FUNCTION_NAME") and host and client_id:
        token, exp = _fetch_databricks_oidc_token(host, client_id)
        return host, token, exp

    from databricks.sdk import WorkspaceClient

    client = WorkspaceClient()
    token = client.config.authenticate()["Authorization"].removeprefix("Bearer ")
    return client.config.host.rstrip("/"), token, time.monotonic() + 2400


@dataclass
class ReaderStore:
    """Thread-safe read-only catalog store + discovery snapshot + saved comparisons."""

    cache_path: Path | None = None
    discoveries_path: Path | None = None
    comparisons_dir: Path | None = None
    comparisons_bucket: str = ""
    discoveries_bucket: str = ""
    discoveries_key: str = "discoveries/latest.json"
    cache_bucket: str = ""
    cache_key: str = "cache/reader-cache.duckdb"
    roster_path: Path = DEFAULT_ROSTER_PATH
    catalog: str = CATALOG
    cache_ttl_seconds: int = 86400
    s3_cache_ttl_seconds: int = 7 * 86400
    offline: bool = False
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _local_con: duckdb.DuckDBPyConnection | None = field(default=None, init=False, repr=False)
    _uc_con: duckdb.DuckDBPyConnection | None = field(default=None, init=False, repr=False)
    _uc_expires: float = field(default=0.0, init=False, repr=False)
    _cache_loaded_at: float = field(default=0.0, init=False, repr=False)
    _discoveries_cache: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _discoveries_mtime: float = field(default=0.0, init=False, repr=False)
    _vector_cache: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _roster_cache: list[dict[str, Any]] | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_env(cls) -> ReaderStore:
        in_lambda = bool(os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
        cache_env = os.environ.get("SUTRA_CACHE_DB")
        cache_path = Path(cache_env) if cache_env else (Path("/tmp/sutra-reader-cache.duckdb") if in_lambda else DEFAULT_LOCAL_CACHE)
        disc_env = os.environ.get("SUTRA_DISCOVERIES_FILE")
        disc_path = Path(disc_env) if disc_env else (Path("/tmp/discoveries.json") if in_lambda else DEFAULT_LOCAL_DISCOVERIES)
        comp_env = os.environ.get("SUTRA_COMPARISONS_DIR")
        comp_dir = Path(comp_env) if comp_env else (None if in_lambda else DEFAULT_LOCAL_COMPARISONS)
        return cls(
            cache_path=cache_path,
            discoveries_path=disc_path,
            comparisons_dir=comp_dir,
            comparisons_bucket=os.environ.get("COMPARISONS_BUCKET", ""),
            discoveries_bucket=os.environ.get("DISCOVERIES_BUCKET", os.environ.get("COMPARISONS_BUCKET", "")),
            discoveries_key=os.environ.get("DISCOVERIES_KEY", "discoveries/latest.json"),
            cache_bucket=os.environ.get("CACHE_BUCKET", os.environ.get("COMPARISONS_BUCKET", "")),
            cache_key=os.environ.get("CACHE_KEY", "cache/reader-cache.duckdb"),
            catalog=os.environ.get("SUTRA_CATALOG", CATALOG),
            offline=os.environ.get("SUTRA_OFFLINE", "").lower() in ("1", "true", "yes"),
        )

    def _attach_uc(self, con: duckdb.DuckDBPyConnection) -> None:
        host, token, _ = _acquire_uc_credentials()
        if os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
            con.execute("SET home_directory = '/tmp'")
            con.execute("SET temp_directory = '/tmp'")
        ext_dir = os.environ.get("DUCKDB_EXTENSION_DIRECTORY")
        if ext_dir:
            Path(ext_dir).mkdir(parents=True, exist_ok=True)
            con.execute(f"SET extension_directory = '{ext_dir}'")
        for ext in ("httpfs", "delta", "unity_catalog"):
            try:
                con.load_extension(ext)
            except duckdb.Error:
                con.install_extension(ext)
                con.load_extension(ext)
        con.execute(
            f"CREATE OR REPLACE SECRET uc (TYPE UNITY_CATALOG, TOKEN '{token}', ENDPOINT '{host}', AWS_REGION '{REGION}')"
        )
        con.execute(f"ATTACH IF NOT EXISTS '{self.catalog}' AS {self.catalog} (TYPE UNITY_CATALOG, SECRET uc, READ_ONLY)")

    def _connect_uc(self) -> duckdb.DuckDBPyConnection:
        now = time.monotonic()
        if self._uc_con is not None and now < self._uc_expires:
            return self._uc_con
        if self._uc_con is not None:
            self._uc_con.close()
        con = duckdb.connect(":memory:")
        self._attach_uc(con)
        self._uc_con = con
        self._uc_expires = time.monotonic() + 2400
        return con

    def _has_cached_tables(self, con: duckdb.DuckDBPyConnection) -> bool:
        existing = {
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        required = {local_name for local_name, _ in CACHED_TABLES} | {"_meta"}
        return required.issubset(existing)

    def _refresh_local_cache(self, con: duckdb.DuckDBPyConnection) -> None:
        # Attach UC directly on the local DuckDB connection so tables copy natively in C++
        # without requiring pyarrow in the Lambda package.
        self._attach_uc(con)
        try:
            for local_name, remote_name in CACHED_TABLES:
                con.execute(f"CREATE OR REPLACE TABLE main.{local_name} AS SELECT * FROM {self.catalog}.{remote_name}")
            con.execute(
                f"CREATE OR REPLACE TABLE main.enrichment_embedding_meta AS "
                f"SELECT model, input_sha, parts, tokens FROM {self.catalog}.enrichment.embeddings"
            )
            con.execute("CREATE OR REPLACE TABLE main._meta (key VARCHAR, value VARCHAR)")
            con.execute("INSERT INTO main._meta VALUES ('refreshed_at', ?)", [datetime.now(UTC).isoformat()])
            self._cache_loaded_at = time.monotonic()
        finally:
            try:
                con.execute(f"DETACH {self.catalog}")
            except duckdb.Error:
                pass

    def _try_download_s3_cache(self) -> bool:
        """Download the pre-hydrated DuckDB file from same-region S3 if fresh, avoiding UC cold start."""
        if not (self.cache_bucket and self.cache_key and self.cache_path):
            return False
        try:
            import boto3
            from botocore.exceptions import BotoCoreError, ClientError

            s3 = boto3.client("s3")
            head = s3.head_object(Bucket=self.cache_bucket, Key=self.cache_key)
            age = (datetime.now(UTC) - head["LastModified"]).total_seconds()
            if age > self.s3_cache_ttl_seconds:
                logger.info("S3 DuckDB cache expired (age=%.0fs); will refresh from UC.", age)
                return False
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.cache_path.with_suffix(".duckdb.tmp")
            s3.download_file(self.cache_bucket, self.cache_key, str(tmp_path))
            tmp_path.replace(self.cache_path)
            logger.info("Downloaded DuckDB cache from s3://%s/%s", self.cache_bucket, self.cache_key)
            return True
        except (BotoCoreError, ClientError, OSError) as err:
            logger.info("S3 DuckDB cache unavailable (%s); will hydrate from UC.", err)
            return False

    def _upload_s3_cache(self) -> None:
        """Checkpoint, close, upload the clean single-file DuckDB cache to S3, then reopen."""
        if not (self.cache_bucket and self.cache_key and self.cache_path and self._local_con is not None):
            return
        try:
            import boto3
            from botocore.exceptions import BotoCoreError, ClientError

            self._local_con.execute("CHECKPOINT")
            self._local_con.close()
            self._local_con = None
            boto3.client("s3").upload_file(str(self.cache_path), self.cache_bucket, self.cache_key)
            logger.info("Uploaded DuckDB cache to s3://%s/%s", self.cache_bucket, self.cache_key)
        except (BotoCoreError, ClientError, OSError, duckdb.Error) as err:
            logger.warning("Failed to upload DuckDB cache to S3: %s", err)
        finally:
            if self._local_con is None and self.cache_path is not None:
                self._local_con = duckdb.connect(str(self.cache_path))
                if os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
                    self._local_con.execute("SET home_directory = '/tmp'")
                    self._local_con.execute("SET temp_directory = '/tmp'")

    def _open_local_con(self) -> duckdb.DuckDBPyConnection:
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            con = duckdb.connect(str(self.cache_path))
        else:
            con = duckdb.connect(":memory:")
        if os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
            con.execute("SET home_directory = '/tmp'")
            con.execute("SET temp_directory = '/tmp'")
        return con

    def db(self) -> duckdb.DuckDBPyConnection:
        """Return the local DuckDB cache connection, restoring from S3 or hydrating from UC if missing."""
        with self._lock:
            if self._local_con is None:
                if (
                    self.cache_path is not None
                    and not self.cache_path.is_file()
                    and not self.offline
                ):
                    self._try_download_s3_cache()
                try:
                    self._local_con = self._open_local_con()
                    has_tables = self._has_cached_tables(self._local_con)
                except duckdb.Error:
                    if self.cache_path is not None and self.cache_path.is_file():
                        self.cache_path.unlink(missing_ok=True)
                    self._local_con = self._open_local_con()
                    has_tables = False
            else:
                has_tables = self._has_cached_tables(self._local_con)
            if has_tables and self._cache_loaded_at == 0.0:
                self._cache_loaded_at = time.monotonic()

            stale = (time.monotonic() - self._cache_loaded_at) > self.cache_ttl_seconds
            if not has_tables or (stale and not self.offline):
                if self.offline and not has_tables:
                    raise RuntimeError(f"Offline mode enabled but cache DB is empty: {self.cache_path}")
                self._refresh_local_cache(self._local_con)
                self._upload_s3_cache()
            return self._local_con

    def query_dicts(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self.db().execute(sql, list(params))
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def query_one(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> dict[str, Any] | None:
        rows = self.query_dicts(sql, params)
        return rows[0] if rows else None

    def vectors_for_shas(self, shas: list[str]) -> dict[str, np.ndarray]:
        """Fetch normalized float32 vectors for `input_sha` keys, using local in-memory/DuckDB cache."""
        unique = [s for s in dict.fromkeys(shas) if s]
        missing = [s for s in unique if s not in self._vector_cache]
        if missing:
            with self._lock:
                # Check if a local `enrichment_embeddings` table exists (used by tests or pre-cached DBs).
                con = self.db()
                has_local_vecs = bool(
                    con.execute(
                        "SELECT 1 FROM information_schema.tables WHERE table_schema='main' AND table_name='enrichment_embeddings'"
                    ).fetchone()
                )
                if has_local_vecs:
                    placeholders = ", ".join("?" for _ in missing)
                    rows = con.execute(
                        f"SELECT input_sha, vector FROM enrichment_embeddings WHERE input_sha IN ({placeholders})",
                        missing,
                    ).fetchall()
                    for isha, vec in rows:
                        arr = np.asarray(vec, dtype=np.float32)
                        norm = float(np.linalg.norm(arr))
                        self._vector_cache[isha] = arr / max(norm, 1e-12)
                    missing = [s for s in missing if s not in self._vector_cache]

                if missing and not self.offline:
                    uc = self._connect_uc()
                    # Batch IN-clauses to stay well below SQL length limits.
                    for start in range(0, len(missing), 400):
                        batch = missing[start : start + 400]
                        quoted = ", ".join(f"'{s}'" for s in batch if s.isalnum())
                        if not quoted:
                            continue
                        rows = uc.execute(
                            f"SELECT input_sha, vector FROM {self.catalog}.enrichment.embeddings WHERE input_sha IN ({quoted})"
                        ).fetchall()
                        for isha, vec in rows:
                            arr = np.asarray(vec, dtype=np.float32)
                            norm = float(np.linalg.norm(arr))
                            self._vector_cache[isha] = arr / max(norm, 1e-12)
        return {s: self._vector_cache[s] for s in unique if s in self._vector_cache}

    def roster(self) -> list[dict[str, Any]]:
        if self._roster_cache is not None:
            return self._roster_cache
        if self.roster_path.is_file():
            raw = json.loads(self.roster_path.read_text(encoding="utf-8")).get("items", [])
            self._roster_cache = [
                {
                    "tradition": item["Tradition"],
                    "families": item["Corpus candidates"],
                    "notes": item["Coverage notes"],
                    "structure": item["Source structure"],
                }
                for item in raw
            ]
        else:
            self._roster_cache = []
        return self._roster_cache

    def discoveries(self) -> dict[str, Any]:
        """Return the R1 discovery snapshot (from local file or S3 bucket), caching in memory."""
        with self._lock:
            if self.discoveries_path and self.discoveries_path.is_file():
                mtime = self.discoveries_path.stat().st_mtime
                if self._discoveries_cache is None or mtime != self._discoveries_mtime:
                    self._discoveries_cache = json.loads(self.discoveries_path.read_text(encoding="utf-8"))
                    self._discoveries_mtime = mtime
                return self._discoveries_cache

            if self._discoveries_cache is not None:
                return self._discoveries_cache

            if self.discoveries_bucket and self.discoveries_key:
                try:
                    import boto3
                    from botocore.exceptions import BotoCoreError, ClientError

                    obj = boto3.client("s3").get_object(Bucket=self.discoveries_bucket, Key=self.discoveries_key)
                    data = json.loads(obj["Body"].read().decode("utf-8"))
                    if self.discoveries_path:
                        self.discoveries_path.parent.mkdir(parents=True, exist_ok=True)
                        self.discoveries_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                        self._discoveries_mtime = self.discoveries_path.stat().st_mtime
                    self._discoveries_cache = data
                    return data
                except (BotoCoreError, ClientError, OSError, json.JSONDecodeError, RuntimeError) as err:
                    logger.info("Discoveries S3 object unavailable (%s); falling back to bundled snapshot.", err)

            if DEFAULT_BUNDLED_DISCOVERIES.is_file():
                with gzip.open(DEFAULT_BUNDLED_DISCOVERIES, "rt", encoding="utf-8") as fh:
                    self._discoveries_cache = json.load(fh)
                return self._discoveries_cache

            return {
                "generated_at": None,
                "pipeline": "r1-dossier-v1",
                "method_summary": "",
                "counts": {"works": 0, "stories": 0, "resumptions": 0, "dossiers": 0, "dev_dossiers": 0, "held_out_dossiers": 0},
                "works": [],
                "dossiers": [],
            }

    # --- Saved comparisons (S3 JSON in AWS, local JSON directory in dev) ---

    def _comparison_key(self, pair_key: str) -> str:
        digest = hashlib.sha256(pair_key.encode("utf-8")).hexdigest()[:32]
        return f"comparisons/{digest}.json"

    def load_comparison_history(self, pair_key: str) -> list[dict[str, Any]]:
        key = self._comparison_key(pair_key)
        if self.comparisons_bucket:
            import boto3
            from botocore.exceptions import ClientError

            try:
                body = boto3.client("s3").get_object(Bucket=self.comparisons_bucket, Key=key)["Body"].read()
                return json.loads(body.decode("utf-8"))
            except ClientError as err:
                if err.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                    return []
                raise
        if self.comparisons_dir:
            path = self.comparisons_dir / f"{Path(key).name}"
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        return []

    def save_comparison_history(self, pair_key: str, records: list[dict[str, Any]]) -> None:
        key = self._comparison_key(pair_key)
        payload = json.dumps(records, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if self.comparisons_bucket:
            import boto3

            boto3.client("s3").put_object(
                Bucket=self.comparisons_bucket,
                Key=key,
                Body=payload,
                ContentType="application/json",
            )
            return
        if self.comparisons_dir:
            self.comparisons_dir.mkdir(parents=True, exist_ok=True)
            (self.comparisons_dir / Path(key).name).write_bytes(payload)
