"""Parse each selected edition's artifact into the silver tables and rebuild its witness alignments.

Editions are written in batches; each batch replaces those editions' rows in every silver table.
An edition that fails its inventory or structural checks keeps its previous rows, and the task
fails after the others are written.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

from .. import lake
from ..editions import parse
from ..sources import EDITIONS
from .common import arguments, spark, volume

# Units per write batch: bounds the rows sent to Spark at once.
BATCH_UNITS = 150_000


def write(session, catalog, batch):
    editions = [p.edition["id"] for p in batch]
    for table, attribute in lake.EDITION_TABLES.items():
        rows = [r for p in batch for r in ([p.edition] if attribute == "edition" else getattr(p, attribute))]
        lake.replace(session, catalog, table, rows, "id" if table == "silver.editions" else "edition_id", editions)
    print(f"wrote {len(editions)} editions, {sum(len(p.units) for p in batch)} units", flush=True)


def align(session, catalog, keys):
    """Witnesses sharing an alignment key pair their units that share a native reference."""
    if not keys:
        return
    listed = lake.quoted(sorted(keys))
    session.sql(f"""
        WITH u AS (
            SELECT e.alignment_key, u.edition_id, u.id, u.ref
            FROM {catalog}.silver.units u JOIN {catalog}.silver.editions e ON e.id = u.edition_id
            WHERE e.alignment_key IN ({listed}))
        SELECT a.alignment_key, a.id AS src, b.id AS dst, a.ref,
               concat('Same work and native reference: ', a.ref) AS evidence
        FROM u a JOIN u b
          ON a.alignment_key = b.alignment_key AND a.ref = b.ref AND a.edition_id < b.edition_id
    """).write.format("delta").mode("overwrite").option(
        "replaceWhere", f"alignment_key IN ({listed})"
    ).saveAsTable(f"{catalog}.gold.witness_alignments")
    print(f"aligned witnesses of {len(keys)} keys", flush=True)


def main():
    args = arguments()
    session = spark()
    lake.ensure(session, args.catalog)
    folder = Path(volume(args.catalog, "bronze", "sources"))
    artifacts = {r.url: r.sha256 for r in session.table(f"{args.catalog}.bronze.artifacts").collect()}
    parsed_at = datetime.now(timezone.utc)

    batch, failed, keys = [], [], set()
    for edition in args.editions:
        url = EDITIONS[edition].url
        if url not in artifacts:
            failed.append((edition, "artifact not acquired"))
            continue
        try:
            result = parse(edition, (folder / artifacts[url]).read_bytes())
        except (ValueError, KeyError, IndexError, StopIteration, OSError) as error:
            failed.append((edition, f"{type(error).__name__}: {error}"))
            continue
        result.edition.update(parsed_at=parsed_at, job_run_id=args.job_run_id)
        if result.edition["alignment_key"]:
            keys.add(result.edition["alignment_key"])
        batch.append(result)
        if sum(len(p.units) for p in batch) >= BATCH_UNITS:
            write(session, args.catalog, batch)
            batch = []
    if batch:
        write(session, args.catalog, batch)
    align(session, args.catalog, keys)

    for edition, reason in failed:
        print(f"failed {edition}: {reason}", file=sys.stderr)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(args.editions)} editions failed to parse")


if __name__ == "__main__":
    main()
