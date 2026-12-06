"""Load translation batch files from the translation_inbox volume into enrichment.translations.

Each file is checked as a whole (sutra/translation_batches.py) against the current units and the
translations already loaded. A valid file's new rows are merged and the file moves to loaded/; a
rejected file stays in the inbox, its errors are printed, and the task fails after the others load.
"""

import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from .. import lake
from ..translation_batches import check, parse_lines
from .common import arguments, spark, volume


def main():
    args = arguments()
    session = spark()
    inbox = Path(volume(args.catalog, "enrichment", "translation_inbox"))
    batches = sorted(p for p in inbox.glob("*.jsonl") if p.is_file())
    if not batches:
        print("no translation batches in the inbox", flush=True)
        return

    parsed = {p.name: parse_lines(p.read_bytes()) for p in batches}
    unit_ids = sorted({r["unit_id"] for rows, _ in parsed.values() for r in rows})
    units = {}
    if unit_ids:
        ids = session.createDataFrame([(u,) for u in unit_ids], "id STRING")
        for r in session.table(f"{args.catalog}.silver.units").join(ids, "id").select("id", "edition_id", "input_sha").collect():
            units[r.id] = (r.edition_id, r.input_sha)
    shas = sorted({sha for _, sha in units.values()})
    loaded = {}
    if shas:
        keys = session.createDataFrame([(s,) for s in shas], "input_sha STRING")
        for r in session.table(f"{args.catalog}.enrichment.translations").join(keys, "input_sha").collect():
            loaded[(r.input_sha, r.translator)] = r.text

    done = inbox / "loaded"
    done.mkdir(exist_ok=True)
    now, rejected = datetime.now(UTC), []
    for path in batches:
        rows, errors = parsed[path.name]
        result = check(rows, units, loaded)
        errors = errors + result.errors
        if errors:
            rejected.append(path.name)
            for error in errors:
                print(f"{path.name}: {error}", file=sys.stderr)
            continue
        new = [{**r, "batch": path.name, "loaded_at": now, "job_run_id": args.job_run_id} for r in result.rows]
        inserted = lake.insert_missing(session, args.catalog, "enrichment.translations", new,
                                       ("input_sha", "translator"))
        for r in result.rows:
            loaded[(r["input_sha"], r["translator"])] = r["text"]
        shutil.move(str(path), str(done / path.name))
        print(f"{path.name}: loaded {inserted}, skipped {result.skipped} already loaded", flush=True)

    if rejected:
        raise SystemExit(f"{len(rejected)} of {len(batches)} translation batches rejected: {', '.join(rejected)}")


if __name__ == "__main__":
    main()
