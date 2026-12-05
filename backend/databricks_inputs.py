"""Move a named experiment slice between SQLite and versioned Delta inputs."""

import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pyarrow as pa
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import TableNotFoundError

from .corpus import DATA, connect
from .slices import SLICES


def projections(editions):
    marks = ",".join("?" for _ in editions)
    selected = f"IN ({marks})"
    by_edition = f"edition_id {selected}"
    unit_ids = f"SELECT id FROM units WHERE {by_edition}"
    span_ids = f"SELECT id FROM spans WHERE {by_edition}"
    aligned = f"kind='aligned edition' AND src IN ({unit_ids}) AND dst IN ({unit_ids})"
    entities = "run IN (SELECT run FROM materializations WHERE stage='entities')"
    return {
        "runs": (f"(scope {selected} AND stage IN ('extract','spans','embed','entities','translate')) "
                 f"OR id IN (SELECT run FROM edges WHERE {aligned})", editions * 3),
        "editions": (f"id {selected}", editions),
        "units": (by_edition, editions),
        "locators": (f"unit IN ({unit_ids})", editions),
        "source_inventory": (by_edition, editions),
        "spans": (by_edition, editions),
        "members": (f"span IN ({span_ids})", editions),
        "vectors": (f"(space,digest) IN (SELECT space,digest FROM inputs WHERE {by_edition})", editions),
        "inputs": (by_edition, editions),
        "materializations": (f"scope {selected} AND stage IN ('extract','spans','embed','entities','translate')", editions),
        "translations": (f"{by_edition} AND run IN (SELECT run FROM materializations WHERE stage='translate')", editions),
        "chains": (f"{by_edition} AND {entities}", editions),
        "mentions": (f"{by_edition} AND {entities}", editions),
        "events": (f"{by_edition} AND {entities}", editions),
        "edges": (aligned, editions * 2),
        "judgments": ("run IS NULL AND json_array_length(evidence)>0 AND NOT EXISTS ("
                      f"SELECT 1 FROM json_each(evidence) WHERE value NOT IN ({unit_ids} UNION {span_ids}))",
                      editions * 2),
    }


TYPES = {"TEXT": pa.string(), "INTEGER": pa.int64(), "BLOB": pa.binary(), "REAL": pa.float64()}


def export_slice(source, base_uri, slice_name, options=None, mode="error"):
    entries = projections(SLICES[slice_name].editions)
    full_uri = Path(source).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(full_uri, uri=True)) as db, closing(connect(":memory:")) as schema_db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        for name, (condition, args) in entries.items():
            schema = pa.schema([(row["name"], TYPES[row["type"]])
                                for row in schema_db.execute(f"PRAGMA table_info({name})")])
            present = db.execute("SELECT 1 FROM sqlite_schema WHERE name=?", (name,)).fetchone()
            rows = [dict(row) for row in db.execute(f"SELECT * FROM {name} WHERE {condition}", args)] if present else []
            if name == "mentions":
                for row in rows:
                    row.setdefault("layer", "native")
            location = f"{base_uri.rstrip('/')}/{name}"
            write_deltalake(location, pa.Table.from_pylist(rows, schema=schema),
                            storage_options=options(location) if callable(options) else options, mode=mode)


def load_slice(db, base_uri, slice_name, options=None):
    editions = SLICES[slice_name].editions
    with db:
        for name in projections(editions):
            try:
                location = f"{base_uri.rstrip('/')}/{name}"
                table = DeltaTable(location, version=0, storage_options=options(location) if callable(options)
                                   else options).to_pyarrow_table(engine="datafusion")
            except TableNotFoundError:
                if name == "judgments":  # The original input fixture predates evaluation inputs.
                    continue
                raise
            if name == "editions" and set(table["id"].to_pylist()) != set(editions):
                raise ValueError(f"Snapshot editions differ from the declared slice {slice_name}")
            names = [row[1] for row in db.execute(f"PRAGMA table_info({name})")]
            columns = ",".join(f'"{column}"' for column in names)
            values = ",".join("?" for _ in names)
            db.executemany(f"INSERT INTO {name} ({columns}) VALUES ({values})",
                           (tuple(row[column] for column in names) for row in table.to_pylist()))


def check_inputs(db, slice_name):
    from .embedding import active, edition_inputs, space_key

    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Lakehouse snapshot has broken input references")
    space = active()
    key = space_key(space)
    bad_vectors = db.execute("SELECT count(*) FROM vectors WHERE space=? AND length(data)<>?",
                             (key, space.dimensions * 4)).fetchone()[0]
    if bad_vectors:
        raise ValueError(f"Lakehouse snapshot has {bad_vectors} vectors with incorrect dimensions")
    for edition in SLICES[slice_name].editions:
        inputs, missing = edition_inputs(db, edition, space, key)
        if not inputs or missing:
            raise ValueError(f"{edition}: {len(inputs)} embedding inputs, {len(missing)} uncached")
        print(f"{edition}: {len(inputs)} cached embedding inputs")


def verify_slice(db, base_uri, slice_name):
    from databricks.sdk import WorkspaceClient

    from .databricks_runs import register_delta

    check_inputs(db, slice_name)
    schema = os.environ["SUTRA_EXPERIMENT_TABLE"].rsplit(".", 1)[0]
    client = WorkspaceClient()
    for name in ("units", "vectors"):
        register_delta(client, f"{schema}.input_{name}", f"{base_uri.rstrip('/')}/{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "load", "verify"))
    parser.add_argument("slice", choices=SLICES)
    parser.add_argument("uri")
    parser.add_argument("--database", type=Path, default=DATA / "corpus.sqlite3")
    args = parser.parse_args()
    if args.action == "export":
        export_slice(args.database, args.uri, args.slice)
    else:
        with closing(connect(args.database)) as db:
            load_slice(db, args.uri, args.slice)
            if args.action == "verify":
                verify_slice(db, args.uri, args.slice)


if __name__ == "__main__":
    main()
