"""Managed Delta tables of the Databricks application and the writes the jobs make to them.

Every table is defined here once. Jobs create missing tables before writing; the reader reads the
same names through credential vending. Tables are clustered on the key the reader looks rows up by.
"""

# Table => (columns, clustering columns).
TABLES = {
    # Upstream artifact bytes in the `sources` volume, by URL; the snapshot every parse reads.
    "bronze.artifacts": (
        ["url STRING NOT NULL", "sha256 STRING NOT NULL", "bytes BIGINT NOT NULL",
         "acquired_at TIMESTAMP NOT NULL", "job_run_id BIGINT"],
        ["url"],
    ),
    "silver.editions": (
        ["id STRING NOT NULL", "work STRING", "tradition STRING", "family STRING", "edition STRING",
         "language STRING", "status STRING", "rights STRING", "url STRING", "params STRING",
         "pinned_sha256 STRING", "artifact_sha256 STRING NOT NULL", "source STRING NOT NULL",
         "source_code_sha STRING NOT NULL", "alignment_key STRING", "window_size INT", "window_stride INT",
         "inventory_records INT", "units INT", "readable_units INT", "sections INT", "gaps STRING",
         "parsed_at TIMESTAMP NOT NULL", "job_run_id BIGINT"],
        ["id"],
    ),
    "silver.units": (
        ["id STRING NOT NULL", "edition_id STRING NOT NULL", "pos INT NOT NULL", "section STRING",
         "ref STRING NOT NULL", "text STRING NOT NULL", "input_sha STRING NOT NULL"],
        ["edition_id", "pos"],
    ),
    "silver.locators": (
        ["unit_id STRING NOT NULL", "edition_id STRING NOT NULL", "locator STRING NOT NULL"],
        ["edition_id"],
    ),
    "silver.windows": (
        ["id STRING NOT NULL", "edition_id STRING NOT NULL", "title STRING", "kind STRING", "description STRING",
         "text STRING NOT NULL", "input_sha STRING NOT NULL"],
        ["edition_id"],
    ),
    "silver.window_members": (
        ["window_id STRING NOT NULL", "edition_id STRING NOT NULL", "unit_id STRING NOT NULL", "pos INT NOT NULL"],
        ["edition_id"],
    ),
    "gold.witness_alignments": (
        ["alignment_key STRING NOT NULL", "src STRING NOT NULL", "dst STRING NOT NULL", "ref STRING NOT NULL",
         "evidence STRING NOT NULL"],
        ["alignment_key"],
    ),
}

# Silver tables replaced together for each parsed edition, with the Parsed attribute holding their rows.
EDITION_TABLES = {
    "silver.editions": "edition",
    "silver.units": "units",
    "silver.locators": "locators",
    "silver.windows": "windows",
    "silver.window_members": "members",
}


def quoted(values):
    return ", ".join("'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'" for v in values)


def ensure(spark, catalog, *names):
    for name in names or TABLES:
        columns, cluster = TABLES[name]
        spark.sql(
            f"CREATE TABLE IF NOT EXISTS {catalog}.{name} ({', '.join(columns)}) CLUSTER BY ({', '.join(cluster)})"
        )


def replace(spark, catalog, name, rows, column, keys):
    """Replace the rows of `name` whose `column` is in `keys` with `rows`, in one atomic write."""
    table = f"{catalog}.{name}"
    schema = spark.table(table).schema
    frame = spark.createDataFrame([tuple(r.get(f.name) for f in schema.fields) for r in rows], schema)
    (frame.write.format("delta").mode("overwrite")
        .option("replaceWhere", f"{column} IN ({quoted(sorted(keys))})")
        .saveAsTable(table))
