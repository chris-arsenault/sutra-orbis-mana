"""Writes the jobs make to the managed Delta tables.

Table schemas are Alembic revisions in migrations/, applied by the Lakehouse deploy; jobs only
write rows, into the schema the table already has.
"""

# Silver tables replaced together for each parsed edition, with the Parsed attribute holding their rows.
EDITION_TABLES = {
    "silver.editions": "edition",
    "silver.units": "units",
    "silver.locators": "locators",
}


def quoted(values):
    return ", ".join("'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'" for v in values)


def replace(spark, catalog, name, rows, column, keys):
    """Replace the rows of `name` whose `column` is in `keys` with `rows`, in one atomic write."""
    table = f"{catalog}.{name}"
    schema = spark.table(table).schema
    frame = spark.createDataFrame([tuple(r.get(f.name) for f in schema.fields) for r in rows], schema)
    (frame.write.format("delta").mode("overwrite")
        .option("replaceWhere", f"{column} IN ({quoted(sorted(keys))})")
        .saveAsTable(table))
