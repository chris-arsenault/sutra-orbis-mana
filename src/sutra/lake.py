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


def frame(spark, catalog, name, rows):
    """`rows` (dicts) as a DataFrame with the table's own schema; missing columns are null."""
    schema = spark.table(f"{catalog}.{name}").schema
    return spark.createDataFrame([tuple(r.get(f.name) for f in schema.fields) for r in rows], schema)


def insert_missing(spark, catalog, name, rows, keys):
    """Insert the rows whose `keys` columns match no existing row, in one MERGE; returns the count."""
    if not rows:
        return 0
    view = f"incoming_{name.replace('.', '_')}"
    frame(spark, catalog, name, rows).createOrReplaceTempView(view)
    on = " AND ".join(f"t.{k} = s.{k}" for k in keys)
    result = spark.sql(f"MERGE INTO {catalog}.{name} t USING {view} s ON {on} WHEN NOT MATCHED THEN INSERT *")
    return int(result.first()["num_inserted_rows"])


def replace(spark, catalog, name, rows, column, keys):
    """Replace the rows of `name` whose `column` is in `keys` with `rows`, in one atomic write."""
    (frame(spark, catalog, name, rows).write.format("delta").mode("overwrite")
        .option("replaceWhere", f"{column} IN ({quoted(sorted(keys))})")
        .saveAsTable(f"{catalog}.{name}"))
