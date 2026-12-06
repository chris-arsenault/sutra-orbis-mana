"""Read-only DuckDB access to the managed tables through Unity Catalog credential vending.

Uses no Databricks compute: Unity Catalog vends short-lived S3 credentials for each table and
DuckDB reads the Delta files directly. The caller's identity needs EXTERNAL USE SCHEMA and SELECT.
"""

CATALOG = "sutra"
REGION = "us-west-2"


def connect(client, catalog=CATALOG):
    """A DuckDB connection with `catalog` attached read-only, authenticated as the SDK client's identity."""
    import duckdb

    token = client.config.authenticate()["Authorization"].removeprefix("Bearer ")
    con = duckdb.connect()
    for extension in ("httpfs", "delta", "unity_catalog"):
        con.install_extension(extension)
        con.load_extension(extension)
    # Secrets take literals only; the token and host are base64url and a URL, so they hold no quote.
    con.execute(f"CREATE SECRET uc (TYPE UNITY_CATALOG, TOKEN '{token}', ENDPOINT '{client.config.host}', "
                f"AWS_REGION '{REGION}')")
    con.execute(f"ATTACH '{catalog}' AS {catalog} (TYPE UNITY_CATALOG, SECRET uc, READ_ONLY)")
    return con
