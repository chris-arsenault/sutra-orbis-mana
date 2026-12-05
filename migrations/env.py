"""Alembic environment for the managed Delta tables of the `sutra` catalog.

Migrations run on the project's SQL warehouse as the identity in the environment (the deployer in
CI). Revisions name tables by schema; the connection's default catalog is DATABRICKS_CATALOG. The
version table lives in the `migrations` schema. Delta DDL is not transactional, so each revision
must be safe to rerun after a partial failure.
"""

import os

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import URL

CATALOG = os.environ.get("DATABRICKS_CATALOG", "sutra")
VERSION_SCHEMA = "migrations"


def url(host, token=None):
    return URL.create(
        "databricks",
        username="token" if token else None,
        password=token,
        host=host.removeprefix("https://").rstrip("/"),
        query={
            "http_path": f"/sql/1.0/warehouses/{os.environ.get('DATABRICKS_WAREHOUSE_ID', 'offline')}",
            "catalog": CATALOG,
            "schema": VERSION_SCHEMA,
        },
    )


def offline():
    """Render the SQL of pending revisions without connecting (`alembic upgrade head --sql`)."""
    context.configure(
        url=url(os.environ.get("DATABRICKS_HOST", "offline.cloud.databricks.com")),
        literal_binds=True,
        version_table_schema=VERSION_SCHEMA,
        transactional_ddl=False,
    )
    with context.begin_transaction():
        context.run_migrations()


def online():
    from databricks.sdk.core import Config

    config = Config()
    token = config.authenticate()["Authorization"].removeprefix("Bearer ")
    engine = create_engine(url(config.host, token), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, version_table_schema=VERSION_SCHEMA, transactional_ddl=False)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    offline()
else:
    online()
