"""Corpus tables written by the acquire and parse tasks.

Revision ID: 0001
Revises:
Create Date: 2026-12-05

bronze.artifacts and gold.witness_alignments already exist with these columns, created by the
corpus job before migrations; IF NOT EXISTS adopts them.
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TABLES = {
    # Upstream artifact bytes in the `sources` volume, by URL; the snapshot every parse reads.
    "bronze.artifacts": """
        url STRING NOT NULL, sha256 STRING NOT NULL, bytes BIGINT NOT NULL,
        acquired_at TIMESTAMP NOT NULL, job_run_id BIGINT
    """,
    "silver.editions": """
        id STRING NOT NULL, work STRING, tradition STRING, family STRING, edition STRING,
        language STRING, status STRING, rights STRING, url STRING, params STRING,
        pinned_sha256 STRING, artifact_sha256 STRING NOT NULL, source STRING NOT NULL,
        source_code_sha STRING NOT NULL, alignment_key STRING, inventory_records INT, units INT,
        readable_units INT, sections INT, gaps STRING, parsed_at TIMESTAMP NOT NULL, job_run_id BIGINT
    """,
    "silver.units": """
        id STRING NOT NULL, edition_id STRING NOT NULL, pos INT NOT NULL, section STRING,
        ref STRING NOT NULL, text STRING NOT NULL, input_sha STRING NOT NULL
    """,
    "silver.locators": "unit_id STRING NOT NULL, edition_id STRING NOT NULL, locator STRING NOT NULL",
    "gold.witness_alignments": """
        alignment_key STRING NOT NULL, src STRING NOT NULL, dst STRING NOT NULL, ref STRING NOT NULL,
        evidence STRING NOT NULL
    """,
}

# Liquid clustering on the key the reader looks rows up by.
CLUSTER = {
    "bronze.artifacts": "url",
    "silver.editions": "id",
    "silver.units": "edition_id, pos",
    "silver.locators": "edition_id",
    "gold.witness_alignments": "alignment_key",
}


def upgrade():
    for table, columns in TABLES.items():
        op.execute(f"CREATE TABLE IF NOT EXISTS {table} ({' '.join(columns.split())}) CLUSTER BY ({CLUSTER[table]})")


def downgrade():
    for table in reversed(TABLES):
        op.execute(f"DROP TABLE IF EXISTS {table}")
