"""Enrichment, neighbor, research and evaluation tables.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-05

The corpus job writes enrichment and gold.neighbors; the experiment job writes research outputs
under the MLflow run ID; evaluation.judgments holds the researcher's and the evaluate job's
judgments, readable only by the evaluation identity and the researcher.
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

TABLES = {
    # One vector per model and unit text (silver.units.input_sha). A text over the model's input
    # limit is embedded in parts; its vector is their length-weighted mean.
    "enrichment.embeddings": ("""
        model STRING NOT NULL, input_sha STRING NOT NULL, vector ARRAY<FLOAT> NOT NULL, parts INT NOT NULL,
        tokens BIGINT NOT NULL, usd DOUBLE NOT NULL, embedded_at TIMESTAMP NOT NULL, job_run_id BIGINT
    """, "model, input_sha"),
    # Machine translations from the researcher's Claude Code sessions, one per unit text and translator.
    "enrichment.translations": ("""
        input_sha STRING NOT NULL, unit_id STRING NOT NULL, edition_id STRING NOT NULL, translator STRING NOT NULL,
        instructions STRING NOT NULL, text STRING NOT NULL, translated_on DATE NOT NULL, batch STRING NOT NULL,
        loaded_at TIMESTAMP NOT NULL, job_run_id BIGINT
    """, "edition_id"),
    # Participants and events of one edition's text layer at one parser version. Chains join across
    # the edition's blocks, so an edition is the unit of reuse; texts_sha covers every input text.
    "enrichment.parses": ("""
        edition_id STRING NOT NULL, layer STRING NOT NULL, parser STRING NOT NULL, descriptor STRING NOT NULL,
        texts_sha STRING NOT NULL, chains STRING NOT NULL, mentions STRING NOT NULL, events STRING NOT NULL,
        statistics STRING NOT NULL, parsed_at TIMESTAMP NOT NULL, job_run_id BIGINT
    """, "edition_id"),
    # The top neighbors of each embedded unit in other traditions and works, by cosine.
    "gold.neighbors": ("""
        model STRING NOT NULL, unit_id STRING NOT NULL, edition_id STRING NOT NULL, query_sha STRING NOT NULL,
        rank INT NOT NULL, target_id STRING NOT NULL, target_edition_id STRING NOT NULL, cosine DOUBLE NOT NULL,
        job_run_id BIGINT
    """, "model, edition_id"),
    # Research outputs (sutra/recording.py), keyed by the MLflow run that recorded them.
    "research.compositions": ("""
        mlflow_run_id STRING NOT NULL, id INT NOT NULL, edition_id STRING NOT NULL, scale STRING, first INT NOT NULL,
        last INT NOT NULL, origins STRING NOT NULL, gaps STRING NOT NULL, evidence STRING NOT NULL, key STRING NOT NULL
    """, "mlflow_run_id, edition_id"),
    "research.composition_members": ("""
        mlflow_run_id STRING NOT NULL, composition INT NOT NULL, pos INT NOT NULL, unit STRING NOT NULL
    """, "mlflow_run_id, composition"),
    "research.containment": ("""
        mlflow_run_id STRING NOT NULL, parent INT NOT NULL, child INT NOT NULL
    """, "mlflow_run_id"),
    "research.alignments": ("""
        mlflow_run_id STRING NOT NULL, id INT NOT NULL, left_edition STRING NOT NULL, right_edition STRING NOT NULL,
        left_composition INT, right_composition INT, raw DOUBLE, normalized DOUBLE, left_coverage DOUBLE,
        right_coverage DOUBLE, evidence STRING NOT NULL
    """, "mlflow_run_id"),
    "research.alignment_pairs": ("""
        mlflow_run_id STRING NOT NULL, alignment INT NOT NULL, pos INT NOT NULL, left_unit STRING NOT NULL,
        right_unit STRING NOT NULL, score DOUBLE
    """, "mlflow_run_id, alignment"),
    "research.candidates": ("""
        mlflow_run_id STRING NOT NULL, query STRING NOT NULL, ranking STRING NOT NULL, rank INT NOT NULL,
        target STRING NOT NULL, scores STRING NOT NULL
    """, "mlflow_run_id, query"),
    "research.chains": ("""
        mlflow_run_id STRING NOT NULL, edition_id STRING NOT NULL, id INT NOT NULL, label STRING NOT NULL, type STRING,
        mentions INT NOT NULL, units INT NOT NULL, evidence STRING NOT NULL
    """, "mlflow_run_id, edition_id"),
    "research.mentions": ("""
        mlflow_run_id STRING NOT NULL, edition_id STRING NOT NULL, unit STRING NOT NULL, start INT NOT NULL,
        stop INT NOT NULL, chain INT NOT NULL, text STRING NOT NULL, type STRING, layer STRING NOT NULL
    """, "mlflow_run_id, edition_id"),
    "research.events": ("""
        mlflow_run_id STRING NOT NULL, edition_id STRING NOT NULL, id INT NOT NULL, unit STRING NOT NULL,
        start INT NOT NULL, stop INT NOT NULL, lemma STRING NOT NULL, text STRING NOT NULL, layer STRING NOT NULL,
        features STRING NOT NULL, args STRING NOT NULL, links STRING NOT NULL
    """, "mlflow_run_id, edition_id"),
    "research.event_slots": ("""
        mlflow_run_id STRING NOT NULL, lemma STRING NOT NULL, role STRING NOT NULL, count INT NOT NULL
    """, "mlflow_run_id"),
    "research.event_pairs": ("""
        mlflow_run_id STRING NOT NULL, a_lemma STRING NOT NULL, a_role STRING NOT NULL, b_lemma STRING NOT NULL,
        b_role STRING NOT NULL, count INT NOT NULL, before INT NOT NULL
    """, "mlflow_run_id"),
    "research.schemas": ("""
        mlflow_run_id STRING NOT NULL, id INT NOT NULL, slots STRING NOT NULL, score DOUBLE NOT NULL,
        evidence STRING NOT NULL
    """, "mlflow_run_id"),
    "research.analyses": ("""
        mlflow_run_id STRING NOT NULL, subject STRING NOT NULL, task STRING NOT NULL, output STRING NOT NULL
    """, "mlflow_run_id"),
    # The run served for each discovery product; written by the researcher.
    "research.releases": ("""
        product STRING NOT NULL, mlflow_run_id STRING NOT NULL, released_at TIMESTAMP NOT NULL, note STRING
    """, "product"),
    "evaluation.judgments": ("""
        id STRING NOT NULL, subject STRING NOT NULL, verdict STRING NOT NULL, rationale STRING NOT NULL,
        evidence STRING NOT NULL, source STRING NOT NULL, mlflow_run_id STRING, at TIMESTAMP NOT NULL
    """, "subject"),
}


def upgrade():
    for table, (columns, cluster) in TABLES.items():
        op.execute(f"CREATE TABLE IF NOT EXISTS {table} ({' '.join(columns.split())}) CLUSTER BY ({cluster})")


def downgrade():
    for table in reversed(TABLES):
        op.execute(f"DROP TABLE IF EXISTS {table}")
