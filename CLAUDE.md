# Sutra Orbis Mana

## Constraints

The application runs on Databricks as designed in [docs/design/databricks-application.md](docs/design/databricks-application.md). Corpus builds and research are batch serverless jobs that the researcher starts; they write managed Delta tables in the one catalog, `sutra`, and track runs in MLflow. Reading uses no Databricks compute and nothing that bills while idle: an Ahara static site and Lambda read the tables through Unity Catalog credential vending. There is one environment.

The research may not yield usable results, so the corpus is built and embedded only as far as the explorations need: the jobs load, parse and embed only the initial edition set in `src/sutra/initial.py`. Do not propose loading or embedding the whole corpus; the set grows only by a change the user approves.

Do not start a billable job run, embedding or model call without the user's go-ahead for that run. Embeddings use Qwen3-Embedding-8B through OpenRouter; paid embedding runs only under an explicit spend limit, and the local `DAILY_LIMIT` is not raised or bypassed. Claude translates in Claude Code sessions on the user's subscription; there is no paid translation API.

The local SQLite pipeline, experiment harness and server are being replaced. Delete each piece in the change whose Databricks replacement keeps its protections (validation before compute, fingerprint reuse, slice limits, the output contract, durable per-run outputs with failures recorded, the spend limit, evaluation isolation), and not before. Delete superseded documents rather than keeping them.

Preserve the rights, source citations and native boundaries of every edition. A computed similarity edge carries the method and evidence for the comparison.

## Project

The application finds and presents computed comparisons between historical religious passages across traditions. The researcher can trace each result back to the source edition. Comparisons are computed, not hand-labelled: do not add curated narratives, theme tags or event labels.

| Location | Responsibility |
| --- | --- |
| `src/sutra/sources/<source>.py`, `source.py`, `parsers/` | One file per upstream source: editions, pinned artifacts, extraction and cleaning rules, inventory, windows, alignment |
| `src/sutra/initial.py` | The initial edition set: the only editions the jobs build, split into development and held-out works |
| `src/sutra/editions.py`, `lake.py`, `jobs/` | Databricks application: one edition's artifact to silver rows; row writes into the managed Delta tables; job tasks run as wheel entry points ([design](docs/design/databricks-application.md)) |
| `src/sutra/embedder.py`, `neighbors.py`, `linguistics.py`, `translation_batches.py`, `translation.md`, `uc.py`, `tools/` | Corpus enrichment: paid-once embedding under `max_usd` and the daily limit; exact incremental neighbors; parse scope and reuse; translation instructions and batch checks; DuckDB reads through credential vending and the translation session tool |
| `migrations/` | Alembic revisions: every table schema and schema change, applied by the deploy |
| `databricks.yml`, `resources/`, `infrastructure/lakehouse/` | Job definitions (bundle); catalog, schemas, volumes, grants, secret scope and SQL warehouse (Terraform) |
| `src/sutra/pipeline.py`, `corpus.py`, `coverage.py` | Local staged builds scoped by source, edition and stage; run lineage; SQLite schema; verification |
| `src/sutra/spans.py` | Editorial boundaries, mechanical windows and range membership |
| `src/sutra/embedding.py`, `research.py`, `graph.py` | Embedding spaces and the paid-spend guard, cached vectors, comparison methods and typed adjacency |
| `src/sutra/server.py`, `frontend/src/` | Loopback API, local source artifacts and React research views |
| `src/sutra/entities.py` | Local participant and event extraction (Stanza entities, coreference and dependency parses) over English editions and machine translations; translations carry it to aligned originals |
| `src/sutra/generation.py`, `translation.py` | Machine translation by text-generation models through OpenRouter under the paid-spend guard; cached answers |
| `src/sutra/discovery/` | Label-free discovery methods: boundary evidence and choice, participant continuity and threads, hierarchical composition, resumption, porting to aligned originals, anchor chaining and local alignment, calibration, comparison views, ranking, metrics; events from dependency parses, narrative chains, structure-mapping alignment of event sequences and their structural contrast; recipe defaults for the discovery stages |
| `src/sutra/recording.py`, `compositions.py` | Run-scoped compositions, containment, alignments and candidates under the data contract; the served (materialized) ones for the API |
| `src/sutra/research_run.py`, `jobs/research.py`, `slices.py`, `experiments/` | Research experiments on named slices as the `experiment` and `evaluate` jobs: validation, fingerprint reuse, MLflow runs, outputs under the MLflow run ID, isolated evaluation judgments; one module per registry experiment; questions in the [experiment registry](docs/design/narrative-experiments.dataset.json) |
| `src/sutra/evaluation.py` | Embedding-space controls: same-reference recovery across translations and languages; corpus cost projection |

The source edition owns reference numbering. Align editions only where their reference systems correspond. Structural, alignment and computed edges have distinct types. For commands, read the local setup and evaluation sections in [README.md](README.md).
