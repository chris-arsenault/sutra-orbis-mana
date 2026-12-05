# Sutra Orbis Mana

## Constraints

Keep the research reader and legacy corpus database local. The Databricks experiment workflow reads the authorized development slice from private project Delta storage and publishes results to Unity Catalog and managed MLflow. Embedding requests go to the local embedder or through OpenRouter, restricted to zero-data-retention hosts. Paid embedding runs only with an explicit `--spend-limit` and is recorded in the `spend` table; do not raise `DAILY_LIMIT` or bypass the budget. Preserve the rights, source citations and native boundaries of every edition. A computed similarity edge carries the method and evidence for the comparison.

## Project

The application finds and presents computed comparisons between historical religious passages across traditions. The researcher can trace each result back to the source edition. Comparisons are computed, not hand-labelled: do not add curated narratives, theme tags or event labels.

| Location | Responsibility |
| --- | --- |
| `src/sutra/sources/<source>.py`, `source.py`, `parsers/` | One file per upstream source: editions, pinned artifacts, extraction and cleaning rules, inventory, windows, alignment |
| `src/sutra/editions.py`, `lake.py`, `jobs/` | Databricks application: one edition's artifact to silver rows; the managed Delta tables; job tasks run as wheel entry points ([design](docs/design/databricks-application.md)) |
| `databricks.yml`, `resources/`, `infrastructure/lakehouse/` | Job definitions (bundle); catalogs, volumes, grants and secret scope (Terraform) |
| `src/sutra/pipeline.py`, `corpus.py`, `coverage.py` | Local staged builds scoped by source, edition and stage; run lineage; SQLite schema; verification |
| `src/sutra/spans.py` | Editorial boundaries, mechanical windows and range membership |
| `src/sutra/embedding.py`, `research.py`, `graph.py` | Embedding spaces and the paid-spend guard, cached vectors, comparison methods and typed adjacency |
| `src/sutra/server.py`, `frontend/src/` | Loopback API, local source artifacts and React research views |
| `src/sutra/entities.py` | Local participant and event extraction (Stanza entities, coreference and dependency parses) over English editions and machine translations; translations carry it to aligned originals |
| `src/sutra/generation.py`, `translation.py` | Machine translation by text-generation models through OpenRouter under the paid-spend guard; cached answers |
| `src/sutra/discovery/` | Label-free discovery methods: boundary evidence and choice, participant continuity and threads, hierarchical composition, resumption, porting to aligned originals, anchor chaining and local alignment, calibration, comparison views, ranking, metrics; events from dependency parses, narrative chains, structure-mapping alignment of event sequences and their structural contrast; recipe defaults for the discovery stages |
| `src/sutra/recording.py`, `compositions.py` | Run-scoped compositions, containment, alignments and candidates under the data contract; the served (materialized) ones for the API |
| `src/sutra/harness.py`, `slices.py`, `experiments/` | Research experiments on named slices: run lineage and reuse, one module per registry experiment, isolated evaluation judgments ([design](docs/design/narrative-discovery.md)) |
| `src/sutra/evaluation.py` | Embedding-space controls: same-reference recovery across translations and languages; corpus cost projection |

The source edition owns reference numbering. Align editions only where their reference systems correspond. Structural, alignment and computed edges have distinct types. For commands, read the local setup and evaluation sections in [README.md](README.md).
