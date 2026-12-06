# Sutra Orbis Mana

Comparative research platform for discovering computed, source-grounded parallels and contrasts across historical religious texts from 18 traditions. Every comparison traces back to its source edition, native reference, and scoring evidence—no hand-labelled narratives, theme tags, or curated parallels.

## Project status and architecture

- **Research methodology and current open questions:** [docs/design/research.md](docs/design/research.md)
- **Databricks platform and planned reader design:** [docs/design/databricks-application.md](docs/design/databricks-application.md)
- **Traditions and source-family roster:** [docs/corpus/traditions.dataset.json](docs/corpus/traditions.dataset.json)

Corpus builds and recorded research run as batch serverless Databricks Lakeflow Jobs writing Unity Catalog managed Delta tables (`sutra`) and managed MLflow. Reading is designed for zero Databricks compute and zero idle cost (an Ahara static site + Lambda API reading managed tables through Unity Catalog credential vending, built once exploratory research proves usable methods).

Work is currently scoped to the **initial edition set** in `src/sutra/initial.py`: 53 editions (38,107 passages) split into development and held-out works across traditions and genres. The full 503-edition registry stays unloaded until exploratory research establishes representations that produce useful results.

## Corpus and Databricks jobs

The **Lakehouse** GitHub Actions workflow tests the Python library, applies `infrastructure/lakehouse` Terraform, runs `alembic upgrade head` when `migrations/` changes, and deploys the bundle in `databricks.yml`. Deployment never starts a job.

| Job | Purpose |
| --- | --- |
| `corpus` | Acquires pinned artifacts (`bronze.sources`), parses editions with inventory checks (`silver`), embeds missing passages with Qwen3-Embedding-8B via OpenRouter under `max_usd` (`enrichment.embeddings`), computes top-3 cross-tradition neighbors (`gold.neighbors`), loads Claude translation batches (`enrichment.translations`), and runs Stanza (`enrichment.parses`) for editions in `src/sutra/initial.py` |
| `experiment` | Runs one module of `src/sutra/experiments/` on a named slice (`src/sutra/slices.py`), logging pinned Delta inputs, parameters, metrics, and outputs to MLflow and `research` tables with fingerprint reuse |
| `evaluate` | Scores a discovery MLflow run against `evaluation.judgments` under the isolated `sutra-evaluation` service principal |

To run a job manually with the operator credential:

```sh
with-cred -- databricks jobs run-now --json '{"job_id": JOB_ID, "job_parameters": {"editions": "dao"}}'
```

### Local slice reads and translations

Exploratory iteration reads managed Delta tables locally with DuckDB through Unity Catalog credential vending (`src/sutra/uc.py`) at zero Databricks compute cost.

Claude translates non-English editions on demand in Claude Code sessions following `src/sutra/translation.md`:

```sh
with-cred -- .venv/bin/python tools/translations.py pending EDITIONS --translator TRANSLATOR_ID
with-cred -- .venv/bin/python tools/translations.py upload BATCH.jsonl
```

Uploaded batches land in `enrichment.translation_inbox` and are loaded on the next `corpus` run.

## Local development and checks

Requires Linux or macOS, Python 3.12+, `uv`, Node 22.12+, and `pnpm` 10.29.3 (frontend ESLint rules live in `../ahara-standards`).

```sh
make setup   # create .venv, install CPU PyTorch + [linguistics,tools], install frontend deps
make check   # Python unit tests, frontend lint, TypeScript check, production frontend build
```

Render Alembic migrations offline without connecting to Databricks:

```sh
.venv/bin/alembic upgrade head --sql
```

## Interpreting results

Computed scores express similarity under a specific representation and method—never historical influence, common authorship, or theological equivalence. Source editions retain their own reference numbering, rights, manuscript gaps, and OCR/edition boundaries. Witness alignments connect only editions whose reference systems correspond.

## Legacy local stack

The repository still contains the original local SQLite pipeline and loopback server (`make build`, `make serve`, `make verify` using `.local/`). It is kept only until the Databricks jobs and Ahara reader fully replace it, and is not the target architecture.
