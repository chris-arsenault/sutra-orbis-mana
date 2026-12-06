# Sutra Orbis Mana

## Constraints

- **Platform:** The application runs on Databricks as designed in [docs/design/databricks-application.md](docs/design/databricks-application.md). Corpus builds and recorded research run as batch serverless Lakeflow Jobs writing Unity Catalog managed Delta tables (`sutra`) and managed MLflow. Reading uses no Databricks compute and nothing billed while idle (Ahara static site + Lambda API via Unity Catalog credential vending). There is one environment.
- **Initial corpus scope:** Research has not yet established usable cross-tradition comparison methods, so jobs load, parse, and embed only the initial edition set in `src/sutra/initial.py` (53 editions, 38,107 passages). Do not load, parse, or embed the full corpus; the set grows only by a user-approved change.
- **Spend and compute approval:** Do not start a billable Databricks job, OpenRouter embedding call, or large compute run without the user's go-ahead for that run and measured slice costs/timings first. Embeddings use Qwen3-Embedding-8B via OpenRouter under explicit `max_usd` and daily limits (`DAILY_LIMIT` is never raised or bypassed). No zero-data-retention host restriction; no legacy vector preservation.
- **Model boundary:** Chat/frontier models do not perform analysis (accounts, contrast, boundary judgment, relations). Analysis uses custom algorithms built from known techniques. Claude translates only in Claude Code sessions on the user's subscription (no paid translation API).
- **Source fidelity:** Preserve the 18 traditions ([docs/corpus/traditions.dataset.json](docs/corpus/traditions.dataset.json)), rights, source citations, and native boundaries of every edition. Comparisons are computed, not hand-labelled: do not add curated narratives, theme tags, event taxonomies, or curated parallels. Every computed similarity edge carries its method and evidence.
- **Legacy retirement:** The local SQLite pipeline, local server, and legacy evaluation/generation code are being retired. Delete each piece in the change whose Databricks replacement preserves its protections (pre-run validation, fingerprint reuse, slice limits, output contract, durable outputs, spend limit, evaluation isolation), and not before. Delete superseded documents rather than keeping them.

## Research discipline

Follow [docs/design/research.md](docs/design/research.md) for all exploratory work:

- **Start with a learning objective, not a parameter sweep.** State the specific unknown, competing mechanisms, minimal checkable slice, and decision unlocked before running anything.
- **Inspect real text outputs.** Always read concrete passages and matches; never judge a representation solely by aggregate metrics on a tiny probe set.
- **Known parallels are sanity checks only.** Never optimize representation choices to maximize recall on famous parallels.
- **Separate cleanup from research.** Parser garbage (`"...."`, `"(…)"`) and shared-lineage grouping (e.g., KJV vs. JPS) are data/metadata fixes, not representation experiments.
- **Prove tool viability on small samples first.** Iterate locally on slices read via Unity Catalog credential vending (free); promote to a Databricks `experiment` job once a finding or method is worth recording in MLflow.

## Code layout

### Active (Databricks application and research library)

| Location | Responsibility |
| --- | --- |
| `docs/design/research.md` | Exploratory research discipline, 2026-12-06 baselines, open learning questions, findings log |
| `docs/design/databricks-application.md` | Databricks platform, catalog, cost model, jobs, and planned Ahara reader architecture |
| `docs/corpus/traditions.dataset.json` | Roster of the 18 traditions and source families |
| `src/sutra/sources/<source>.py`, `source.py`, `parsers/` | Upstream source definitions, pinned artifacts, parsers, inventory checks, witness alignment |
| `src/sutra/initial.py`, `slices.py` | Tagged 53-edition initial set (development + held-out split) and named research slices |
| `src/sutra/editions.py`, `lake.py`, `jobs/` | Databricks corpus and research jobs (wheel console scripts) |
| `src/sutra/embedder.py`, `neighbors.py`, `linguistics.py`, `translation_batches.py`, `translation.md`, `uc.py`, `tools/` | OpenRouter Qwen3-8B embedding under spend limits, exact neighbors, Stanza parse scope, Claude translation batches, DuckDB reads via credential vending |
| `src/sutra/discovery/`, `src/sutra/methods/` | Pure-function comparison and discovery methods (segmentation, composition, alignment, calibration, events, contrast, metrics) |
| `src/sutra/recording.py`, `research_run.py`, `experiments/` | Databricks `experiment` and `evaluate` job core: pre-run validation, fingerprint reuse, output contract, evaluation isolation |
| `migrations/`, `databricks.yml`, `resources/`, `infrastructure/lakehouse/` | Alembic Delta table schemas, Lakeflow Job bundle, Terraform catalog/volumes/grants/warehouse |

### Legacy (local SQLite stack — to be deleted as Databricks + Ahara reader replace it)

| Location | Responsibility |
| --- | --- |
| `src/sutra/pipeline.py`, `corpus.py`, `coverage.py`, `spans.py`, `embedding.py`, `research.py`, `graph.py`, `compositions.py`, `entities.py`, `generation.py`, `translation.py`, `evaluation.py`, `server.py` | Local SQLite staged pipeline, loopback API server, and pre-Databricks helpers |
| `frontend/src/` | React research UI (will connect to the Ahara Lambda API in M5) |

For commands and local setup, see [README.md](README.md).
