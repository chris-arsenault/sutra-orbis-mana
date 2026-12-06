# Databricks application

Sutra Orbis Mana keeps its data in Unity Catalog managed Delta tables and tracks research in managed MLflow. Every write happens in batch: Databricks jobs build the corpus, call models and run experiments, and the researcher starts each one. Reading never uses Databricks compute. The reader is an Ahara static site with a Lambda API that reads the managed tables through Unity Catalog credential vending.

## Cost model

| Side | What runs | When it bills |
| --- | --- | --- |
| Write | Serverless Lakeflow Jobs in standard performance mode; OpenRouter embedding calls from those jobs; predictive optimization after writes | Only during a batch the researcher starts. Each batch's cost is projected from the dev slice and measured from `system.billing.usage` |
| Read | CloudFront, S3 and the reader Lambda | Per request in AWS. No Databricks charge and nothing billed while idle |
| Storage | S3 | A few GB, under $1/month |

### Expected write-side cost

Prices: AWS Premium, US West (Oregon), from Databricks' pricing data on 2026-12-05. Serverless jobs cost $0.35/DBU. Serverless notebooks cost $0.75/DBU. Serverless bills with a one-minute minimum and does not bill VM startup. The jobs build only the initial edition set in `src/sutra/initial.py`: 53 editions, 38,107 passages and 6.4M characters, 5.9% of the 645,401 registered passages. The research may not yield usable results, so the corpus grows only as far as the explorations need, by a reviewed change to that set. At the legacy run's measured 0.56 tokens per character, one embedding setting over the initial set is about 3.6M tokens, about $0.04.

| Work | Basis | Estimate |
| --- | --- | --- |
| Embed the initial set with Qwen3-Embedding-8B | ~3.6M tokens per embedding setting at OpenRouter's $0.01/M, called from the job | About $0.04 per setting, plus the job's compute |
| Translate non-English text | Claude in Claude Code on the researcher's subscription. Upper bound if every non-English edition is translated: ~31M input and ~12M output tokens | No per-token charge; limited by subscription usage |
| Stanza parses | Not estimated: the editions, the Stanza processors and the translation coverage are not chosen | Measured on a slice first |
| Neighbors | Not estimated: depends on how many units are embedded and the vector dimensions | Measured on a slice first |
| Acquire and parse | The 3-edition test took 8 minutes | Under $1 |

Experiments are not estimated until their modules and slices are chosen. Later builds pay only for changed editions and new hashes. Serverless DBUs per core-hour are not published, so a run's cost comes from `system.billing.usage` after it runs, and a larger run's scope and timeout are set from a measured slice run.

Algorithm design iterates on the pure-function library locally against slices read through credential vending. Those reads are free, and local iteration avoids $0.75/DBU interactive serverless. Recorded experiments run as jobs.

### Read-side cost

Reads pay Lambda duration, S3 GET requests and cross-region transfer. The Ahara ALB and the reader Lambda are in `us-east-1`, and the data bucket is in `us-west-2`. Transfer is about $0.02/GB, and the Lambda's `/tmp` cache keeps repeated reads local. A month of reading costs cents. Nothing in the design bills by the hour, so read cost never accumulates without traffic.

## Components

| Concern | Feature | Responsibility |
| --- | --- | --- |
| Data and governance | Unity Catalog managed Delta tables and volumes in the project bucket | Every dataset, grants, lineage of the jobs that write it |
| Corpus build | Lakeflow Job `corpus`: serverless, standard performance mode, Python tasks | Source files to published tables; enrichment computed once per input hash |
| Embeddings | Qwen3-Embedding-8B on OpenRouter, called from the jobs with the key in the `sutra` secret scope | Vectors with their tokens and cost, paid once per text |
| Translations | Claude Code sessions on the researcher's subscription; files loaded by the `corpus` job | Machine translations with their provenance |
| Research | Lakeflow Jobs `experiment` and `evaluate`, managed MLflow | Method runs, metrics, artifacts and input table versions |
| Reader | Ahara `website` (S3 + CloudFront) and `alb-api` (Lambda behind the shared ALB with Cognito) | React views; API over the managed tables through DuckDB and credential vending |
| Cost control | Standard performance mode, `max_usd` and daily limit before embedding calls, job timeouts, account budget alert | Predictable batch spend |
| Delivery | Terraform (data, identity, reader infrastructure), Alembic migrations (table schemas) and a Declarative Automation Bundle (jobs, MLflow experiment), GitHub Actions | CI tests and deploys and never starts a workload |

## Catalog

One catalog, `sutra`, with managed storage in the project bucket. A research project has one environment; small runs use named slices, not a second catalog. Tables are managed Delta tables with predictive optimization and liquid clustering on their lookup keys. Predictive optimization runs after writes, so it is a write-side cost. External data access is enabled on the metastore so the reader can use credential vending.

| Schema | Contents | Written by |
| --- | --- | --- |
| `bronze` | Volume `sources`: upstream files named by SHA-256. `artifacts`: the snapshot SHA-256 of each URL, which unpinned editions parse | `corpus` |
| `silver` | `editions` (with rights and artifact SHA), `units`, `locators` | `corpus` |
| `enrichment` | `embeddings` (model, input_sha, vector, parts, tokens, usd), `translations` (input_sha, unit, translator, instructions, text, batch), `parses` (one row per edition and text layer: parser, texts_sha, chains, mentions and events as JSON). Volume `translation_inbox`: translation batch files awaiting load | `corpus` and `experiment` (embeddings only), inserting only missing keys; the researcher's sessions upload to the inbox |
| `gold` | `neighbors` (top 3 across traditions and works per embedded unit per model; the reader's candidate depth is chosen in M5), `witness_alignments`, released discovery views | `corpus`, releases |
| `research` | Method outputs keyed by `mlflow_run_id` (`compositions`, `composition_members`, `containment`, `alignments`, `alignment_pairs`, `candidates`, `chains`, `mentions`, `events`, `event_slots`, `event_pairs`, `schemas`, `analyses`), `releases` | `experiment`; `releases` by the researcher |
| `evaluation` | `judgments` | Researcher; read by `evaluate` |

The source registry in code owns edition identity, reference numbering and rights. Each edition keeps its native locators and order. Witness alignment pairs only editions whose reference systems correspond. Rows carry their artifact SHA, so every passage traces to the exact upstream bytes.

## Write side

### Corpus build

The Lakeflow Job `corpus` runs on demand. Parameters choose editions of the initial set; empty selects the whole initial set, and an edition outside it is refused before any work.

1. `acquire`: download each pinned artifact missing from the volume, verify its SHA-256 and store it under that hash. An edition without a pinned checksum keeps its URL's first download, recorded in `bronze.artifacts`, as the snapshot until a run sets `refresh`.
2. `parse`: run each source module over its artifact and replace that edition's rows in `silver` (`replaceWhere` by edition). Inventory checks fail the task on a violation: counts, unique native references, alignment endpoints. Rebuild `witness_alignments` for affected witness groups.
3. `embed`: estimate the tokens and cost of the passage texts in the model's languages that have no vector. With the job parameter `max_usd` at 0, the default, report the estimate and embed nothing. Otherwise stop before any request if the estimate exceeds `max_usd` or the daily limit, then embed and `MERGE` the vectors. Each text is paid for once.
4. `neighbors`: exact top-3 cosine neighbors across traditions and works, by NumPy block products, recomputed only for queries whose edition's vectors or stored neighbors changed. Over the whole initial set, whatever the run's editions.
5. `load_translations`: validate the batch files in `translation_inbox` and `MERGE` them into `enrichment.translations`. A batch loads whole or not at all: each row must match a current unit's input hash, and a passage already translated by that translator is skipped when identical and rejected when different. Loaded files move to `translation_inbox/loaded/`; a rejected file stays and fails the task after the others load.
6. `linguistics`: Stanza participants and events for English editions, and for other editions through their Claude translation once every passage has one. Chains join across an edition's blocks, so the edition is the unit of reuse: an edition is reparsed when its texts or the parser (Stanza versions, settings, extraction code) change. Each parse passes the recording contract's participant and event checks before it is written. Porting to aligned originals belongs to the experiments.

A rerun costs nothing for unchanged editions and texts, apart from job startup. The job stops after 3 hours; a larger run's limit comes from a measured slice run.

### Models

Qwen3-Embedding-8B is the embedding model. An embedding setting is its input instruction (none, or a task description) and the number of dimensions read, and each setting is its own space (`src/sutra/embedder.py`). Vectors are requested and stored at the full 4096 dimensions, one row per text and instruction; a setting with fewer dimensions reads the leading dimensions renormalized, which Qwen3-Embedding is trained to support, so comparing dimensions costs no extra requests. An experiment names its settings as parameters: `qwen3-8b` for no instruction at full dimensions, or `{"instruction": ..., "dimensions": ...}`; an asymmetric comparison names one setting per side. The corpus job embeds the default setting. Choosing settings is exploratory research ([docs/design/research.md](research.md)), not configuration. The jobs call OpenRouter directly with the API key from the `sutra` secret scope. OpenRouter bills per token; Databricks bills only the job's compute. Every vector records its tokens and dollars, so spend is a sum over `enrichment.embeddings`. The `corpus` job's `embed` task and the `experiment` job embed, both under a `max_usd` and the daily limit in `src/sutra/embedding.py`.

An AI Gateway external-model endpoint was the first design. Its documentation does not establish that the `dimensions` parameter reaches a custom provider, and its usage tracking is a paid feature that duplicates the per-vector cost records.

### Translations

Claude translates in Claude Code sessions on the researcher's subscription. A session:

1. Lists the passages that still need a translation by its translator: `tools/translations.py pending EDITIONS --translator T`. The tool queries `silver` and `enrichment.translations` with DuckDB through credential vending, which costs nothing.
2. Translates them with the instructions in `src/sutra/translation.md`. One passage becomes one translation, and every rendering stays tied to its source passage by `input_sha`.
3. Writes a JSON Lines batch (`unit_id`, `input_sha`, `text`, `translator`, `instructions`, `translated_on`) and uploads it with `tools/translations.py upload FILE`, through the Files API, which also costs nothing.

The next `corpus` run loads the batch, so translations reach the tables through the same batch write as everything else. The translator field records the Claude model and session date. The reader labels every translation as machine-generated.

Translation scope follows the research. Translate the editions that a slice or a released product needs, starting with originals that have no aligned English edition. Translating every non-English edition is about 31M input and 12M output tokens. That would take many sessions against the subscription's usage limits.

### Research

Exploratory investigations iterate locally against slices read through Unity Catalog credential vending (zero Databricks compute cost) to answer concrete learning objectives before committing to corpus-scale enrichment or recorded runs ([docs/design/research.md](research.md)).

When a representation or method is worth recording durably, the `experiment` job runs one module of `src/sutra/experiments/` on one slice with JSON parameter overrides (`src/sutra/research_run.py`, `src/sutra/jobs/research.py`). It reads the slice's rows of `silver`, `enrichment.parses`, `enrichment.translations` and `gold.witness_alignments` at pinned Delta versions and logs each table and version as an MLflow dataset input (`mlflow.data.load_delta`). Unit vectors come from `enrichment.embeddings`. Mechanical windows are computed from units under each source's rule, and a window's vector is the mean of its units' vectors. Parameters, metrics and artifacts go to the MLflow experiment `sutra`, and tabular outputs to `research` tables under the MLflow run ID. A fingerprint tag lets an identical finished run be reused unless `force` is set. Slices are named in `src/sutra/slices.py` with the role `smoke`, `dev` or `holdout`; a holdout slice runs only when `holdout` is set.

The `evaluate` job scores a discovery run, named by its MLflow run ID, against `evaluation.judgments` and records its own MLflow run. It runs as the `sutra-evaluation` service principal. Only that principal and the researcher can read `evaluation`. The researcher records judgments by writing `evaluation.judgments` or through the evaluation module's `judgments` parameter.

Machine translation in experiments is the Claude translations already loaded: an experiment that compares threads from a translation (COMP-04) reads the translation-layer parse and fails before the run without one.

`research.releases` names the run served for each discovery product. The `gold` discovery views select that run's rows.

The MLflow UI in the workspace is the research view of runs and metrics.

The `experiment` and `evaluate` jobs replace the local experiment harness and keep every protection it gives, so a long run never ends with nothing to show:

- **Validation before compute**: an unknown module, slice or parameter, an embedding setting that is not Qwen3-Embedding-8B with an instruction and 32 to 4096 dimensions, a module of the other job's role, a holdout slice without `holdout`, or a slice edition without silver rows fails before any table is read or before the MLflow run starts.
- **Reuse**: the fingerprint covers the module's code and the library modules it reaches, the parameters, the slice, the model and a content digest of each slice edition's units, parse, translations and witness alignments, so a write to another edition does not prevent reuse; evaluation also covers the judgments. An identical finished run is reused instead of rerun unless `force` is set.
- **Slice limits**: a module reads and records only the slice's editions.
- **Output contract**: the recorder checks every output before it is written: compositions in source order with evidence for skipped text, strict acyclic containment, order-preserving alignments, ranked candidates with their scores, participant mentions and events that are exact character ranges of the unit text, counted narrative slots, and judgments with subject, verdict, rationale, evidence and source.
- **Durable results**: outputs are appended under the MLflow run ID only after the method returns, so runs coexist and compare, and the run ends FINISHED only after every table is written. A failure deletes the run's rows from the tables already written, keeps the error, metrics so far and spend in MLflow, and ends the run FAILED.
- **Spend**: an experiment that embeds texts without a vector needs a `max_usd` and stops before exceeding it or the daily limit; every vector records its tokens and cost.
- **Evaluation isolation**: only `evaluate`, running as `sutra-evaluation`, reads or records judgments; the jobs identity has no access to `evaluation`.

The local harness is deleted. The local pipeline and server stay until the reader replaces them.

## Read side

The React build is served by the Ahara `website` module. The API is a Python Lambda behind the shared ALB through `alb-api`, with Cognito JWT validation on every route. It keeps the current routes: catalog, sections, units, search, selection, graph, matches, compositions, participants, events, translations, alignment, lineage, comparisons and diffs.

The Lambda reads managed tables with DuckDB using the Unity Catalog REST API. Its execution role signs in to Databricks through AWS outbound federation as the `sutra-reader` service principal, so no secret is stored. Unity Catalog vends short-lived read credentials for each table. Tokens and credentials are cached for their lifetime in the warm Lambda.

- Edition and passage routes read only that edition's files: tables are clustered by edition.
- Text search scans `units` and caches the table in `/tmp` between warm invocations.
- Related texts take candidates from `gold.neighbors`, fetch the candidates' vectors from `enrichment.embeddings` and rerank them with the chosen comparison method (whole input, pooled, coverage, one-to-one or sequence). The methods come from the same library the experiments use.
- Saved comparisons are JSON objects named by fingerprint in the reader's own S3 bucket. They are application state, not corpus data. An unchanged pair returns the existing object.
- Source downloads return a short-lived presigned URL for the original in the `sources` volume.
- Lineage combines a row's artifact SHA, its producing job run or MLflow run, and links to Catalog Explorer and MLflow.

The reader reads each table's latest version. Writes happen only in batches the researcher starts, and each table write is atomic.

## Identity and governance

| Principal | Access |
| --- | --- |
| `sutra-deployer` (GitHub Actions, OIDC federation) | Deploys and owns bundle resources |
| `sutra-jobs` (runs `corpus`, `experiment`) | Writes rows in `bronze`, `silver`, `enrichment`, `gold` and `research`; reads the OpenRouter key from the `sutra` secret scope; no access to `evaluation` |
| `sutra-evaluation` (runs `evaluate`) | Reads `research`; reads and writes `evaluation` |
| `sutra-reader` (reader Lambda, AWS outbound federation) | `EXTERNAL USE SCHEMA` and `SELECT` on `silver`, `enrichment` and `gold`; `READ VOLUME` on `sources` |
| `sutra-operator` (the researcher's terminal, OAuth M2M secret in SSM `/ahara/sutra-orbis-mana/databricks/operator/`) | `EXTERNAL USE SCHEMA` and `SELECT` on `bronze`, `silver`, `enrichment`, `gold` and `research`; reads and writes the `sources` and `translation_inbox` volumes; writes the `sutra` secret scope; `CAN_MANAGE_RUN` on the jobs. No table writes and no compute of its own |
| Researcher group | Reads everything; writes `evaluation`, `research.releases` and the `translation_inbox` volume; runs jobs |

Edition rights are a column of `silver.editions` and are shown in the reader. The reader is behind Cognito and the originals stay in the private bucket. Any publication beyond that is checked per edition.

## Delivery

Terraform in `infrastructure/lakehouse`, applied with the project's Databricks role, owns:
- Data: the bucket, storage credential, external location, and the catalog with its schemas and volumes.
- Grants for the runtime service principals and the secret scope holding the OpenRouter key.
- The SQL warehouse `sutra`: serverless, 2X-Small, stopping one minute after its last statement. It runs schema migrations during deploys and the operator's cost queries on `system.billing`, which Delta Sharing serves only inside Databricks. It serves no reads.

Table schemas are Alembic revisions in `migrations/`, using the Databricks SQLAlchemy dialect. The deploy applies pending revisions on the warehouse as the deployer when the push changes `migrations/` or the workflow is started by hand, so other deploys never start the warehouse. CI renders the revisions offline on every push. Jobs write rows into existing tables only; no runtime identity may create a table.

Terraform in `infrastructure/terraform`, applied by the shared Ahara CI, owns the reader: the `website`, `alb-api` and `cognito-app` modules from `ahara-tf-patterns`, plus the comparisons bucket.

The Ahara hub (`ahara-infra`, `databricks-account`) owns account-level resources: the deployer and its GitHub federation, the jobs, evaluation, reader and operator service principals, the reader's federation policy, the operator's secret, and the deployer's right to run jobs as the jobs and evaluation principals. External data access is enabled on the metastore there. A budget emails the account owner when the workspace's list-price spending passes $50 in a month; Databricks cannot stop compute at a budget, so each job also has a timeout. A serverless budget policy was refused to the hub deployer (`missing CreateBudgetPolicyPermission`); jobs carry a `project` tag instead. Data containers stay out of the bundle, so `bundle destroy` cannot drop data.

A Declarative Automation Bundle at the repository root owns the three jobs and the MLflow experiment. It builds one Python wheel from the domain library, and the reader Lambda packages the same library. It has one target, deployed to the deployer's own workspace folder.

GitHub Actions runs unit tests, `databricks bundle validate` and the frontend build on every push. On `main` it applies Terraform, runs `alembic upgrade head` when the migrations changed and runs `databricks bundle deploy`. Deployment creates definitions only. The researcher starts batch jobs.

## Code layout

| Path | Responsibility |
| --- | --- |
| `src/sutra/sources/`, `src/sutra/parsers/` | Source registry and parsers: artifact bytes to rows |
| `src/sutra/methods/`, `src/sutra/discovery/`, `src/sutra/experiments/` | Comparison and discovery methods as pure functions; experiment modules |
| `src/sutra/editions.py`, `src/sutra/lake.py` | One edition's artifact to silver rows; replace-by-key and insert-missing writes |
| `src/sutra/embedder.py`, `neighbors.py`, `linguistics.py`, `translation_batches.py` | Paid-once embedding under the spend limits; exact incremental neighbors; parse scope and reuse; translation batch checks |
| `src/sutra/jobs/` | Job tasks as wheel console scripts (`sutra-acquire`, `sutra-parse`, `sutra-embed`, …) run by `python_wheel_task` |
| `migrations/` | Alembic revisions: every table schema |
| `src/sutra/translation.md`, `tools/translations.py`, `src/sutra/uc.py` | Translation instructions; the session helper that lists untranslated passages and uploads a batch; DuckDB reads through credential vending |
| `api/` | Reader Lambda: routes, DuckDB access, credential and token caching |
| `frontend/` | React reader |
| `resources/`, `databricks.yml` | Bundle definitions |
| `infrastructure/lakehouse/` | Data containers and grants |
| `infrastructure/terraform/` | Reader infrastructure |

Pure functions take rows and arrays and return rows. Unit tests run them locally on fixtures, without Spark or a workspace.

## Rejected alternatives

- **Databricks App, SQL warehouse, Lakebase or AI Search for reading**: each bills by the hour while serving. The Lambda bills per request.
- **External tables written by delta-rs from Lambda**: moves writes out of Databricks and loses job lineage and predictive optimization. The user accepts batch write cost.
- **Translation through a paid API from the `corpus` job**: the researcher's Claude subscription covers translation at no per-token cost.
- **Lakeflow Declarative Pipelines**: serverless pipelines require the Advanced edition and would be a second write mechanism beside the job tasks.
- **Rust reader API**: the Ahara default for `alb-api`, but reranking would need a second implementation of the Python comparison methods.
- **Migrating the SQLite database**: the corpus is rebuilt from pinned artifacts, seeded from `.local/sources`. The legacy Qwen3-8B vectors cover 4,013 inputs and cost about $0.007. Re-embedding them costs less than a migration path.

## Facts to verify before relying on them

- Unity Catalog REST calls and credential vending carry no Databricks charge. The docs list no charge but do not state that.
- DuckDB reads managed tables through the Unity Catalog REST API from Lambda, with data skipping on clustered columns. The docs name DuckDB as a supported client.
- `alb-api` takes a Python runtime and ZIP package, as the `lambda` module already does. Otherwise the module gains that passthrough.
- The reader Lambda can call the workspace's Unity Catalog API from the Ahara VPC: NAT or egress path.
- Standard performance mode DBU use per task on the dev slice.

Verified on 2026-12-06:

- The initial set loads: acquire and parse wrote 53 editions and 38,107 units in about 7 minutes of task time (run 443501465226876), matching the local inventory edition by edition.
- The `linguistics` environment installs CPU PyTorch and downloads the Stanza and Hugging Face models (about 2.8 GB). Stanza with coreference parsed the smoke slice, 39,201 words, in 2,861 seconds including the downloads (run 1030710557149789): about 14 words a second. The task now logs CPU count and words per second per edition.
- The initial set's 36,241 distinct passage texts embedded at 4096 dimensions for $0.0222 of OpenRouter spend in 29 minutes, and exact neighbors for its 37,988 units took 4.5 minutes in one task (run 137152585107731), so `toArrow()` and the vector matrix work on serverless.
- The experiment job reads the slice at pinned versions, logs `mlflow.data.load_delta` inputs (MLflow cannot profile a Spark Connect DataFrame and says so), records outputs under the MLflow run ID, and reuses an identical finished run. The evaluate job runs as `sutra-evaluation` and reads judgments and a discovery run's results.
- The smallest neighbor depth k whose candidate union, reranked, matches an exact scan for sampled range queries on the dev slice. The graph shows 3 neighbors; k only needs to be larger if range ranking requires it.
