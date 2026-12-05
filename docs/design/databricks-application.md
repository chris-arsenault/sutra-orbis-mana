# Databricks application

Sutra Orbis Mana keeps its data in Unity Catalog managed Delta tables and tracks research in managed MLflow. Every write happens in batch: Databricks jobs build the corpus, call models and run experiments, and the researcher starts each one. Reading never uses Databricks compute. The reader is an Ahara static site with a Lambda API that reads the managed tables through Unity Catalog credential vending.

## Cost model

| Side | What runs | When it bills |
| --- | --- | --- |
| Write | Serverless Lakeflow Jobs in standard performance mode; OpenRouter embedding calls through AI Gateway; predictive optimization after writes | Only during a batch the researcher starts. Each batch's cost is projected from the dev slice and measured from `system.billing.usage` |
| Read | CloudFront, S3 and the reader Lambda | Per request in AWS. No Databricks charge and nothing billed while idle |
| Storage | S3 | A few GB, under $1/month |

### Expected write-side cost

Prices: AWS Premium, US West (Oregon), from Databricks' pricing data on 2026-12-05. Serverless jobs cost $0.35/DBU. Serverless notebooks cost $0.75/DBU. Serverless bills with a one-minute minimum and does not bill VM startup. Corpus volume: 645,401 passages and 62.6M characters, 25.7M of them English. Embedding inputs are about 35M tokens. That figure use the legacy run's measured tokens per character for six languages and assume similar ratios for the rest.

| Work | Basis | Estimate |
| --- | --- | --- |
| Embed the corpus with Qwen3-Embedding-8B | ~35M tokens at OpenRouter's $0.01/M, through an AI Gateway external-model endpoint, which Databricks does not bill | About $0.35, plus cents of gateway usage logging |
| Translate non-English text | Claude in Claude Code on the researcher's subscription. Upper bound if every non-English edition is translated: ~31M input and ~12M output tokens | No per-token charge; limited by subscription usage |
| Stanza parses | ~13M English and translated words at an assumed 100–400 words/s per core, 9–37 core-hours | Roughly $1–7 |
| Neighbors | ~1.5 × 10^15 FLOPs, about 14 core-hours | Roughly $1–3 |
| Acquire and parse | Minutes | Under $1 |
| One slice experiment | A few core-minutes plus the one-minute minimum | Cents |
| One corpus-scale discovery run | Core-hours | A few dollars |

A full first population is roughly $3–12, most of it CPU time for Stanza and neighbors. Later builds pay only for changed editions and new hashes. Serverless DBUs per core-hour are not published, so the Stanza, neighbors and experiment rows assume about 0.25–0.5 DBU per vCPU-hour. M3 replaces those assumptions with measured `system.billing.usage` figures from the dev slice.

Algorithm design iterates on the pure-function library locally against slices read through credential vending. Those reads are free, and local iteration avoids $0.75/DBU interactive serverless. Recorded experiments run as jobs.

### Read-side cost

Reads pay Lambda duration, S3 GET requests and cross-region transfer. The Ahara ALB and the reader Lambda are in `us-east-1`, and the data bucket is in `us-west-2`. Transfer is about $0.02/GB, and the Lambda's `/tmp` cache keeps repeated reads local. A month of reading costs cents. Nothing in the design bills by the hour, so read cost never accumulates without traffic.

## Components

| Concern | Feature | Responsibility |
| --- | --- | --- |
| Data and governance | Unity Catalog managed Delta tables and volumes in the project bucket | Every dataset, grants, lineage of the jobs that write it |
| Corpus build | Lakeflow Job `corpus`: serverless, standard performance mode, Python tasks | Source files to published tables; enrichment computed once per input hash |
| Embeddings | AI Gateway external-model endpoint for Qwen3-Embedding-8B (OpenRouter, OpenAI-compatible custom provider), called with `ai_query` from jobs | Vectors, usage records, rate limits |
| Translations | Claude Code sessions on the researcher's subscription; files loaded by the `corpus` job | Machine translations with their provenance |
| Research | Lakeflow Jobs `experiment` and `evaluate`, managed MLflow | Method runs, metrics, artifacts and input table versions |
| Reader | Ahara `website` (S3 + CloudFront) and `alb-api` (Lambda behind the shared ALB with Cognito) | React views; API over the managed tables through DuckDB and credential vending |
| Cost control | Standard performance mode, `max_usd` check before embedding calls, usage policy tag, account budget alert | Predictable batch spend |
| Delivery | Terraform (data, identity, reader infrastructure) and a Declarative Automation Bundle (jobs, MLflow experiment, endpoint gateway configuration), GitHub Actions | CI tests and deploys and never starts a workload |

## Catalog

One catalog, `sutra`, with managed storage in the project bucket. A research project has one environment; small runs use named slices, not a second catalog. Tables are managed Delta tables with predictive optimization and liquid clustering on their lookup keys. Predictive optimization runs after writes, so it is a write-side cost. External data access is enabled on the metastore so the reader can use credential vending.

| Schema | Contents | Written by |
| --- | --- | --- |
| `bronze` | Volume `sources`: upstream files named by SHA-256. `artifacts`: the snapshot SHA-256 of each URL, which unpinned editions parse | `corpus` |
| `silver` | `editions` (with rights and artifact SHA), `units`, `locators` | `corpus` |
| `enrichment` | `embeddings` (model, input_sha, vector), `translations` (translator, input_sha, text, batch), `parses` (parser version, input_sha, mentions, chains, events). Volume `translation_inbox`: translation batch files awaiting load | `corpus`, inserting only missing keys; the researcher's sessions upload to the inbox |
| `gold` | `neighbors` (top k across traditions per unit per model; k is the reader's candidate depth, chosen in M5), `witness_alignments`, released discovery views | `corpus`, releases |
| `research` | `slices`, method outputs keyed by `mlflow_run_id`, `releases` | `experiment`; `releases` by the researcher |
| `evaluation` | `judgments` | Researcher; read by `evaluate` |

The source registry in code owns edition identity, reference numbering and rights. Each edition keeps its native locators and order. Witness alignment pairs only editions whose reference systems correspond. Rows carry their artifact SHA, so every passage traces to the exact upstream bytes.

## Write side

### Corpus build

The Lakeflow Job `corpus` runs on demand. Parameters choose the editions; empty selects every edition.

1. `acquire`: download each pinned artifact missing from the volume, verify its SHA-256 and store it under that hash. 336 of the 503 editions have no pinned checksum; their URL's first download is recorded in `bronze.artifacts` and stays the snapshot until a run sets `refresh`.
2. `parse`: run each source module over its artifact and replace that edition's rows in `silver` (`replaceWhere` by edition). Inventory checks fail the task on a violation: counts, unique native references, alignment endpoints. Rebuild `witness_alignments` for affected witness groups.
3. `embed`: compute the tokens and cost of the input hashes that have no embedding, and stop if that exceeds `max_usd`. Then `MERGE` them with `ai_query`. Each input is paid for once.
4. `load_translations`: validate the batch files in `translation_inbox` and `MERGE` them into `enrichment.translations`. Each row must match a current unit's input hash and must not already have a translation from that translator. Loaded files move to `translation_inbox/loaded/`.
5. `linguistics`: Stanza parses for English and translated text whose hash has no parse at the current parser version, ported to aligned originals.
6. `neighbors`: exact top-k cosine neighbors across traditions, by NumPy block products, for editions whose vectors changed.

A rerun costs nothing for unchanged editions and hashes, apart from job startup.

### Models

Qwen3-Embedding-8B at 1024 dimensions is the embedding model. It is served by an AI Gateway external-model endpoint whose OpenAI-compatible custom provider is OpenRouter. The API key is in a Databricks secret scope. Databricks does not bill the endpoint; OpenRouter bills per token. The gateway records usage in `system.ai_gateway.usage` and limits tokens per minute. Only the `corpus` job calls it.

### Translations

Claude translates in Claude Code sessions on the researcher's subscription. A session:

1. Reads the passages that still need translation for the chosen editions. It queries `silver` and `enrichment.translations` with DuckDB through credential vending, which costs nothing.
2. Translates them with the shared translation instructions in `src/sutra/translation.md`. One passage becomes one translation, and every rendering stays tied to its source passage.
3. Writes a batch file of rows (`input_sha`, `unit_id`, `text`, translator, instructions version, date) and uploads it to `translation_inbox` through the Files API, which also costs nothing.

The next `corpus` run loads the batch, so translations reach the tables through the same batch write as everything else. The translator field records the Claude model and session date. The reader labels every translation as machine-generated.

Translation scope follows the research. Translate the editions that a slice or a released product needs, starting with originals that have no aligned English edition. Translating every non-English edition is about 31M input and 12M output tokens. That would take many sessions against the subscription's usage limits.

### Research

The `experiment` job runs one module of the method library on one slice with JSON parameter overrides. It reads `silver`, `enrichment` and `gold` at their current Delta versions and logs each table and version as an MLflow dataset input (`mlflow.data.load_delta`). Parameters, metrics and artifacts go to the MLflow experiment, and tabular outputs to `research` tables under the MLflow run ID. A fingerprint tag (code version, parameters, slice, input versions) lets an identical finished run be reused unless `force` is set. Slices are rows of `research.slices` with the role `smoke`, `dev` or `holdout`. A holdout slice runs only when `holdout` is set.

The `evaluate` job scores a discovery run against `evaluation.judgments` and logs to a linked MLflow run. It runs as a separate service principal. Only that principal and the researcher can read `evaluation`.

`research.releases` names the run served for each discovery product. The `gold` discovery views select that run's rows.

The MLflow UI in the workspace is the research view of runs and metrics.

The `experiment` and `evaluate` jobs replace the local experiment harness and keep every protection it gives, so a long run never ends with nothing to show:

- **Validation before compute**: an unknown module, slice or parameter, a holdout slice without `holdout`, or a slice edition whose inputs are not built fails before any work.
- **Reuse**: the fingerprint covers the module's code and the library modules it reaches, the parameters, the input table versions for the slice's editions and the embedding space; evaluation also covers the judgments. An identical finished run is returned instead of rerun unless `force` is set.
- **Slice limits**: a module reads and records only the slice's editions.
- **Output contract**: the recorder checks every output before it is written: compositions in source order with evidence for skipped text, strict acyclic containment, order-preserving alignments, ranked candidates with their scores, participant mentions and events that are exact character ranges of the unit text, counted narrative slots, and judgments with subject, verdict, rationale, evidence and source.
- **Durable results**: outputs are written once, atomically, under the MLflow run ID, so runs coexist and compare. A failed run keeps its error, metrics so far and spend in MLflow and writes no partial outputs.
- **Spend**: an experiment that embeds missing inputs needs a `max_usd` and stops before exceeding it; every call's tokens and cost are recorded.
- **Evaluation isolation**: only `evaluate`, running as `sutra-evaluation`, reads or records judgments.

The local harness, pipeline and server are deleted in the change whose Databricks replacement provides the same protections.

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
| `sutra-jobs` (runs `corpus`, `experiment`) | Writes `bronze`, `silver`, `enrichment`, `gold` and `research`; queries model endpoints; no access to `evaluation` |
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

A Declarative Automation Bundle at the repository root owns the three jobs, the MLflow experiment and the embedding endpoint with its AI Gateway configuration. It builds one Python wheel from the domain library, and the reader Lambda packages the same library. It has one target, deployed to the deployer's own workspace folder.

GitHub Actions runs unit tests, `databricks bundle validate` and the frontend build on every push. On `main` it applies Terraform, runs `alembic upgrade head` when the migrations changed and runs `databricks bundle deploy`. Deployment creates definitions only. The researcher starts batch jobs.

## Code layout

| Path | Responsibility |
| --- | --- |
| `src/sutra/sources/`, `src/sutra/parsers/` | Source registry and parsers: artifact bytes to rows |
| `src/sutra/methods/`, `src/sutra/discovery/`, `src/sutra/experiments/` | Comparison and discovery methods as pure functions; experiment modules |
| `src/sutra/editions.py`, `src/sutra/lake.py` | One edition's artifact to silver rows; table definitions and replace-by-key writes |
| `src/sutra/jobs/` | Job tasks as wheel console scripts (`sutra-acquire`, `sutra-parse`, …) run by `python_wheel_task` |
| `src/sutra/translation.md`, `tools/translations.py` | Translation instructions; the session helper that lists untranslated passages and uploads a batch |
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
- `ai_query` against the OpenRouter external-model endpoint for embeddings at 1024 dimensions. The custom provider must pass the `dimensions` parameter.
- Stanza with CPU PyTorch in a serverless job environment.
- The smallest neighbor depth k whose candidate union, reranked, matches an exact scan for sampled range queries on the dev slice. The graph shows 3 neighbors; k only needs to be larger if range ranking requires it.
