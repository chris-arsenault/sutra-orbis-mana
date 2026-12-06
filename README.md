# Sutra Orbis Mana

A local research library for comparing historical religious texts across traditions. Start with a cited passage or range, find computed matches in other traditions, and inspect them alongside their editions and scoring evidence.

## Run locally

Use Linux or macOS, Python 3.12 or later, uv, Node 22.12 or later and pnpm 10.29.3. The frontend consumes the ESLint rules in a sibling checkout at `../ahara-standards`.

```sh
make setup
make build
make serve
```

Open `http://127.0.0.1:8371`. The first build downloads public editions; embedding them is a paid step with its own spend limit (see below). After the build, reading, graph traversal, and comparison work offline. The server binds to loopback. Use `.venv/bin/python -m sutra serve --port 8372` to select another port.

The SQLite database and original source artifacts live under `.local/`. Set `SUTRA_DATA` before each command to use a different directory. A failed acquisition records the edition and error in `attempts` and retains any previously acquired text. Rebuilding reuses vectors with identical model settings and input hashes.

## Sources and rebuilds

Each upstream source has one file in `src/sutra/sources/`. It declares the source's editions and pinned artifacts, the extraction and cleaning rules, an independent inventory check, the window rule and alignment between witnesses. Formats shared by several sources live in `src/sutra/parsers/`. The contract is in `src/sutra/source.py`.

`build` reruns only stale work. Each stage records a run with its parameters, input digests, output digest and dates, and every derived row names the run that produced it:

| Stage | Scope | Produces |
| --- | --- | --- |
| `extract` | edition | edition record, native units, locators, inventory |
| `spans` | edition | windows and their member units |
| `embed` | edition in the active space's languages | embedding inputs; vectors are cached by space and input digest |
| `index` | corpus | the active embedding space |
| `structure` | edition | containment, reading order and membership edges |
| `align` | witness group | aligned-reference edges |
| `neighbors` | unit, window | cross-tradition semantic neighbors, updated incrementally |
| `translate` | embedded edition outside English with no aligned English edition | a model's English translation, one text per passage (paid) |
| `entities` | English edition that is embedded or aligned with an embedded edition; a machine-translated edition | participants: named entities and coreference chains, each mention a character range of one passage or of its translation; events: predicates with their arguments and clause links from a dependency parse, each argument linked to its participant chain |
| `threads` | edition with participants | compositions that follow one participant through the edition, with its longer absences as gaps |
| `compose` | embedded edition | computed segments, their merge hierarchy and resumption candidates; participants and discourse marks of the events are continuity evidence where extracted |
| `schemas` | all extracted events | narrative-chain statistics over the corpus's events (protagonist slots, their association and order), the chains induced from them, and each chain's instances as compositions |
| `parallels` | edition pair with enough neighbor anchors | calibrated local alignments between the two editions; those passing false-discovery control become `computed parallel` edges |
| `contrast` | edition pair with parallels | the structural differences between the event sequences on the two sides of each discovered parallel, each cited on both sides |
| `relations` | all compositions with events | compositions of different editions whose event sequences align under a one-to-one participant mapping, calibrated against shuffled order, as `computed relation` edges |
| `port` | translation and an original aligned with it by reference | the translation's threads carried onto the original in its own order, ready to vectorize from the original's passages |

A stage reruns when its parameters or upstream outputs change. An upstream rerun with identical output leaves everything below it current.

```sh
.venv/bin/python -m sutra status                          # stale stages and the reason for each
.venv/bin/python -m sutra build --source ebl              # one source through every downstream stage
.venv/bin/python -m sutra build --edition gen-jps --stage extract --stage spans
.venv/bin/python -m sutra build --source quran_api --force
.venv/bin/python -m sutra lineage gen-jps/6:14            # runs behind a passage, span or edition
```

The reader's `/api/lineage?id=` returns the same record.

Each comparison is saved as a dated run of stage `compare`. Its fingerprint covers both sides' units and text, embedding input digests and the active space. Reopening an unchanged pair returns the saved run. After a source or window change, the next comparison records a new run with score, boundary and evidence changes against the previous one. The reader shows the run history under the comparison scores.

```sh
.venv/bin/python -m sutra compare window/analects-legge/XVII.XVI window/dao/65   # saves a run, or reuses the current one
.venv/bin/python -m sutra diff BEFORE AFTER                      # any two saved run ids of a comparison
```

## Explore the corpus

1. Open **Corpus library**, choose an edition and open a passage, or select a range of passages.
2. Open **Related texts** to rank passages or windows from other traditions under a chosen method. Open a result to compare the two side by side, with aligned units, unpaired material and each edition's local source artifact.
3. Open **Graph** for the passage's containing windows, aligned witnesses and computed neighbors.
4. Use **Choose a comparison text** for a specific pair, including originals. **Text search** finds literal wording and references in every language.

The [corpus inventory](docs/corpus/traditions.dataset.json) defines the 18 traditions and their source families. Filter the library by tradition to see acquired editions within each family. Each edition has its own language, citation system, canonical context, rights, local source artifact and acquisition totals. Readable text, source blanks, manuscript images and indexed passages have separate counts.

The holdings include three biblical editions with their respective canons, biblical and nonbiblical Qumran witnesses, rabbinic literature, all 114 surahs, two Arabic hadith collections and al-Ghazālī. South and East Asian sources include the Sanskrit epics, the Ṛgveda, Buddhist texts from three canons, Jain Āgamas and the Tattvārthasūtra, both Gurmukhi and English Guru Granth Sahib, the Four Books and Five Classics, the Daozang, Japanese chronicles and liturgy. The collection also includes Avestan and Middle Persian works, Mesopotamian tablets, Egyptian mortuary texts, Greek and Roman poetry, both Eddas, the Popol Vuh and two pictorial codices, Mandaean books and Manichaean fragments.

Coverage is edition-specific. For example, the Talmud selection is Berakhot, the Dēnkard selection is Book IX, and the Tibetan Kangyur selection is Toh 21. An eBL tablet with no reconstructed lines remains in the catalog. The Dresden and Colombino codices open as local facsimiles. Historical OCR editions retain printed pages and recognition errors; where a source file separates them, translator's notes and running heads stay with each page as its locator. Original-language witnesses and translations can have different boundaries.

## Text, embeddings and relationships

The source files pin repository commits or source checksums. Adapters retain ordered references and the original downloaded bytes. Arnold’s Gītā uses chapter-relative paragraphs. Qumran uses manuscript column and line. The Guru Granth Sahib preserves canonical ang and musical section. Pyramid Texts retain Sethe numbers and pyramid witnesses. The catalog records historical editions' rights individually. Source files remain on the local system.

Windows are mechanical search candidates: consecutive native units within one source section. Each source file sets their size and stride, by default six units advancing by three. Their boundaries are hypotheses. A comparison can also use any contiguous range of native units. Edition and passage links lead back to the underlying evidence.

Semantic retrieval uses one embedding space at a time: a model under fixed input settings, defined in `src/sutra/embedding.py`, which also names the active space and the languages it embeds. The active space is Qwen3-Embedding-8B through OpenRouter, restricted to hosts with zero data retention; the local English Nomic v1.5 model is defined beside it. Every space's vectors stay cached, so switching back costs nothing. SQLite stores normalized vectors, the space descriptor, input hashes and character offsets.

OpenRouter spaces are paid per token and read the API key from `OPENROUTER_API_KEY`. A command that would call one refuses to run without `--spend-limit USD`, stops before it would exceed that limit or the daily limit in `src/sutra/embedding.py`, and records every call's tokens and cost in the `spend` table. The same guard and the same daily limit cover the language models that write machine translations (`src/sutra/generation.py`), whose answers are cached so an identical request is paid once. `build --dry-run` estimates the cost of the uncached texts and requests, and `spend` lists recorded spending by day. In this environment, run paid commands through `with-cred --`, which supplies the key. Oversized inputs retain traceable parts. Similarity search scans eligible vectors locally. The comparison methods use different evidence:

| Method | Interpretation |
| --- | --- |
| Whole input | Cosine between separately embedded complete texts. Available for indexed units and windows that fit one input. |
| Pooled units | Cosine between normalized means of native-unit vectors. Also supports arbitrary contiguous ranges. |
| Multi-vector coverage | Mean best-unit similarity in both directions. Units may align out of order. |
| One-to-one alignment | Best increasing unit pairs, with unpaired units reducing coverage. The evidence list shows each pair. |
| Sequence coverage | Monotone alignment that allows several units to match one. This accommodates different verse and paragraph boundaries. |

The graph indexes directed edges in both directions in SQLite. It stores source structure, shared references between witnesses of the same text, and three computed cross-tradition neighbors per unit and window where available. The semantic edges use the indexed text vectors. Selecting a different comparison method recomputes the ranking. Default cross-tradition searches exclude editions of the query work. Change the comparison scope to inspect shared-text and translation controls.

## Interpreting results

Scores express resemblance under the displayed method. Establishing historical influence, a theological contradiction or a common source requires independent evidence. Missing manuscript material, a translator’s vocabulary, window boundaries and the composition of the candidate set can all change a ranking. Two translations of the same target can occupy two result positions.

Run `make evaluate` to measure how well the active space recovers the same native reference across two editions of one work: English translations of the Qur'an and Genesis, and Arabic, Hebrew, Greek, Pāli and Akkadian witnesses against English. `with-cred -- .venv/bin/python -m sutra evaluate --space qwen3-8b --space nomic-v1.5 --spend-limit 0.1` compares spaces on the same sample and projects the cost of embedding the corpus in each paid space from measured tokens per character. These are controls on the embedding space, not research findings. Original-language reading and edition alignment remain available even where semantic quality is unestablished.

## Databricks application

The Databricks application is described in [docs/design/databricks-application.md](docs/design/databricks-application.md). The **Lakehouse** workflow tests the library, applies `infrastructure/lakehouse` (catalog `sutra`, volumes, grants, SQL warehouse), applies the table migrations in `migrations/` with `alembic upgrade head` when a push changes them or the workflow is started by hand, and deploys the bundle in `databricks.yml`. A schema change is a new Alembic revision; `.venv/bin/alembic upgrade head --sql` prints its SQL without connecting. Deployment never starts a run.

The jobs build only the initial edition set in `src/sutra/initial.py`: development and held-out works across traditions, 53 of the registered editions. The `corpus` job takes `editions` (comma-separated IDs of that set; empty selects all of it; any other edition is refused), `refresh` and `max_usd`. Slices (`src/sutra/slices.py`) lie inside the set: `dev` is its development works and `holdout` its held-out works. Each task skips inputs that have not changed:

| Task | Writes |
| --- | --- |
| `acquire` | Each pinned artifact into the `bronze.sources` volume under its SHA-256, recorded in `bronze.artifacts`. An unpinned URL keeps its recorded snapshot unless `refresh` is `true` |
| `parse` | `silver.editions`, `units` and `locators`, replacing only the parsed editions, and `gold.witness_alignments` for their alignment keys. An edition that fails its inventory checks keeps its previous rows and fails the run |
| `embed` | `enrichment.embeddings` for passages in the model's languages without a vector. With `max_usd` at 0 it only reports the estimated cost; otherwise it stops before any request if the estimate exceeds `max_usd` or the daily limit |
| `neighbors` | `gold.neighbors`: the top 3 units of other traditions and works for every embedded unit |
| `load_translations` | `enrichment.translations` from the batch files in the `translation_inbox` volume |
| `linguistics` | `enrichment.parses`: Stanza participants and events for English editions and for fully translated ones |

The embed task reads the OpenRouter key from the `sutra` secret scope (key `openrouter-api-key`). With the operator credential:

```bash
with-cred -- databricks jobs run-now --json '{"job_id": JOB_ID, "job_parameters": {"editions": "dao"}}'
```

Claude translates in Claude Code sessions, following `src/sutra/translation.md`. `tools/translations.py pending EDITIONS --translator T` lists the passages a translator has not translated, and `tools/translations.py upload FILE` sends a finished batch to the inbox for the next `corpus` run. Both read through Unity Catalog credential vending and the Files API, so neither uses Databricks compute. Install them with `uv pip install -e '.[tools]'` and run them with the operator credential (`with-cred --` here).

## Research experiments

Discovery methods live in `src/sutra/discovery/` as functions over ordered unit vectors and texts:
- multiscale boundary evidence and boundary choice;
- participant continuity and threads from entity and coreference chains;
- hierarchical composition and discontinuous resumption;
- porting compositions from a translation onto its aligned original;
- events from dependency parses, narrative chains learned from their protagonists' slots, structure-mapping alignment of event sequences and the structural differences of an alignment;
- machine translation of originals with no aligned English edition;
- anchor chaining with local alignment;
- calibration against shuffled and unrelated nulls;
- independent comparison views, rank fusion and evaluation measures.

Participants and events are extracted from English text by Stanza on the CPU (`src/sutra/entities.py`). Other languages receive threads from an aligned translation, or from a machine translation when no English edition is aligned. The discovery stages run the methods with defaults in `src/sutra/discovery/recipe.py`. The application reads materialized runs through the inspector, graph and comparison view. The [experiment registry](docs/design/narrative-experiments.dataset.json) lists the research questions and the runs behind results.

Recorded experiments run as the Databricks `experiment` job: one module of `src/sutra/experiments/` on one slice of `src/sutra/slices.py`, with parameters `module`, `slice`, `params` (JSON overrides), `max_usd`, `force` and `holdout`. Each run is an MLflow run in the `sutra` experiment, and its outputs are rows of the `research` tables under its MLflow run ID. An identical finished run is reused unless `force` is `true`. A module's `space` parameters name embedding settings: `"qwen3-8b"` (no instruction, all 4096 dimensions) or `{"instruction": "...", "dimensions": 1024}`; vectors are paid once per text and instruction, and any dimension count reads the stored full vectors. The `evaluate` job scores a discovery run, named by its MLflow run ID in `params` (`{"run": "..."}`), against `evaluation.judgments`, as the evaluation identity.

Run `make check` for library regression tests, frontend lint, TypeScript and a production frontend build. After `make build`, run `make verify` to reconcile the local editions and reference inventories against the acquired artifacts, the current source files, the semantic index, window contiguity, graph endpoints and the lineage records.
