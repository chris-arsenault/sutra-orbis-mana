# Exploratory Research

Sutra Orbis Mana discovers computed, source-grounded comparisons across historical religious traditions—at both passage and multi-passage narrative scales. Comparisons must be traceable to exact source editions, never hand-labelled narratives, theme tags, or curated parallels. Similarity is never presented as historical influence.

Chat models do not perform analysis (accounts, contrast, boundary judgment, or relations). Analysis uses custom algorithms built from known techniques; Claude in Claude Code sessions is used only for translation on the researcher's subscription.

## How experiments work here

We do not yet know which text representations or extraction methods produce meaningful, non-obvious cross-tradition comparisons. Experiments are **learning inquiries**, not parameter sweeps against a fixed benchmark leaderboard.

Every experiment must define:

1. **Learning objective:** One specific unknown whose answer changes the representation, rules in a method family, or rules out a dead end.
2. **Competing hypotheses / mechanisms:** What we expect to see if the bottleneck is X versus Y.
3. **Minimal checkable test:** The smallest slice of the initial edition set ([`src/sutra/initial.py`](../../src/sutra/initial.py)) that can answer the question. Iterate locally against slices read through Unity Catalog credential vending (zero Databricks compute cost) and bounded OpenRouter probes under explicit spend limits.
4. **Direct text inspection:** Read real passages, matches, and failure cases alongside any summary diagnostic. A higher metric on a small probe set does not establish discovery quality.
5. **Decision unlocked:** What we learned, what branch of the design it opens or closes, and whether anything should change before scaling.

### Guardrails

- **Known parallels are sanity checks only.** Famous pairs (e.g., Genesis/Gilgamesh flood, Genesis/Qur'an Joseph) can verify that a method is not broken, never serve as the optimization objective to pick a "winning" representation.
- **Separate mechanical cleanup from representation research.** Empty punctuation units (`"...."`, `"(…)"`) are parser bugs; KJV Genesis matching JPS Exodus across "different traditions" is a shared-lineage metadata rule. Fix mechanical defects directly instead of conflating them with representation experiments.
- **Test tool viability before scaling compute.** Never propose multi-hour batch runs (Stanza, translations, or full-corpus embedding) until a small checkable sample proves the tool's output is usable on ancient religious text.
- **Promote only settled work to Databricks `experiment` jobs.** Use local slice iteration to learn rapidly; run the Databricks `experiment` job and MLflow tracking once a representation or method answers a question worth recording durably.

## Baseline observations (2026-12-06)

All baseline work is scoped to the initial edition set (53 editions, 38,107 passages: 34 development editions, 19 held-out editions).

### Naive Qwen3-Embedding-8B verse baseline

36,241 distinct passages embedded at 4096 dimensions for $0.0222; top-3 cross-tradition/cross-work cosine neighbors computed.

- **Sanity checks pass on raw text:** Genesis 8:7 ↔ Gilgamesh XI 155 (raven and receding waters, 0.80), Genesis 8:8 ↔ Gilgamesh XI 148 (dove), Gilgamesh Uruk measurements ↔ Genesis 6:15 ark dimensions, Genesis 45 ↔ Qur'an 12:69 (Joseph), Gilgamesh XI 43 ↔ Qur'an 71:11 (Noah).
- **Five observed failure modes:**
  1. **Formulaic and empty hubs dominate top-k:** `"Thus he spoke his word"` (Popol Vuh) appears in the top-3 matches for 654 passages; `"He said:"`, `"...."`, `"(…)"`, and genealogical formulas swamp results.
  2. **Surface lexical/entity collisions beat structural meaning:** Noah's dove matches the dove at Jesus's baptism (Mark 1:10).
  3. **Shared textual lineage looks like an independent parallel:** JPS Hebrew Bible and KJV Old Testament cross-match because Judaism and Christianity are distinct traditions; Qur'an/Bible shared material dominates cross-tradition ranks.
  4. **Original-language editions match weakly:** Greek Hesiod (*Theogony*) peaks at 0.43; Pāli passages land on loose associations.
  5. **Single verses fragment stories:** Multi-verse narratives appear only as isolated verse hits, not coherent parallel episodes.

### Raw Stanza baseline (Genesis 6–9, local CPU)

Unusable on raw KJV text:

- Merges distinct participants (`"the sons of God"` resolves to `God`; `"Noah begat Shem, Ham and Japheth"` parses as begetting `God, God, Canaan, Japheth`).
- Splits single entities (`"the earth"` into 4 chains, `"the ark"` into 3).
- Records nouns/adjectives (`"year"`, `"flesh"`, `"generation"`, `"old"`) as actions.
- Fails to lemmatize archaic verb forms (`"repenteth"`).

## Current open learning questions

Before scaling any enrichment, building the reader, or expanding beyond the initial 53 editions, resolve these core unknowns (and fix obvious parser/lineage defects separately):

1. **Embedding steerability (Qwen3-Embedding-8B):** Can input construction—task instructions, local passage context, name masking, or normalized prose—actually move Qwen3-8B's similarity geometry away from surface lexical/entity overlap toward structural/event meaning, or does single-vector cosine remain surface-bound regardless of framing?
2. **Ancient-language geometry:** Why do Greek, Pāli, and Hebrew originals score weakly—can Qwen3-8B bridge ancient languages directly under better input framing, or must cross-tradition discovery run over English translations and carry spans back through reference alignments?
3. **Chunk granularity vs. plot compression:** Does embedding larger units (windows, paragraphs, whole episodes) recover coherent story parallels, or do holistic span vectors blur multi-step narratives into generic topical similarity (requiring ordered alignment over smaller units)?
4. **Stanza go/no-go:** Is Stanza failing mainly because of archaic KJV syntax and morphology—meaning modernized English or Claude-translated prose makes its participant/event extraction reliable—or does an OntoNotes-trained parser still break on ancient religious narrative/poetry even in clean modern English?

## Record of completed learning experiments

### 2026-12-06 — Learning Question 4: Stanza go/no-go (local CPU, $0)

- **Learning objective:** Separate three competing causes of the Genesis 6–9 Stanza failures—(H1) archaic KJV English, (H2) bugs/choices in our own `entities.py`/`events.py`, and (H3) OntoNotes domain mismatch on ancient religious discourse—and decide whether Stanza is salvageable.
- **Slices tested:** `kjva-genesis` 6:1–22 + 8:1–14 (36 verses) in three variants (current `entities.read()`, raw Stanza `\n\n`-joined, raw Stanza space-joined, and a 1-to-1 plain modern English prose rewrite); `ebl-4-XI-en` lines 19–45 + 135–164 (`\n\n` raw vs. bracket-stripped space-joined); `popol` units 40–64; `mn-en` units 71–104.
- **Inspected findings:**
  1. **Three of the four "catastrophic" Genesis errors were our own code, not Stanza (H2):**
     - Raw Stanza kept `the sons of God` (5 mentions) completely separate from `God / the Lord` (28 mentions) and parsed `Noah begat Shem, Ham, and Japheth` cleanly. `src/sutra/entities.py` (`_names()` + union-find) merged them because `"god"` is a `PROPN` inside `"the sons of God"`.
     - Raw Stanza produced one chain for `the earth` (24 mentions) and one for `the ark` (18 mentions). `src/sutra/entities.py` split them because cross-block linking only joins chains sharing a `PROPN`.
     - `"flesh"`, `"generation"`, `"year"`, `"old"` were emitted because `src/sutra/discovery/events.py` line 60 intentionally extracts every copular noun/adjective as an event (`copula=True`).
  2. **Raw Stanza works surprisingly well on clean modern English narratives (H1):**
     - On `ebl-4-XI-en`, raw Stanza tracked Utnapishtim across 37 mentions (bridging 2nd-person `"you"` in Ea's speech and 1st-person `"I"`), `the boat` (15), `Ea` (11), `Mount Nimuš` (6), and `dove`/`swallow`/`raven` (5 each), extracting the full bird-release sequence (`bring → set → go → come` / raven `see waters receding → eat/scratch/peck → NOT come`). Stripping editorial brackets and joining lines instead of `\n\n` fixed cross-line subject loss (`Ea repeated`).
     - Modernizing Genesis 6–8 eliminated archaic verb failures (`repenteth`, `bare`) and unified `the dove` into a single 11-mention chain (vs. 3 fragments in KJV).
     - On `mn-en`, raw Stanza cleanly separated the Buddha (`I`, 39 mentions), `Āḷāra Kālāma` (28 mentions, including `"I"` inside his quoted speech), and `this teaching` (14 mentions).
  3. **Real Stanza limits remain even on modern English (H3):**
     - Archaic 2nd-person (`thou`/`thee`) and long monologues (`you`/`your` in Genesis 6:14–21) fail to link back to the addressee (`Noah`).
     - Compound clausal mythic epithets (`popol`: `"She Who Has Borne Children and He Who Has Begotten Sons"`) break NER (`WORK_OF_ART`), generate phantom verb events (`bear(Borne)` every time the name appears), and fragment plural creators across 5 overlapping `we`/`they` chains.
     - Unattributed alternating dialogue (`mn-en` 99–104) swaps speakers and misparses `"reverend"` as a verb; poetic inversions (`"Off went the dove"`) swap `subj`/`obj`; imperatives lack subjects.
  4. **Bonus corpus defect caught by reading raw text:** `popol` units 33–34 (`p. 61 ¶6–7`) leak truncated translator footnotes into body text.
- **Decision unlocked (conditional hold — do not scale yet):** Stanza is **not dead**, so do not delete the relational/event library yet—but **do not run batch `linguistics` on the 34 dev editions** either. Before investing in fixing `entities.py`/`events.py` or normalizing archaic text for Stanza, answer Questions 1–3 to see how far Qwen3-8B representations + alignment go on their own, and note that even with clean parses, Genesis 8 and Gilgamesh XI share very few surface verb lemmas (`send` vs `bring`, `abate` vs `recede`).

### 2026-12-06 — Learning Question 2 & Hubness/Anisotropy Diagnosis (existing vectors via UC, $0)

- **Learning objective:** Test whether weak original-language matching (Greek, Pāli, Hebrew) and formulaic hubness stem from (H2a) embedding-space anisotropy / language-subspace offset (fixable geometrically at $0) or (H2b) Qwen3-8B semantic blindness to ancient languages (requiring English translation before discovery).
- **Slices tested:** All 37,988 embedded initial-set units read via Unity Catalog credential vending (`$0` compute, `$0` OpenRouter). Same-reference recovery across 9 aligned edition pairs (`wlc-genesis`/`gen-jps`, `wlc-exodus`/`jps-exodus`, `tr-mark`/`kjva-mark`, `tr-matthew`/`matt`, `dn16-pli`/`dn16-en`, `mn-pli`/`mn-en`, `tlg001-hesiod-grc`/`tlg001-hesiod-en`, plus English controls); anisotropy and top-3 cross-tradition hubness across all 34 development editions (19,603 English dev units).
- **Inspected findings:**
  1. **Severe anisotropy drives both hubness and cross-language score depression:** Across English dev units, random-pair cosine averages `0.4048` (`std=0.0871`, `p99=0.6274`) and **PC1 alone explains 41.2% of total variance** (top 5 PCs: 49.1%).
  2. **H2a confirmed — Qwen3-8B's ancient-language geometry is far stronger than raw cosine showed:**
     - **Biblical Hebrew:** `wlc-genesis ↔ gen-jps` reaches **0.99 Top-1 / 1.00 Top-5**; `wlc-exodus ↔ jps-exodus` reaches **0.96 / 1.00**. Cross-tradition check: Hebrew Genesis 8:7 (`wlc 8:7`) retrieves English Gilgamesh XI:155 (*raven & receding waters*) at **#1** under per-edition centering + CSLS (`0.286` vs. `#2 0.013`), and Hebrew 6:15 retrieves Gilgamesh XI:30/29 boat dimensions at **#1 & #2**.
     - **Koine Greek:** `tr-mark ↔ kjva-mark` **0.99 / 1.00**; `tr-matthew ↔ matt` **0.97 / 0.98**.
     - **Pāli:** Per-edition centering + CSLS jumps `dn16-pli ↔ dn16-en` from **0.60/0.80 → 0.70/0.90** and `mn-pli ↔ mn-en` from **0.45/0.68 → 0.60/0.85**; inspecting misses revealed off-by-1 segment numbering (`mn26:25.19` matching `mn26:25.18`), not model failure.
     - **Epic Greek (`tlg001-hesiod-grc`):** Raw cosine looked weak (0.43) for two confounding reasons: (a) anisotropy/subspace offset, and (b) **unit-granularity mismatch** (`tlg001-hesiod-grc` has 1,042 single-line units vs. `tlg001-hesiod-en`'s 216 five-line blocks). Even against 5× coarser blocks, centering + CSLS lifted recovery from **0.31/0.55 → 0.46/0.70**.
  3. **Per-edition mean-centering + CSLS cuts hubness 4× without losing parallels:** On clean English dev units (`>=25` chars & `>=5` alpha words) with Hebrew-Bible lineage grouped, `hubness_skew` drops from **9.42 (max hub 221 hits)** → **2.36 (max hub 39 hits)** while sharpening sanity checks (e.g., Noah's raven `kjva-genesis/8:7` → Gilgamesh XI:155 margin widens to `0.443` vs. `0.154`).
  4. **Reading the top calibrated single-verse matches exposes the next core bottleneck:** Even after centering + CSLS cures hubness, top single-verse hits mix genuine cross-tradition parallels (Book of the Dead 173 ¶41 ↔ Gilgamesh VIII:34 anointing with oil; Jain Uttarādhyayana ↔ Mark 5:26 suffering under physicians) with single-line clichés (`"you are just like me"` ↔ `"I am like you and you are like me"`) and pure lexical collisions (`"Turtle Dove"` ↔ `"turtle dove"`).
  5. **Bonus corpus defects caught by reading hubs:** `dead/047 ¶5` is literal `'Note.'` (150 raw hub hits); `uttara-jacobi` contains OCR artifacts (`Svaya;;2sa;;2buddha`).
- **Decision unlocked:**
  - **Do not batch-translate Biblical Hebrew, Koine Greek, Pāli, or Ancient Greek just to make embeddings work.** Per-edition mean-centering + CSLS + matched unit granularity already unlocks strong cross-language geometry in Qwen3-8B. (Translation remains relevant only for languages Qwen3-8B actually fails on, or if Stanza is later needed on non-English editions.)
  - **Do not use raw uncentered cosine for any cross-edition comparison or neighbor table.** Per-edition centering + CSLS should be the baseline geometry for all downstream tests.
  - **Next bottleneck to isolate:** Single-verse clichés and lexical collisions remain even after geometric calibration → test Q3 (multi-verse pooling vs. ordered local alignment, `$0` on existing vectors) before spending on Q1 (instruction/framing OpenRouter probes).

### 2026-12-06 — Learning Question 3 & 34-Edition Data Cleanliness Audit (existing vectors via UC, $0)

- **Learning objective:** Measure the actual ceiling of off-the-shelf Qwen3-8B at multi-passage scale—comparing multi-verse pooled windows (H3a) vs. ordered local Smith-Waterman alignment (H3b) over calibrated (`ed_center + CSLS`) vectors—and audit data cleanliness and unit granularity across all 34 development editions.
- **Slices tested:** All 23,240 units across the 34 development editions (granularity/noise audit); 6,982 pooled windows (size 6, stride 3) across 30 English dev editions; ordered Smith-Waterman alignment (p95 background threshold, 10-permutation shuffled null) across 9 cross-tradition edition pairs.
- **Inspected findings:**
  1. **Severe data-quality and granularity spread (58×) across the 34 dev editions:**
     - Median words per unit ranges from **7 words** (`ebl-4-II-en`, `tlg001-hesiod-grc`, `mn-pli`) to **191–407 words** (`uttara-jacobi` 191, `nihongi1` 377, `john-mandaean` 407—whole raw book pages).
     - `uttara-jacobi`: **225 of 232 units** contain OCR corruption (`6^ina`, `Hght`, `6^yesh//^amula`) and inline footnote numbers.
     - `ebl-4-*` (Gilgamesh): up to **92% of units** contain lacuna brackets (`[…]`, `ebl-4-IV-en` 161/175) and 25–30% have `<5` words.
     - `popol`: **46 ALL-CAPS headings**, 40 tiny units, plus leaked translator footnotes. `dead`: **44 `'Note.'`/footnote units**. `john-mandaean`: inline footnote numbers (`husband.50`) and multi-topic 407-word pages.
  2. **Calibrated multi-passage retrieval actually works well as candidate generation (kills single-line clichés):**
     - **Pooled windows** eliminated `"you are just like me"` / `"Turtle Dove"` clichés, dropped max window hub hits to 26 across 6,982 windows, and surfaced genuine cross-tradition thematic/narrative matches: Dhammapada 102–108 ↔ Uttarādhyayana p. 39 (*self-conquest*, `0.395`), Dao 74 ↔ Dhammapada 124–133 (*fear of death*, `0.369`), Mandaean Book of John p. 87 ↔ Mark 1:4–9 (*John baptizing*, `0.344`), Dao 57 ↔ Analects XIII (*governing by personal rectitude*, `0.325`), Gilgamesh XI 145–150 ↔ Genesis 8:9–14 (*flood dove*, `0.289`), Uttarādhyayana p. 144 ↔ Bundahishn 25.5–10 (*seasonal calendar*, `0.274`).
     - **Ordered local alignment (`smith_waterman`)** recovered full multi-step narrative parallels well above shuffled-order nulls:
       - Genesis 7:22–8:12 ↔ Gilgamesh XI 127–156 (**2.49×** null, 14 pairs: storm stops → waters recede → dove sent → no perch → returns → raven sees receding waters).
       - Genesis 1:1–28 ↔ Popol Vuh p. 56–62 (**2.79×** null, 19 pairs: primordial silence/void → earth created by speech → land/plants → animals → command to multiply).
       - Genesis 1:1–16 ↔ Prose Edda Gylfaginning IV–V (**1.71×** null, 13 pairs: primordial void → earth/seas formed → sun & moon).
       - Genesis 1:14–17 ↔ Bundahishn 1.28–2.2 (**1.64×** null, 4 pairs: sky/water → formation of luminaries).
       - Popol Vuh p. 55–56 ↔ Prose Edda Gylfaginning III–IV (**1.25×** null, primordial void `0.587`).
  3. **Clear empirical ceiling of off-the-shelf similarity alone:**
     - Dirty/page-sized editions corrupt matches (e.g., `john-mandaean` p. 87 matches Mark 1:4–9 while mixing in an unrelated paragraph from the same 407-word page; `uttara-jacobi` OCR degrades text; `tlg001-hesiod-en` 5-line blocks + genealogies yield only river lists against Genesis, `1.29×`).
     - Non-narrative/aphoristic genres get no lift from ordered alignment (`Dao ↔ Gita` `1.01×`, `Book of the Dead ↔ Gilgamesh VIII` `0.98×`)—pooled/unordered comparison is needed for non-narrative genres.
     - Raw similarity cannot distinguish *structural mechanism or contrast*: `MN 26:29` ↔ `Mark 6:40–43` (`1.37×`) aligns *"five mendicants / two go for alms / feed all six"* with *"five loaves / two fishes / feed the multitude"*, and Genesis 1 ↔ Prose Edda IV cannot show that one creates by divine speech while the other dismembers Ymir's body.
- **Decision unlocked:** Calibrated Qwen3-8B (`ed_center + CSLS` pooled windows + ordered local alignment) is already good enough for **candidate discovery**—do not keep tuning raw embedding prompts yet. The highest-leverage bottleneck is now **(1) a cleaned, granularity-normalized analysis text layer** (preserving raw `silver.units` untouched for citations) and **(2) structured feature extraction** (discourse mode/genre features, fixed event extraction, and within-tradition discrete actor/epithet resolution) so comparisons surface actors, actions, and concrete structural differences rather than raw similarity scores.

### 2026-12-06 — Stage 1 & 2 Prototype: Generic Cleaning, Discourse Profiling, Discrete Actors & Structured Comparisons (local CPU, $0)

- **Learning objective:** Test how far a 100% generic cleaning + granularity normalizer (`src/sutra/analysis_units.py`), linguistic discourse-mode profiler (`src/sutra/discovery/discourse.py`), and fixed syntactic-head / dominant-name actor & event layer (`src/sutra/entities.py`, `src/sutra/discovery/events.py`, `src/sutra/discovery/actors.py`) go across diverse traditions and genres—and find where they still break on real text.
- **Slices tested:** All 34 development editions (23,240 units) for cleaning/granularity normalization; 10 diverse editions for discourse profiling; real Stanza CPU parses over KJV Genesis 6–8, Genesis 1, Gilgamesh X+XI, Bhagavad Gītā ch. 1–2, Popol Vuh p. 56–62, Prose Edda Gylfaginning IV–V, MN 26:29, and Mark 6:34–44.
- **Inspected findings:**
  1. **Generic cleaning & granularity normalization (`analysis_units.py`):** Compressed the 34 dev editions from a **58× median-word spread (7w–407w)** to a consistent **16w–67w** discourse scale (`tlg001-hesiod-grc` 1,042 lines → 205 blocks matching `hesiod-en`'s 216; `ebl-4-XI-en` 329 lines → 97 sentences; `john-mandaean` 110 pages → 706 units; `popol` 48 headings and `dead` `'Note.'` quarantined; `uttara-jacobi` OCR flagged at 57 units with `>2%` artifact rate).
  2. **Generic discourse-mode profiler (`discovery/discourse.py`):** Cleanly separated genres without hand-labeled themes—Genesis 11 genealogies, MN 26 repetitive lists, and Book of the Dead litanies surfaced as `catalogue`; Gilgamesh XI and Prose Edda as `narrative`; Popol Vuh Hero Twins exchanges as `dialogue_narrative`; Dhammapada and Dao De Jing maxims as `aphorism`; Book of the Dead spells as `invocation`.
  3. **Fixed entity/event extraction & snowball fix (`entities.py`, `events.py`, `actors.py`):**
     - **KJV Genesis 6–8:** Syntactic-head `PROPN` linking kept `the sons of God` (5 mentions) completely separate from `God` (28 mentions), unified `the earth` (24) and `the ark` (18) across blocks, preserved `Noah begat Shem, Ham, Japheth`, and separated 21 copular states from 98 verbal actions.
     - **Snowball failure caught & fixed:** First run on Bhagavad Gītā ch. 1–2 collapsed `Arjuna`, `Krishna`, `Brahma`, `Sanjaya`, and `Duryodhana` into one 323-mention snowball actor via transitive union-find over noisy poetic coref blocks. Restricting cross-block and cross-edition linking to each chain's dominant proper head (and excluding pronoun/honorific `PROPN` mistags like `Thou`/`Thee`/`Driver`) fixed the collapse: **Gilgamesh X+XI** resolved `Gilgameš` (60) and `Ūta-napišti` (22) cleanly across both tablets; **Bhagavad Gītā ch. 1** cleanly separated `Arjuna` (63), `Krishna` (34), `Sanjaya` (17), `Bhishma` (10), and `Drupada` (6), while `extract_appositions()` captured real epithets (`Krishna = the Divine / his charioteer`, `The Driver = Madhusudan`, `Delight of Men = Janardana`).
     - **Popol Vuh:** `is_epithet_verb()` filtered 9 phantom capitalized epithet verbs (`Borne`, `Have`, `Has`, `Framer`).
  4. **Structured comparisons beyond cosine (`compare_structured()`):**
     - **Genesis 1 ↔ Prose Edda Gylf. IV–V:** Surfacing actors and oblique mechanisms immediately exposed the contrast—Genesis `God` (`say, see, make`, `divide from darkness`) vs. Prose Edda `Ganglere` (frame dialogue) + `Ymer` + `Odin` (`fly out_of Muspelheim`, `melt into drops`, `flow from his wounds`).
     - **Genesis 1 ↔ Popol Vuh p. 56–62:** Singular commanding `God` vs. plural deliberating `Heart of Sky` (`speak with Quetzal Serpent`, `arrange for germination`, `lie in the darkness`).
     - **MN 26:29 ↔ Mark 6:34–44:** Exposed why the cosine echo is structurally different—MN 26 `the other three / the other two` (`go for alms`, `feed`) vs. Mark `Jesus / disciples / great multitude` (`buy`, `eat`, `go into villages`).
  5. **Honest remaining limits:**
     - Stanza `coref` (`xlm-roberta-large`) is slow on CPU (~10 min for ~9 long passages); it should run **selectively on aligned/candidate spans or on-demand**, not eagerly over 761k words.
     - Purely syntactic actor linking keeps unnamed epithet chains (`Prince` in Gītā ch. 1) or zero-word-overlap epithets (`Janardana` vs. `Krishna`) separate unless linked by an explicit apposition or a later alias-clustering pass.
- **Decision unlocked:** Use **fast, cheap Stage 1 + Stage 2A (`analysis_units` + `discourse`) + calibrated Qwen3-8B (`ed_center + CSLS` pooled windows & ordered local alignment)** across editions to discover clean, genre-appropriate candidate spans, and apply **Stage 2B (Stanza + `actors.compare_structured`) selectively on candidate spans** (turning raw similarity scores into actor/action/mechanism/contrast profiles without multi-hour corpus-wide Stanza runs).
