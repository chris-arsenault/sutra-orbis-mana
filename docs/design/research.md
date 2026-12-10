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

### 2026-12-06 — End-to-End 34-Edition Comparative Discovery & Selective Dossier Experiment (local CPU, $0)

- **Learning objective:** Test the full integrated pipeline—Stage 1 (`analysis_units`) + Stage 2A (`discourse` routing & catalogue exclusion) + calibrated Qwen3-8B (`ed_center + CSLS`) + selective Stage 2B Stanza dossiers—unprompted across all 17 canonical English development work streams (19,154 analysis units) to measure actual discovery quality, runtime, and emergent failure modes.
- **Slices tested:** All 17 canonical English work streams from `DEVELOPMENT` (16 single editions + combined 12-tablet `gilgamesh`), excluding duplicate translations and Abrahamic-internal pairs. Track A ran all-pairs ordered Smith-Waterman alignment (15-permutation null) across 12 narrative-capable streams (22.0s); Track B ran pooled window CSLS across 3,273 non-catalogue windows (2.4s); Stage 2B ran Stanza + `actors.compare_structured()` selectively on the top 10 discoveries (8,102 words in 112.3s; total end-to-end runtime 2m 51s at $0).
- **Inspected findings:**
  1. **Genuine, non-obvious cross-tradition discoveries surfaced unprompted:**
     - **Buddhism (`mn-en` 26:30–32) ↔ Taoism (`dao` 12):** Buddha warning ascetics against the *five kinds of sensual stimulation* ↔ Laozi warning that the *five colours, five notes, and five flavours* blind, deafen, and dull the senses (`CSLS=0.324`).
     - **Jainism (`uttara-jacobi` p. 128) ↔ Buddhism (`dhammapada` 189–193):** Keśi and Gautama asking for *"a safe, happy, and quiet place for living beings which suffer from pains"* ↔ Dhammapada's *"safe refuge... delivered from all pains"* (`CSLS=0.445`).
     - **Jainism (`uttara-jacobi` p. 143) ↔ Zoroastrianism (`bundahishn` 25.5–9):** Division of day/night into *paurushi* watches for study/meditation ↔ division of summer/winter day/night into *Hasars* (`CSLS=0.396`).
     - **Islam (`q-pick` 24:2–6) ↔ Mandaeism (`john-mandaean` p. 79):** Qur'anic legal penalties for adultery/unwitnessed accusations (`scourge with stripe`) ↔ Mandaean judgment litany (`bind in the dark mountain`, `erase from Life's house`, `CSLS=0.365`).
     - **Confucianism (`analects-legge` X.VIII) ↔ Hinduism (`gita-arnold` 17 ¶3):** Confucius's dietary purity rules ↔ Krishna's threefold classification of foods (genuine thematic match, though inflated in Track A by vector cloning—see #3).
     - **Ordered narrative sanity & refinement:** `kjva-genesis 1:1–28 ↔ popol p. 55–62` (`3.01×` null, 20 pairs) and `kjva-genesis 7:15–8:11 ↔ gilgamesh XI:85–155` (`2.64×` null, 18 pairs—improved over raw-line `2.49×` / 14 pairs thanks to `merge_fine`).
  2. **Selective Stage 2B dossiers proved fast and informative:** 10 full dossiers ran in 112.3s on CPU (vs. 15h serverless eager Stanza) and cleanly surfaced concrete contrasts (e.g., Genesis `God: command, shut, remember` vs. Gilgamesh `the gods: weep` and `The goddess screaming like a woman in childbirth`).
  3. **Critical artifact caught by inspecting Track A scores — split-unit vector cloning:** When `normalize_edition()` split long outlier units (`>=120w`, e.g., `popol p. 233 ¶1#1..#3`, `gita-arnold 1 ¶3#1..#3`, `analects-legge X.VIII#1..#3`), reusing the parent `silver.units` vector gave all sub-units **identical vectors** (`0.061, 0.061, 0.061` and `0.308, 0.308, 0.308`). Smith-Waterman scored these cloned blocks as multi-step ordered alignments beating shuffled nulls (`3.32×`, `2.97×`, `2.19×`, `2.18×`).
  4. **Thematic comparison gap caught in Track B:** All 4 Track B dossiers had `Shared action verbs: []` because philosophical/legal/thematic parallels share **nominal concepts and states**, not surface action verbs.
- **Decisions unlocked:**
  - **Never feed split sub-units sharing a parent vector into ordered alignment.** Either embed split analytical sub-units cleanly (~$0.003–$0.005 on OpenRouter for the dev set's split chunks) so every `AnalysisUnit` has a true distinct vector (also curing `john-mandaean`/`uttara-jacobi` 407-word mixed-page retrieval!), or align only unsplit/merged units.
  - **Extend `compare_structured()` with shared/divergent nominal concepts & states** so Track B (thematic/aphoristic/legal) dossiers explain *why* passages match as clearly as Track A (narrative) dossiers do.

### 2026-12-06 — Clean 17-Stream Discovery with Embedded Split Chunks & Concept-Enriched Dossiers ($0.00450 OpenRouter, local CPU)

- **Learning objective:** Verify whether (a) embedding the 5,013 split analytical sub-units eliminates Track A vector cloning and mixed 407-word page retrieval, (b) unlocking `nihongi1`, `john-mandaean`, and `uttara-jacobi` at uniform granularity surfaces genuine multi-step discoveries across more traditions, and (c) adding nominal concepts/states (`extract_concepts()`) cures the Track B thematic explanation gap.
- **Spend & runtime:** 5,013 distinct split sub-units embedded via `Qwen3-Embedding-8B` (OpenRouter, 450,457 tokens, **$0.00450** actual spend, cached locally by SHA-256). Clean end-to-end discovery across all 17 canonical English dev streams (19,154 analysis units, **0 adjacent split clones**): Track A all-pairs across 15 narrative streams in **39.3s** (37 alignments beat 15-perm `null_max` & `>= 1.35×`), Track B across 2,807 uniform windows in **1.4s**, selective Stage 2B Stanza on top 10 dossiers (5,792 words) in **95.4s** (**2m 52s** total).
- **Inspected findings (honest audit of top 10 unprompted dossiers: 9/10 genuine cross-tradition parallels, 1/10 weak catalogue slippage):**
  1. **Genesis 1:4–26 ↔ Popol Vuh p. 55–62** (Track A `2.87×`, 18p): Shared concepts `['darkness', 'earth', 'light', 'night', 'water']`; contrasts singular `God` (`divide from the darkness`) vs. plural `Heart of Sky` (`speak with Quetzal Serpent`, `arrange for germination`).
  2. **Genesis 7:15–8:11 ↔ Gilgamesh XI:85–155** (Track A `2.60×`, 18p): Contrasts `God`/`Noah` vs. weeping polytheistic council (`the gods: weep`, `The goddess, screaming like a woman in childbirth`).
  3. **Genesis 10:31–11:9 ↔ Prose Edda Foreword ¶3** (Track A `2.39×`, 6p): Shared concepts `['earth', 'tongue', 'tower']` — Snorri's Norse euhemerist retelling of Babel and division of tongues.
  4. **Genesis 36:33–39 ↔ Uttarādhyayana p. 85–88** (Track A `1.91×`, 7p — **weak hit / catalogue slippage**): Edomite king-succession list (`reign, die`) slipped past `catalogue` detection and aligned with a Jain list of renouncing monarchs; immediately exposed by empty shared concepts/verbs.
  5. **Bundahishn 19.20–25 ↔ Mandaean Book of John p. 105–107** (Track A `1.90×`, 6p): Shared concept `['bird']` — Zoroastrian white falcon killing the serpent vs. Mandaean white eagle circling over the tree of birds.
  6. **Dhammapada 416–420 ↔ Uttarādhyayana p. 138–139** (Track B `0.399`): Classic Buddhist–Jain parallel defining the true *Brāhmaṇa* by renunciation rather than birth (`states: ['extinct', 'free', 'arhat']` vs. `['exempt', 'pious', 'sentient']`).
  7. **Mandaean Book of John p. 197 ↔ Qur'an 24:2–6** (Track B `0.353`): Split chunks pinpointed the exact Mandaean adultery-judgment passage (`lapse into adultery`, `bind in the dark mountain`) vs. Qur'anic penalties (`scourge with stripe`).
  8. **Book of the Dead 028–029b ↔ Popol Vuh p. 117–118** (Track B `0.330` — **surprising non-obvious discovery**): Shared concept `['heart']` — Egyptian funerary spell (`"Let not this Whole Heart of mine be torn from me"`) ↔ Mayan owl messengers sent with the White Dagger to take Blood Moon's heart and her tree-sap substitute.
  9. **Genesis 1:13–17 ↔ Bundahishn 1.27–2.2** (Track B `0.305`): Shared concepts `['earth', 'star']` — monotheistic luminaries vs. dualist `Ohrmazd`/`Ahriman` celestial sphere.
  10. **Mark 13:22–26 ↔ Mandaean Book of John p. 153–155** (Track B `0.300`): Shared concepts `['heaven', 'light']`, shared verbs `['come', 'fall', 'take']`, both featuring `the moon` and apocalyptic/chariot signs.
  - **Additional unlocked discoveries in top-15 Track A / top-12 Track B:** Hesiod *Theogony* 115–130 ↔ *Nihon Shoki* Vol. I p. 5 (`1.67×`, Greek ↔ Shinto cosmogony); Bhagavad Gītā 14–15 (World Tree *Aśvattha*) ↔ Prose Edda *Gylfaginning* VII (World Tree *Yggdrasil*, `0.281`); Bhagavad Gītā 15 ↔ Mandaean Book of John p. 105 (`1.79×`, Tree of Life).
- **Decisions unlocked:**
  - **The end-to-end architecture is validated on the development slice:** Stage 1 (`analysis_units` with embedded split chunks) + Stage 2A (`discourse` routing & catalogue exclusion) + calibrated `ed_center + CSLS` (Track A ordered alignment + Track B thematic windows) + selective Stage 2B dossiers (`actors` + `extract_concepts`) yields high-precision, non-obvious, researcher-grade cross-tradition discoveries in ~3 minutes locally for fractions of a cent.
  - **Next gate before building M5 reader / Databricks jobs:** (1) tighten `catalogue` detection slightly for king-succession lists (`reigned in his stead`), (2) package this end-to-end comparative dossier pipeline cleanly in `src/sutra/discovery/`, and (3) run a **single blind generalization check on the 19 held-out editions (`HELD_OUT`)** to verify discovery precision holds on texts never touched during R1.

### 2026-12-07 — Within-Book Unsupervised Story Extraction Probe (`signals` + `boundaries` + `hierarchy`, $0)

- **Learning objective:** Test whether the repo's existing unsupervised segmentation, hierarchy, and resumption algorithms (`src/sutra/discovery/signals.py`, `boundaries.py`, `hierarchy.py`) recover human-recognizable stories and episodes when run **100% blind** (all chapter numbers and ALL-CAPS editorial headings hidden, `section_weight=0`) over our cleaned, per-edition-centered Qwen3-8B vectors.
- **Slices tested:** Full `kjva-genesis` (1,533 clean units), full `popol` (1,087 clean units, 46 editorial headings hidden), full `mark` (677 clean units), and `ebl-4-XI-en` (97 merged sentences). Compared 4 regimes (`default_peaks`, `peaks+lexical`, `peaks_coarse` with lexical+persistence, and `pelt` with `penalty=2.0`) in ~60s total locally at $0.
- **Inspected findings:**
  1. **Multiscale peak picking + lexical/persistence continuity (`peaks+lexical` / `peaks_coarse`) recovers real stories with high accuracy—completely blind:**
     - **Genesis (`kjva-genesis`):** `peaks_coarse` carved out `1:1–2:17` (Creation/Garden), `2:18–4:16` (Fall + Cain & Abel, exact end), `4:17–5:32` (Genealogies, exact end), `6:1–8:15` (Flood, exact start & end), `8:16–9:17` (Post-Flood Covenant, exact start & end), `9:18–10:32` (Table of Nations, exact), and **`11:1–11:9` (Tower of Babel to the exact first and last verse)**. Top-level hierarchy split Genesis at the exact scholarly boundary between **Primeval History (`1:1–11:9`)** and the **Abraham Cycle (`11:10–24:1`)**.
     - **Gilgamesh Tablet XI (`ebl-4-XI-en`):** Split cleanly into Meeting Utnapishtim & Ea's warning (`1–42`), Building/loading the boat (`43–86`), Šamaš's deadline (`87–96`), The Black Cloud & Deluge (`97–139`), **Mount Nimuš & Dove/Swallow/Raven (`140–155`)**, Sacrifice & Weeping Gods (`156–197`), Enlil's Blessing & Sleep Test (`198–248`), Return & Plant of Immortality (`271–328`).
     - **Popol Vuh (`popol`, headings hidden):** Nailed `p. 70–75` (Wood Effigies), **`p. 76 ¶2–87 ¶2` (Pride & Defeat of Seven Macaw, exact)**, `p. 87 ¶3–91 ¶5` (Zipacna & 400 Boys, exact), and `p. 91 ¶6–98 ¶3` (Defeat of Zipacna, exact). Top-level hierarchy split **Part I Creation (`p. 48–75 ¶5`)** from the **Seven Macaw / Hero Twins Cycle (`p. 76 ¶2–150 ¶9`)** at the exact paragraph.
     - **Gospel of Mark (`mark`):** Nailed `1:1–1:20` (Baptism/Temptation/Call), `3:20–3:30` (Beelzebul, exact), `3:31–3:35` (Jesus's family, exact), **`4:1–4:34` (Parables Discourse, exact)**, `4:35–6:13` (Miracles/Twelve, exact), **`6:14–6:29` (Beheading of John the Baptist, exact)**, `6:30–6:56` (Feeding 5,000 + Walking on Water, exact).
  2. **Discontinuous resumption (`hierarchy.resumptions`) works on real interruptions:** Reconnected Joseph's reveal (`Gen 45:1–46:5`) with Jacob's arrival in Goshen (`46:28–47:26`) across the 22-verse genealogy interruption (`sim=0.685` vs. intervening `0.091`); reconnected Table of Nations (`9:18–10:32`) with Shem's line (`11:10–12:10`) across Babel; reconnected **Feeding the 5,000 (`Mark 6:30–56`) with Feeding the 4,000 (`Mark 8:1–21`)** (`sim=0.526` vs. `0.054`); reconnected Hero Twins Xibalba trials across intervening episodes.
  3. **What failed:** `boundaries.pelt` (`penalty=2.0`) severely under-segmented on centered vectors (0 cuts in Mark and Gilgamesh XI, 6 cuts in Genesis); default `hierarchy.agglomerate` (`stop=4.0`) merged all of Mark and Gilgamesh XI into 1 root node, so episode-level consumption should use leaf scenes and intermediate hierarchy nodes rather than only `tops`.
- **Decision unlocked:** **Adopt multiscale `peaks` + lexical/rare-token continuity over cleaned, per-edition-centered vectors as our within-book story extractor** (drop `pelt` as default). This solves all three gaps at once: standalone stories per book, clean story-sized chunks replacing arbitrary 5-unit windows in Track B, and reconnected interrupted narratives.

### 2026-12-07 — Blind Out-of-Sample Generalization Check on `HELD_OUT` (`dossier.py`, $0.00014 OpenRouter)

- **Learning objective:** Run the locked 5-step pipeline (`src/sutra/discovery/dossier.py`) completely blind—zero parameter tuning—on the 10 untouched English work streams in `HELD_OUT` (Exodus, Atrahasis, Enuma Elish, Sumerian Flood, Poetic Edda, Homeric Hymn to Demeter, Matthew, DN 16, Zhuangzi, Yasna) to measure out-of-sample story extraction and discovery precision.
- **Spend & runtime:** 172 split sub-units embedded via OpenRouter (`14,018` tokens, **$0.00014**); 10,919 units read via UC (`$0` Databricks compute). Total end-to-end runtime: **2m 50s** (Track A: 11.7s, Track B story-to-story: 0.01s, selective Stage 2B Stanza on top 10 dossiers: 115.2s).
- **Inspected findings:**
  1. **Blind story extraction generalized cleanly to untouched works:**
     - `jps-exodus`: isolated the exact genealogy interruption (`6:14–6:25`, tagged `catalogue`), Pharaoh confrontation (`5:1–23`), Blood/Frog plagues (`6:26–7:25`, `7:26–8:15`), Golden Calf (`31:18–33:11`).
     - `matt`: cleanly split Beatitudes (`5:3–42`, `injunction`), Love Your Enemies/Alms (`5:43–6:18`, `injunction`), Treasures/Judging (`6:19–7:2`, `injunction`).
     - `enuma-elish` & `hymn-2`: cleanly separated Creation, Tiamat battle, Marduk's kingship & 50 names; Demeter's abduction, search, house of Celeus, chariot reunion.
  2. **Honest audit of top 10 blind discoveries (~6/10 genuine cross-tradition parallels, 4/10 weak/noisy — lower than dev's 9/10):**
     - **Genuine blind discoveries:**
       - **Zhuangzi Ch. XIV ¶11–25 ↔ Matthew 5:43–6:18** (Track B `0.263`): Critique of tribal "natural love" (*"Tigers and wolves have it"*) vs. universal perfection ↔ Sermon on the Mount (*"Love your enemies... even the heathen love those who love them; be perfect"*); shared concepts `['neighbour', 'perfect']`.
       - **Exodus 31:18–33:11 ↔ Atrahasis 122–179** (Track B `0.275`): Israelites' Golden Calf rebellion & Moses interceding ↔ Igigi gods' rebellion at Enlil's gate & Nusku mediating.
       - **Exodus 23:14–18 ↔ Homeric Hymn to Demeter 445–465** (Track A `1.42×`): Three-part seasonal agricultural festival year ↔ Persephone's three-part seasonal year (`third part` in darkness / `two parts` of spring harvest).
       - **Poetic Edda (`Fjolsvinnsmol`) ↔ Matthew 22:42–23:2** (Track A `1.39×`): Lineage riddle interrogation (*"what father thou hast?"*) ↔ Jesus's lineage riddle (*"If David call him Lord, how is he his son?"*); shared concept `['question']`, verbs `['answer', 'ask']`.
       - **Poetic Edda (`Grimnismol`) ↔ Enuma Elish VII** (Track B `0.336`): Naming divine dwellings/realms ↔ Naming Marduk's 50 cosmic/agricultural titles; shared concepts `['god', 'holy', 'land']`.
       - **Additional strong hits outside top 10:** Matthew 27:57–60 ↔ DN 16 5.10–11 (Track A #6: burial of Jesus ↔ funerary rites for the Buddha); Matthew 12:24–45 ↔ Yasna 30–33 (Track B #7: cosmic dualism / Beelzebul ↔ Two Primal Spirits).
     - **Four weak hits (and their exact root causes):**
       - **#6 (`poetic-edda` ↔ `matt 1:1–15`):** Matthew's short-sentence `"X begot Y"` genealogy slipped past `catalogue` detection.
       - **#1 (`matt 26–27` ↔ `zhuangzi XXVIII`, `1.68×`), #2 (`exodus 7–8 frogs` ↔ `zhuangzi well-frog`, `1.56×`), #3 (`poetic-edda` ↔ `zhuangzi XIII`, `1.49×`):** Weak Track A alignments (`ratio < 1.75` with individual aligned pair scores near or below `0.00` — e.g., `-0.024`, `0.004`) slipped past `min_ratio=1.35`; #2 is a classic surface `"frog"` collision (immediately exposed by the dossier's actors/mechanisms).
       - **#10 (`hymn-2` ↔ `atrahasis`, `0.242`):** Loose goddess/household topical overlap.
  3. **New parser/cleaning artifacts caught on untouched editions:**
     - `poetic-edda` uses literal ASCII caesura pipes (`|`) in every line, which Stanza parsed as a top character (`Actor '|', 38 mentions`).
     - `jps-exodus` uses `L-rd` (alongside `G-d`).
- **Decisions unlocked (R1 complete enough to transition once 3 small fixes land):**
  - Strip caesura pipes (`|`) and normalize `L-rd` → `Lord` in `analysis_units.clean_text()`.
  - Catch short-sentence `"begat/begot"` genealogies in `discourse.py`.
  - Raise Track A's acceptance floor (`min_ratio >= 1.75` and positive mean aligned-pair score) so low-margin lexical coincidences stop passing as multi-step story parallels.

### 2026-12-10 — R2 Noun/Actor Hygiene & 8-Method Multi-Dimensional Comparison (`DEVELOPMENT` 11-work slice, $0.00800 OpenRouter)

- **Learning objective:** After exploring the deployed reader surfaced noisy actor labels (`themselves`, `their pride`, verbose relative-clause spans) and 1-word surface collisions (`bread`/`loaf`, `flowers`/`ants`), test (1) whether UD syntactic-head collapsing and entity typing cleanly separate actors from places/objects/noise, and (2) how **structured/symbolic methods** (action/causal graphs, normative/moral frames, role structure-mapping, concrete multi-object motifs) compare head-to-head against **vector methods** (raw Qwen3-8B, per-unit ordered Smith-Waterman, entity-masked Qwen3-8B, and moral/lesson instruction-steered Qwen3-8B) on the exact same stories—including explicit extraction of **theme / lesson / morality**.
- **Slices & spend:** All **273 non-catalogue stories (276,305 words)** across 11 `DEVELOPMENT` works (11 traditions: `gen-jps`, `gilgamesh`, `popol`, `prose-edda`, `bundahishn`, `dhammapada`, `mark`, `dao`, `dead`, `gita-arnold`, `uttara-jacobi`); `HELD_OUT` untouched. Local Stanza UD+NER (`$0`, 22m52s) + local Stanza `coref` on 27 diagnostic probe stories (`$0`, 5m21s) + OpenRouter `Qwen3-Embedding-8B` for `M7` (`$0.00368`) and `M8` (`$0.00432`, **$0.00800** total across `799,949` tokens).
- **Inspected findings:**
  1. **Noun/actor hygiene (`entities.py` `_mention_summary()`, `discovery/actors.py` `_classify_entity()`):** Collapsing relative clauses to syntactic heads and classifying entities into `agent` vs. `place_or_object` vs. dropped `pronoun`/`abstract_or_part` cleanly fixed the *Prose Edda* Babel failure case—before: `['he who was foremost', 'themselves', 'the world', 'a tower with tile and stone, which they meant should reach to heaven, on the plain called Sennar', 'God', 'their pride', 'Babylon', 'Sennar']`; after: **Agents** `Zoroaster (16), God (4), Baal (2), man (2)`, **Places/Objects** `world (5), tower (5), Babylon (3), Sennar (2)`, **Dropped** `themselves`, `their pride`.
  2. **Vector methods and symbolic methods are completely orthogonal (`0/20` exact story-pair overlap across every vector-vs-symbolic pair):**
     - **M1 (Raw `Qwen3-8B` CSLS baseline):** Recovered Flood (`#5/31,637`) and Creation (`#8`), but **failed 2 of 3 surface traps in its Top 3**—`Flowers/Ants` (`Popol Vuh` Blade House ↔ `Dhammapada 47–59`, `#2`, `0.326`) and `Bread/Loaf` (`Mark 8` ↔ `Book of the Dead 52`, `#3`, `0.312`)—and missed Babel (`#5,224`).
     - **M2 (Per-unit `Qwen3-8B` ordered Smith-Waterman vs. shuffled null):** Ultra-high precision, very low recall alone. Only **1 pair** out of 250 candidates passed `ratio >= 1.35, p <= 0.04`: **Flood** (`Genesis 6–8 ↔ Gilgamesh XI`, `2.43×`, 8 ordered beats). Rejected all 3 traps.
     - **M3 (Symbolic Action & Causal Graph, 0 vectors):** Surfaced a genuinely non-obvious structural match raw vectors missed completely—**#1 `Popol Vuh p. 168–170` (Hero Twins' dance heard by Lords of Xibalba, who delight and summon them) ↔ `Mark 6:14–29` (Herod hears / Salome's dance delights Herod → fatal request)** via `CAUSE:PERCEIVE_KNOW->FEEL_DESIRE`, `V:dance`, `V:ask`, `sw=1.37×` (ranked `#9,947` in `M1`, `#11,304` in `M8`). Rejected `Bread/Loaf` (`#8,207`) and `Foot` (`#7,801`), though repeated vivid verbs still pull noisy matches (e.g., `#2` `V:dig` Isaac's wells ↔ Zipacna's pit trap).
     - **M4 / M4b (Symbolic Normative / Moral / Contrastive Frames, 0 vectors):** First draft (`M4`) was drowned by conversational dialogue imperatives (`"Sit down"`, `"Tell me"`, `"Stay here"`). Filtering conversational commands (`M4b`) rejected all 3 traps and surfaced real **explicit ethical parallels** that all vector methods missed: **#6 `Dhammapada 85–97 ↔ Dao De Jing 26–36`** (wise/free sage; `#21,054` in `M8`) and **#12 `Genesis 18:16–32 ↔ Bundahishn 30`** (righteous vs. wicked judgment; `#2,719` in `M8`). Blind to *implicit* story morals lacking explicit ethical vocabulary (Babel = `REJECTED`).
     - **M5 (Gentner Role Structure-Mapping via `narrative.Model` + `analogy.align`, 0 passage vectors):** Collapsed without coreference (only 2 trivial `links=0` hits across 273 stories). Turning on Stanza `coref` on 27 diagnostic stories revived discrimination—rejected all 3 traps while passing Babel (`1.71×`, `p=0.0`), Flood (`1.50×`), Fall/Eden (`1.36×`), and Creation (`1.75×`)—but `links` remained `0` on nearly every pair and mapped chains were still sparse 1-mention labels (`woman↔dog(1)`, `morning↔Heart(1)`), too slow and noisy for corpus-wide primary retrieval.
     - **M6b (Concrete Multi-Object Motif Cluster, `≥ 3` distinct non-generic objects, 0 vectors):** Rejected all 3 single-word traps and surfaced concrete physical-setting/prop parallels: `#1` `Bundahishn 30 ↔ Uttarādhyayana` Parable of the Ram (`food, hell, meat, water`), `#2` `Genesis 31–33 ↔ Gilgamesh IV` (`bread, camp, mountain, sun`), `#4` `Genesis 24 ↔ Prose Edda` Niflungs (`gold, ring, water`), `#7` `Bundahishn 27 ↔ Gita 12–15` (`fruit, root, seed, tree`).
     - **M7 (Entity-Masked `Qwen3-8B`, `[AGENT]/[PLACE]` masking, no instruction — hypothesis refuted):** Stripping proper names (`Jesus`, `Horus`, `Thoth`) left common physical nouns (`loaves`, `bread`, `corn`, `flowers`) naked and **amplified surface traps**—`Bread/Loaf` jumped to **#1 overall** (`0.375`) and `Flowers/Ants` stayed `#4` (`0.283`).
     - **M8 (Moral/Lesson Instruction-Steered `Qwen3-8B` — biggest breakthrough):** Instructing `Qwen3-8B` to represent the moral lesson, ethical principle, hubris/virtue dynamic, or cautionary warning (ignoring characters, places, and physical objects) surfaced high-signal **implicit narrative morals** across zero shared names or props: **#1 (`0.513`)** `Genesis 37` (Joseph & jealous older brothers) ↔ `Popol Vuh p. 125–130` (Hero Twins & jealous older brothers One Batz / One Chouen); **#2 (`0.417`)** `Popol Vuh p. 187–216` (human hubris / confusion of languages) ↔ `Prose Edda Foreword` (Babel / hubris / confusion of tongues, up from `#33` in `M1`); **#3 (`0.413`)** Flood; **#4 (`0.404`)** `Genesis 2–4` (Adam & Eve's Fall) ↔ `Bundahishn 14–15` (Mashye & Mashyane deceived by the Evil Spirit, up from **`#376`** in `M1`); **#7** Enkidu's funerary treasure ↔ Mark 14 costly anointing; **#8** Humbaba ↔ Tyr binding Fenrir; **#10** `Dao 65–81 ↔ Gita 4–7` detached action. Suppressed `Bread/Loaf` (`#3 → #27`) and `Flowers/Ants` (`#2 → #22`, score `0.219`).
- **Decisions unlocked:**
  - **Drop `M7`** (strictly dominated by `M8`) and **demote `M5`** (too expensive/sparse for corpus-wide retrieval).
  - **Replace single-bucket raw similarity (`M1`) with three independent, verifiable lenses:** (1) **Theme & Moral** (`M8` implicit narrative morals + `M4b` explicit ethical/normative frames), (2) **Plot & Event Sequence** (`M2` ordered per-unit SW + `M3` symbolic action/causal graph with single-verb cap), and (3) **Concrete Motif Cluster** (`M6b` `≥ 3` distinct concrete objects).
  - **Next design question before implementing & blind-testing on `HELD_OUT`:** Extend these three lenses beyond pairwise matches into **cross-tradition clusters / archetypes** (multi-tradition story communities and shared fundamental components across traditions, not just pairs).
