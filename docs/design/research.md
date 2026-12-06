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

None yet. Record each completed inquiry here with its date, learning objective, slice tested, inspected text findings, and resulting architecture decision.
