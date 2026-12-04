# Automated discourse composition and comparative narrative discovery

**Project:** Sutra Orbis Mana  
**Plan:** [Automated narrative composition and cross-text discovery](https://sulion.services.ahara.io/?plan=e9274f5c-d16e-4955-84bb-59bf48420215)  
**Experiment registry:** `docs/design/narrative-experiments.dataset.json`

## 1. Scope and required behavior

Discover previously unknown cross-cultural parallels from unannotated primary texts, at native passage and multi-passage scales. Narratives are computed compositions, not categories. Include non-narrative discourse (arguments, prayers, instructions) without forcing story semantics onto them.

Required capabilities are variable-length multiscale composition, overlapping hypotheses, independently supported discontinuous joins, two complementary discovery paths (intrinsic and comparative), partial and whole-span order-sensitive alignment, independent analytical views, source evidence and agent-run tuning. No handcrafted narratives, event tags, motif taxonomy, curated match edges or hardcoded textual examples. Evaluation-only judgments may be used, isolated from discovery; no user annotation workflow. Algorithms below are concrete starting points; alternatives are permitted if experiments demonstrate equivalent or better capabilities. Do not turn every proposed technique into a mandatory subsystem.

This design elaborates root phases 4–5 and the quality pass. It depends on completion of Source-scoped analysis iteration and removal of the curated layer. The corpus is embedded only as a step of the embedding plan this research produces. Embedding uses Qwen3-Embedding-8B through OpenRouter, defined as spaces in `backend/embedding.py`; Nomic vectors and the cached Cohere test vectors are separate baselines, not compatible spaces. Preserve the existing local Python/SQLite pipeline, source-scoped stages, run lineage, cache and exploratory React/TypeScript application. The agent does research and analysis, not the user. No deployment or productionization.

## 2. Architecture

```mermaid
flowchart TD
    A[Native segments and compatible embeddings] --> B[Intrinsic multiscale segmentation]
    A --> C[Cross-text semantic anchors]
    B --> D[Ordered hierarchical composition]
    C --> E[Local sequence alignment]
    D --> F[Composition graph]
    E --> F
    F --> G[Multi-view representations]
    G --> H[Calibrated comparative graph]
    H --> I[Existing exploratory application]
    H -. additional span hypotheses .-> F
```

The two discovery routes must remain independently useful. Intrinsic discovery does not require a match in another work. Comparative discovery must not require an existing narrative boundary. Feedback produces alternate span hypotheses with explicit origin, not independent confirmation of the alignment that generated them.

## 3. Data contracts and pipeline integration

Use stable edition/native unit IDs, locators, source order and existing materializations. Distinguish native structural ranges, mechanical windows, discovered compositions and comparative alignments.

A composition records edition, ordered members (ranges or IDs), covered intervals, optional child references, scale, origin, boundary/merge evidence and run ID. Contiguous ranges cannot skip records. Discontinuous members record explicit gaps and continuity evidence. No composition across editions. Containment edges are acyclic and strictly nested; overlap is allowed outside containment. Deduplicate identical memberships while retaining origins; avoid enumerating all substrings. No forced universal root. Cross-source edges are separate from membership.

Key representations by source/input digest, model, input mode, dimensions, preprocessing and recipe. Evaluate Qwen3 without an instruction, with one shared instruction on both sides, and with a query-side instruction against plain documents; each mode is its own space. Never mix incompatible spaces or silently truncate. Reuse cached vectors; parameter-only experiments on existing vectors must not re-embed. Scoped rebuilds update only affected products and edges; check incremental versus complete recomputation on bounded slices. Inspect the actual implementation before choosing schema changes. Existing graph and saved comparison lineage are integration targets, not reasons to rebuild them.

### Experiment harness

An experiment is a module in `backend/experiments/` naming its registry ID, default parameters and a `run(ctx)` function, executed with `python -m backend experiment run <module> --slice <name>`. Each execution is a run of stage `experiment` whose fingerprint covers the module's code, its parameters, the slice's extract and spans outputs and every embedding space it uses. An identical finished run is reused; a changed one is a new dated run; a failed run keeps its error and discards its outputs.

Outputs are rows scoped to the run, so runs coexist for comparison: compositions with their members, gaps, origins and evidence, and containment edges between them (a composition may sit in several hierarchies; strict containment keeps them acyclic); alignments with ordered pairs and separate raw, normalized and coverage scores; retrieval candidates with all their scores; and metrics in the run's statistics. Recording enforces the composition contract above. Slices are named edition sets in `backend/slices.py` with a smoke, development or holdout role; a holdout slice runs only with `--holdout`. Evaluation judgments have their own table, which the harness passes only to modules declared as evaluation. Vectors for any space come through the shared cache under the spend guard. The registry dataset references the runs behind each experiment's results and decision.

## 4. Intrinsic multiscale segmentation

For every gap i in ordered native units, compute left/right context means of normalized vectors at multiple scales w (initial sweep 2, 4, 8, 16, 32 units and token-budget analogues). Normalize means and calculate `d_w(i) = 1 - cos(L, R)`. Use available consecutive units, minimum evidence on both sides, explicit missing/edge handling, and prefix sums for efficient centroid computation. Compare mean pairwise distance, energy distance or kernel MMD if centroid comparison obscures mixed content.

Robustly standardize by edition and scale (median/MAD, percentiles or an empirical null); find prominent local peaks with nonmaximum suppression and length regularization rather than an arbitrary absolute cutoff. Compare against penalized global dynamic programming: within-span dispersion `sum ||e_i - mean||²` plus boundary penalty; consider PELT where cost assumptions hold. Source headings and chapter breaks are soft priors, not forced story boundaries; distinguish genuine missing text and work breaks. Compare lexical cohesion (TextTiling), mechanical windows, source divisions and adjacent cosine. Tune windows and penalties against boundary evidence, span length distribution, downstream retrieval and held-out works; uniform chunk length is not an objective.

Add automatically derived entity/coreference persistence, speaker/frame changes, lexical/discourse connectives and temporal/causal continuity. A missing feature is not negative evidence; repeated generic names or divine titles cannot dominate. An LLM can examine ambiguous transitions with bounded source context, returning join/split/uncertain with supporting unit IDs, not story names or categories. Ablate each signal against the semantic-only baseline. Avoid model familiarity with famous stories substituting for actual source evidence.

## 5. Ordered hierarchical composition

Initialize with native units or local segments. Implement adjacent-only agglomeration with a priority queue of neighbor costs; recompute affected neighbors after merges. A Ward-like dispersion increase, `nA*nB/(nA+nB) * ||meanA-meanB||²`, is a baseline; combine with boundary strength, referential/event continuity, length and scale regularization. Compare top-down recursive splitting and global segmentation. Stop where merge evidence is weak, not at an arbitrary book-wide root; preserve intermediate levels, alternative overlapping spans and traceable membership. Weight pooling correctly by constituent weights, not repeated unweighted averaging. Re-embed direct text within provider limits where useful.

Noncontiguous resumption is a separate candidate process: retrieve within-edition candidate episodes, score referential/temporal/causal continuation, contextual framing and gap cost; require independent evidence beyond shared topic. Record omitted ranges, alternative links and source IDs. Test interruptions, embedded discourse and false topical joins. Unproven links remain hypotheses.

### Participant threads and translated originals

Entity recognition and coreference run locally on English text (`backend/entities.py`). Coreference resolves within blocks of consecutive passages of one source section. Chains of different blocks join when they share a proper name; that shared name is recorded as the evidence for the join. Each mention is a character range of one passage. Participant chains act as continuity evidence beside shared rare tokens:
- persistence across a gap is boundary evidence;
- shared participants lower a merge's cost;
- shared participants are the independent evidence a resumption needs.

A chain's weight falls with the share of passages it appears in, so a participant present throughout says little about boundaries.

A thread follows one participant through an edition. Short absences stay inside the thread. Longer absences become recorded gaps, and the longest end the thread. Participants present in most of the edition do not thread.

Advanced functions read English, so other languages are handled through translation. A thread found in a translation is ported onto the original edition through the shared native references. The ported span keeps the original's own order. Original passages without any translation counterpart fill the span when they fall inside one continuous stretch. Passages whose counterparts lie outside the thread become gaps that state why. The ported span is then vectorized from the original's own passages.

An embedded original with no aligned English edition is machine-translated instead. A language model translates consecutive passages of one source section together, giving one English text per passage, and the extractor reads that translation. Each mention records whether it lies in the native text or in the translation. Threads of such an edition are built on the original's own passages directly, so nothing is ported onto it.

Machine translation is the one task given to a language model (`backend/translation.py`, through `backend/generation.py` under the same spend guard as paid embedding). Each answer is checked to give exactly one text per passage shown, is asked again once with the reason when it fails, and is cached by generator, task version and request.

### Events

The extractor's dependency parse (Universal Dependencies) gives open predicate-argument events (`backend/discovery/events.py`). Each verbal or copular predicate takes its subject, object, indirect object and prepositional obliques as arguments, keyed by the dependency relation. Passives are normalized so the patient is the object and the agent the subject. Conjoined and controlled verbs inherit the subject (or controlling object) they share, and the inheritance is marked. Negation, voice, tense, mood, modal auxiliaries and the sentence-opening connective are kept as features, and adverbial, complement, coordinated and paratactic clauses become links between events. Each argument names the coreference chain of the smallest mention containing its head word, so events relate participants rather than words. Events are placed as character ranges of a passage or of its translation.

Events add discourse marks to boundary evidence: tense and mood, the speaker and addressee of a reporting event, and the opening connective. A change in the marks across a gap counts toward a boundary as participants do.

### Narrative chains

Narrative chains follow Chambers & Jurafsky (2008, 2009): a protagonist is a participant chain, and the events it takes part in are slots `(predicate, role)`. Slot pairs are counted when one protagonist fills both within a window of its events, in order (skip pairs, Jans et al. 2012). Discounted pointwise mutual information measures association, and the share of co-occurrences in one order measures precedence. Chains are induced greedily from the strongest pairs, each slot joining the chain it is most associated with on average, and ordered by precedence. Narrative cloze (ranking a held-out slot of a protagonist's sequence) measures what the counts predict. Predicates that share slot company without meeting each other are similar by the cosine of their positive-PMI profiles; this learned similarity is what alignment uses to match different words for the same action. The counts, chains and their instances (the passages where one protagonist fills enough of a chain's slots) are recorded per run.

### Structure mapping and contrast

Two event sequences correspond when they relate their own participants through the same ordered actions, whatever the participants are called (Gentner's structure mapping). `backend/discovery/analogy.py` alternates two steps until the participant mapping stops changing: an affine-gap local alignment of the sequences (the recurrence of §6), scoring an event pair by predicate similarity scaled by its role agreement under the current mapping; and a one-to-one participant mapping, the linear assignment (Hungarian algorithm) over how often two participants fill the same role of aligned events. Clause links that both sides keep between aligned events count as preserved structure.

Contrast (`backend/discovery/contrast.py`) is the list of structural differences of such an alignment, each cited on both sides: negation on one side only, a difference of mood or modal, mapped participants exchanging roles, a role filled by a participant the mapping pairs with someone else, a role filled on one side only, events one side skips inside the aligned stretch, and how the tellings continue after it. Nothing decides whether two texts agree or contradict.

Relations retrieve candidate pairs of compositions in different editions by tf-idf over predicate lemmas, align them, and compare each alignment's score with the same events in shuffled order. The p-value comes from a Gumbel tail fitted to that null (local-alignment maxima follow an extreme-value distribution, Karlin & Altschul 1990), and Benjamini–Hochberg controls the false-discovery rate across all candidates.

## 6. Independent comparative discovery

Use ANN retrieval on native units, mechanical windows and multiple discovered scales. Retrieve top-k with target work/tradition diversity where appropriate; reciprocal neighbors are a confidence signal, not a hard requirement. Calibrate raw cosine with local density/hubness correction (CSLS, neighborhood percentile or margin), and downweight ubiquitous language; retain raw scores. Separate translations, shared textual families and near duplicates from other candidates; do not infer independent origins from tradition IDs.

Group anchors by edition pair and compatible ordered positions/diagonals with bounded gaps. Sparse anchors propose regions; calculate dense local similarity blocks (ANN absence is not negative evidence). Extend in both directions via Smith–Waterman local alignment, calibrated substitution `s(i,j) = similarity(i,j) - background threshold`, zero restart, affine gap-open/extend penalties and traceback. A concrete baseline recurrence is:

```
E[i,j] = max(H[i-1,j] - gap_open, E[i-1,j] - gap_extend)
F[i,j] = max(H[i,j-1] - gap_open, F[i,j-1] - gap_extend)
H[i,j] = max(0, H[i-1,j-1] + s(i,j), E[i,j], F[i,j])
```

Initialize H boundaries to zero and gap states to negative infinity; trace back from a positive maximum to a restart. Tune substitution calibration, gap penalties and candidate bounds against actual evidence. Permit insertion/deletion, partial matches, overlapping alternatives and differing granularity through pooled consecutive blocks or multiscale units; constrain many-to-one matches. Compare constrained DTW/global alignment for bounded spans and unordered optimal transport as a control. Preserve all aligned source positions and gaps. Sequence shuffling should degrade genuinely order-specific evidence.

Avoid corpus-scale dense all-pairs computation: use candidate blocks, sparse work-pair chaining and cached vectors; measure pruning recall on exhaustive small slices. Holistic/window retrieval also seeds candidates without a dominant native anchor.

Normalize by aligned length and both-side coverage; retain raw score, normalized score, coverage and length separately. Estimate an empirical null with matched unrelated windows and shuffled sequences; account for the number of searched windows where feasible. Do not present raw similarity as probability. Control boilerplate, large works and short repeated phrase dominance; collapse redundant overlaps without hiding substantive submatches. Strong alignments propose alternative compositions even where intrinsic segmentation disagrees. Retain origin and do not double-count the same alignment as independent validation; no uncontrolled recursive feedback.

## 7. Multi-view representations and comparison

Required working baseline: native/window embeddings, direct holistic span embeddings where the model permits, weighted pooled vectors as a baseline, ordered constituent vectors and evidence alignment. For oversized spans use explicit hierarchy rather than truncation. Compare distributional optimal transport or bidirectional best match with coverage penalties against sequence-aware matching; preserve scores separately. Holistic cosine captures meaning, not necessarily progression.

Investigate automated abstraction: open-form, source-grounded accounts of participants/roles, actions, claims, relationships and outcomes with cited unit IDs; no fixed taxonomy or invented events. Compare role anonymization and raw versus abstracted embeddings; audit lost distinctions and hallucinations. Use original source text, not recursive summaries as sole evidence.

Relational view: automatically extract open predicates/arguments and temporal/causal/referential edges anchored to units; soft semantic graph matching or graph kernels rather than exact labels. Non-narrative discourse may benefit from claim/argument structure. Investigate contrast via calibrated entailment/contradiction or evidence-grounded pair inference, swap-symmetry and abstention. High cosine is not agreement; low cosine is not contradiction. Different outcomes are not necessarily logical contradictions. Do not make historical transmission claims based on similarity alone.

Separate candidate generation from reranking. Retrieve a high-recall union across views and scales, followed by evidence alignment and optional cross-encoder/LLM reranking. Compare rank fusion or calibrated combinations against separate scores; avoid opaque arbitrary weighting. Expose views, source references, aligned/unmatched portions and provenance in the existing comparison inspector and graph. Generated descriptions aid reading, never serve as category join keys.

## 8. Research starting points

Read original research and reproduce relevant baselines before escalating complexity:

- Hearst, TextTiling (1997): https://aclanthology.org/J97-1003/ — lexical cohesion and discourse segmentation.
- Choi, Advances in domain independent linear text segmentation (2000): https://aclanthology.org/A00-2004/ — unsupervised cohesion matrix segmentation.
- Killick et al., Optimal detection of changepoints with a linear computational cost (2012): https://doi.org/10.1080/01621459.2012.737745 — penalized change-point optimization and its assumptions.
- Pevzner & Hearst, WindowDiff (2002): https://aclanthology.org/J02-1002/ — segmentation evaluation and its limitations.
- Smith & Waterman (1981): https://doi.org/10.1016/0022-2836(81)90087-5 — local alignment; adapt substitution scores and null calibration to semantic vectors.
- RAPTOR (2024): https://arxiv.org/abs/2401.18059 — recursive retrieval representations, not order-preserving discourse segmentation.
- SemEval-2026 Task 4: https://aclanthology.org/2026.semeval-1.429/ — narrative similarity and embedding evaluation; investigate raw, abstracted and learned representations. Its story-summary task is not direct validation for religious literature.
- SemEval proceedings: https://aclanthology.org/volumes/2026.semeval-1/ — investigate aspect decomposition, learned metrics, reranking and uncertainty techniques; do not import task ontologies as product labels. Explainable narrativity embeddings: https://aclanthology.org/2026.semeval-1.299/ — investigate theme dominance and uneven aspect quality.

These are research starting points, not evidence that a technique will work for this corpus. Verify bibliographic details and applicability during the research phase.

## 9. Experimental design and tuning

Use `docs/design/narrative-experiments.dataset.json`. Record model/recipe, run IDs, parameters, scope, evidence, observed results, failure analysis and decision. Preserve unsuccessful runs; add experiments when warranted. Start with authorized representative development slices, then held-out works/translation families and broader corpus. No tuning on the final holdout. Evaluation-only judgments may come from agent source review or established scholarly evidence; no annotated discovery corpus.

Controls include known parallels for sanity only, near-duplicates, topical-but-structurally-different hard negatives, boundary perturbation, shuffled order, name masking, insertion/deletion and translation stability. Synthetic controls alone are insufficient. Review stratified/random top- and lower-ranked candidates, report denominators, false positives, diversity and novelty relative to available evidence, not claims of first discovery. Evaluate across genres and lengths; avoid textual family leakage.

| Area | Evaluation |
| --- | --- |
| Boundaries | Tolerance precision/recall/F1, P_k/WindowDiff where appropriate |
| Composition | Span IoU, coverage, overmerge/oversplit, hierarchy and gap evidence |
| Retrieval | Recall@k, graded nDCG/precision@k, candidate pruning recall |
| Alignment | Coverage on each side, position/order accuracy, shuffle degradation, gap behavior |
| Calibration | Hard-negative false positives, score distributions, hubness, diversity |
| Robustness | Translation and genre stability; sensitivity to masking, deletions and insertions |
| Operations | Throughput, cost, cache reuse and scoped recomputation |

Report sample sizes and uncertainty. Establish measurable targets relative to real baselines rather than inventing universal thresholds. If inadequate, tune features, segmentation, alignment, calibration and representations. Custom ML — self-supervised boundary or sequence encoders, contrastive learning on transformations and parallel editions, learned similarity metrics — is permitted when justified by observed failures; avoid translation identity and genre shortcuts. Compare against the unchanged held-out evaluation. No mandatory training for its own sake.

### Experiment registry coverage

| ID | Investigation | Module in `backend/experiments/` |
| --- | --- | --- |
| SEG-01 | Multiscale semantic change points | `segment` |
| SEG-02 | Distributional versus centroid context | `segment_distributional` |
| SEG-03 | Automatically extracted continuity signals | `segment_continuity` (lexical cohesion, rare-token and participant persistence, discourse marks of events, source divisions as a prior) |
| COMP-01 | Ordered hierarchical composition | `compose` |
| COMP-02 | Discontinuous resumption | `resume` (shared participants where extracted, else rare tokens) |
| COMP-03 | Participant threads ported to originals | `threads` |
| COMP-04 | Threads from machine translation | `translation` |
| REP-01 | Direct versus pooled span embeddings | `views` (direct embedding with `direct_space`) |
| ALIGN-01 | Independent cross-text discovery | `align` (pruning recall with `exhaustive_k`) |
| ALIGN-02 | Sequence matching versus topical similarity | `order` |
| REP-02 | Distributional matching | `views` (coverage and transport views) |
| REP-03 | Source-grounded abstraction | `abstraction` (event renders, named and masked, against pooled vectors) |
| REP-04 | Relational representations | `relations` (structure-mapping alignment of event sequences) |
| REP-05 | Narrative chains | `narrative` (cloze against a frequency baseline) |
| DIFF-01 | Contrast independent of cosine | `contrast` (structural differences, counterpart against control) |
| RANK-01 | Calibration and boilerplate suppression | `calibrate` |
| RANK-02 | Multi-view retrieval and reranking | `rank` |
| ML-01 | Learned methods justified by observed failures | — |
| SYS-01 | Source-scoped iteration and cache reuse | `smoke`; stage reuse and pruning in `backend/test_discovery.py` |
| EVAL-01 | End-to-end discovery quality | `evaluate` (evaluation role) |

Speaker and connective signals have no module yet. ML-01 starts only when measured failures justify training.

## 10. Delivery and acceptance

Follow the [implementation plan](https://sulion.services.ahara.io/?plan=e9274f5c-d16e-4955-84bb-59bf48420215). Foundation, curated-layer removal and embedding constraints take precedence.

1. Build the experiment harness, output tables, slices and registry links on the source-scoped pipeline; then establish development and held-out slices, baselines and evaluation protocol.
2. Implement and tune multiscale boundary detection and ordered hierarchical composition; persist reusable evidence. Evaluate noncontiguous joining separately.
3. Implement compatible span representations and independent anchor-driven cross-text alignment; measure pruning recall and alignment quality, retaining candidate span origins.
4. Investigate additional continuity, abstraction, distributional, relational and contrast views; retain useful approaches and extend where evidence warrants.
5. Integrate selected approaches into the existing graph, reader, comparison runs and exploratory UI; verify scoped rebuilds and cache reuse. Agent performs iterative analysis, not user labeling.
6. Embed the corpus as a step of the embedding plan this research produces, then repeat held-out evaluation; report findings, failures, costs and chosen recipes. Preserve root full-corpus and UI deliverables.

Acceptance requires automatically discovered coherent variable-scale spans, independent boundary-free cross-text discovery, meaningful partial and whole-span alignments, and useful contrast views on unannotated held-out sources. Inspect source evidence, not just counts, screenshots, software tests or known matches. Compare against native/window baselines and report limitations and negative results. If discovery remains poor, investigate and iterate rather than quietly substituting generic clustering, fixed windows or manual labels. The research program is extensible; alternatives are encouraged when they preserve the intended capabilities and demonstrate value.

No corpus-wide processing is authorized by this design alone.
