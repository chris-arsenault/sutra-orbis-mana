import { type Open } from "../../data/api";
import {
  AncientLanguageLiftChart,
  CorpusBalanceChart,
  GranularityChart,
  MethodScorecardMatrix,
} from "./ReportCharts";
import { REPORT_CHAPTERS } from "./reportData";

function InlineLink({ to, open, children }: { to: string; open: Open; children: string }) {
  return (
    <button className="report-link" onClick={() => open(to)}>
      {children}
    </button>
  );
}

function OverviewStats() {
  const stats: [string, string][] = [
    ["Initial editions · Works", "53 · 27"],
    ["Independent traditions", "16"],
    ["Extracted stories (non-cat.)", "938 (843)"],
    ["Multi-tradition archetypes", "19"],
    ["3-lens pairwise dossiers", "52"],
    ["Total embedding spend", "~$0.02"],
  ];
  return (
    <div className="scores">
      {stats.map(([label, val]) => (
        <div key={label}>
          <small>{label}</small>
          <strong>{val}</strong>
        </div>
      ))}
    </div>
  );
}

export function OverviewChapter({ open }: { open: Open }) {
  return (
    <div className="report-prose">
      <p className="report-lead">
        Sutra Orbis Mana tests a straightforward question: can computed, source-grounded algorithms
        find shared human-condition patterns across independent religious traditions without
        hand-labelled themes, curated parallel lists, or chat-model interpretation?
      </p>
      <OverviewStats />
      <h2>Three core results</h2>
      <ol className="report-list">
        <li>
          <strong>Raw passage similarity fails on surface collisions — separating lenses fixes it.</strong>{" "}
          Uninstructed story embeddings put word-overlap traps (<em>flowers/ants</em> at #2,{" "}
          <em>bread/loaves</em> at #3) ahead of genuine parallels. Splitting comparison into three
          explicit lenses —{" "}
          <InlineLink to="discoveries" open={open}>
            Theme &amp; Moral, Plot &amp; Action, and Concrete Motif
          </InlineLink>{" "}
          — eliminated those traps while showing <code>0 / 20</code> overlap between vector and
          symbolic methods.
        </li>
        <li>
          <strong>Multi-tradition clustering moves beyond pairs to fundamental human themes.</strong>{" "}
          Requiring 3 to 6 independent traditions per cluster killed 100% of tested pairwise traps
          and uncovered{" "}
          <InlineLink to="archetypes" open={open}>
            19 cross-tradition archetypes
          </InlineLink>{" "}
          — including a 6-tradition cluster on grief and equanimity before death, a 6-tradition
          cluster on primordial creation and light, and a 4-tradition cluster on rebellion against
          oppressive rule.
        </li>
        <li>
          <strong>Methods generalized blind to untouched texts.</strong> Locked on 11 development
          works and run with zero tuning on 10 held-out works (8 traditions), moral-instruction
          embeddings scored <code>7 / 7</code> clean cross-tradition hits above threshold and grouped
          the Ten Commandments, Sermon on the Mount, Brynhild&apos;s counsels, and Zhuangzi into one
          4-tradition moral-law archetype.
        </li>
      </ol>
      <CorpusBalanceChart open={open} />
      <h2>Inside this report</h2>
      <div className="toc-cards">
        {REPORT_CHAPTERS.slice(1).map((ch) => (
          <article key={ch.slug} className="panel-card">
            <p className="eyebrow">Chapter {ch.num}</p>
            <h3>
              <button onClick={() => open("report/" + ch.slug)}>{ch.title}</button>
            </h3>
            <p className="muted">{ch.summary}</p>
          </article>
        ))}
      </div>
    </div>
  );
}

function SegmentationCallout({ open }: { open: Open }) {
  const spans = [
    ["1:1 – 2:17", "Creation & Garden of Eden"],
    ["2:18 – 4:16", "The Fall + Cain & Abel (exact end)"],
    ["4:17 – 5:32", "Genealogies (flagged as catalogue)"],
    ["6:1 – 8:15", "Noah's Flood (exact start & end)"],
    ["8:16 – 9:17", "Post-Flood Covenant"],
    ["9:18 – 10:32", "Table of Nations"],
    ["11:1 – 11:9", "Tower of Babel (exact first & last verse)"],
  ];
  return (
    <div className="callout-box">
      <p className="eyebrow">Blind segmentation check · Genesis 1–11</p>
      <p>
        With every chapter number and heading hidden, multiscale peak detection + lexical continuity
        carved{" "}
        <InlineLink to="edition/gen-jps" open={open}>
          JPS Genesis
        </InlineLink>{" "}
        into exact traditional boundaries and placed the top-level split right between Primeval
        History (<code>1:1–11:9</code>) and the Abraham Cycle (<code>11:10–24:1</code>):
      </p>
      <div className="chips">
        {spans.map(([ref, desc]) => (
          <span key={ref} className="chip">
            <strong>{ref}</strong> · {desc}
          </span>
        ))}
      </div>
      <p className="muted">
        Discontinuous resumption also reconnected interrupted narratives automatically — bridging
        Joseph&apos;s reveal across a 22-verse genealogy (<code>sim=0.685</code> vs. intervening{" "}
        <code>0.091</code>) and connecting Feeding the 5,000 with Feeding the 4,000 in{" "}
        <InlineLink to="edition/mark" open={open}>
          Mark
        </InlineLink>{" "}
        (<code>sim=0.526</code> vs. <code>0.054</code>). Inspect all 938 stories in{" "}
        <InlineLink to="stories" open={open}>
          Extracted stories
        </InlineLink>
        .
      </p>
    </div>
  );
}

export function CorpusChapter({ open }: { open: Open }) {
  return (
    <div className="report-prose">
      <p className="report-lead">
        Early experiments showed that most comparison failures were not model intelligence limits —
        they were source-text granularity mismatches, embedding anisotropy, and boilerplate hubs.
      </p>
      <h2>1. Cleaning a 58× unit-size spread</h2>
      <p>
        Across the 34 development editions, raw source units ranged from 7-word poetic lines in
        Gilgamesh and Greek Hesiod to 407-word raw book pages in the Mandaean Book of John.{" "}
        <code>analysis_units.py</code> applies generic normalization — merging fine lines into
        sentences, splitting long pages at paragraph/sentence boundaries, quarantining ALL-CAPS
        editorial headers and literal <code>&quot;Note.&quot;</code> units, and flagging OCR
        corruption in Jain Uttarādhyayana — without changing raw <code>silver.units</code> citations.
      </p>
      <GranularityChart />
      <h2>2. Fixing anisotropy &amp; hubness at zero cost</h2>
      <p>
        Raw Qwen3-Embedding-8B vectors are strongly anisotropic: random English pairs average{" "}
        <code>0.405</code> cosine and PC1 alone accounts for <code>41.2%</code> of variance. One
        boilerplate line in{" "}
        <InlineLink to="edition/popol" open={open}>
          Popol Vuh
        </InlineLink>{" "}
        (<em>&quot;Thus he spoke his word&quot;</em>) hijacked top-3 matches for 654 passages.
        Per-edition mean-centering plus Cross-Domain Similarity Local Scaling (CSLS) cut hubness
        skew 4× (<code>9.42 → 2.36</code>) and immediately exposed strong cross-language geometry
        across Biblical Hebrew, Koine Greek, Pāli, and Epic Greek.
      </p>
      <AncientLanguageLiftChart />
      <h2>3. Blind story extraction &amp; catalogue filtering</h2>
      <p>
        Single verses fragment narratives and match clichés; arbitrary fixed windows split episodes
        in half. Running multiscale context-discontinuity peaks plus rare-token lexical continuity
        over centered unit vectors recovers standalone episodes completely blind, while linguistic
        discourse profiling quarantines genealogies and king lists (<code>catalogue</code> mode) so
        formulaic lists stop polluting cross-tradition search.
      </p>
      <SegmentationCallout open={open} />
    </div>
  );
}

function ActorHygieneCard({ open }: { open: Open }) {
  return (
    <div className="columns callout-pair">
      <article className="panel-card">
        <p className="eyebrow">Before · Raw mention spans</p>
        <h3>Prose Edda (Babel)</h3>
        <ul className="report-list">
          <li><code>he who was foremost</code> · 16 mentions</li>
          <li><code>themselves</code> · 15 mentions</li>
          <li>
            <code>a tower with tile and stone, which they meant should reach to heaven, on the plain called Sennar</code>
          </li>
          <li><code>their pride</code> · 3 mentions (listed as an actor)</li>
          <li><code>the world</code>, <code>Babylon</code>, <code>God</code> mixed together</li>
        </ul>
      </article>
      <article className="panel-card">
        <p className="eyebrow">After · UD syntactic heads + entity typing</p>
        <h3>
          <InlineLink to="dossier/dev:A:01:gen-jps--prose-edda" open={open}>
            Clean agents vs. places &amp; objects
          </InlineLink>
        </h3>
        <p>
          <strong>Agents:</strong> <code>Zoroaster (16)</code>, <code>God (4)</code>,{" "}
          <code>Baal (2)</code>, <code>man (2)</code>
        </p>
        <p>
          <strong>Places &amp; objects:</strong> <code>world (5)</code>, <code>tower (5)</code>,{" "}
          <code>Babylon (3)</code>, <code>Sennar (2)</code>
        </p>
        <p className="muted">
          <strong>Dropped:</strong> pronouns (<code>themselves</code>) and abstract nouns (
          <code>their pride</code>).
        </p>
      </article>
    </div>
  );
}

export function MethodsChapter({ open }: { open: Open }) {
  return (
    <div className="report-prose">
      <p className="report-lead">
        Inspecting the first deployed reader revealed two structural weaknesses: noisy noun/actor
        extraction and weak 1-word surface collisions being justified instead of rejected. To test
        whether structured analysis should come before or alongside vectors, we benchmarked eight
        methods head-to-head on the exact same 273 development stories (11 traditions).
      </p>
      <h2>1. Fixing noun &amp; actor hygiene first</h2>
      <p>
        Collapsing relative clauses to Universal Dependencies syntactic heads and classifying
        resolved chains into <code>agent</code> vs. <code>place_or_object</code> vs. dropped{" "}
        <code>pronoun / abstract</code> immediately cleaned up character profiles:
      </p>
      <ActorHygieneCard open={open} />
      <h2>2. Eight methods compared head-to-head</h2>
      <p>
        We tested four zero-vector symbolic methods (<code>M3</code> Action/Causal Graph,{" "}
        <code>M4b</code> Normative/Moral Frames, <code>M5</code> Coref Role Structure-Mapping,{" "}
        <code>M6b</code> Concrete Multi-Object Motifs) against four vector methods (<code>M1</code>{" "}
        Raw Story Vectors, <code>M2</code> Per-Unit Ordered Smith-Waterman, <code>M7</code>{" "}
        Entity-Masked Vectors, and <code>M8</code> Moral-Instruction Qwen3-8B).
      </p>
      <MethodScorecardMatrix open={open} />
      <h2>3. Four decisive empirical lessons</h2>
      <ul className="report-list">
        <li>
          <strong>Vector and symbolic methods had <code>0 / 20</code> exact overlap.</strong> They
          capture genuinely different dimensions: <code>M8</code> surfaced implicit narrative morals
          like{" "}
          <InlineLink to="dossier/r2:moral_implicit:01:gen-jps--popol" open={open}>
            Joseph ↔ Hero Twins
          </InlineLink>{" "}
          (#1) and{" "}
          <InlineLink to="dossier/r2:moral_implicit:07:gen-jps--bundahishn" open={open}>
            Adam &amp; Eve ↔ Mashye &amp; Mashyane
          </InlineLink>{" "}
          (#4, up from #376 in raw vectors); <code>M4b</code> caught explicit ethical aphorisms{" "}
          <code>M8</code> missed; <code>M3</code> found{" "}
          <InlineLink to="dossier/r2:plot_action:10:popol--mark" open={open}>
            Popol Vuh&apos;s Hero Twins dance ↔ Mark 6 Salome&apos;s dance
          </InlineLink>{" "}
          with zero vectors.
        </li>
        <li>
          <strong>Entity masking (<code>M7</code>) backfired.</strong> Stripping proper names (
          <em>Jesus, Horus, Thoth</em>) left common physical nouns (<em>seven loaves, bread, corn</em>)
          louder, pushing the <em>Bread/Loaf</em> trap from #3 to <strong>#1 overall</strong>.{" "}
          <code>M7</code> was dropped.
        </li>
        <li>
          <strong>Requiring multi-object clusters (<code>M6b</code>, ≥3 distinct objects) killed every 1-word trap</strong>{" "}
          while surfacing genuine physical-setting parallels like{" "}
          <InlineLink to="dossier/r2:motif_concrete:09:gen-jps--gilgamesh" open={open}>
            Jacob&apos;s mountain camp ↔ Gilgamesh IV
          </InlineLink>{" "}
          (<em>bread, camp, mountain, sun</em>).
        </li>
        <li>
          <strong>Gentner role structure-mapping (<code>M5</code>) needs coreference and stays too sparse.</strong>{" "}
          Without coref it produced zero multi-event links; turning coref on revived statistical
          discrimination (passing Babel, Flood, Creation, and rejecting all 3 traps) but mapped
          chains stayed noisy single-mention pairs (<em>woman↔dog(1)</em>) at ~12s/story on CPU.
        </li>
      </ul>
    </div>
  );
}
