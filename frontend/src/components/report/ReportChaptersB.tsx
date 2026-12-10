import {
  type ArchetypesResponse,
  type Open,
  type TraditionMapResponse,
  useResource,
} from "../../data/api";
import { Resource } from "../SharedUI";
import { ArchetypeAtlasMatrix, TraditionAffinityHeatmap } from "./ReportLiveCharts";

function InlineLink({ to, open, children }: { to: string; open: Open; children: string }) {
  return (
    <button className="report-link" onClick={() => open(to)}>
      {children}
    </button>
  );
}

function TradLink({ tradition, open }: { tradition: string; open: Open }) {
  return (
    <button className="report-link" onClick={() => open("archetypes", tradition)}>
      {tradition}
    </button>
  );
}

function ArchetypeHighlights({ open }: { open: Open }) {
  return (
    <div className="highlight-grid">
      <article className="panel-card">
        <p className="eyebrow">6 traditions · Moral NMF</p>
        <h3>Grief, Mortality &amp; Equanimity</h3>
        <p>
          Connects Demeter&apos;s bereavement in Greece and Gilgamesh&apos;s grief for Enkidu with
          Krishna&apos;s counsel against grief (Gītā 2), Zhuangzi singing at his wife&apos;s death,
          the Hero Twins defeating Death (Popol Vuh), and the Buddha&apos;s serene passing (DN 16) —
          one shared human crisis met with sharply contrasting cultural answers.
        </p>
        <p>
          <InlineLink to="archetypes" open={open}>
            Inspect all 6 passages in Archetypes →
          </InlineLink>
        </p>
      </article>
      <article className="panel-card">
        <p className="eyebrow">4 traditions · Moral NMF</p>
        <h3>Rebellion Against Oppressive Rule</h3>
        <p>
          Links{" "}
          <InlineLink to="dossier/r2:moral_implicit:02:jps-exodus--ebl-1-I-en" open={open}>
            Exodus 5 (Moses confronting Pharaoh over brickmaking) ↔ Atrahasis I (Igigi gods
            rebelling against Enlil&apos;s labor)
          </InlineLink>{" "}
          with Hesiod&apos;s Titanomachy (younger gods overthrowing Cronos) and the Mandaean Book of
          John.
        </p>
      </article>
      <article className="panel-card">
        <p className="eyebrow">Blind Held-Out Proof · 4 traditions</p>
        <h3>Moral Law &amp; Ethical Restraint</h3>
        <p>
          On completely untouched held-out works (zero parameter tuning), Exodus 20 (Ten
          Commandments), Matthew 5 (Sermon on the Mount), Brynhild&apos;s counsels in the Poetic
          Edda, and Zhuangzi&apos;s discipline of virtue converged in one archetype — even with
          Judaism ↔ Christianity edges forbidden. Pairwise Moral M8 also surfaced{" "}
          <InlineLink to="dossier/r2:moral_implicit:17:matt--analects-legge" open={open}>
            Matthew 7&apos;s Golden Rule ↔ Analects XV&apos;s Silver Rule
          </InlineLink>
          .
        </p>
      </article>
      <article className="panel-card">
        <p className="eyebrow">Zero-vector symbolic · 3–5 traditions</p>
        <h3>Physical &amp; Ritual Motifs</h3>
        <p>
          Strict 2-core motif graphs (requiring ≥3 shared concrete objects) linked{" "}
          <em>Nihon Shoki</em>&apos;s 500-branched Sakaki tree at Amaterasu&apos;s rock-cave door
          with Zhuangzi&apos;s sacred oak and Valhalla&apos;s doors (<em>tree, branch, door</em>),
          plus a 5-tradition cosmic light cluster (<em>sun, moon, gold, silver</em>) and{" "}
          <InlineLink to="dossier/r2:moral_implicit:09:popol--q-pick" open={open}>
            Popol Vuh&apos;s false sun Seven Macaw ↔ Qur&apos;an 16
          </InlineLink>
          .
        </p>
      </article>
    </div>
  );
}

export function ArchetypesChapter({ open }: { open: Open }) {
  const query = useResource<ArchetypesResponse>("/archetypes");
  return (
    <div className="report-prose">
      <p className="report-lead">
        Pairwise matches are useful starting points, but isolated pairs remain vulnerable to
        coincidence. Requiring dense cross-tradition agreement across 3 to 6 independent traditions
        eliminated 100% of our tested pairwise traps and surfaced recurring structural building
        blocks across the corpus.
      </p>
      <h2>1. Why tradition balancing mattered at scale</h2>
      <p>
        When we scaled from 273 development stories to all 843 non-catalogue stories across 16
        traditions, unweighted Symmetric NMF yielded only 5 four-tradition clusters: large books
        (Qur&apos;an at 141 stories, Nihon Shoki at 94, Zhuangzi at 84) absorbed most components
        while smaller canons (Dao De Jing at 8, Hesiod at 8, Gītā at 12) were starved. Scaling
        cross-tradition edge weights by <code>mean_count / √(n_i · n_j)</code> immediately unlocked{" "}
        <strong>11 four-to-six-tradition moral archetypes covering 14 of 16 traditions</strong>,
        complemented by 8 symbolic 2-core clusters in Explicit Ethics and Concrete Motifs.
      </p>
      <Resource query={query}>
        {(data) => (
          <ArchetypeAtlasMatrix items={data.items} traditions={data.traditions} open={open} />
        )}
      </Resource>
      <h2>2. Standout cross-tradition findings</h2>
      <ArchetypeHighlights open={open} />
      <p className="muted">
        Also inspect new cross-corpus pairwise bridges discovered once all 27 works merged:{" "}
        <InlineLink to="dossier/r2:moral_implicit:05:gilgamesh--poetic-edda" open={open}>
          Gilgamesh III (Ninsun&apos;s prayer) ↔ Poetic Edda (Groa&apos;s Spell)
        </InlineLink>{" "}
        and{" "}
        <InlineLink to="dossier/r2:moral_implicit:03:gen-jps--hymn-2" open={open}>
          Genesis 46–47 (Jacob welcomed in Goshen) ↔ Hymn to Demeter (Demeter welcomed by Celeus)
        </InlineLink>
        .
      </p>
    </div>
  );
}

export function TraditionsChapter({ open }: { open: Open }) {
  const query = useResource<TraditionMapResponse>("/traditions-map");
  return (
    <div className="report-prose">
      <p className="report-lead">
        A single &quot;tradition similarity tree&quot; hides more than it reveals. Profiling each of
        the 16 traditions by its participation in computed multi-tradition archetypes shows that
        traditions regroup sharply depending on which analytical lens you choose.
      </p>
      <Resource query={query}>
        {(data) => (
          <>
            <TraditionAffinityHeatmap data={data} />
            <h2>What the cross-lens divergences show</h2>
            <ul className="report-list">
              <li>
                <strong>Theme &amp; Moral vs. Explicit Ethics:</strong>{" "}
                <TradLink tradition="Buddhism" open={open} /> and{" "}
                <TradLink tradition="Taoism" open={open} /> align closely on implicit moral
                archetypes (grief/equanimity, non-attachment, accountability), while{" "}
                <TradLink tradition="Christianity" open={open} /> and{" "}
                <TradLink tradition="Confucianism" open={open} /> converge tightly on explicit
                ethical framing (guilt, integrity, reciprocity — see{" "}
                <InlineLink to="dossier/r2:moral_implicit:17:matt--analects-legge" open={open}>
                  Matthew 7 ↔ Analects XV
                </InlineLink>
                ) despite having very different narrative structures.
              </li>
              <li>
                <strong>Concrete Motifs cut across geography:</strong>{" "}
                <TradLink tradition="Mesoamerican" open={open} />,{" "}
                <TradLink tradition="Norse" open={open} />,{" "}
                <TradLink tradition="Zoroastrianism" open={open} />, and{" "}
                <TradLink tradition="Islam" open={open} /> share dense physical-cosmology motifs
                (sun, moon, gold, silver, storm, mountain) even where their explicit ethical
                vocabularies diverge.
              </li>
              <li>
                <strong>Why archetype-profile affinity beats raw pair averages:</strong> In earlier
                experiments, a single high-scoring outlier pair distorted tradition-level averages.
                Computing cosine similarity over multi-tradition archetype participation makes the{" "}
                <InlineLink to="traditions" open={open}>
                  live Tradition map
                </InlineLink>{" "}
                far more stable against single-passage noise.
              </li>
            </ul>
          </>
        )}
      </Resource>
    </div>
  );
}

function DirectionsGrid() {
  const dirs = [
    {
      tag: "Direction A · Corpus breadth",
      title: "Close single-work bottlenecks & add missing traditions",
      body: "16 of 18 roster traditions are loaded, and Hinduism, Jainism, Confucianism, Shinto, and Mandaeism currently rely on one work each. Adding representative second works (e.g., Upanishads, Psalms, Mencius, Kojiki) plus the two missing traditions will test whether the 11 core archetypes hold and expand to 8–12 traditions each.",
    },
    {
      tag: "Direction B · Deep contrastive analysis",
      title: "Compute how traditions diverge inside each archetype",
      body: "Right now we surface which 6 traditions share Mortality & Grief. Next: automatically extract structured contrast tables inside each archetype — e.g., divine command vs. impersonal karma vs. natural transformation vs. heroic defiance — using our clean agent, normative, and causal frames.",
    },
    {
      tag: "Direction C · Cross-lingual & translation control",
      title: "Test Moral-Instruction M8 directly on originals",
      body: "We verified in R1 that centered Qwen3-8B bridges Biblical Hebrew, Koine Greek, Pāli, and Epic Greek directly. Testing M8 on originals (plus modernized English controls) will measure how much Victorian translation vocabulary (e.g., Müller, Arnold, Mills) biases ethical frames.",
    },
    {
      tag: "Direction D · Production pipeline",
      title: "Promote lenses.py to scheduled Databricks jobs",
      body: "Move the R2 3-lens and archetype build from local cached scripts into versioned Databricks jobs with MLflow lineage, storing archetypes and tradition maps directly in Unity Catalog gold tables so the reader updates automatically when new editions land.",
    },
  ];
  return (
    <div className="highlight-grid">
      {dirs.map((d) => (
        <article key={d.tag} className="panel-card">
          <p className="eyebrow">{d.tag}</p>
          <h3>{d.title}</h3>
          <p>{d.body}</p>
        </article>
      ))}
    </div>
  );
}

export function LimitsNextChapter({ open }: { open: Open }) {
  return (
    <div className="report-prose">
      <p className="report-lead">
        Strong exploratory tools should be explicit about where they stop working. Below are the
        known limits of the current R2 pipeline and four concrete directions for what we can build
        next.
      </p>
      <h2>Honest limits &amp; caveats</h2>
      <ul className="report-list">
        <li>
          <strong>Translation era &amp; style bias:</strong> Some editions use 19th-century
          translations (<em>Dhammapada</em>, <em>Bhagavad Gītā</em>, <em>Yasna</em>,{" "}
          <em>Uttarādhyayana</em>) while others use modern translations (<em>Popol Vuh</em>,{" "}
          <em>Gilgamesh</em>, <em>DN 16</em>). Symbolic keyword lenses (<code>M4b</code>) are more
          sensitive to archaic English phrasing than instruction-steered embeddings (<code>M8</code>).
        </li>
        <li>
          <strong>Sparse symbolic recall:</strong> Adding a single-verb cap cleanly stopped noisy
          matches in <code>M3</code> (Action/Causal) and <code>M4b</code> (Explicit Ethics), but
          made both conservative (11 <code>M3</code> hits and 2 <code>M4b</code> 2-cores across 843
          stories). High precision came at the cost of recall.
        </li>
        <li>
          <strong>Corpus coverage &amp; rights:</strong> Only 16 of 18 planned traditions are inside
          the initial 53-edition slice, and four editions (<code>popol</code>, <code>sumer</code>,{" "}
          <code>yasna</code>, <code>bundahishn</code>) carry personal/scholarly-use rights notices
          that need review before broad public promotion.
        </li>
        <li>
          <strong>Analytical purity vs. display labels:</strong> Zero chat-model outputs ever enter
          feature extraction, similarity scoring, clustering, or tradition maps. The human-readable
          archetype titles in{" "}
          <InlineLink to="archetypes" open={open}>
            Archetypes
          </InlineLink>{" "}
          are strictly post-processing UI labels badged as <em>Display label</em> alongside the raw
          computed signatures.
        </li>
      </ul>
      <h2>Recommended next research directions</h2>
      <DirectionsGrid />
    </div>
  );
}
