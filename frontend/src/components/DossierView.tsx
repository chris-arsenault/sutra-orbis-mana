import {
  type AlignedPassage,
  type Dossier,
  type DossierActor,
  type DossierSide,
  type MatchSynopsis,
  type Open,
  useResource,
} from "../data/api";
import { Resource, ViewHeader } from "./SharedUI";

function trackLabel(sublens: string, track: string) {
  if (sublens === "moral_implicit") return "Theme & moral · Implicit (M8)";
  if (sublens === "moral_explicit") return "Theme & moral · Explicit ethics (M4b)";
  if (sublens === "plot_ordered" || track.startsWith("A_")) return "Plot & action · Ordered sequence";
  if (sublens === "plot_action") return "Plot & action · Causal graph (M3)";
  if (sublens === "motif_concrete") return "Concrete motif · Multi-object (M6b)";
  return track;
}

function splitLabel(split: string) {
  if (split === "held_out") return "Held-out";
  if (split === "cross") return "Cross-split";
  return "Development";
}

function modeLabel(mode: string) {
  return mode.replace(/_/g, " ");
}

function EntityCard({
  eyebrow,
  title,
  emptyText,
  actors,
}: {
  eyebrow: string;
  title: string;
  emptyText: string;
  actors: DossierActor[];
}) {
  return (
    <article className="panel-card">
      <p className="eyebrow">{eyebrow}</p>
      <h3>{title}</h3>
      {!actors.length && <p className="muted">{emptyText}</p>}
      <ul className="actor-list">
        {actors.map((a) => (
          <li key={a.label}>
            <strong>{a.label}</strong>{" "}
            <span className="muted-inline">· {a.mentions} mentions</span>
            {a.epithets.length > 0 && <small>epithets: {a.epithets.join(", ")}</small>}
            {a.does.length > 0 && <small>does: {a.does.join(", ")}</small>}
            {a.undergoes.length > 0 && <small>undergoes: {a.undergoes.join(", ")}</small>}
            {a.states.length > 0 && <small>states: {a.states.join(", ")}</small>}
          </li>
        ))}
      </ul>
    </article>
  );
}

function ConceptBlock({
  title,
  items,
  shared,
}: {
  title: string;
  items: string[];
  shared: boolean;
}) {
  if (!items.length) return null;
  return (
    <div className="concept-group">
      <small>{title}</small>
      <div className="chips">
        {items.map((c) => (
          <span key={c} className={shared ? "chip chip-shared" : "chip"}>
            {c}
          </span>
        ))}
      </div>
    </div>
  );
}

function AlignedPairsTable({
  pairs,
  leftTitle,
  rightTitle,
  open,
}: {
  pairs: AlignedPassage[];
  leftTitle: string;
  rightTitle: string;
  open: Open;
}) {
  if (!pairs.length) return null;
  return (
    <section>
      <h2>Top aligned passage pairs</h2>
      <table className="history pair-table">
        <thead>
          <tr>
            <th>{leftTitle}</th>
            <th>{rightTitle}</th>
            <th>CSLS</th>
          </tr>
        </thead>
        <tbody>
          {pairs.map((p, idx) => (
            <tr key={`${p.left_ref}-${p.right_ref}-${idx}`}>
              <td>
                <button className="ref" onClick={() => p.left_unit_id && open(p.left_unit_id)}>
                  {p.left_ref}
                </button>
                {p.left_text}
              </td>
              <td>
                <button className="ref" onClick={() => p.right_unit_id && open(p.right_unit_id)}>
                  {p.right_ref}
                </button>
                {p.right_text}
              </td>
              <td>{p.score.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

function SpanColumn({ side, open }: { side: DossierSide; open: Open }) {
  return (
    <article className="text-column">
      <p className="eyebrow">
        {side.tradition} · {modeLabel(side.mode)}
      </p>
      <h3>{side.work_title}</h3>
      <small>{side.span}</small>
      <div className="reading">
        {side.units.map((u) => (
          <p key={u.id}>
            <button className="ref" onClick={() => u.source_unit_id && open(u.source_unit_id)}>
              {u.ref}
            </button>
            {u.text}
          </p>
        ))}
      </div>
      <div className="pager">
        <button
          className="primary"
          onClick={() => open("edition/" + side.edition_id, side.start_unit_id)}
        >
          Read in edition
        </button>
        {side.story_id && (
          <button onClick={() => open(side.story_id ?? "")}>Inspect extracted story</button>
        )}
      </div>
    </article>
  );
}

function DossierScoreStrip({ d }: { d: Dossier }) {
  const [mLeft, mRight] = d.comparison.discourse_modes;
  return (
    <div className="scores">
      <div>
        <small>Traditions</small>
        <strong>
          {d.left.tradition} ↔ {d.right.tradition}
        </strong>
      </div>
      <div>
        <small>{d.ratio !== null ? "Ratio vs shuffled null" : "CSLS score"}</small>
        <strong>{d.ratio !== null ? `${d.ratio.toFixed(2)}×` : d.score.toFixed(3)}</strong>
      </div>
      <div>
        <small>Discourse modes</small>
        <strong>
          {modeLabel(mLeft)} ↔ {modeLabel(mRight)}
        </strong>
      </div>
      <div>
        <small>Parsed words</small>
        <strong>
          {d.left.parsed_words} · {d.right.parsed_words}
        </strong>
      </div>
    </div>
  );
}

function DossierVocabulary({ d }: { d: Dossier }) {
  const cmp = d.comparison;
  return (
    <section>
      <h2>Shared & divergent vocabulary</h2>
      <ConceptBlock title="Shared concepts" items={cmp.shared_concepts} shared />
      <ConceptBlock title="Shared action verbs" items={cmp.shared_action_verbs} shared />
      <div className="columns">
        <div className="panel-card">
          <ConceptBlock
            title={`Distinctive in ${d.left.work_title}`}
            items={cmp.left_only_concepts}
            shared={false}
          />
          <ConceptBlock title="Left-only actions" items={cmp.left_only_verbs} shared={false} />
          <ConceptBlock title="Mechanisms" items={cmp.left_mechanisms} shared={false} />
        </div>
        <div className="panel-card">
          <ConceptBlock
            title={`Distinctive in ${d.right.work_title}`}
            items={cmp.right_only_concepts}
            shared={false}
          />
          <ConceptBlock title="Right-only actions" items={cmp.right_only_verbs} shared={false} />
          <ConceptBlock title="Mechanisms" items={cmp.right_mechanisms} shared={false} />
        </div>
      </div>
    </section>
  );
}

function DossierEntities({ d }: { d: Dossier }) {
  const cmp = d.comparison;
  const hasPlaces =
    (cmp.left_places_objects?.length ?? 0) > 0 || (cmp.right_places_objects?.length ?? 0) > 0;
  return (
    <>
      <section>
        <h2>Agents (actors)</h2>
        <div className="columns">
          <EntityCard
            eyebrow="Agents & actions"
            title={d.left.work_title}
            emptyText="No recurring agents extracted in this span."
            actors={cmp.left_actors}
          />
          <EntityCard
            eyebrow="Agents & actions"
            title={d.right.work_title}
            emptyText="No recurring agents extracted in this span."
            actors={cmp.right_actors}
          />
        </div>
      </section>
      {hasPlaces && (
        <section>
          <h2>Places &amp; objects</h2>
          <div className="columns">
            <EntityCard
              eyebrow="Physical setting & objects"
              title={d.left.work_title}
              emptyText="No recurring places or objects extracted."
              actors={cmp.left_places_objects}
            />
            <EntityCard
              eyebrow="Physical setting & objects"
              title={d.right.work_title}
              emptyText="No recurring places or objects extracted."
              actors={cmp.right_places_objects}
            />
          </div>
        </section>
      )}
    </>
  );
}

function MatchSynopsisPanel({ synopsis }: { synopsis: MatchSynopsis | null }) {
  if (!synopsis) return null;
  return (
    <section className="callout-box synopsis-panel" aria-label="Match synopsis">
      <div className="badge-row">
        <span
          className="badge badge-display"
          title="Post-processing reading aid generated after analysis; never used in scoring, edges, or clustering."
        >
          Display-only synopsis
        </span>
        <span className="muted-inline">
          Post-analysis explanation ({synopsis.generated_by}) · not used in scoring
        </span>
      </div>
      <h2>{synopsis.headline}</h2>
      <p className="synopsis-summary">{synopsis.summary}</p>
      <div className="synopsis-grid">
        <div>
          <small>Why this lens matched them</small>
          <p>{synopsis.why_matched}</p>
        </div>
        <div>
          <small>Where they diverge</small>
          <p>{synopsis.key_difference}</p>
        </div>
      </div>
    </section>
  );
}

function DossierBody({ d, open }: { d: Dossier; open: Open }) {
  const cmp = d.comparison;
  return (
    <>
      <p className="pager">
        <button onClick={() => open("discoveries")}>← All discoveries</button>
      </p>
      <ViewHeader
        title={`${d.left.work_title} ↔ ${d.right.work_title}`}
        detail={`${splitLabel(d.split)} · ${trackLabel(d.sublens, d.track)}`}
      />
      {d.evidence.length > 0 && (
        <div className="chips">
          {d.evidence.map((ev) => (
            <span key={ev} className="chip chip-shared">
              {ev}
            </span>
          ))}
        </div>
      )}
      <DossierScoreStrip d={d} />
      <MatchSynopsisPanel synopsis={d.synopsis} />
      <DossierVocabulary d={d} />
      <DossierEntities d={d} />
      <AlignedPairsTable
        pairs={d.aligned_pairs}
        leftTitle={d.left.work_title}
        rightTitle={d.right.work_title}
        open={open}
      />
      <section>
        <h2>Matched passages side by side</h2>
        <div className="columns">
          <SpanColumn side={d.left} open={open} />
          <SpanColumn side={d.right} open={open} />
        </div>
      </section>
      <details>
        <summary>States & method details</summary>
        <p>
          Score: {d.score.toFixed(3)}
          {d.null_mean !== null && ` · Shuffled null mean: ${d.null_mean.toFixed(3)}`}
          {d.null_max !== null && ` · Shuffled null max: ${d.null_max.toFixed(3)}`}
        </p>
        <p>
          {d.left.work_title} states: {cmp.left_states.join(", ") || "—"}
        </p>
        <p>
          {d.right.work_title} states: {cmp.right_states.join(", ") || "—"}
        </p>
      </details>
    </>
  );
}

export function DossierView({ id, open }: { id: string; open: Open }) {
  const query = useResource<Dossier>("/dossier", { id });
  return <Resource query={query}>{(d) => <DossierBody d={d} open={open} />}</Resource>;
}
