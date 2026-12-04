import { useState } from "react";
import {
  type CitedEvent,
  type Difference,
  type EventComparison,
  type EventItem,
  type Open,
  type Relation,
  useResource,
} from "../data/api";
import { Resource } from "./SharedUI";

type Labels = Record<string, string | null>;

function name(labels: Labels, chain: number | null | undefined) {
  if (chain === null || chain === undefined) return "—";
  return labels[String(chain)] ?? `participant ${chain}`;
}

function Cite({ events, open }: { events: CitedEvent[]; open: Open }) {
  return (
    <>
      {events.map((e) => (
        <button key={`${e.unit}/${e.event}`} className="ref" onClick={() => open(e.unit)} title={e.unit}>
          {e.text}
        </button>
      ))}
    </>
  );
}

/** One line per extracted event: arguments in dependency-role order around the predicate. */
function eventLine(e: EventItem) {
  const arg = (role: string) => e.args.filter((a) => a.role === role).map((a) => a.label ?? a.text);
  const rest = e.args
    .filter((a) => !["subj", "obj", "iobj"].includes(a.role))
    .map((a) => `${a.role} ${a.label ?? a.text}`);
  const negated = e.features.polarity === "negative" ? "not " : "";
  const modal = e.features.modal.length ? e.features.modal.join(" ") + " " : "";
  return [arg("subj").join(", "), `${modal}${negated}${e.lemma}`, arg("iobj").join(", "), arg("obj").join(", "), ...rest]
    .filter(Boolean)
    .join(" · ");
}

/** Events whose predicate lies in a unit, from its own edition's parse or the aligned
 * translation's. */
export function Events({ unit, open }: { unit: string; open: Open }) {
  const query = useResource<EventItem[]>("/events", { unit });
  return (
    <Resource query={query}>
      {(items) =>
        items.length ? (
          <>
            <h3>Events · {items.length}</h3>
            <p className="muted">
              Predicates and their arguments read from a dependency parse; participant names come from
              entity and coreference chains.
            </p>
            <ul className="edges">
              {items.map((e) => (
                <li key={`${e.edition_id}/${e.id}`}>
                  <span className="eyebrow">
                    {e.features.tense ?? "untensed"}
                    {e.features.mood ? ` · ${e.features.mood}` : ""}
                    {e.features.lead ? ` · opens with “${e.features.lead}”` : ""}
                    {e.via ? ` · through the aligned ${e.via} passage` : ""}
                    {e.layer === "translation" ? " · read from the machine translation" : ""}
                  </span>
                  {eventLine(e)}
                  {e.via && (
                    <small>
                      {" "}
                      · <button onClick={() => open(e.unit)}>{e.unit}</button>
                    </small>
                  )}
                </li>
              ))}
            </ul>
          </>
        ) : null
      }
    </Resource>
  );
}

function modality([mood, modal]: [string | null, string[]]) {
  return [mood ?? "indicative", ...modal].join(" ");
}

function describe(d: Difference, left: Labels, right: Labels) {
  switch (d.kind) {
    case "polarity":
      return `${d.values[0]} on the left, ${d.values[1]} on the right`;
    case "modality":
      return `${modality(d.values[0])} on the left, ${modality(d.values[1])} on the right`;
    case "reversal":
      return `mapped participants exchange roles: ${d.roles.map(([a, b]) => `${a} → ${b}`).join(", ")}`;
    case "substitution":
      return `${d.role}: ${name(left, d.chains[0])} / ${name(right, d.chains[1])}, where the mapping pairs ${name(
        left,
        d.chains[0],
      )} with ${name(right, d.mapped_to[0])}`;
    case "unmatched argument":
      return `${d.role} ${name(d.side === "left" ? left : right, d.chain)} only on the ${d.side}`;
    case "omission":
      return `told only on the ${d.side}`;
    case "continuation":
      return "after the last aligned event";
  }
}

/** The aligned events, the participant mapping and the structural differences of a comparison. */
function Comparison({ c, open }: { c: EventComparison; open: Open }) {
  const [left, right] = c.labels;
  return (
    <>
      <p>
        {c.pairs.length} aligned events · per event {c.normalized.toFixed(3)} · coverage{" "}
        {c.coverage[0].toFixed(2)} / {c.coverage[1].toFixed(2)} · {c.preserved_links} clause links preserved
        {c.converged ? "" : ` · mapping still changing after ${c.iterations} passes`}
        {c.via[0] || c.via[1] ? ` · events read through ${[c.via[0], c.via[1]].filter(Boolean).join(" and ")}` : ""}
      </p>
      {c.mapping.length > 0 && (
        <ul className="edges">
          {c.mapping.map(([l, r, support]) => (
            <li key={`${l}~${r}`}>
              <span className="eyebrow">participant mapping · {support} shared roles</span>
              {name(left, l)} ↔ {name(right, r)}
            </li>
          ))}
        </ul>
      )}
      <ul className="edges">
        {c.differences.map((d, i) => (
          <li key={i}>
            <span className="eyebrow">{d.kind}</span>
            {describe(d, left, right)} <Cite events={d.left} open={open} />
            {d.left.length > 0 && d.right.length > 0 ? " · " : " "}
            <Cite events={d.right} open={open} />
          </li>
        ))}
      </ul>
      <details>
        <summary>Aligned events · {c.aligned.length}</summary>
        <ul className="edges">
          {c.aligned.map((a, i) => (
            <li key={i}>
              <span className="eyebrow">{a.score.toFixed(3)}</span>
              <Cite events={[a.left]} open={open} /> ↔ <Cite events={[a.right]} open={open} />
            </li>
          ))}
        </ul>
      </details>
    </>
  );
}

/** Where the events on the two sides of an alignment differ in structure. */
export function ContrastView({ contrast, open }: { contrast: EventComparison; open: Open }) {
  return (
    <details open>
      <summary>Event contrast · {contrast.differences.length} differences</summary>
      <Comparison c={contrast} open={open} />
    </details>
  );
}

/** Compositions in other editions whose event sequences align with this one. */
export function RelationsView({ relations, open }: { relations: Relation[]; open: Open }) {
  const [shown, setShown] = useState<string>("");
  if (!relations.length) return null;
  return (
    <>
      <h3>Aligned event sequences · {relations.length}</h3>
      <ul className="edges">
        {relations.map((r) => (
          <li key={r.other}>
            <span className="eyebrow">
              {r.discovery ? "Passed false-discovery control" : "Did not pass false-discovery control"} · p{" "}
              {r.p === null ? "—" : r.p.toPrecision(3)} · {r.pairs.length} aligned events · {r.mapping.length}{" "}
              participants mapped
            </span>
            <button onClick={() => open(r.other)}>Open the other span</button>
            <button aria-pressed={shown === r.other} onClick={() => setShown(shown === r.other ? "" : r.other)}>
              {shown === r.other ? "Hide comparison" : "Show comparison"}
            </button>
            {shown === r.other && <Comparison c={r} open={open} />}
          </li>
        ))}
      </ul>
    </>
  );
}
