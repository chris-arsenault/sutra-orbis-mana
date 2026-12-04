import { useState } from "react";
import {
  type AlignmentDetail,
  type CompositionDetail,
  type CompositionSummary,
  type Open,
  type Parallel,
  type Participant,
  useResource,
} from "../data/api";
import { AccountView, ContrastView, RelationsView } from "./Readings";
import { Resource } from "./SharedUI";

function fixed(v: number | null | undefined, digits = 3) {
  return v === null || v === undefined ? "—" : v.toFixed(digits);
}

function Summary({ c, open }: { c: CompositionSummary; open: Open }) {
  return (
    <li>
      <span className="eyebrow">
        {c.scale ?? "composition"} · {c.size} units{c.discontinuous ? " · discontinuous" : ""}
      </span>
      <button onClick={() => open(c.key)}>
        {c.first_ref} – {c.last_ref}
      </button>
      <small>{c.origins.join(", ")}</small>
    </li>
  );
}

/** Participants (entity and coreference chains) mentioned in a unit, read from its own edition
 * or, for an original, from the aligned translation units. */
function Participants({ unit, open }: { unit: string; open: Open }) {
  const query = useResource<Participant[]>("/participants", { unit });
  return (
    <Resource query={query}>
      {(items) =>
        items.length ? (
          <>
            <h3>Participants</h3>
            <ul className="edges">
              {items.map((p) => (
                <li key={p.edition_id + p.id + p.unit}>
                  <span className="eyebrow">
                    {p.type ?? "participant"} · {p.mentions} mentions in {p.units} passages
                    {p.via ? ` · through the aligned ${p.via} passage` : ""}
                    {p.layer === "translation" ? " · read from the machine translation" : ""}
                  </span>
                  <strong>{p.label}</strong>
                  <small>
                    here: {p.here}
                    {p.via && (
                      <>
                        {" "}
                        · <button onClick={() => open(p.unit)}>{p.unit}</button>
                      </>
                    )}
                  </small>
                </li>
              ))}
            </ul>
          </>
        ) : null
      }
    </Resource>
  );
}

/** Computed compositions that include a unit, smallest first. */
export function Containing({ unit, open }: { unit: string; open: Open }) {
  const query = useResource<CompositionSummary[]>("/compositions", { unit });
  return (
    <section>
      <h2>Computed compositions</h2>
      <p className="muted">
        Spans found from the text itself by boundary detection, hierarchical merging, resumption,
        participant threads, alignment with another edition, or carried over from an aligned
        translation. Each lists the methods that produced it.
      </p>
      <Participants unit={unit} open={open} />
      <Resource query={query}>
        {(items) =>
          items.length ? (
            <ul className="edges">
              {items.map((c) => (
                <Summary key={c.key} c={c} open={open} />
              ))}
            </ul>
          ) : (
            <p className="empty-state">No computed composition includes this passage yet.</p>
          )
        }
      </Resource>
    </section>
  );
}

function AlignmentScores({ a }: { a: AlignmentDetail }) {
  return (
    <div className="scores">
      <div>
        <small>raw</small>
        <strong>{fixed(a.raw)}</strong>
      </div>
      <div>
        <small>per pair</small>
        <strong>{fixed(a.normalized)}</strong>
      </div>
      <div>
        <small>coverage left · right</small>
        <strong>
          {fixed(a.coverage[0], 2)} · {fixed(a.coverage[1], 2)}
        </strong>
      </div>
      <div>
        <small>empirical p</small>
        <strong>{fixed(a.evidence.p as number | null)}</strong>
      </div>
    </div>
  );
}

function AlignmentGaps({ a, open }: { a: AlignmentDetail; open: Open }) {
  const gaps = (a.evidence.gaps as { side: string; units: string[] }[] | undefined) ?? [];
  if (!gaps.length) return null;
  return (
    <details>
      <summary>Unaligned units inside the alignment · {gaps.length} gaps</summary>
      {gaps.map((g, i) => (
        <p key={i}>
          {g.side}:{" "}
          {g.units.map((u) => (
            <button key={u} className="ref" onClick={() => open(u)}>
              {u}
            </button>
          ))}
        </p>
      ))}
    </details>
  );
}

function Alignment({ p, open }: { p: Parallel; open: Open }) {
  const query = useResource<AlignmentDetail>("/alignment", {
    run: String(p.run),
    alignment: String(p.alignment),
  });
  return (
    <Resource query={query}>
      {(a) => (
        <>
          <AlignmentScores a={a} />
          {a.contrast && <ContrastView contrast={a.contrast} open={open} />}
          <table className="history">
            <thead>
              <tr>
                <th>{a.left_edition}</th>
                <th>{a.right_edition}</th>
                <th>cosine</th>
              </tr>
            </thead>
            <tbody>
              {a.pairs.map((pair) => (
                <tr key={pair.pos}>
                  <td>
                    <button className="ref" onClick={() => open(pair.left_id)}>
                      {pair.left_ref}
                    </button>{" "}
                    {pair.left_text}
                  </td>
                  <td>
                    <button className="ref" onClick={() => open(pair.right_id)}>
                      {pair.right_ref}
                    </button>{" "}
                    {pair.right_text}
                  </td>
                  <td>{fixed(pair.score)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <AlignmentGaps a={a} open={open} />
          <details>
            <summary>Calibration evidence</summary>
            <code>{JSON.stringify(a.evidence)}</code>
          </details>
        </>
      )}
    </Resource>
  );
}

/** A computed composition: how it was found, where it sits, and what it aligns with. */
interface ThreadEvidence {
  labels: string[];
  runs: number;
}
interface PortEvidence {
  from: string;
  translation: string;
  coverage: number;
  filled_count: number;
  unmapped_count: number;
  inversions: number;
}

/** Which participants a thread follows, and which translation composition a ported span came from. */
function Provenance({ c, open }: { c: CompositionDetail; open: Open }) {
  const thread = c.evidence.thread as ThreadEvidence | undefined;
  const ported = c.evidence.port as PortEvidence | undefined;
  return (
    <>
      <p>
        {c.origins.join(", ")} · {c.scale ?? "composition"} · {c.size} units · {c.stage?.stage} run{" "}
        {c.run}
      </p>
      {thread && (
        <p>
          Follows {thread.labels.join(", ")} through {thread.runs} stretches of the text.
        </p>
      )}
      {ported && (
        <p>
          Carried over from <button onClick={() => open(ported.from)}>a composition</button> of{" "}
          {ported.translation} through the shared references · {fixed(ported.coverage, 2)} of its
          passages aligned · {ported.filled_count} unaligned passages filled in ·{" "}
          {ported.unmapped_count} without a counterpart · {ported.inversions} order inversions
        </p>
      )}
    </>
  );
}

export function CompositionPanel({ c, open }: { c: CompositionDetail; open: Open }) {
  const [shown, setShown] = useState<string>("");
  return (
    <section>
      <h2>How this span was computed</h2>
      <Provenance c={c} open={open} />
      {c.account && <AccountView account={c.account} open={open} />}
      {c.gaps.length > 0 && (
        <details open>
          <summary>Omitted text · {c.gaps.length} gaps</summary>
          {c.gaps.map((g) => (
            <p key={g.after}>
              {g.omitted} units between <button onClick={() => open(g.after)}>{g.after}</button> and{" "}
              <button onClick={() => open(g.before)}>{g.before}</button>{" "}
              <code>{JSON.stringify(g.evidence)}</code>
            </p>
          ))}
        </details>
      )}
      {(c.parents.length > 0 || c.children.length > 0) && (
        <details open>
          <summary>
            Hierarchy · {c.parents.length} containing · {c.children.length} contained
          </summary>
          <ul className="edges">
            {c.parents.map((k) => (
              <li key={k}>
                <span className="eyebrow">Contained in</span>
                <button onClick={() => open(k)}>{k}</button>
              </li>
            ))}
            {c.children.map((k) => (
              <li key={k}>
                <span className="eyebrow">Contains</span>
                <button onClick={() => open(k)}>{k}</button>
              </li>
            ))}
          </ul>
        </details>
      )}
      <h3>Computed parallels · {c.parallels.length}</h3>
      {!c.parallels.length && <p className="empty-state">No alignment with another edition.</p>}
      <ul className="edges">
        {c.parallels.map((p) => {
          const id = `${p.run}/${p.alignment}`;
          return (
            <li key={id}>
              <span className="eyebrow">
                {p.discovery
                  ? "Passed false-discovery control"
                  : "Did not pass false-discovery control"}{" "}
                · {p.other_edition}
              </span>
              <button onClick={() => open(p.other)}>Open the other side</button>
              <small>
                per pair {fixed(p.normalized)} · coverage {fixed(p.coverage[0], 2)} /{" "}
                {fixed(p.coverage[1], 2)} · p {fixed(p.p)}
              </small>
              <button aria-pressed={shown === id} onClick={() => setShown(shown === id ? "" : id)}>
                {shown === id ? "Hide alignment" : "Show alignment"}
              </button>
              {shown === id && <Alignment p={p} open={open} />}
            </li>
          );
        })}
      </ul>
      <RelationsView relations={c.relations} open={open} />
      <details>
        <summary>Method evidence</summary>
        <code>{JSON.stringify(c.evidence)}</code>
      </details>
    </section>
  );
}
