import { type Comparison, type Open, type Selection, useResource } from "../data/api";
import { PassageText, Resource, Source } from "./SharedUI";

function citation(s: Selection) {
  const ranges: { first: string; last: string }[] = [];
  s.units.forEach((unit, i) => {
    if (i === 0 || s.units[i - 1].pos + 1 !== unit.pos)
      ranges.push({ first: unit.ref, last: unit.ref });
    else ranges[ranges.length - 1].last = unit.ref;
  });
  return ranges.map((r) => (r.first === r.last ? r.first : r.first + " – " + r.last)).join(", ");
}

export function TextColumn({ s, open }: { s: Selection; open: Open }) {
  return (
    <article className="text-column">
      <p className="eyebrow">
        {s.edition.tradition} · {s.edition.language}
      </p>
      <h3>{s.edition.work}</h3>
      <small>
        {s.edition.edition} · {citation(s)}
      </small>
      {s.span && <p className="annotation">{s.span.note}</p>}
      <div className="reading">
        {s.units.map((u) => (
          <p key={u.id}>
            <button className="ref" onClick={() => open(u.id)}>
              {u.ref}
            </button>{" "}
            <PassageText unit={u} />
          </p>
        ))}
      </div>
      <Source s={s} />
    </article>
  );
}
export function ComparePanel({
  id,
  end,
  other,
  open,
}: {
  id: string;
  end: string;
  other: string;
  open: Open;
}) {
  const query = useResource<Comparison>("/compare", { id, end, other });
  return (
    <Resource query={query}>
      {(data) => (
        <section>
          <h2>Side-by-side comparison</h2>
          <div className="columns">
            <TextColumn s={data.left} open={open} />
            <TextColumn s={data.right} open={open} />
          </div>
          {Object.keys(data.scores).length === 0 ? (
            <p>
              Semantic scoring needs both sides in the semantic index. The edition references remain
              available for comparison.
            </p>
          ) : (
            <Scores data={data} open={open} />
          )}
        </section>
      )}
    </Resource>
  );
}
function Scores({ data, open }: { data: Comparison; open: Open }) {
  return (
    <>
      <h3>Representation scores</h3>
      <div className="scores">
        {Object.entries(data.scores).map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <strong>{v?.toFixed(3) ?? "Unavailable"}</strong>
          </div>
        ))}
      </div>
      <p className="muted">
        Pooled compares mean unit vectors. Whole embeds the complete input. Multi averages each
        side’s best unit matches. Ordered rewards one-to-one matches in sequence. Sequence coverage
        also permits several units to align to one source unit.
      </p>
      <details open>
        <summary>Ordered evidence · {data.pairs.length} pairs</summary>
        <div className="evidence">
          {data.pairs.map((p) => (
            <div key={p.left}>
              <button onClick={() => open(p.left)}>{p.left}</button>
              <span>↔</span>
              <button onClick={() => open(p.right)}>{p.right}</button>
              <b>{p.score.toFixed(3)}</b>
            </div>
          ))}
        </div>
      </details>
      <details>
        <summary>Unpaired source units</summary>
        <Unpaired data={data} open={open} />
      </details>
      <details>
        <summary>Embedding model and input method</summary>
        <code>{data.space}</code>
      </details>
      <History data={data} open={open} />
    </>
  );
}
function score(v: number | null | undefined) {
  return v === null || v === undefined ? "—" : v.toFixed(3);
}
function History({ data, open }: { data: Comparison; open: Open }) {
  const methods = Object.keys(data.scores);
  const changes = data.changes;
  return (
    <details open={changes !== null}>
      <summary>
        Saved as run {data.run.run} · {data.run.date}
        {data.history.length > 1 && ` · ${data.history.length} runs of this comparison`}
      </summary>
      <p className="muted">
        A comparison is saved when its texts, boundaries, source rules or embeddings change.
        Reopening an unchanged pair shows the saved run.
      </p>
      {changes && (
        <>
          <h4>
            Changes since run {changes.before.run} ({changes.before.date})
          </h4>
          <ul>
            {Object.entries(changes.scores).map(([k, v]) => (
              <li key={k}>
                {k}: {score(v.before)} → {score(v.after)}
              </li>
            ))}
            {(["left", "right"] as const).map((side) =>
              [
                ...changes.units[side].added.map((u) => ["added", u]),
                ...changes.units[side].removed.map((u) => ["removed", u]),
              ].map(([what, u]) => (
                <li key={side + what + u}>
                  {side} {what}: <button onClick={() => open(u)}>{u}</button>
                </li>
              ))
            )}
            <li>
              Ordered pairs: {changes.pairs.added.length} added, {changes.pairs.removed.length}{" "}
              removed
            </li>
          </ul>
        </>
      )}
      {data.history.length > 1 && (
        <table className="history">
          <thead>
            <tr>
              <th>Run</th>
              <th>Date</th>
              {methods.map((m) => (
                <th key={m}>{m}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.history.map((r) => (
              <tr key={r.run}>
                <td>{r.run}</td>
                <td>{r.date}</td>
                {methods.map((m) => (
                  <td key={m}>{score(r.scores[m])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </details>
  );
}
function Unpaired({ data, open }: { data: Comparison; open: Open }) {
  const linked = new Set(data.pairs.flatMap((p) => [p.left, p.right]));
  const rest = [...data.left.units, ...data.right.units].filter((u) => !linked.has(u.id));
  return (
    <>
      {!rest.length && <p>All units received an ordered match.</p>}
      {rest.map((u) => (
        <p key={u.id}>
          <button onClick={() => open(u.id)}>{u.id}</button> {u.text}
        </p>
      ))}
    </>
  );
}
