import type { ReactNode } from "react";
import type { UseQueryResult } from "@tanstack/react-query";
import { API_ORIGIN, type Lineage, type Selection, type Unit, useResource } from "../data/api";

export function PassageText({ unit }: { unit: Unit }) {
  if (!unit.text && /^Scan \d+$/.test(unit.ref))
    return (
      <a
        target="_blank"
        rel="noreferrer"
        href={API_ORIGIN + "/source?edition=" + encodeURIComponent(unit.edition_id) + "#page=" + (unit.pos + 1)}
      >
        View manuscript image {unit.pos + 1}
      </a>
    );
  return (
    <>
      {unit.text.trim() || "No text at this reference in the source edition."}
      {unit.locator && (
        <small className="locator">
          {Object.entries(unit.locator)
            .map(([k, v]) => k + " · " + (typeof v === "string" ? v : JSON.stringify(v)))
            .join(" · ")}
        </small>
      )}
    </>
  );
}

export function ViewHeader({ title, detail }: { title: string; detail: string }) {
  return (
    <header className="view-header">
      <p className="eyebrow">{detail}</p>
      <h1>{title}</h1>
    </header>
  );
}
export function Resource<T>({
  query,
  children,
}: {
  query: UseQueryResult<T, Error>;
  children: (value: T) => ReactNode;
}) {
  if (query.isError)
    return (
      <p className="error" role="alert">
        {query.error.message}
      </p>
    );
  if (query.isPending)
    return (
      <p role="status" className="empty-state">
        Loading…
      </p>
    );
  return <>{children(query.data)}</>;
}
export function Source({ s }: { s: Selection }) {
  return (
    <details className="source">
      <summary>Edition and provenance</summary>
      <p>
        {s.edition.edition} · {s.edition.language} · {s.edition.status}
      </p>
      <p>{s.edition.rights}</p>
      <p className="hash">SHA-256 {s.edition.digest}</p>
      <a
        href={API_ORIGIN + "/source?edition=" + encodeURIComponent(s.edition.id)}
        target="_blank"
        rel="noreferrer"
      >
        Local source artifact
      </a>
      {" · "}
      <a href={s.edition.url} target="_blank" rel="noreferrer">
        Upstream edition
      </a>
      {(s.span || s.units.length === 1) && <InputProvenance id={s.id} />}
      {(s.span || s.units.length === 1) && <LineageRuns id={s.id} />}
    </details>
  );
}
const STAGE_DETAIL: Record<string, (p: Record<string, unknown>) => string> = {
  extract: (p) => `source file ${String(p.source)}.py · rules ${String(p.code).slice(0, 12)}`,
  spans: (p) => {
    const w = p.windows as { size: number; stride: number };
    return `windows of ${w.size} advancing ${w.stride}`;
  },
  embed: (p) => {
    const space = p.space as { model_id: string; model_sha: string };
    return `${space.model_id} @ ${space.model_sha.slice(0, 8)}`;
  },
  neighbors: (p) => `top ${String(p.top)}, ${String(p.rule)}`,
};
function LineageRuns({ id }: { id: string }) {
  const query = useResource<Lineage>("/lineage", { id });
  return (
    <Resource query={query}>
      {(lineage) => (
        <details>
          <summary>Build lineage · {lineage.runs.length} runs</summary>
          <p>
            Defined in <code>src/sutra/sources/{lineage.edition.source}.py</code>
          </p>
          <ul className="lineage">
            {lineage.runs.map((r) => (
              <li key={r.run}>
                <b>{r.stage}</b> run {r.run} · {r.scope} · {r.finished ?? r.started}
                {STAGE_DETAIL[r.stage] && <small> · {STAGE_DETAIL[r.stage](r.params)}</small>}
              </li>
            ))}
          </ul>
        </details>
      )}
    </Resource>
  );
}
function InputProvenance({ id }: { id: string }) {
  const query = useResource<
    { part: number; start: number; stop: number; digest: string; space: string }[]
  >("/inputs", { id });
  return (
    <Resource query={query}>
      {(inputs) =>
        inputs.length > 0 && (
          <details>
            <summary>Embedding inputs</summary>
            <p>
              Character offsets use an exclusive end. Span inputs join the ordered units with a
              newline.
            </p>
            <code>{inputs[0].space}</code>
            {inputs.map((i) => (
              <p className="hash" key={i.part}>
                Part {i.part + 1} · characters [{i.start}, {i.stop}) · SHA-256 {i.digest}
              </p>
            ))}
          </details>
        )
      }
    </Resource>
  );
}
export function Select({
  label,
  value,
  change,
  options,
}: {
  label: string;
  value: string;
  change: (key: string) => void;
  options: [string, string][];
}) {
  return (
    <label>
      {label}
      <select value={value} onChange={(e) => change(e.target.value)}>
        {options.map(([key, text]) => (
          <option value={key} key={key}>
            {text}
          </option>
        ))}
      </select>
    </label>
  );
}
