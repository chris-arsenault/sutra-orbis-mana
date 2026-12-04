import { useState } from "react";
import {
  type Catalog,
  type Hit,
  type Open,
  type Params,
  type Selection,
  useResource,
} from "../data/api";
import { ComparePanel, TextColumn } from "./Comparison";
import { Relations } from "./Relations";
import { ChooseComparison } from "./ChooseComparison";
import { CompositionPanel, Containing } from "./Compositions";
import { Select, Resource, ViewHeader } from "./SharedUI";

const methods: [string, string][] = [
  ["sequence", "Sequence coverage"],
  ["ordered", "One-to-one alignment"],
  ["multi", "Multi-vector coverage"],
  ["pooled", "Pooled units"],
  ["whole", "Whole input"],
];
const kinds: [string, string][] = [
  ["window", "Candidate spans"],
  ["unit", "Native passages"],
];

function ScopeFilters({
  catalog,
  params,
  set,
}: {
  catalog: Catalog;
  params: Params;
  set: (key: string, value: string) => void;
}) {
  const options = (key: "tradition" | "work" | "language"): [string, string][] => [
    ["", "Any"],
    ...[...new Set(catalog.editions.map((e) => e[key]))]
      .sort()
      .map((s) => [s, s] as [string, string]),
  ];
  return (
    <details>
      <summary>Comparison scope</summary>
      <div className="filters">
        <Select
          label="Traditions"
          value={params.scope}
          change={(v) => set("scope", v)}
          options={[
            ["cross", "Other traditions"],
            ["all", "All traditions"],
          ]}
        />
        <Select
          label="Works"
          value={params.works}
          change={(v) => set("works", v)}
          options={[
            ["different", "Other works"],
            ["all", "Include parallel editions"],
          ]}
        />
        {(["tradition", "work", "language"] as const).map((key) => (
          <Select
            key={key}
            label={"Target " + key}
            value={params[key]}
            change={(v) => set(key, v)}
            options={options(key)}
          />
        ))}
        <Select
          label="Target edition"
          value={params.edition}
          change={(v) => set("edition", v)}
          options={[
            ["", "Any"],
            ...catalog.editions.map((e) => [e.id, e.work + " · " + e.edition] as [string, string]),
          ]}
        />
      </div>
    </details>
  );
}
function Matches({
  catalog,
  id,
  end,
  choose,
  span,
}: {
  catalog: Catalog;
  id: string;
  end: string;
  choose: (v: string) => void;
  span: boolean;
}) {
  const [params, setParams] = useState<Params>({
    kind: span ? "window" : "unit",
    method: span ? "whole" : "pooled",
    scope: "cross",
    works: "different",
    tradition: "",
    work: "",
    language: "",
    edition: "",
  });
  const set = (key: string, value: string) => setParams((old) => ({ ...old, [key]: value }));
  const query = useResource<Hit[]>("/matches", { ...params, id, end });
  return (
    <section>
      <h2>Related texts</h2>
      <div className="filters">
        <Select label="Find" value={params.kind} change={(v) => set("kind", v)} options={kinds} />
        <Select
          label="Rank by"
          value={params.method}
          change={(v) => set("method", v)}
          options={methods}
        />
      </div>
      <ScopeFilters catalog={catalog} params={params} set={set} />
      <Resource query={query}>
        {(hits) => (
          <>
            <ol className="hits">
              {hits.map((h) => (
                <li key={h.id}>
                  <button onClick={() => choose(h.id)}>{h.title}</button>
                  <strong>{h.score.toFixed(3)}</strong>
                  <small>
                    {h.work} · {h.edition}
                  </small>
                </li>
              ))}
            </ol>
            {!hits.length && (
              <p className="empty-state">
                No indexed matches in this scope. Widen the filters or choose an indexed target
                edition.
              </p>
            )}
          </>
        )}
      </Resource>
    </section>
  );
}
export function Inspector({
  catalog,
  id,
  end,
  open,
}: {
  catalog: Catalog;
  id: string;
  end: string;
  open: Open;
}) {
  const query = useResource<Selection>("/selection", { id, end });
  const [tab, setTab] = useState("text");
  const [other, setOther] = useState("");
  function choose(key: string) {
    setOther(key);
    setTab("compare");
  }
  return (
    <Resource query={query}>
      {(s) => (
        <>
          <ViewHeader
            title={s.span?.title ?? s.edition.work}
            detail={s.composition ? "Computed composition" : (s.span?.kind ?? "Passage")}
          />
          <div className="tabs">
            {Object.entries({
              text: "Source text",
              computed: s.composition ? "How it was computed" : "Computed compositions",
              matches: "Related texts",
              graph: "Graph",
              ...(other ? { compare: "Comparison" } : {}),
            }).map(([key, title]) => (
              <button key={key} aria-pressed={tab === key} onClick={() => setTab(key)}>
                {title}
              </button>
            ))}
          </div>
          <TabBody
            tab={tab}
            s={s}
            catalog={catalog}
            id={id}
            end={end}
            other={other}
            choose={choose}
            open={open}
          />
        </>
      )}
    </Resource>
  );
}
function TabBody({
  tab,
  s,
  catalog,
  id,
  end,
  other,
  choose,
  open,
}: {
  tab: string;
  s: Selection;
  catalog: Catalog;
  id: string;
  end: string;
  other: string;
  choose: (key: string) => void;
  open: Open;
}) {
  if (tab === "computed")
    return s.composition ? (
      <CompositionPanel c={s.composition} open={open} />
    ) : (
      <Containing unit={s.units[0].id} open={open} />
    );
  if (tab === "matches")
    return <Matches catalog={catalog} id={id} end={end} choose={choose} span={!!s.span} />;
  if (tab === "graph") return <Relations id={id} open={open} />;
  if (tab === "compare") return <ComparePanel id={id} end={end} other={other} open={open} />;
  return (
    <>
      <TextColumn s={s} open={open} />
      <button className="primary" onClick={() => open("edition/" + s.edition.id, s.units[0].id)}>
        Read in edition
      </button>
      <ChooseComparison catalog={catalog} choose={choose} />
    </>
  );
}
