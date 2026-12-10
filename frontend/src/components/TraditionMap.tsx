import { useState } from "react";
import {
  type Open,
  type TraditionDivergence,
  type TraditionLensMap,
  type TraditionMapResponse,
  useResource,
} from "../data/api";
import { Resource, ViewHeader } from "./SharedUI";

const LENS_OPTIONS: [string, string][] = [
  ["moral", "Theme & moral (NMF)"],
  ["ethics", "Explicit ethics (2-core)"],
  ["motif", "Concrete motifs (2-core)"],
];

function TraditionGroups({ map, open }: { map: TraditionLensMap; open: Open }) {
  const entries = Object.entries(map.tradition_groups);
  if (!entries.length) {
    return <p className="empty-state">Not enough multi-tradition clusters in this lens to group.</p>;
  }
  return (
    <section>
      <h2>Computed tradition clusters ({map.n_components} archetypes)</h2>
      <div className="trad-group-grid">
        {entries.map(([gid, trads]) => (
          <article key={gid} className="panel-card">
            <p className="eyebrow">Group {gid}</p>
            <div className="chips">
              {trads.map((t) => (
                <button key={t} className="chip chip-shared" onClick={() => open("archetypes", t)}>
                  {t}
                </button>
              ))}
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}

function TopBridges({ map }: { map: TraditionLensMap }) {
  const pairs = map.top_tradition_pairs.filter(([, , score]) => score > 0);
  if (!pairs.length) return null;
  return (
    <section>
      <h2>Strongest cross-tradition bridges</h2>
      <table className="history pair-table">
        <thead>
          <tr>
            <th>Tradition pair</th>
            <th>Profile affinity</th>
          </tr>
        </thead>
        <tbody>
          {pairs.map(([a, b, score]) => (
            <tr key={`${a}-${b}`}>
              <td>
                <strong>{a}</strong> ↔ <strong>{b}</strong>
              </td>
              <td>
                <meter className="affinity-meter" min={0} max={1} value={score} />{" "}
                {score.toFixed(3)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

function DivergencesTable({ items }: { items: TraditionDivergence[] }) {
  if (!items.length) return null;
  const lensKeys = Object.keys(items[0].ranks);
  return (
    <section>
      <h2>Sharpest cross-lens divergences</h2>
      <p className="muted">
        Tradition pairs that align closely under one analytical lens while diverging sharply under
        another (rank #1 = closest pair).
      </p>
      <table className="history pair-table">
        <thead>
          <tr>
            <th>Tradition pair</th>
            {lensKeys.map((k) => (
              <th key={k}>{k} rank</th>
            ))}
            <th>Spread</th>
          </tr>
        </thead>
        <tbody>
          {items.map((d) => (
            <tr key={d.traditions.join("-")}>
              <td>
                <strong>{d.traditions[0]}</strong> ↔ <strong>{d.traditions[1]}</strong>
              </td>
              {lensKeys.map((k) => (
                <td key={k}>#{d.ranks[k]}</td>
              ))}
              <td>{d.spread}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

export function TraditionMapView({ open }: { open: Open }) {
  const [lens, setLens] = useState("moral");
  const query = useResource<TraditionMapResponse>("/traditions-map");

  return (
    <>
      <ViewHeader
        title="Tradition structural map"
        detail="How 16 traditions group differently by lens"
      />
      <p className="muted">
        Each tradition is profiled by its participation across computed multi-tradition archetypes
        rather than raw single-pair averages. Click any tradition to inspect its archetypes.
      </p>
      <div className="tabs" role="group" aria-label="Structural map lens">
        {LENS_OPTIONS.map(([key, label]) => (
          <button key={key} aria-pressed={lens === key} onClick={() => setLens(key)}>
            {label}
          </button>
        ))}
      </div>
      <Resource query={query}>
        {(data) => {
          const active = data.lenses[lens];
          return (
            <>
              {active ? (
                <>
                  <TraditionGroups map={active} open={open} />
                  <TopBridges map={active} />
                </>
              ) : (
                <p className="empty-state">No structural map computed for this lens.</p>
              )}
              <DivergencesTable items={data.cross_lens_divergences} />
            </>
          );
        }}
      </Resource>
    </>
  );
}
