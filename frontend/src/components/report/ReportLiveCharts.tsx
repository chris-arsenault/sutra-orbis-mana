import { useState } from "react";
import { type ArchetypeItem, type Open, type TraditionMapResponse } from "../../data/api";

function shortTrad(t: string) {
  const map: Record<string, string> = {
    Buddhism: "Buddh.",
    Christianity: "Christ.",
    Confucianism: "Confuc.",
    Egyptian: "Egypt.",
    "Greek and Roman": "Greek",
    Hinduism: "Hindu.",
    Islam: "Islam",
    Jainism: "Jain.",
    Judaism: "Judaism",
    Mandaeism: "Mandae.",
    Mesoamerican: "Mayan",
    Mesopotamian: "Mesop.",
    Norse: "Norse",
    Shinto: "Shinto",
    Taoism: "Taoism",
    Zoroastrianism: "Zoroas.",
  };
  return map[t] ?? t.slice(0, 7);
}

function AtlasRow({
  item,
  y,
  labelW,
  colW,
  width,
  traditions,
  open,
}: {
  item: ArchetypeItem;
  y: number;
  labelW: number;
  colW: number;
  width: number;
  traditions: string[];
  open: Open;
}) {
  const memberSet = new Set(item.traditions);
  const dotClass =
    item.lens === "moral"
      ? "svg-dot-moral"
      : item.lens === "ethics"
        ? "svg-dot-ethics"
        : "svg-dot-motif";
  return (
    <g>
      <line x1={0} y1={y + 7} x2={width - 10} y2={y + 7} className="svg-gridline" />
      <text
        x={labelW - 8}
        y={y}
        textAnchor="end"
        className="svg-label svg-clickable"
        onClick={() => open("archetypes")}
      >
        {item.display_title.slice(0, 34)} ({item.n_traditions}T)
      </text>
      {traditions.map((t, ci) => {
        const active = memberSet.has(t);
        return (
          <circle
            key={t}
            cx={labelW + ci * colW + colW / 2}
            cy={y - 4}
            r={active ? 6.5 : 2}
            className={active ? dotClass : "svg-dot-empty"}
          >
            <title>
              {item.display_title} · {t}: {active ? "member" : "not in cluster"}
            </title>
          </circle>
        );
      })}
    </g>
  );
}

export function ArchetypeAtlasMatrix({
  items,
  traditions,
  open,
}: {
  items: ArchetypeItem[];
  traditions: string[];
  open: Open;
}) {
  const labelW = 245;
  const colW = 30;
  const rowH = 22;
  const topH = 74;
  const width = labelW + traditions.length * colW + 24;
  const height = topH + items.length * rowH + 20;

  return (
    <figure className="chart-figure">
      <figcaption>
        <strong>Live Human-Condition Atlas: 19 multi-tradition archetypes × 16 traditions.</strong>{" "}
        Filled dots show which independent traditions participate in each computed cluster (green =
        Moral NMF, rust = Explicit Ethics 2-core, dark = Concrete Motif 2-core). Click any
        tradition header to filter the Archetypes view.
      </figcaption>
      <div className="table-scroll">
        <svg
          className="report-svg atlas-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label="Matrix showing participation of 16 traditions across 19 multi-tradition archetypes"
        >
          {traditions.map((t, ci) => (
            <g
              key={t}
              className="svg-clickable"
              onClick={() => open("archetypes", t)}
              transform={`translate(${labelW + ci * colW + colW / 2}, ${topH - 8}) rotate(-45)`}
            >
              <title>Filter archetypes by {t}</title>
              <text x={0} y={0} textAnchor="start" className="svg-col-head">
                {shortTrad(t)}
              </text>
            </g>
          ))}
          {items.map((a, ri) => (
            <AtlasRow
              key={a.id}
              item={a}
              y={topH + ri * rowH + 14}
              labelW={labelW}
              colW={colW}
              width={width}
              traditions={traditions}
              open={open}
            />
          ))}
        </svg>
      </div>
    </figure>
  );
}

function heatClass(val: number, diag: boolean) {
  if (diag) return "heat-diag";
  if (val >= 0.75) return "heat-5";
  if (val >= 0.5) return "heat-4";
  if (val >= 0.3) return "heat-3";
  if (val >= 0.12) return "heat-2";
  if (val > 0) return "heat-1";
  return "heat-0";
}

function HeatmapGrid({
  trads,
  matrix,
  lens,
}: {
  trads: string[];
  matrix: number[][];
  lens: string;
}) {
  const labelW = 108;
  const cell = 24;
  const topH = 74;
  const width = labelW + trads.length * cell + 16;
  const height = topH + trads.length * cell + 16;
  return (
    <div className="table-scroll">
      <svg
        className="report-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`16 by 16 tradition affinity heatmap under the ${lens} lens`}
      >
        {trads.map((t, ci) => (
          <g key={t} transform={`translate(${labelW + ci * cell + cell / 2}, ${topH - 8}) rotate(-45)`}>
            <text x={0} y={0} textAnchor="start" className="svg-col-head">
              {shortTrad(t)}
            </text>
          </g>
        ))}
        {trads.map((ta, ri) => (
          <g key={ta}>
            <text x={labelW - 6} y={topH + ri * cell + 16} textAnchor="end" className="svg-label">
              {shortTrad(ta)}
            </text>
            {trads.map((tb, ci) => {
              const val = matrix[ri]?.[ci] ?? 0;
              return (
                <rect
                  key={tb}
                  x={labelW + ci * cell + 1}
                  y={topH + ri * cell + 1}
                  width={cell - 2}
                  height={cell - 2}
                  rx={2}
                  className={heatClass(val, ri === ci)}
                >
                  <title>
                    {ta} ↔ {tb}: {val.toFixed(3)}
                  </title>
                </rect>
              );
            })}
          </g>
        ))}
      </svg>
    </div>
  );
}

export function TraditionAffinityHeatmap({ data }: { data: TraditionMapResponse }) {
  const [lens, setLens] = useState("moral");
  const active = data.lenses[lens];

  return (
    <figure className="chart-figure">
      <div className="tabs" role="group" aria-label="Heatmap lens">
        {[
          ["moral", "Theme & moral (NMF)"],
          ["ethics", "Explicit ethics (2-core)"],
          ["motif", "Concrete motifs (2-core)"],
        ].map(([k, lbl]) => (
          <button key={k} aria-pressed={lens === k} onClick={() => setLens(k)}>
            {lbl}
          </button>
        ))}
      </div>
      <figcaption>
        <strong>Live 16×16 tradition archetype-profile affinity ({lens}).</strong> Darker green cells
        indicate traditions sharing a high fraction of multi-tradition archetypes under this lens;
        hover any cell for exact cosine similarity.
      </figcaption>
      {active ? (
        <HeatmapGrid trads={data.traditions} matrix={active.affinity_matrix} lens={lens} />
      ) : (
        <p className="empty-state">No matrix available for this lens.</p>
      )}
    </figure>
  );
}
