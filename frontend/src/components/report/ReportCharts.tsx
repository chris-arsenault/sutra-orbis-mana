import { type Open } from "../../data/api";
import {
  GRANULARITY_SAMPLES,
  LANGUAGE_RECOVERY,
  METHOD_COLUMNS,
  METHOD_SCORECARD,
  TRADITION_VOLUMES,
} from "./reportData";

export function CorpusBalanceChart({ open }: { open: Open }) {
  const maxStories = Math.max(...TRADITION_VOLUMES.map((d) => d.stories));
  const rowH = 24;
  const labelW = 128;
  const barMaxW = 360;
  const height = TRADITION_VOLUMES.length * rowH + 34;

  return (
    <figure className="chart-figure">
      <figcaption>
        <strong>Non-catalogue stories per tradition (843 total across 16 traditions).</strong>{" "}
        A 14× span between the largest canon (Islam, 141 stories) and smallest (Jainism, 10)
        made tradition-balanced weighting essential for clustering.
      </figcaption>
      <svg
        className="report-svg"
        viewBox={`0 0 ${labelW + barMaxW + 110} ${height}`}
        role="img"
        aria-label="Horizontal bar chart of non-catalogue stories per tradition"
      >
        {TRADITION_VOLUMES.map((d, idx) => {
          const y = 12 + idx * rowH;
          const w = Math.max(4, (d.stories / maxStories) * barMaxW);
          const tradParam = d.tradition === "Greek & Roman" ? "Greek and Roman" : d.tradition;
          return (
            <g
              key={d.tradition}
              className="svg-clickable"
              onClick={() => open("archetypes", tradParam)}
            >
              <title>
                {d.tradition}: {d.stories} stories, {d.words.toLocaleString()} words ({d.works}{" "}
                works) — click to filter archetypes
              </title>
              <text x={labelW - 8} y={y + 13} textAnchor="end" className="svg-label">
                {d.tradition}
              </text>
              <rect
                x={labelW}
                y={y + 2}
                width={w}
                height={15}
                rx={2}
                className={d.stories >= 80 ? "svg-bar-accent" : "svg-bar-primary"}
              />
              <text x={labelW + w + 6} y={y + 13} className="svg-val">
                {d.stories} ({Math.round(d.words / 1000)}k w)
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

export function GranularityChart() {
  const maxW = 420;
  const rowH = 38;
  const labelW = 165;
  const barW = 310;
  const height = GRANULARITY_SAMPLES.length * rowH + 40;

  return (
    <figure className="chart-figure">
      <figcaption>
        <strong>Granularity normalization: raw median words vs. cleaned analytical units.</strong>{" "}
        Compressing the 58× raw spread (7–407 words) into a consistent 16–67 word band prevents
        mixed-topic pages and one-line fragments from skewing alignment.
      </figcaption>
      <svg
        className="report-svg"
        viewBox={`0 0 ${labelW + barW + 135} ${height}`}
        role="img"
        aria-label="Before and after median word count per unit across six editions"
      >
        <g transform={`translate(${labelW}, 14)`}>
          <rect x={0} y={-9} width={12} height={9} className="svg-bar-muted" />
          <text x={17} y={0} className="svg-val">
            Raw source median (words)
          </text>
          <rect x={175} y={-9} width={12} height={9} className="svg-bar-primary" />
          <text x={192} y={0} className="svg-val">
            Cleaned analytical median
          </text>
        </g>
        {GRANULARITY_SAMPLES.map((s, i) => {
          const y = 30 + i * rowH;
          const rw = Math.max(4, (s.rawMedian / maxW) * barW);
          const cw = Math.max(4, (s.cleanMedian / maxW) * barW);
          return (
            <g key={s.work}>
              <text x={labelW - 8} y={y + 11} textAnchor="end" className="svg-label">
                {s.work}
              </text>
              <rect x={labelW} y={y} width={rw} height={11} rx={2} className="svg-bar-muted" />
              <text x={labelW + rw + 5} y={y + 9} className="svg-val">
                {s.rawMedian}w
              </text>
              <rect x={labelW} y={y + 14} width={cw} height={11} rx={2} className="svg-bar-primary" />
              <text x={labelW + cw + 5} y={y + 23} className="svg-val">
                {s.cleanMedian}w · {s.note}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

export function AncientLanguageLiftChart() {
  const rowH = 34;
  const labelW = 180;
  const barW = 280;
  const height = LANGUAGE_RECOVERY.length * rowH + 42;

  return (
    <figure className="chart-figure">
      <figcaption>
        <strong>Same-reference alignment recovery (Top-1 %): raw cosine vs. centered + CSLS.</strong>{" "}
        Removing per-edition mean offsets unlocks Qwen3-8B&apos;s cross-language geometry across
        Hebrew, Koine Greek, Pāli, and Epic Greek at zero translation cost.
      </figcaption>
      <svg
        className="report-svg"
        viewBox={`0 0 ${labelW + barW + 100} ${height}`}
        role="img"
        aria-label="Grouped bar chart comparing raw cosine and centered CSLS alignment recovery"
      >
        <g transform={`translate(${labelW}, 14)`}>
          <rect x={0} y={-9} width={12} height={9} className="svg-bar-muted" />
          <text x={17} y={0} className="svg-val">
            Raw Top-1 %
          </text>
          <rect x={110} y={-9} width={12} height={9} className="svg-bar-primary" />
          <text x={127} y={0} className="svg-val">
            Centered + CSLS Top-1 % (Top-5 in label)
          </text>
        </g>
        {LANGUAGE_RECOVERY.map((d, i) => {
          const y = 30 + i * rowH;
          const rw = (d.rawTop1 / 100) * barW;
          const cw = (d.calTop1 / 100) * barW;
          return (
            <g key={d.pair}>
              <text x={labelW - 8} y={y + 15} textAnchor="end" className="svg-label">
                {d.pair}
              </text>
              <rect x={labelW} y={y} width={rw} height={10} rx={2} className="svg-bar-muted" />
              <rect x={labelW} y={y + 12} width={cw} height={10} rx={2} className="svg-bar-primary" />
              <text x={labelW + Math.max(rw, cw) + 6} y={y + 19} className="svg-val">
                {d.rawTop1}% → {d.calTop1}% (T5 {d.calTop5}%)
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

export function MethodScorecardMatrix({ open }: { open: Open }) {
  return (
    <figure className="chart-figure">
      <figcaption>
        <strong>Head-to-head diagnostic panel (273 dev stories, 31,637 cross-tradition pairs).</strong>{" "}
        Green marks strong recovery on genuine parallels or clean rejection on traps; rust marks
        surface-trap failures. (*Babel is caught at span scale in Track A at 2.39× null.)
      </figcaption>
      <div className="table-scroll">
        <table className="history scorecard-table">
          <thead>
            <tr>
              <th>Diagnostic probe</th>
              {METHOD_COLUMNS.map((c) => (
                <th key={c}>{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {METHOD_SCORECARD.map((row) => (
              <tr key={row.probe} className={row.kind === "trap" ? "row-trap" : undefined}>
                <td>
                  {row.dossierId ? (
                    <button onClick={() => open("dossier/" + row.dossierId)}>{row.probe}</button>
                  ) : (
                    row.probe
                  )}
                </td>
                {row.cells.map((cell, ci) => (
                  <td key={METHOD_COLUMNS[ci]} className={`cell-${cell.tone}`}>
                    {cell.label}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </figure>
  );
}
