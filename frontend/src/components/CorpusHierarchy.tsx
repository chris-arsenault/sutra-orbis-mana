import {
  type CatalogSource,
  type CatalogText,
  type CatalogTradition,
  type CatalogVersion,
  type Open,
} from "../data/api";

function SourcesProvenance({ sources, open }: { sources: CatalogSource[]; open: Open }) {
  return (
    <details className="provenance-drawer">
      <summary>
        Sources &amp; provenance ({sources.length} {sources.length === 1 ? "file" : "files"})
      </summary>
      <ul className="source-list">
        {sources.map((s) => (
          <li key={s.id}>
            <button className="ref" onClick={() => open("edition/" + s.id)}>
              {s.part_label}
            </button>{" "}
            <code>{s.id}</code> · <code>{s.canonical_part}</code> · {s.readable.toLocaleString()}{" "}
            records
            {s.rights && <small>Rights: {s.rights}</small>}
            {s.url && (
              <small>
                <a href={s.url} target="_blank" rel="noreferrer">
                  {s.url}
                </a>
              </small>
            )}
          </li>
        ))}
      </ul>
    </details>
  );
}

function VersionBlock({ version, open }: { version: CatalogVersion; open: Open }) {
  const single = version.sources.length === 1;
  return (
    <div className="version-block">
      <div className="badge-row">
        <strong>{version.label}</strong>
        <span className="badge badge-mode">{version.language}</span>
        {version.is_primary_analysis && (
          <span className="badge badge-dev">Primary analysis</span>
        )}
      </div>
      <small>
        {version.readable.toLocaleString()} readable · {version.indexed.toLocaleString()} indexed ·{" "}
        {version.source_count} {version.source_count === 1 ? "source" : "sources"}
      </small>
      {single ? (
        <p className="pager">
          <button
            className="primary"
            onClick={() => open("edition/" + version.sources[0].id)}
          >
            Read {version.sources[0].part_label}
          </button>
        </p>
      ) : (
        <div className="chips" aria-label={`Parts of ${version.label}`}>
          {version.sources.map((s) => (
            <button key={s.id} className="chip part-chip" onClick={() => open("edition/" + s.id)}>
              {s.part_label}
            </button>
          ))}
        </div>
      )}
      <SourcesProvenance sources={version.sources} open={open} />
    </div>
  );
}

function TextCard({ text, open }: { text: CatalogText; open: Open }) {
  return (
    <article className="text-card">
      <div className="badge-row">
        <span className="eyebrow">
          {text.version_count} {text.version_count === 1 ? "version" : "versions"} ·{" "}
          {text.languages.join(", ")}
        </span>
        {text.has_overlapping_versions && (
          <span
            className="badge badge-mode"
            title="Multiple versions/witnesses share canonical parts; only primary analysis versions enter cross-tradition discovery."
          >
            Parallel witnesses
          </span>
        )}
      </div>
      <h3>{text.title}</h3>
      <small>{text.readable.toLocaleString()} total readable records across loaded versions</small>
      <div className="version-list">
        {text.versions.map((v) => (
          <VersionBlock key={v.id} version={v} open={open} />
        ))}
      </div>
    </article>
  );
}

function matchesFilter(text: CatalogText, needle: string) {
  if (!needle) return true;
  const hay = [
    text.title,
    text.tradition,
    ...text.versions.flatMap((v) => [
      v.label,
      v.language,
      ...v.sources.flatMap((s) => [s.id, s.part_label, s.canonical_part, s.edition]),
    ]),
  ]
    .join(" ")
    .toLowerCase();
  return hay.includes(needle);
}

function TraditionSection({ t, open }: { t: CatalogTradition; open: Open }) {
  return (
    <section className="tradition-section">
      <div className="tradition-head">
        <div>
          <p className="eyebrow">
            {t.lineage !== t.tradition ? `${t.lineage} lineage · ` : ""}
            {t.texts.length} {t.texts.length === 1 ? "text" : "texts"} · {t.version_count}{" "}
            {t.version_count === 1 ? "version" : "versions"} · {t.source_count}{" "}
            {t.source_count === 1 ? "source" : "sources"}
          </p>
          <h2>{t.tradition}</h2>
        </div>
        <button className="chip chip-shared" onClick={() => open("archetypes", t.tradition)}>
          View archetypes →
        </button>
      </div>
      {t.notes && <p className="muted">{t.notes}</p>}
      <div className="text-grid">
        {t.texts.map((tx) => (
          <TextCard key={tx.id} text={tx} open={open} />
        ))}
      </div>
    </section>
  );
}

export function CorpusHierarchy({
  traditions,
  selectedTradition,
  filter,
  open,
}: {
  traditions: CatalogTradition[];
  selectedTradition: string;
  filter: string;
  open: Open;
}) {
  const needle = filter.trim().toLowerCase();
  const active = traditions
    .filter((t) => (!selectedTradition || t.tradition === selectedTradition) && t.texts.length > 0)
    .map((t) => ({ ...t, texts: t.texts.filter((tx) => matchesFilter(tx, needle)) }))
    .filter((t) => t.texts.length > 0);
  const empty = traditions.filter(
    (t) => (!selectedTradition || t.tradition === selectedTradition) && t.texts.length === 0,
  );

  const totalTexts = active.reduce((s, t) => s + t.texts.length, 0);
  const totalVersions = active.reduce(
    (s, t) => s + t.texts.reduce((sv, tx) => sv + tx.version_count, 0),
    0,
  );
  const totalSources = active.reduce(
    (s, t) => s + t.texts.reduce((sv, tx) => sv + tx.source_count, 0),
    0,
  );

  return (
    <>
      <div className="scores">
        <div>
          <small>Active traditions</small>
          <strong>{active.length}</strong>
        </div>
        <div>
          <small>Canonical texts</small>
          <strong>{totalTexts}</strong>
        </div>
        <div>
          <small>Versions (translations / witnesses)</small>
          <strong>{totalVersions}</strong>
        </div>
        <div>
          <small>Ingested sources (files / tablets)</small>
          <strong>{totalSources}</strong>
        </div>
      </div>
      {!active.length && (
        <p className="empty-state">No matching texts or versions. Try another filter.</p>
      )}
      {active.map((t) => (
        <TraditionSection key={t.tradition} t={t} open={open} />
      ))}
      {empty.length > 0 && !needle && (
        <details>
          <summary>Roster traditions not yet in the initial 53-source slice ({empty.length})</summary>
          <ul>
            {empty.map((t) => (
              <li key={t.tradition}>
                <strong>{t.tradition}:</strong> {t.notes || "Awaiting acquisition"}
              </li>
            ))}
          </ul>
        </details>
      )}
    </>
  );
}
