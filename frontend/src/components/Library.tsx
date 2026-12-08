import { useState } from "react";
import { useResource, type Catalog, type Open, type Section, type Unit } from "../data/api";
import { formatSectionLabel } from "../data/format";
import { PassageText, Resource, Select, ViewHeader } from "./SharedUI";

export function Library({ catalog, open }: { catalog: Catalog; open: Open }) {
  const [filter, setFilter] = useState("");
  const [tradition, setTradition] = useState("");
  const traditions = catalog.roster.map((e) => e.tradition);
  const matches = catalog.editions.filter(
    (e) =>
      (!tradition || tradition === e.tradition) &&
      [e.work, e.edition, e.tradition, e.language]
        .join(" ")
        .toLowerCase()
        .includes(filter.toLowerCase())
  );
  return (
    <>
      <ViewHeader title="Corpus library" detail="Sources & coverage" />
      <Select
        label="Tradition"
        value={tradition}
        change={setTradition}
        options={[["", "All traditions"], ...traditions.map((t) => [t, t] as [string, string])]}
      />
      <label>
        Find an edition
        <input
          type="search"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="Work, tradition, language or translator"
        />
      </label>
      <TraditionCoverage catalog={catalog} tradition={tradition} />
      <p>
        {new Set(matches.map((e) => e.work)).size} work titles · {matches.length} work-editions ·{" "}
        {matches.reduce((sum, e) => sum + e.readable, 0).toLocaleString()} readable records across
        the selected editions
      </p>
      {catalog.missing.map((e) => (
        <p className="error" key={e.tradition + e.work + e.edition}>
          {e.tradition} · {e.work} · {e.edition} · awaiting acquisition
        </p>
      ))}
      <div className="editions">
        {matches.map((e) => (
          <article key={e.id}>
            <p className="eyebrow">
              {e.tradition} · {e.language}
            </p>
            <h2>
              <button onClick={() => open("edition/" + e.id)}>{e.work}</button>
            </h2>
            <p>{e.edition}</p>
            <small>
              {e.facsimile
                ? e.total + " manuscript images"
                : e.readable.toLocaleString() + " readable"}{" "}
              ·{" "}
              {e.expected === null
                ? "Source inventory pending"
                : `${e.total.toLocaleString()} of ${e.expected.toLocaleString()} source references`}{" "}
              · {e.facsimile ? "Digitization order" : e.total - e.readable + " blank"} ·{" "}
              {e.indexed > 0
                ? `${e.indexed.toLocaleString()} indexed for similarity`
                : "Literal search"}{" "}
              · {e.status}
            </small>
          </article>
        ))}
      </div>
      {!matches.length && (
        <p className="empty-state">No matching editions. Try another work or tradition.</p>
      )}
      <CoverageNotes catalog={catalog} />
    </>
  );
}

function TraditionCoverage({ catalog, tradition }: { catalog: Catalog; tradition: string }) {
  return (
    <details open={!!tradition}>
      <summary>Source families in the corpus plan</summary>
      {catalog.roster
        .filter((r) => !tradition || r.tradition === tradition)
        .map((row) => (
          <section key={row.tradition}>
            <h3>{row.tradition}</h3>
            <p>{row.notes}</p>
            <ul>
              {row.families.map((f) => {
                const books = catalog.editions.filter(
                  (e) =>
                    e.tradition === row.tradition &&
                    e.family === f &&
                    (e.readable > 0 || e.facsimile)
                );
                const records = books.reduce((sum, e) => sum + e.readable, 0);
                const scans = books.reduce((sum, e) => sum + (e.facsimile ? e.total : 0), 0);
                return (
                  <li key={f}>
                    <strong>{f}</strong> ·{" "}
                    {books.length
                      ? `${books.length} acquired work-editions · ${records.toLocaleString()} readable records`
                      : "No acquired text"}
                    {scans > 0 && ` · ${scans} manuscript images`}
                  </li>
                );
              })}
            </ul>
          </section>
        ))}
    </details>
  );
}

function CoverageNotes({ catalog }: { catalog: Catalog }) {
  return (
    <>
      <h2>Coverage notes</h2>
      <ul>
        {catalog.gaps.map((g) => (
          <li key={g}>{g}</li>
        ))}
      </ul>
      {catalog.failures.map((f) => (
        <p className="error" key={f.edition_id}>
          {f.edition_id} · {f.error}
        </p>
      ))}
    </>
  );
}

export function Reader({ id, focus, open }: { id: string; focus: string; open: Open }) {
  const query = useResource<Section[]>("/sections", { edition: id, focus });
  return (
    <Resource query={query}>
      {(sections) =>
        sections.length ? (
          <ReaderBody id={id} sections={sections} focus={focus} open={open} />
        ) : (
          <p>This edition has no acquired text.</p>
        )
      }
    </Resource>
  );
}
type ReaderProps = { id: string; sections: Section[]; focus: string; open: Open };
function ReaderBody({ id, sections, focus, open }: ReaderProps) {
  const initial = sections.find((s) => s.focused)?.section ?? sections[0].section;
  const [section, setSection] = useState(initial);
  const [through, setThrough] = useState(initial);
  const [fromRef, setFromRef] = useState(focus);
  const [throughRef, setThroughRef] = useState(focus);
  const query = useResource<Unit[]>("/units", { edition: id, section });
  const endQuery = useResource<Unit[]>("/units", { edition: id, section: through });
  const translated = useResource<Record<string, string>>("/translations", { edition: id, section });
  function goSection(value: string) {
    setSection(value);
    setThrough(value);
    setFromRef("");
    setThroughRef("");
  }
  function begin(value: string) {
    setFromRef(value);
    setThrough(section);
    setThroughRef(value);
  }
  const sectionOptions: [string, string][] = sections.map((s) => [s.section, formatSectionLabel(s.section)]);
  return (
    <Resource query={query}>
      {(units) => (
        <Resource query={endQuery}>
          {(endUnits) => {
            const start = units.find((u) => u.id === fromRef) ?? units[0];
            const available = endUnits.filter((u) => u.pos >= start.pos);
            const end = available.find((u) => u.id === throughRef) ?? available[0];
            return (
              <>
                <div className="filters">
                  <Select
                    label="Read section"
                    value={section}
                    change={goSection}
                    options={sectionOptions}
                  />
                  <Select
                    label="From reference"
                    value={start.id}
                    change={begin}
                    options={units.map((u) => [u.id, u.ref])}
                  />
                  <Select
                    label="Through section"
                    value={through}
                    change={(v) => {
                      setThrough(v);
                      setThroughRef("");
                    }}
                    options={sections
                      .filter((s) => s.last >= start.pos)
                      .map((s) => [s.section, formatSectionLabel(s.section)])}
                  />
                  <Select
                    label="Through reference"
                    value={end.id}
                    change={setThroughRef}
                    options={available.map((u) => [u.id, u.ref])}
                  />
                  <button className="primary" onClick={() => open(start.id, end.id)}>
                    Inspect range
                  </button>
                </div>
                <Passages units={units} translations={translated.data ?? {}} open={open} />
              </>
            );
          }}
        </Resource>
      )}
    </Resource>
  );
}

type PassagesProps = { units: Unit[]; translations: Record<string, string>; open: Open };
/** The section's passages; an edition read through a machine translation shows it, labelled,
 * under each passage. */
function Passages({ units, translations, open }: PassagesProps) {
  return (
    <div className="reading">
      {units.map((u) => (
        <p key={u.id}>
          <button className="ref" onClick={() => open(u.id)}>
            {u.ref}
          </button>{" "}
          <PassageText unit={u} />
          {translations[u.id] && (
            <small className="locator">machine translation · {translations[u.id]}</small>
          )}
        </p>
      ))}
    </div>
  );
}

export function Search({ catalog, open }: { catalog: Catalog; open: Open }) {
  const [term, setTerm] = useState("");
  const [edition, setEdition] = useState("");
  const [offset, setOffset] = useState(0);
  const query = useResource<(Unit & { work: string; edition: string })[]>(
    "/search",
    { q: term, edition, offset: String(offset) },
    !!term.trim()
  );
  return (
    <>
      <ViewHeader title="Search the texts" detail="Literal text & references" />
      <div className="filters">
        <label>
          Text or reference
          <input
            type="search"
            value={term}
            onChange={(e) => {
              setTerm(e.target.value);
              setOffset(0);
            }}
            placeholder="e.g. Genesis 6:14"
          />
        </label>
        <Select
          label="Edition"
          value={edition}
          change={(v) => {
            setEdition(v);
            setOffset(0);
          }}
          options={[
            ["", "All editions"],
            ...catalog.editions.map((e) => [e.id, e.work + " · " + e.edition] as [string, string]),
          ]}
        />
      </div>
      {term.trim() && (
        <Resource query={query}>
          {(hits) => (
            <>
              {!hits.length && (
                <p className="empty-state">No matching text. Try a shorter phrase.</p>
              )}
              {hits.slice(0, 50).map((h) => (
                <article key={h.id}>
                  <button onClick={() => open(h.id)}>
                    {h.work} {h.ref}
                  </button>
                  <small>{h.edition}</small>
                  <p>{h.text}</p>
                </article>
              ))}
              <Pager offset={offset} more={hits.length > 50} set={setOffset} />
            </>
          )}
        </Resource>
      )}
    </>
  );
}
export function Pager({
  offset,
  more,
  set,
}: {
  offset: number;
  more: boolean;
  set: (i: number) => void;
}) {
  return (
    <div className="pager">
      {offset > 0 && <button onClick={() => set(offset - 50)}>Previous 50</button>}
      {more && <button onClick={() => set(offset + 50)}>Next 50</button>}
    </div>
  );
}
