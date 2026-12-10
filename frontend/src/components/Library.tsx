import { useState } from "react";
import { useResource, type Catalog, type Open, type Section, type Unit } from "../data/api";
import { formatSectionLabel } from "../data/format";
import { CorpusHierarchy } from "./CorpusHierarchy";
import { PassageText, Resource, Select, ViewHeader } from "./SharedUI";

export function Library({ catalog, open }: { catalog: Catalog; open: Open }) {
  const [filter, setFilter] = useState("");
  const [tradition, setTradition] = useState("");
  const traditions = catalog.traditions.map((e) => e.tradition);
  return (
    <>
      <ViewHeader
        title="Corpus library"
        detail="Tradition → Text → Version → Source"
      />
      <p className="muted">
        Organized into four clean layers: traditions contain canonical texts, texts hold one or more
        versions (translations or original-language witnesses), and versions roll up their raw
        ingested source files (tablets, books, volumes). Overlapping versions share canonical part
        keys so duplicate verses never double-count in discovery.
      </p>
      <div className="filters">
        <Select
          label="Tradition"
          value={tradition}
          change={setTradition}
          options={[["", "All traditions"], ...traditions.map((t) => [t, t] as [string, string])]}
        />
        <label>
          Find text, version, book or source
          <input
            type="search"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="e.g. Gilgamesh, King James, Genesis, Tablet XI"
          />
        </label>
      </div>
      <CorpusHierarchy
        traditions={catalog.traditions}
        selectedTradition={tradition}
        filter={filter}
        open={open}
      />
      <CoverageNotes catalog={catalog} />
    </>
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
