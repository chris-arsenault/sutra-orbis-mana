import { useState } from "react";
import { useResource, type Catalog, type Section, type Unit } from "../data/api";
import { formatSectionLabel } from "../data/format";
import { Resource, Select } from "./SharedUI";

export function ChooseComparison({
  catalog,
  choose,
}: {
  catalog: Catalog;
  choose: (key: string) => void;
}) {
  const [edition, setEdition] = useState("");
  const [section, setSection] = useState("");
  const sections = useResource<Section[]>("/sections", { edition }, !!edition);
  const currentSection = section || sections.data?.[0]?.section || "";
  const units = useResource<Unit[]>(
    "/units",
    { edition, section: currentSection },
    !!currentSection
  );
  return (
    <details>
      <summary>Choose a comparison text</summary>
      <div className="filters">
        <Select
          label="Choose comparison edition"
          value={edition}
          change={(v) => {
            setEdition(v);
            setSection("");
          }}
          options={[
            ["", "Choose edition"],
            ...catalog.editions.map((e) => [e.id, e.work + " · " + e.edition] as [string, string]),
          ]}
        />
        {edition && (
          <Resource query={sections}>
            {(items) => (
              <Select
                label="Comparison section"
                value={currentSection}
                change={setSection}
                options={items.map((s) => [s.section, formatSectionLabel(s.section)])}
              />
            )}
          </Resource>
        )}
        {edition && currentSection && (
          <Resource query={units}>
            {(rows) => (
              <Select
                label="Compare a reference"
                value=""
                change={choose}
                options={[
                  ["", "Choose reference"],
                  ...rows.map((u) => [u.id, u.ref] as [string, string]),
                ]}
              />
            )}
          </Resource>
        )}
      </div>
    </details>
  );
}
