import { useState } from "react";
import {
  type DiscoveriesResponse,
  type DiscoverySummary,
  type Open,
  useResource,
} from "../data/api";
import { Resource, Select, ViewHeader } from "./SharedUI";

function trackLabel(track: string) {
  return track.startsWith("A_") ? "Ordered sequence (Track A)" : "Story match (Track B)";
}

function splitLabel(split: string) {
  return split === "held_out" ? "Held-out" : "Development";
}

function DiscoveryCard({ item, open }: { item: DiscoverySummary; open: Open }) {
  const metric =
    item.ratio !== null
      ? `${item.ratio.toFixed(2)}× shuffled null · ${item.n_pairs ?? 0} pairs`
      : `CSLS ${item.score.toFixed(3)}`;
  return (
    <article className="dossier-card">
      <div className="badge-row">
        <span className={item.split === "held_out" ? "badge badge-heldout" : "badge badge-dev"}>
          {splitLabel(item.split)}
        </span>
        <span className="eyebrow">
          {trackLabel(item.track)} · {metric}
        </span>
      </div>
      <h2>
        <button onClick={() => open("dossier/" + item.id)}>
          {item.left.work_title} ↔ {item.right.work_title}
        </button>
      </h2>
      <p className="muted">
        {item.left.tradition} ({item.left.span}) ↔ {item.right.tradition} ({item.right.span})
      </p>
      {item.shared_concepts.length > 0 && (
        <div className="chips">
          {item.shared_concepts.map((c) => (
            <span key={c} className="chip chip-shared">
              {c}
            </span>
          ))}
        </div>
      )}
      <div className="preview-pair">
        <p>
          <strong>{item.left.work_title}:</strong> {item.left_preview}
        </p>
        <p>
          <strong>{item.right.work_title}:</strong> {item.right_preview}
        </p>
      </div>
    </article>
  );
}

function DiscoveryStats({ data }: { data: DiscoveriesResponse }) {
  const { counts } = data;
  return (
    <div className="scores">
      <div>
        <small>Comparative dossiers</small>
        <strong>{counts.dossiers}</strong>
      </div>
      <div>
        <small>Development · Held-out</small>
        <strong>
          {counts.dev_dossiers} · {counts.held_out_dossiers}
        </strong>
      </div>
      <div>
        <small>Analyzed works</small>
        <strong>{counts.works}</strong>
      </div>
      <div>
        <small>Extracted stories</small>
        <strong>{counts.stories}</strong>
      </div>
      <div>
        <small>Resumptions</small>
        <strong>{counts.resumptions}</strong>
      </div>
    </div>
  );
}

type FilterState = { split: string; track: string; tradition: string; q: string };

function DiscoveryFilters({
  filters,
  traditions,
  setField,
}: {
  filters: FilterState;
  traditions: string[];
  setField: (key: keyof FilterState, value: string) => void;
}) {
  return (
    <div className="filters">
      <Select
        label="Evaluation split"
        value={filters.split}
        change={(v) => setField("split", v)}
        options={[
          ["", "All splits"],
          ["dev", "Development (17 works)"],
          ["held_out", "Held-out (10 works)"],
        ]}
      />
      <Select
        label="Discovery track"
        value={filters.track}
        change={(v) => setField("track", v)}
        options={[
          ["", "Both tracks"],
          ["A_ordered_narrative", "Ordered sequences (Track A)"],
          ["B_story_match", "Story matches (Track B)"],
        ]}
      />
      <Select
        label="Tradition"
        value={filters.tradition}
        change={(v) => setField("tradition", v)}
        options={[["", "All traditions"], ...traditions.map((t) => [t, t] as [string, string])]}
      />
      <label>
        Filter by work, actor or concept
        <input
          type="search"
          value={filters.q}
          onChange={(e) => setField("q", e.target.value)}
          placeholder="e.g. tower, heart, flood, Demeter"
        />
      </label>
    </div>
  );
}

export function DiscoveriesList({ open }: { open: Open }) {
  const [filters, setFilters] = useState<FilterState>({
    split: "",
    track: "",
    tradition: "",
    q: "",
  });
  const setField = (key: keyof FilterState, value: string) =>
    setFilters((prev) => ({ ...prev, [key]: value }));
  const query = useResource<DiscoveriesResponse>("/discoveries", filters);

  return (
    <>
      <ViewHeader title="Cross-tradition discoveries" detail="Unprompted computed comparisons" />
      <p className="muted">
        Every parallel below was discovered automatically from normalized passages and calibrated
        geometry without hand-labelled themes or curated parallels. Similarity is structural and
        textual, never a claim of historical influence.
      </p>
      <DiscoveryFilters
        filters={filters}
        traditions={query.data?.traditions ?? []}
        setField={setField}
      />
      <Resource query={query}>
        {(data) => (
          <>
            <DiscoveryStats data={data} />
            {!data.items.length && (
              <p className="empty-state">
                No comparative dossiers match these filters yet. Clear a filter or generate the
                discovery snapshot.
              </p>
            )}
            <div className="dossier-grid">
              {data.items.map((item) => (
                <DiscoveryCard key={item.id} item={item} open={open} />
              ))}
            </div>
          </>
        )}
      </Resource>
    </>
  );
}
