import { useState } from "react";
import {
  type DiscoveriesResponse,
  type DiscoverySummary,
  type MatchSynopsis,
  type Open,
  useResource,
} from "../data/api";
import { Resource, Select, ViewHeader } from "./SharedUI";

const LENS_TABS: [string, string][] = [
  ["", "All lenses"],
  ["moral", "Theme & moral"],
  ["plot", "Plot & action"],
  ["motif", "Concrete motif"],
];

function sublensLabel(sublens: string, track: string) {
  if (sublens === "moral_implicit") return "Implicit moral (M8)";
  if (sublens === "moral_explicit") return "Explicit ethics (M4b)";
  if (sublens === "plot_ordered" || track.startsWith("A_")) return "Ordered plot (Track A)";
  if (sublens === "plot_action") return "Action & causal (M3)";
  if (sublens === "motif_concrete") return "Concrete motif (M6b)";
  return track;
}

function splitLabel(split: string) {
  if (split === "held_out") return "Held-out";
  if (split === "cross") return "Cross-split";
  return "Development";
}

function CardSynopsis({ synopsis }: { synopsis: MatchSynopsis | null }) {
  if (!synopsis) return null;
  return (
    <div className="card-synopsis">
      <div className="badge-row">
        <span
          className="badge badge-display"
          title="Post-processing reading aid explaining this computed match; never used in scoring."
        >
          Display synopsis
        </span>
        <strong>{synopsis.headline}</strong>
      </div>
      <p>{synopsis.summary}</p>
    </div>
  );
}

function DiscoveryCard({ item, open }: { item: DiscoverySummary; open: Open }) {
  const metric =
    item.ratio !== null
      ? `${item.ratio.toFixed(2)}× null · ${item.n_pairs ?? 0} pairs`
      : `score ${item.score.toFixed(3)}`;
  const badgeClass =
    item.split === "held_out"
      ? "badge badge-heldout"
      : item.split === "cross"
        ? "badge badge-mode"
        : "badge badge-dev";
  return (
    <article className="dossier-card">
      <div className="badge-row">
        <span className={badgeClass}>{splitLabel(item.split)}</span>
        <span className="eyebrow">
          {sublensLabel(item.sublens, item.track)} · {metric}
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
      <CardSynopsis synopsis={item.synopsis} />
      {item.evidence.length > 0 && (
        <div className="chips">
          {item.evidence.slice(0, 4).map((ev) => (
            <span key={ev} className="chip">
              {ev}
            </span>
          ))}
        </div>
      )}
      {item.shared_concepts.length > 0 && (
        <div className="chips">
          {item.shared_concepts.slice(0, 6).map((c) => (
            <span key={c} className="chip chip-shared">
              {c}
            </span>
          ))}
        </div>
      )}
      {!item.synopsis && (
        <div className="preview-pair">
          <p>
            <strong>{item.left.work_title}:</strong> {item.left_preview}
          </p>
          <p>
            <strong>{item.right.work_title}:</strong> {item.right_preview}
          </p>
        </div>
      )}
    </article>
  );
}

function DiscoveryStats({ data }: { data: DiscoveriesResponse }) {
  const { counts } = data;
  return (
    <div className="scores">
      <div>
        <small>3-lens dossiers</small>
        <strong>{counts.dossiers}</strong>
      </div>
      <div>
        <small>Dev · Held-out · Cross</small>
        <strong>
          {counts.dev_dossiers} · {counts.held_out_dossiers} · {counts.cross_dossiers ?? 0}
        </strong>
      </div>
      <div>
        <small>Traditions · Works</small>
        <strong>
          {counts.traditions ?? data.traditions.length} · {counts.works}
        </strong>
      </div>
      <div>
        <small>Extracted stories</small>
        <strong>{counts.stories}</strong>
      </div>
    </div>
  );
}

type FilterState = { split: string; lens: string; tradition: string; q: string };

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
          ["dev", "Development"],
          ["held_out", "Held-out"],
          ["cross", "Cross-split"],
        ]}
      />
      <Select
        label="Tradition"
        value={filters.tradition}
        change={(v) => setField("tradition", v)}
        options={[["", "All traditions"], ...traditions.map((t) => [t, t] as [string, string])]}
      />
      <label>
        Filter by work, actor, concept or evidence
        <input
          type="search"
          value={filters.q}
          onChange={(e) => setField("q", e.target.value)}
          placeholder="e.g. flood, dance, sword, Demeter"
        />
      </label>
    </div>
  );
}

export function DiscoveriesList({ open }: { open: Open }) {
  const [filters, setFilters] = useState<FilterState>({
    split: "",
    lens: "",
    tradition: "",
    q: "",
  });
  const setField = (key: keyof FilterState, value: string) =>
    setFilters((prev) => ({ ...prev, [key]: value }));
  const query = useResource<DiscoveriesResponse>("/discoveries", filters);

  return (
    <>
      <ViewHeader title="3-lens pairwise discoveries" detail="Independent verified comparisons" />
      <p className="muted">
        Each comparison is computed and verified under one of three algorithmic lenses — Theme &amp;
        Moral, Plot &amp; Action, or Concrete Motif. Plain-English synopses are post-processing
        reading aids explaining what each passage says and why the lens matched them; they never
        enter scoring or clustering.
      </p>
      <div className="tabs" role="group" aria-label="Similarity lens">
        {LENS_TABS.map(([key, label]) => (
          <button
            key={key || "all"}
            aria-pressed={filters.lens === key}
            onClick={() => setField("lens", key)}
          >
            {label}
          </button>
        ))}
      </div>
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
              <p className="empty-state">No comparative dossiers match these filters.</p>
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
