import { useState } from "react";
import {
  type ArchetypeItem,
  type ArchetypeMember,
  type ArchetypeSignature,
  type ArchetypesResponse,
  type Open,
  useResource,
} from "../data/api";
import { Resource, Select, ViewHeader } from "./SharedUI";

const LENS_TABS: [string, string][] = [
  ["", "All lenses"],
  ["moral", "Theme & moral (NMF)"],
  ["ethics", "Explicit ethics (2-core)"],
  ["motif", "Concrete motifs (2-core)"],
];

function lensName(lens: string) {
  if (lens === "moral") return "Theme & moral";
  if (lens === "ethics") return "Explicit ethics";
  if (lens === "motif") return "Concrete motif";
  return lens;
}

function cleanSigToken(raw: string) {
  const m = raw.match(/^(?:[a-z]+:)?(?:[a-z]+:)?(.+?)\((\d+T)\)$/);
  if (!m) return raw;
  return `${m[1].replace(/_/g, " ").toLowerCase()} · ${m[2]}`;
}

function SignatureChips({ sig }: { sig: ArchetypeSignature }) {
  const tokens = [
    ...sig.shared_concepts.slice(0, 4),
    ...sig.shared_objects.slice(0, 4),
    ...sig.shared_moral.slice(0, 3),
    ...sig.shared_actions.slice(0, 3),
  ].slice(0, 8);
  if (!tokens.length) return null;
  return (
    <div className="chips" aria-label="Computed shared signature">
      {tokens.map((t) => (
        <span key={t} className="chip chip-shared">
          {cleanSigToken(t)}
        </span>
      ))}
    </div>
  );
}

function MemberCard({ member, open }: { member: ArchetypeMember; open: Open }) {
  return (
    <div className="member-card">
      <div className="badge-row">
        <span className="eyebrow">{member.tradition}</span>
        <span className="badge badge-mode">{member.mode.replace(/_/g, " ")}</span>
      </div>
      <h3>
        <button onClick={() => open("edition/" + member.edition_id, member.start_unit_id)}>
          {member.work_title}
        </button>
      </h3>
      <small>{member.ref_span}</small>
      <p className="member-excerpt">{member.excerpt}…</p>
      {member.agents.length > 0 && (
        <small>
          <strong>Agents:</strong> {member.agents.join(", ")}
        </small>
      )}
      {member.places_objects.length > 0 && (
        <small>
          <strong>Places & objects:</strong> {member.places_objects.join(", ")}
        </small>
      )}
    </div>
  );
}

function ArchetypeCard({ item, open }: { item: ArchetypeItem; open: Open }) {
  return (
    <article className="archetype-card">
      <div className="badge-row">
        <span className="badge badge-dev">{item.n_traditions} independent traditions</span>
        <span className="badge badge-mode">{lensName(item.lens)}</span>
        {item.display_only_title && (
          <span
            className="badge badge-display"
            title="Human-readable display title assigned after analysis; never used in computation."
          >
            Display label
          </span>
        )}
        <span className="eyebrow">
          {item.method === "symmetric_nmf"
            ? `${item.n_stories} stories · tradition-balanced NMF`
            : `density ${(item.density ?? 0).toFixed(2)} · 2-core`}
        </span>
      </div>
      <h2>{item.display_title}</h2>
      <p className="muted">{item.traditions.join(" · ")}</p>
      <SignatureChips sig={item.signature} />
      <div className="archetype-members">
        {item.members.map((m) => (
          <MemberCard key={`${item.id}-${m.story_id}`} member={m} open={open} />
        ))}
      </div>
    </article>
  );
}

function ArchetypeStats({ data }: { data: ArchetypesResponse }) {
  const { counts } = data;
  return (
    <div className="scores">
      <div>
        <small>Multi-tradition archetypes</small>
        <strong>{counts.archetypes ?? data.items.length}</strong>
      </div>
      <div>
        <small>Independent traditions</small>
        <strong>{counts.traditions ?? data.traditions.length}</strong>
      </div>
      <div>
        <small>Theme & moral · Ethics · Motif</small>
        <strong>
          {counts.moral_archetypes ?? 0} · {counts.ethics_archetypes ?? 0} ·{" "}
          {counts.motif_archetypes ?? 0}
        </strong>
      </div>
      <div>
        <small>Analyzed works · stories</small>
        <strong>
          {counts.works} · {counts.stories}
        </strong>
      </div>
    </div>
  );
}

export function ArchetypesView({
  initialTradition,
  open,
}: {
  initialTradition: string;
  open: Open;
}) {
  const [lens, setLens] = useState("");
  const [tradition, setTradition] = useState(initialTradition);
  const [q, setQ] = useState("");
  const query = useResource<ArchetypesResponse>("/archetypes", { lens, tradition, q });

  return (
    <>
      <ViewHeader
        title="Cross-tradition archetypes"
        detail="Fundamental components across 3 to 6 independent traditions"
      />
      <p className="muted">
        Computed solely from cross-tradition edges (zero within-tradition links, zero
        Abrahamic-internal links) using tradition-balanced Symmetric NMF and 2-core community
        detection. Display labels are post-processing reading aids and never enter the analysis.
      </p>
      <div className="tabs" role="group" aria-label="Archetype lens">
        {LENS_TABS.map(([key, label]) => (
          <button key={key || "all"} aria-pressed={lens === key} onClick={() => setLens(key)}>
            {label}
          </button>
        ))}
      </div>
      <div className="filters">
        <Select
          label="Tradition"
          value={tradition}
          change={setTradition}
          options={[
            ["", "All traditions"],
            ...(query.data?.traditions ?? []).map((t) => [t, t] as [string, string]),
          ]}
        />
        <label>
          Search archetypes, concepts or passages
          <input
            type="search"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="e.g. death, light, rebellion, tree"
          />
        </label>
      </div>
      <Resource query={query}>
        {(data) => (
          <>
            <ArchetypeStats data={data} />
            {!data.items.length && (
              <p className="empty-state">No archetypes match these filters.</p>
            )}
            <div className="archetype-list">
              {data.items.map((item) => (
                <ArchetypeCard key={item.id} item={item} open={open} />
              ))}
            </div>
          </>
        )}
      </Resource>
    </>
  );
}
