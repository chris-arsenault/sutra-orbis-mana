import { useState } from "react";
import {
  type Open,
  type ResumptionItem,
  type StoriesResponse,
  type StoryItem,
  type WorkStories,
  useResource,
} from "../data/api";
import { storyHeadline } from "../data/format";
import { Resource, Select, ViewHeader } from "./SharedUI";

const MODES: [string, string][] = [
  ["", "All discourse modes"],
  ["narrative", "Narrative"],
  ["dialogue_narrative", "Dialogue narrative"],
  ["catalogue", "Catalogue / genealogy"],
  ["injunction", "Injunction / law"],
  ["aphorism", "Aphorism / proverb"],
  ["invocation", "Invocation / hymn"],
  ["exposition", "Exposition"],
];

function modeLabel(mode: string) {
  return mode.replace(/_/g, " ");
}

function ResumptionsList({ items, open }: { items: ResumptionItem[]; open: Open }) {
  if (!items.length) return null;
  return (
    <details>
      <summary>Interrupted-story resumptions · {items.length}</summary>
      <div className="resumption-list">
        {items.map((r, idx) => (
          <div key={`${r.work_key}-r-${idx}`} className="resumption-card">
            <p className="eyebrow">
              {r.gap_units} skipped units
              {r.similarity !== null && ` · similarity ${r.similarity.toFixed(3)}`}
            </p>
            {r.shared_tokens.length > 0 && (
              <div className="chips">
                {r.shared_tokens.map((t) => (
                  <span key={t} className="chip chip-shared">
                    {t}
                  </span>
                ))}
              </div>
            )}
            {r.parts.map((part, pIdx) => (
              <p key={`${part.ref_span}-${pIdx}`}>
                <button
                  className="ref"
                  onClick={() => open(part.story_id ?? part.start_unit_id)}
                >
                  Part {pIdx + 1}: {part.ref_span}
                </button>
                {part.preview}
              </p>
            ))}
          </div>
        ))}
      </div>
    </details>
  );
}

function StoryRow({ story, open }: { story: StoryItem; open: Open }) {
  return (
    <li>
      <div className="badge-row">
        <span className="badge badge-mode">{modeLabel(story.mode)}</span>
        <span className="eyebrow">
          {story.ref_span} · {story.word_count.toLocaleString()} words
        </span>
      </div>
      <button onClick={() => open(story.id)}>
        {storyHeadline(story.preview, story.ref_span)}
      </button>
      <div className="pager">
        <button onClick={() => open("edition/" + story.edition_id, story.start_unit_id)}>
          Read in edition
        </button>
        {story.dossier_ids.map((did) => (
          <button key={did} className="primary" onClick={() => open("dossier/" + did)}>
            Open comparative dossier
          </button>
        ))}
      </div>
    </li>
  );
}

function WorkSection({ work, open }: { work: WorkStories; open: Open }) {
  return (
    <section className="work-stories">
      <div className="badge-row">
        <span className={work.split === "held_out" ? "badge badge-heldout" : "badge badge-dev"}>
          {work.split === "held_out" ? "Held-out" : "Development"}
        </span>
        <span className="eyebrow">
          {work.tradition} · {work.story_count} stories · {work.resumption_count} resumptions
        </span>
      </div>
      <h2>{work.work_title}</h2>
      <ResumptionsList items={work.resumptions} open={open} />
      <details open={work.story_count <= 20}>
        <summary>Extracted episodes · {work.story_count}</summary>
        <ul className="edges">
          {work.stories.map((st) => (
            <StoryRow key={st.id} story={st} open={open} />
          ))}
        </ul>
      </details>
    </section>
  );
}

export function StoriesExplorer({ open }: { open: Open }) {
  const [split, setSplit] = useState("");
  const [mode, setMode] = useState("");
  const [workKey, setWorkKey] = useState("");
  const allQuery = useResource<StoriesResponse>("/stories", { split, mode, work: workKey });
  const optionsQuery = useResource<StoriesResponse>("/stories");

  const workOptions: [string, string][] = [
    ["", "All analyzed works"],
    ...(optionsQuery.data?.works ?? []).map(
      (w) => [w.work_key, `${w.work_title} (${w.tradition})`] as [string, string]
    ),
  ];

  return (
    <>
      <ViewHeader title="Extracted stories" detail="Blind segmentation & discourse modes" />
      <p className="muted">
        Episodes found blindly from text geometry and lexical continuity without chapter headings.
        Each episode is profiled by discourse mode so catalogues and genealogies are separated from
        narratives automatically.
      </p>
      <div className="filters">
        <Select
          label="Evaluation split"
          value={split}
          change={setSplit}
          options={[
            ["", "All splits"],
            ["dev", "Development"],
            ["held_out", "Held-out"],
          ]}
        />
        <Select label="Work" value={workKey} change={setWorkKey} options={workOptions} />
        <Select label="Discourse mode" value={mode} change={setMode} options={MODES} />
      </div>
      <Resource query={allQuery}>
        {(data) => (
          <>
            {!data.works.length && (
              <p className="empty-state">No extracted stories match these filters.</p>
            )}
            {data.works.map((w) => (
              <WorkSection key={w.work_key} work={w} open={open} />
            ))}
          </>
        )}
      </Resource>
    </>
  );
}

export function EditionStories({ editionId, open }: { editionId: string; open: Open }) {
  const query = useResource<StoriesResponse>("/stories", { edition: editionId });
  if (!query.data || !query.data.works.length) return null;
  const work = query.data.works[0];
  return (
    <details className="edition-stories">
      <summary>
        Blindly extracted stories · {work.story_count} episodes
        {work.resumption_count > 0 && ` · ${work.resumption_count} resumptions`}
      </summary>
      <ResumptionsList items={work.resumptions} open={open} />
      <ul className="edges">
        {work.stories.map((st) => (
          <StoryRow key={st.id} story={st} open={open} />
        ))}
      </ul>
    </details>
  );
}
