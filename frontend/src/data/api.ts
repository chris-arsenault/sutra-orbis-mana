import { useQuery } from "@tanstack/react-query";

export const API_BASE = "/api";
export type Params = Record<string, string>;
export function url(path: string, params: Params = {}) {
  return path + "?" + new URLSearchParams(params).toString();
}
export async function apiGet<T>(path: string, params: Params, signal: AbortSignal): Promise<T> {
  const res = await fetch(url(API_BASE + path, params), { signal });
  if (!res.ok) {
    const error = (await res.json()) as { error: string };
    throw new Error(error.error);
  }
  return res.json() as Promise<T>;
}
export function useResource<T>(path: string, params: Params = {}, enabled = true) {
  return useQuery({
    queryKey: [path, params],
    queryFn: ({ signal }) => apiGet<T>(path, params, signal),
    enabled,
    retry: false,
    staleTime: 30_000,
  });
}
export interface Edition {
  family: string;
  id: string;
  edition: string;
  work: string;
  tradition: string;
  language: string;
  rights: string;
  status: string;
  digest: string;
  url: string;
  total: number;
  readable: number;
  facsimile?: boolean;
  indexed: number;
  expected: number | null;
  expected_readable: number | null;
  source: string;
  run: number;
}
export interface Section {
  section: string;
  first: number;
  last: number;
  focused: number;
}
export interface Unit {
  id: string;
  edition_id: string;
  ref: string;
  text: string;
  section: string;
  pos: number;
  locator?: Record<string, unknown>;
}
export interface Span {
  id: string;
  edition_id: string;
  title: string;
  note: string;
  kind: string;
}
export interface Catalog {
  roster: { tradition: string; families: string[]; notes: string; structure: string }[];
  editions: Edition[];
  gaps: string[];
  failures: { edition_id: string; error: string }[];
  missing: Pick<Edition, "work" | "edition" | "tradition">[];
}
export interface Selection {
  id: string;
  edition: Edition;
  span: Span | null;
  composition: CompositionDetail | null;
  units: Unit[];
}
export interface CompositionSummary {
  key: string;
  edition: string;
  scale: string | null;
  origins: string[];
  first_ref: string | null;
  last_ref: string | null;
  size: number;
  discontinuous: boolean;
}
export interface Parallel {
  run: number;
  alignment: number;
  side: "left" | "right";
  other: string;
  other_edition: string;
  raw: number | null;
  normalized: number | null;
  coverage: [number | null, number | null];
  p: number | null;
  discovery: boolean | null;
}
export interface CompositionDetail extends CompositionSummary {
  evidence: Record<string, unknown>;
  gaps: { after: string; before: string; omitted: number; evidence: unknown }[];
  parents: string[];
  children: string[];
  stage: { stage: string; scope: string } | null;
  run: number;
  parallels: Parallel[];
  account: Account | null;
  relations: Relation[];
}
/** A model's cited account of a span (accounts stage); every item names the passages it rests on. */
export interface Account {
  participants: { name: string; role: string; units: string[] }[];
  events: { agent: string; action: string; patient: string; units: string[] }[];
  claims: { statement: string; units: string[] }[];
  outcomes: { statement: string; units: string[] }[];
  dropped: number;
}
/** Two accounts whose event sequences align (relations stage). */
export interface Relation {
  other: string;
  side: "left" | "right";
  pairs: [number, number, number][];
  normalized: number;
  coverage: [number, number];
  role_consistency: number | null;
  render_cosine: number;
}
export interface ContrastPoint {
  kind: "shared" | "different" | "contradictory";
  statement: string;
  left: string[];
  right: string[];
}
/** A contrast of two aligned spans, read in both orders (contrast stage). */
export interface Contrast {
  relation: string;
  agree: boolean;
  relations: [string, string];
  points: ContrastPoint[];
  points_swapped: ContrastPoint[];
  dropped: number;
}
export interface Participant {
  edition_id: string;
  id: number;
  label: string;
  type: string | null;
  mentions: number;
  units: number;
  here: string;
  unit: string;
  via: string | null;
  layer: "native" | "translation";
}
export interface AlignmentPair {
  pos: number;
  score: number | null;
  left_id: string;
  left_ref: string;
  left_text: string;
  right_id: string;
  right_ref: string;
  right_text: string;
}
export interface AlignmentDetail {
  run: number;
  alignment: number;
  left_edition: string;
  right_edition: string;
  left: string | null;
  right: string | null;
  raw: number | null;
  normalized: number | null;
  coverage: [number | null, number | null];
  evidence: Record<string, unknown>;
  pairs: AlignmentPair[];
  contrast: Contrast | null;
}
export interface Hit {
  id: string;
  title: string;
  work: string;
  edition: string;
  score: number;
}
export interface Pair {
  left: string;
  right: string;
  score: number;
}
export interface ComparisonRun {
  run: number;
  date: string;
  scores: Record<string, number | null>;
}
export interface ComparisonChanges {
  before: { run: number; date: string };
  after: { run: number; date: string };
  scores: Record<string, { before: number | null; after: number | null }>;
  units: Record<"left" | "right", { added: string[]; removed: string[] }>;
  pairs: { added: Pair[]; removed: Pair[] };
}
export interface Comparison {
  left: Selection;
  right: Selection;
  scores: Record<string, number | null>;
  space: string;
  pairs: Pair[];
  run: ComparisonRun;
  history: ComparisonRun[];
  changes: ComparisonChanges | null;
}
export interface LineageRun {
  run: number;
  stage: string;
  scope: string;
  started: string;
  finished: string | null;
  params: Record<string, unknown>;
  stats: Record<string, unknown> | null;
}
export interface Lineage {
  entity: string;
  artifact: { url: string; sha256: string; path: string };
  edition: Edition;
  runs: LineageRun[];
}
export interface Edge {
  label: string;
  src: string;
  dst: string;
  target: string;
  kind: string;
  evidence: string;
  score: number | null;
  method: string;
}
export type Open = (id: string, end?: string) => void;
