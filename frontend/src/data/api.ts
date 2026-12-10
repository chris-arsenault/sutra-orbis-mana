import { useQuery } from "@tanstack/react-query";

interface RuntimeConfig {
  apiBaseUrl: string;
  cognitoUserPoolId: string;
  cognitoClientId: string;
}

declare global {
  interface Window {
    __APP_CONFIG__: Partial<RuntimeConfig> | undefined;
  }
}

const runtimeConfig = typeof window !== "undefined" ? window.__APP_CONFIG__ : undefined;
const apiOrigin = (runtimeConfig?.apiBaseUrl ?? "").replace(/\/+$/, "");

let authTokenProvider: (() => Promise<string | null>) | null = null;
export function setAuthTokenProvider(provider: (() => Promise<string | null>) | null) {
  authTokenProvider = provider;
}

export const API_ORIGIN = apiOrigin;
export const API_BASE = `${apiOrigin}/api`;
export type Params = Record<string, string>;
export function url(path: string, params: Params = {}) {
  const clean = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== ""));
  const qs = new URLSearchParams(clean).toString();
  return qs ? `${path}?${qs}` : path;
}
export async function apiGet<T>(path: string, params: Params, signal: AbortSignal): Promise<T> {
  const headers: Record<string, string> = {};
  if (authTokenProvider) {
    const token = await authTokenProvider();
    if (token) headers.Authorization = `Bearer ${token}`;
  }
  const res = await fetch(url(API_BASE + path, params), { signal, headers });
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
  split: string | undefined;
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
export interface CatalogSource extends Edition {
  part_label: string;
  part_order: number;
  canonical_part: string;
}
export interface CatalogVersion {
  id: string;
  label: string;
  language: string;
  is_primary_analysis: boolean;
  source_count: number;
  readable: number;
  indexed: number;
  splits: string[];
  canonical_parts: string[];
  sources: CatalogSource[];
}
export interface CatalogText {
  id: string;
  title: string;
  tradition: string;
  lineage: string;
  version_count: number;
  source_count: number;
  readable: number;
  indexed: number;
  languages: string[];
  has_overlapping_versions: boolean;
  versions: CatalogVersion[];
}
export interface CatalogTradition {
  tradition: string;
  lineage: string;
  notes: string;
  structure: string;
  text_count: number;
  version_count: number;
  source_count: number;
  readable: number;
  texts: CatalogText[];
}
export interface Catalog {
  roster: { tradition: string; families: string[]; notes: string; structure: string }[];
  traditions: CatalogTradition[];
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
  relations: Relation[];
}
/** An argument of an extracted event: its dependency role, words and participant chain. */
export interface EventArgument {
  role: string;
  lemma: string;
  text: string;
  chain: number | null;
  inherited: boolean;
  unit: string;
  start: number;
  stop: number;
  label: string | null;
}
/** A predicate with its arguments, read from a dependency parse (entities stage). */
export interface EventItem {
  edition_id: string;
  id: number;
  unit: string;
  start: number;
  stop: number;
  lemma: string;
  text: string;
  layer: "native" | "translation";
  features: {
    polarity: "positive" | "negative";
    voice: "active" | "passive";
    tense: string | null;
    mood: string | null;
    verb_form: string | null;
    modal: string[];
    copula: boolean;
    lead: string | null;
  };
  args: EventArgument[];
  links: { rel: string; to: number; mark: string[] }[];
  via: string | null;
}
/** An event as an analysis cites it: where its predicate stands in the source text. */
export interface CitedEvent {
  event: number;
  unit: string;
  start: number;
  stop: number;
  text: string;
  lemma: string;
}
type Side = "left" | "right";
/** Mood and modal auxiliaries of an event. */
type Modality = [string | null, string[]];
/** A structural difference of an event alignment, cited on both sides. */
export type Difference = { left: CitedEvent[]; right: CitedEvent[] } & (
  | { kind: "polarity"; values: [string, string] }
  | { kind: "modality"; values: [Modality, Modality] }
  | { kind: "reversal"; roles: [string, string][] }
  | { kind: "substitution"; role: string; chains: [number, number]; mapped_to: [number | null, number | null] }
  | { kind: "unmatched argument"; role: string; side: Side; chain: number }
  | { kind: "omission"; side: Side }
  | { kind: "continuation" }
);
/** A structure-mapping alignment of two event sequences with its participant mapping and
 * differences (contrast and relations stages). */
export interface EventComparison {
  pairs: [number, number, number][];
  score: number;
  normalized: number;
  coverage: [number, number];
  mapping: [number, number, number][];
  iterations: number;
  converged: boolean;
  preserved_links: number;
  aligned: { left: CitedEvent; right: CitedEvent; score: number }[];
  differences: Difference[];
  via: [string | null, string | null];
  labels: [Record<string, string | null>, Record<string, string | null>];
}
export type Contrast = EventComparison;
/** Two compositions in different editions whose event sequences align (relations stage). */
export interface Relation extends EventComparison {
  other: string;
  side: "left" | "right";
  left: string;
  right: string;
  retrieval: number;
  shuffled: { z: number | null; p: number | null; mean: number | null; null: number };
  p: number | null;
  discovery: boolean;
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
export * from "./discoveries";
