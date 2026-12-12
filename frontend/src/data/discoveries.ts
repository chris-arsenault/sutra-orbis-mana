export interface MatchSynopsis {
  headline: string;
  summary: string;
  why_matched: string;
  key_difference: string;
  display_only: boolean;
  generated_by: string;
}
export interface DiscoverySideSummary {
  work_key: string;
  work_title: string;
  tradition: string;
  edition_id: string;
  span: string;
  mode: string;
  actors: string[];
}
export interface DiscoverySummary {
  id: string;
  split: string;
  track: string;
  lens: string;
  sublens: string;
  score: number;
  ratio: number | null;
  n_pairs: number | null;
  evidence: string[];
  synopsis: MatchSynopsis | null;
  left: DiscoverySideSummary;
  right: DiscoverySideSummary;
  shared_concepts: string[];
  left_preview: string;
  right_preview: string;
}
export interface DiscoveriesCounts {
  works: number;
  traditions: number;
  stories: number;
  resumptions: number;
  dossiers: number;
  dev_dossiers: number;
  held_out_dossiers: number;
  cross_dossiers: number;
  archetypes: number;
  moral_archetypes: number;
  ethics_archetypes: number;
  motif_archetypes: number;
}
export interface DiscoveriesResponse {
  generated_at: string | null;
  pipeline: string;
  method_summary: string;
  counts: DiscoveriesCounts;
  traditions: string[];
  items: DiscoverySummary[];
}
export interface DossierUnit {
  id: string;
  ref: string;
  text: string;
  words: number;
  source_unit_id: string;
  source_unit_ids: string[];
}
export interface DossierSide {
  work_key: string;
  work_title: string;
  tradition: string;
  edition_id: string;
  span: string;
  mode: string;
  start_unit_id: string;
  end_unit_id: string;
  story_id: string | null;
  parsed_words: number;
  units: DossierUnit[];
}
export interface AlignedPassage {
  score: number;
  left_ref: string;
  left_text: string;
  left_unit_id: string;
  right_ref: string;
  right_text: string;
  right_unit_id: string;
}
export interface DossierActor {
  label: string;
  mentions: number;
  epithets: string[];
  does: string[];
  undergoes: string[];
  states: string[];
}
export interface DossierComparison {
  discourse_modes: [string, string];
  shared_concepts: string[];
  left_only_concepts: string[];
  right_only_concepts: string[];
  shared_action_verbs: string[];
  left_only_verbs: string[];
  right_only_verbs: string[];
  shared_states: string[];
  left_states: string[];
  right_states: string[];
  left_actors: DossierActor[];
  right_actors: DossierActor[];
  left_places_objects: DossierActor[];
  right_places_objects: DossierActor[];
  left_mechanisms: string[];
  right_mechanisms: string[];
}
export interface Dossier {
  id: string;
  split: string;
  track: string;
  lens: string;
  sublens: string;
  score: number;
  ratio: number | null;
  null_mean: number | null;
  null_max: number | null;
  n_pairs: number | null;
  evidence: string[];
  synopsis: MatchSynopsis | null;
  left: DossierSide;
  right: DossierSide;
  aligned_pairs: AlignedPassage[];
  comparison: DossierComparison;
}
export interface ArchetypeSignature {
  shared_moral: string[];
  shared_actions: string[];
  shared_objects: string[];
  shared_concepts: string[];
}
export interface ArchetypeMember {
  story_id: string;
  tradition: string;
  work_key: string;
  work_title: string;
  edition_id: string;
  ref_span: string;
  start_unit_id: string;
  end_unit_id: string;
  mode: string;
  weight: number;
  agents: string[];
  places_objects: string[];
  moral_qualities: string[];
  excerpt: string;
}
export interface ArchetypeItem {
  id: string;
  lens: string;
  method: string;
  display_title: string;
  display_only_title: boolean;
  n_traditions: number;
  traditions: string[];
  n_stories: number;
  density: number | null;
  mean_weight: number | null;
  signature: ArchetypeSignature;
  members: ArchetypeMember[];
}
export interface ArchetypesResponse {
  generated_at: string | null;
  pipeline: string;
  counts: DiscoveriesCounts;
  traditions: string[];
  items: ArchetypeItem[];
}
export interface TraditionLensMap {
  n_components: number;
  top_tradition_pairs: [string, string, number][];
  tradition_groups: Record<string, string[]>;
  affinity_matrix: number[][];
}
export interface TraditionDivergence {
  traditions: [string, string];
  spread: number;
  ranks: Record<string, number>;
}
export interface TraditionMapResponse {
  generated_at: string | null;
  pipeline: string;
  counts: DiscoveriesCounts;
  traditions: string[];
  lenses: Record<string, TraditionLensMap>;
  cross_lens_divergences: TraditionDivergence[];
}
export interface StoryItem {
  id: string;
  story_idx: number;
  work_key: string;
  work_title: string;
  tradition: string;
  split: string;
  edition_id: string;
  edition_ids: string[];
  ref_span: string;
  mode: string;
  unit_count: number;
  word_count: number;
  start_unit_id: string;
  end_unit_id: string;
  preview: string;
  dossier_ids: string[];
}
export interface ResumptionPart {
  story_id: string | null;
  ref_span: string;
  start_unit_id: string;
  end_unit_id: string;
  preview: string;
}
export interface ResumptionItem {
  work_key: string;
  work_title: string;
  tradition: string;
  split: string;
  parts: ResumptionPart[];
  gap_units: number;
  similarity: number | null;
  bridge_score: number | null;
  shared_tokens: string[];
}
export interface WorkStories {
  work_key: string;
  work_title: string;
  tradition: string;
  split: string;
  edition_ids: string[];
  unit_count: number;
  quarantined_count: number;
  story_count: number;
  resumption_count: number;
  stories: StoryItem[];
  resumptions: ResumptionItem[];
}
export interface StoriesResponse {
  generated_at: string | null;
  works: WorkStories[];
}
