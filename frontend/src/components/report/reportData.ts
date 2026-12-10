export interface ReportChapterMeta {
  slug: string;
  num: string;
  title: string;
  shortTitle: string;
  summary: string;
}

export const REPORT_CHAPTERS: ReportChapterMeta[] = [
  {
    slug: "overview",
    num: "01",
    title: "Overview & key findings",
    shortTitle: "Overview",
    summary: "What Sutra measures, headline numbers across 16 traditions, and how the pieces fit.",
  },
  {
    slug: "corpus",
    num: "02",
    title: "Corpus cleaning & blind story extraction",
    shortTitle: "Corpus & R1",
    summary: "Fixing 58× unit-size noise, vector anisotropy, ancient languages, and unsupervised segmentation.",
  },
  {
    slug: "methods",
    num: "03",
    title: "Why raw similarity failed: the 8-method test",
    shortTitle: "8-method test",
    summary: "Head-to-head comparison of vector and symbolic methods, actor hygiene, and trap rejection.",
  },
  {
    slug: "archetypes",
    num: "04",
    title: "Findings: multi-tradition human-condition archetypes",
    shortTitle: "Archetypes",
    summary: "19 clusters across 3–6 independent traditions, tradition-balanced NMF, and blind held-out proof.",
  },
  {
    slug: "traditions",
    num: "05",
    title: "Tradition geometry across lenses",
    shortTitle: "Tradition map",
    summary: "How 16 traditions regroup depending on whether you compare morals, ethics, or physical motifs.",
  },
  {
    slug: "limits",
    num: "06",
    title: "Limits, blind spots & next research directions",
    shortTitle: "Limits & next",
    summary: "Where methods still break, translation and rights caveats, and four concrete next paths.",
  },
];

export interface TraditionVolume {
  tradition: string;
  works: number;
  stories: number;
  words: number;
}

export const TRADITION_VOLUMES: TraditionVolume[] = [
  { tradition: "Islam", works: 1, stories: 141, words: 154_958 },
  { tradition: "Shinto", works: 1, stories: 94, words: 138_571 },
  { tradition: "Norse", works: 2, stories: 93, words: 89_960 },
  { tradition: "Taoism", works: 2, stories: 92, words: 94_963 },
  { tradition: "Judaism", works: 2, stories: 84, words: 63_766 },
  { tradition: "Christianity", works: 2, stories: 70, words: 37_999 },
  { tradition: "Egyptian", works: 1, stories: 44, words: 50_178 },
  { tradition: "Mesopotamian", works: 4, stories: 42, words: 31_326 },
  { tradition: "Buddhism", works: 3, stories: 36, words: 25_614 },
  { tradition: "Mesoamerican", works: 1, stories: 35, words: 38_719 },
  { tradition: "Zoroastrianism", works: 2, stories: 33, words: 51_895 },
  { tradition: "Mandaeism", works: 1, stories: 24, words: 39_909 },
  { tradition: "Confucianism", works: 1, stories: 17, words: 22_282 },
  { tradition: "Greek & Roman", works: 2, stories: 16, words: 14_869 },
  { tradition: "Hinduism", works: 1, stories: 12, words: 18_571 },
  { tradition: "Jainism", works: 1, stories: 10, words: 17_716 },
];

export interface GranularitySample {
  work: string;
  rawMedian: number;
  cleanMedian: number;
  note: string;
}

export const GRANULARITY_SAMPLES: GranularitySample[] = [
  { work: "Mandaean Book of John", rawMedian: 407, cleanMedian: 54, note: "whole book pages → paragraphs" },
  { work: "Nihon Shoki Vol. I", rawMedian: 377, cleanMedian: 62, note: "multi-event pages → clauses" },
  { work: "Uttarādhyayana (Jain)", rawMedian: 191, cleanMedian: 49, note: "OCR-flagged pages → chunks" },
  { work: "Genesis (JPS)", rawMedian: 27, cleanMedian: 27, note: "already verse-scale" },
  { work: "Gilgamesh XI", rawMedian: 8, cleanMedian: 28, note: "short poetic lines → sentences" },
  { work: "Hesiod Theogony (Greek)", rawMedian: 7, cleanMedian: 36, note: "single lines → 5-line blocks" },
];

export interface LanguageRecovery {
  pair: string;
  rawTop1: number;
  calTop1: number;
  calTop5: number;
}

export const LANGUAGE_RECOVERY: LanguageRecovery[] = [
  { pair: "Hebrew Genesis ↔ JPS", rawTop1: 95, calTop1: 99, calTop5: 100 },
  { pair: "Koine Greek Mark ↔ KJV", rawTop1: 96, calTop1: 99, calTop5: 100 },
  { pair: "Pāli DN 16 ↔ English", rawTop1: 60, calTop1: 70, calTop5: 90 },
  { pair: "Pāli MN 26 ↔ English", rawTop1: 45, calTop1: 60, calTop5: 85 },
  { pair: "Epic Greek Hesiod ↔ En", rawTop1: 31, calTop1: 46, calTop5: 70 },
];

export type CellTone = "hit" | "mid" | "reject" | "fail";

export interface MethodProbeRow {
  probe: string;
  kind: "genuine" | "trap";
  dossierId: string;
  cells: { label: string; tone: CellTone }[];
}

export const METHOD_COLUMNS = [
  "M1 Raw",
  "M7 Masked",
  "M8 Moral",
  "M2 Plot SW",
  "M3 Action",
  "M4b Ethics",
  "M6b Motif",
  "M5 Coref",
];

export const METHOD_SCORECARD: MethodProbeRow[] = [
  {
    probe: "Jealous brothers (Gen 37 ↔ Popol Vuh)",
    kind: "genuine",
    dossierId: "r2:moral_implicit:01:gen-jps--popol",
    cells: [
      { label: "—", tone: "mid" },
      { label: "—", tone: "mid" },
      { label: "#1", tone: "hit" },
      { label: "—", tone: "mid" },
      { label: "—", tone: "mid" },
      { label: "reject", tone: "reject" },
      { label: "reject", tone: "reject" },
      { label: "—", tone: "mid" },
    ],
  },
  {
    probe: "Hubris & tongues (Popol Vuh ↔ Prose Edda)",
    kind: "genuine",
    dossierId: "r2:moral_implicit:04:popol--prose-edda",
    cells: [
      { label: "#33", tone: "mid" },
      { label: "#11", tone: "hit" },
      { label: "#2", tone: "hit" },
      { label: "reject", tone: "reject" },
      { label: "#5,632", tone: "mid" },
      { label: "reject", tone: "reject" },
      { label: "reject", tone: "reject" },
      { label: "1.20×", tone: "mid" },
    ],
  },
  {
    probe: "The Flood (Gen 6–8 ↔ Gilgamesh XI)",
    kind: "genuine",
    dossierId: "",
    cells: [
      { label: "#5", tone: "hit" },
      { label: "#2", tone: "hit" },
      { label: "#3", tone: "hit" },
      { label: "#1 (2.4×)", tone: "hit" },
      { label: "#1,211", tone: "mid" },
      { label: "reject", tone: "reject" },
      { label: "reject", tone: "reject" },
      { label: "1.50×", tone: "hit" },
    ],
  },
  {
    probe: "Fall of first couple (Gen 2–4 ↔ Bundahishn)",
    kind: "genuine",
    dossierId: "r2:moral_implicit:07:gen-jps--bundahishn",
    cells: [
      { label: "#376", tone: "mid" },
      { label: "#83", tone: "mid" },
      { label: "#4", tone: "hit" },
      { label: "reject", tone: "reject" },
      { label: "#4,499", tone: "mid" },
      { label: "reject", tone: "reject" },
      { label: "#392", tone: "mid" },
      { label: "1.36×", tone: "hit" },
    ],
  },
  {
    probe: "Wise & free sage (Dhammapada ↔ Dao)",
    kind: "genuine",
    dossierId: "",
    cells: [
      { label: "#18,946", tone: "mid" },
      { label: "#9,415", tone: "mid" },
      { label: "#21,054", tone: "mid" },
      { label: "reject", tone: "reject" },
      { label: "#14,454", tone: "mid" },
      { label: "#6", tone: "hit" },
      { label: "reject", tone: "reject" },
      { label: "reject", tone: "reject" },
    ],
  },
  {
    probe: "Dance → royal desire (Popol Vuh ↔ Mark 6)",
    kind: "genuine",
    dossierId: "r2:plot_action:10:popol--mark",
    cells: [
      { label: "#9,947", tone: "mid" },
      { label: "#4,578", tone: "mid" },
      { label: "#11,304", tone: "mid" },
      { label: "reject", tone: "reject" },
      { label: "#1", tone: "hit" },
      { label: "reject", tone: "reject" },
      { label: "reject", tone: "reject" },
      { label: "1.18×", tone: "mid" },
    ],
  },
  {
    probe: "Babel (Gen 11 ↔ Prose Edda Foreword)",
    kind: "genuine",
    dossierId: "dev:A:01:gen-jps--prose-edda",
    cells: [
      { label: "#5,224", tone: "mid" },
      { label: "#716", tone: "mid" },
      { label: "#14,365", tone: "mid" },
      { label: "reject*", tone: "reject" },
      { label: "#3,074", tone: "mid" },
      { label: "reject", tone: "reject" },
      { label: "reject", tone: "reject" },
      { label: "1.71×", tone: "hit" },
    ],
  },
  {
    probe: "TRAP: Bread & loaves (Mark 8 ↔ Dead 52)",
    kind: "trap",
    dossierId: "",
    cells: [
      { label: "#3 FAIL", tone: "fail" },
      { label: "#1 FAIL", tone: "fail" },
      { label: "#27", tone: "mid" },
      { label: "reject", tone: "hit" },
      { label: "#8,207", tone: "hit" },
      { label: "reject", tone: "hit" },
      { label: "reject", tone: "hit" },
      { label: "reject", tone: "hit" },
    ],
  },
  {
    probe: "TRAP: Flowers & ants (Popol ↔ Dham 47)",
    kind: "trap",
    dossierId: "",
    cells: [
      { label: "#2 FAIL", tone: "fail" },
      { label: "#4 FAIL", tone: "fail" },
      { label: "#22", tone: "mid" },
      { label: "reject", tone: "hit" },
      { label: "#45", tone: "mid" },
      { label: "reject", tone: "hit" },
      { label: "reject", tone: "hit" },
      { label: "reject", tone: "hit" },
    ],
  },
  {
    probe: "TRAP: Foot collision (Bundahishn ↔ Dead)",
    kind: "trap",
    dossierId: "",
    cells: [
      { label: "#20,348", tone: "hit" },
      { label: "#26,715", tone: "hit" },
      { label: "#13,681", tone: "hit" },
      { label: "reject", tone: "hit" },
      { label: "#7,801", tone: "hit" },
      { label: "reject", tone: "hit" },
      { label: "reject", tone: "hit" },
      { label: "reject", tone: "hit" },
    ],
  },
];
