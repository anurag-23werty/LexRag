export type ActId = "constitution" | "bns" | "bnss" | "bsa";

export interface Citation {
  marker: number;
  act: string | null;
  reference: string;
  ref: string | null;
  quote: string;
}
export interface Answer {
  answerable: boolean;
  answer: string;
  citations: Citation[];
  confidence: "high" | "medium" | "low";
  grounded: boolean;
  dropped_citations: number;
  uncited?: string[]; // absent in answers saved before December 2026
  unsupported?: string[]; // cited sentences the number rule or the NLI model didn't find in their sections
  to_check?: { sentence: string; sources: number[]; parts?: string[] }[]; // left for the NLI model, which the browser runs on request
}
export interface Source {
  n: number;
  chunk_id: number;
  label: string;
  ref: string | null;
  act: string | null;
  content: string;
}
export interface AnswerEvent {
  message_id: number;
  answer: Answer;
  sources: Source[];
  trace: { route?: string; cached?: boolean; degraded?: string; memory?: number };
  pipeline: string;
  latency_ms: number;
}
export interface StageEvent {
  node: string;
  standalone?: string | null;
  route?: string;
  acts?: string[] | null;
  sub_questions?: string[];
  attempt?: number;
  top?: string[];
  relevant?: number | null;
  of?: number;
  query?: string | null;
}

export interface Entry {
  slug: string;
  label: string;
  title: string;
}
export interface Contents {
  act: ActId;
  title: string;
  source_url: string | null;
  items: (Entry & { group: string })[];
}
export interface LinkedEntry extends Entry {
  act: ActId;
}

export interface Provision extends Entry {
  act: ActId;
  act_title: string;
  ref: string;
  group: string;
  page: number | null;
  source_url: string | null;
  body: string;
  note?: string | null;
  refers_to?: LinkedEntry[];
  referred_by?: LinkedEntry[];
  prev: Entry | null;
  next: Entry | null;
}

export interface UploadedDoc {
  id: number;
  title: string;
  status: "indexing" | "ready" | "failed";
  error: string | null;
  n_pages: number | null;
}

export interface SavedConversation {
  id: string;
  title: string | null;
  questions: number;
  updated_at: string;
}
export interface SavedMessage {
  id: number;
  role: "user" | "assistant";
  content: string;
  answer: Answer | null;
  pipeline: string;
  trace_id: string;
  trace: AnswerEvent["trace"] | null;
  latency_ms: number | null;
}

/** Long-term memory, as shown on the account page. */
export interface Memory {
  on: boolean;
  facts: { id: number; fact: string; updated_at: string }[];
}
/** What one question changed in it. */
export interface MemoryChange {
  saved: string[];
  forgotten: number;
}

export type Metrics = Record<string, number | null | undefined>;
export interface LadderRow {
  pipeline: string;
  run_id: number;
  description?: string | null;
  overall: Metrics;
}
export interface Ladder {
  mode: string;
  split: string;
  rows: LadderRow[];
}
export interface RunResult {
  qid: string;
  qtype: string;
  question: string;
  reference_answer: string | null;
  relevant_refs: string[] | null;
  retrieved_refs: string[] | null;
  answer: { answer?: string; judge?: { correctness: number; rationale?: string } } | null;
  metrics: Metrics | null;
}
export interface Run {
  run: { id: number; pipeline: string; mode: string };
  results: RunResult[];
}
