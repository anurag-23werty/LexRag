-- Eval framework: stable question ids, dev/test split, standalone form for conversational questions,
-- broader `source` values, and a generic cache for LLM results (answers, judge verdicts).
ALTER TABLE testset ADD COLUMN IF NOT EXISTS qid TEXT;
ALTER TABLE testset ADD COLUMN IF NOT EXISTS split TEXT NOT NULL DEFAULT 'test';
ALTER TABLE testset ADD COLUMN IF NOT EXISTS standalone_question TEXT;   -- conversational: retrieval-only evals use this
ALTER TABLE testset ADD COLUMN IF NOT EXISTS notes TEXT;
ALTER TABLE testset DROP CONSTRAINT IF EXISTS testset_source_check;
ALTER TABLE testset ADD CONSTRAINT testset_source_check
  CHECK (source IN ('human', 'seed', 'synthetic', 'synthetic_reviewed', 'production'));
CREATE UNIQUE INDEX IF NOT EXISTS testset_version_qid ON testset (version, qid);

ALTER TABLE eval_runs ADD COLUMN IF NOT EXISTS mode TEXT;               -- 'retrieval' | 'full'
ALTER TABLE eval_runs ADD COLUMN IF NOT EXISTS split TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS eval_results_run_q ON eval_results (run_id, testset_id);

CREATE TABLE IF NOT EXISTS llm_cache (
  key        TEXT PRIMARY KEY,      -- sha256 of everything that determines the output
  kind       TEXT NOT NULL,         -- 'answer' | 'judge' | 'synthetic'
  value      JSONB NOT NULL,
  created_at TIMESTAMPTZ DEFAULT now()
);
