-- LexRAG schema (see ARCHITECTURE.md §8). Idempotent: safe to run repeatedly.
CREATE EXTENSION IF NOT EXISTS vector;

-- Corpus ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
  id            SERIAL PRIMARY KEY,
  session_id    TEXT,                          -- NULL for the shared statute corpus
  doc_type      TEXT NOT NULL CHECK (doc_type IN ('statute', 'upload', 'report')),
  act           TEXT,                          -- 'constitution' | 'bns' | 'bnss' | 'bsa'
  title         TEXT,
  source_url    TEXT,
  file_path     TEXT,                          -- object key in storage
  file_hash     TEXT UNIQUE,
  created_at    TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS images (
  id            SERIAL PRIMARY KEY,
  document_id   INT REFERENCES documents(id) ON DELETE CASCADE,
  page          INT,
  storage_path  TEXT,
  caption       TEXT,
  description   JSONB                          -- ImageDescription
);

CREATE TABLE IF NOT EXISTS chunks (
  id             SERIAL PRIMARY KEY,
  document_id    INT REFERENCES documents(id) ON DELETE CASCADE,
  index_version  TEXT NOT NULL,                -- e.g. 'structure_aware+ctx@v1'
  chunk_type     TEXT NOT NULL DEFAULT 'text' CHECK (chunk_type IN ('text', 'table', 'image')),
  parent_id      INT REFERENCES chunks(id) ON DELETE CASCADE,
  image_id       INT REFERENCES images(id) ON DELETE CASCADE,
  content        TEXT NOT NULL,
  context_prefix TEXT,
  structure_path TEXT,                         -- 'constitution/part-III/article-21'
  act            TEXT,
  article_no     TEXT,
  section_no     TEXT,
  page           INT,
  content_hash   TEXT NOT NULL,
  refs           TEXT[] NOT NULL DEFAULT '{}',   -- provisions this chunk covers, e.g. {'bns/section-103'}
  ordinal        INT,                          -- order within the act for this index_version
  is_parent      BOOLEAN NOT NULL DEFAULT false,  -- parent_child: parents are context-only, never searched
  embedding      VECTOR(1024),
  clip_embedding VECTOR(768),
  tsv            TSVECTOR GENERATED ALWAYS AS
                 (to_tsvector('english', coalesce(context_prefix, '') || ' ' || content)) STORED,
  UNIQUE (index_version, content_hash)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_clip_hnsw      ON chunks USING hnsw (clip_embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin        ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_lookup         ON chunks (index_version, act, article_no);
CREATE INDEX IF NOT EXISTS documents_session     ON documents (session_id);
-- columns added after the first schema version (no-ops on fresh databases)
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS refs TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS ordinal INT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS is_parent BOOLEAN NOT NULL DEFAULT false;
CREATE INDEX IF NOT EXISTS chunks_refs_gin       ON chunks USING gin (refs);

-- Caches (re-indexing and eval re-runs never pay twice) -------------------
CREATE TABLE IF NOT EXISTS embedding_cache (
  key        TEXT PRIMARY KEY,                 -- sha256(model + text)
  model      TEXT NOT NULL,
  embedding  VECTOR(1024) NOT NULL,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS context_cache (
  key        TEXT PRIMARY KEY,                 -- sha256(mode + model + chunk text + parent text)
  prefix     TEXT NOT NULL,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- App ------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sessions (
  id          TEXT PRIMARY KEY,
  created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
  id          SERIAL PRIMARY KEY,
  session_id  TEXT REFERENCES sessions(id) ON DELETE CASCADE,
  role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
  content     TEXT,
  answer      JSONB,                           -- GroundedAnswer
  pipeline    TEXT,
  trace_id    TEXT,
  created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feedback (
  id          SERIAL PRIMARY KEY,
  message_id  INT REFERENCES messages(id) ON DELETE CASCADE,
  rating      SMALLINT CHECK (rating IN (-1, 1)),
  reason      TEXT,
  created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS llm_calls (
  id             SERIAL PRIMARY KEY,
  trace_id       TEXT,
  stage          TEXT,                         -- 'rewrite' | 'grade' | 'generate' | 'judge' | ...
  model          TEXT,
  input_tokens   INT,
  output_tokens  INT,
  latency_ms     INT,
  cost_usd       NUMERIC(10, 6),
  ok             BOOLEAN,
  created_at     TIMESTAMPTZ DEFAULT now()
);

-- Evals ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS testset (
  id                SERIAL PRIMARY KEY,
  version           TEXT NOT NULL,
  qtype             TEXT NOT NULL CHECK (qtype IN
                    ('factual', 'multi_hop', 'comparison', 'unanswerable', 'conversational', 'figure')),
  question          TEXT NOT NULL,
  chat_history      JSONB,
  reference_answer  TEXT,
  relevant_refs     TEXT[],
  source            TEXT CHECK (source IN ('human', 'synthetic_reviewed', 'production'))
);

CREATE TABLE IF NOT EXISTS eval_runs (
  id               SERIAL PRIMARY KEY,
  pipeline         TEXT NOT NULL,
  config           JSONB,
  testset_version  TEXT,
  git_sha          TEXT,
  judge_model      TEXT,
  started_at       TIMESTAMPTZ DEFAULT now(),
  finished_at      TIMESTAMPTZ,
  summary          JSONB
);

CREATE TABLE IF NOT EXISTS eval_results (
  id              SERIAL PRIMARY KEY,
  run_id          INT REFERENCES eval_runs(id) ON DELETE CASCADE,
  testset_id      INT REFERENCES testset(id) ON DELETE CASCADE,
  retrieved_refs  TEXT[],
  answer          JSONB,
  metrics         JSONB,
  latency_ms      INT,
  cost_usd        NUMERIC(10, 6)
);
