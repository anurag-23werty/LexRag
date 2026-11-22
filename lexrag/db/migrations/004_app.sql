-- Phase 6: upload indexing status, message traces/latency (idempotent)
ALTER TABLE documents ADD COLUMN IF NOT EXISTS status   TEXT DEFAULT 'ready';   -- indexing | ready | failed
ALTER TABLE documents ADD COLUMN IF NOT EXISTS error    TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS n_chunks INT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS n_pages  INT;
ALTER TABLE messages  ADD COLUMN IF NOT EXISTS trace      JSONB;
ALTER TABLE messages  ADD COLUMN IF NOT EXISTS latency_ms INT;
CREATE INDEX IF NOT EXISTS messages_session ON messages (session_id, id);
CREATE INDEX IF NOT EXISTS documents_upload_age ON documents (doc_type, created_at);
