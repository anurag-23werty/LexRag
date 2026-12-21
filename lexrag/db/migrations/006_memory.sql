-- Long-term memory: short facts a signed-in person gave about their own situation. Off until they turn it on.
-- A fact goes when its owner deletes it, deletes the conversation it came from, or deletes their account.
ALTER TABLE users ADD COLUMN IF NOT EXISTS memory_on BOOLEAN NOT NULL DEFAULT false;
CREATE TABLE IF NOT EXISTS memories (
  id         BIGSERIAL PRIMARY KEY,
  user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
  fact       TEXT NOT NULL CHECK (char_length(fact) BETWEEN 1 AND 300),
  embedding  VECTOR(1024),                 -- NULL if the embedding service was down
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS memories_user ON memories (user_id);
CREATE INDEX IF NOT EXISTS memories_session ON memories (session_id);
