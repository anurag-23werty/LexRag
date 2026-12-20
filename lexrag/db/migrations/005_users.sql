-- Accounts. The id is Firebase's uid; names and emails stay with Firebase and are never stored here.
-- Deleting a user deletes their conversations, messages and feedback (uploads are removed first, files included).
CREATE TABLE IF NOT EXISTS users (
  id         TEXT PRIMARY KEY,
  created_at TIMESTAMPTZ DEFAULT now()
);
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS user_id TEXT REFERENCES users(id) ON DELETE CASCADE;  -- NULL = signed out
CREATE INDEX IF NOT EXISTS sessions_user ON sessions (user_id);
