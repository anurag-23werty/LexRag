-- Field-weighted full-text vector: heading line (A) > context prefix (B) > body (D).
-- ts_rank_cd default weights are {D:0.1, C:0.2, B:0.4, A:1.0}.
-- Idempotent: only rebuilds the column if it is not weighted yet.
DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_name = 'chunks' AND column_name = 'tsv' AND generation_expression LIKE '%setweight%'
  ) THEN
    DROP INDEX IF EXISTS chunks_tsv_gin;
    ALTER TABLE chunks DROP COLUMN IF EXISTS tsv;
    ALTER TABLE chunks ADD COLUMN tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', split_part(content, E'\n', 1)), 'A')
     || setweight(to_tsvector('english', coalesce(context_prefix, '')), 'B')
     || setweight(to_tsvector('english', content), 'D')
    ) STORED;
    CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv);
  END IF;
END $$;
