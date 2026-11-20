# LexRAG

Advanced, evaluated RAG over Indian law (Constitution, BNS, BNSS, BSA), with multimodal support for uploaded documents. Every answer cites the exact Article or Section, and every pipeline technique is measured by a built-in eval lab.

**Status:** Phase 0 complete (foundations). See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design and phase-wise plan.

## Quick start

```bash
cp .env.example .env          # add GROQ_API_KEY and MISTRAL_API_KEY
uv sync                       # install dependencies
docker compose up -d          # Postgres 16 + pgvector (schema applied automatically)
uv run python -m lexrag.db.session   # (re)apply schema, check connection
uv run pytest                 # smoke tests
```

To use Neon instead of local Postgres, set `DATABASE_URL` to the Neon connection string and run `uv run python -m lexrag.db.session` once.

## Layout

```
lexrag/
  config/      model + retrieval settings
  db/          schema.sql, SQLAlchemy session
  storage/     ObjectStore: local disk (dev) or Supabase Storage (prod)
  legacy/      v0 multi-document RAG prototype (FAISS + LCEL), kept as the eval baseline
  utils/ prompts/ model/ logger/ exceptions/
scripts/cli_chat.py   interactive chat with the v0 pipeline
tests/                pytest suite
```

## History

v0 was a multi-document chat prototype (FAISS + LangChain). LexRAG grows it into a deployed, evaluated system; the v0 pipeline lives on in `lexrag/legacy/` as the baseline every improvement is measured against.
