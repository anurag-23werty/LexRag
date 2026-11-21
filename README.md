# LexRAG

Advanced, evaluated RAG over Indian law (Constitution, BNS, BNSS, BSA), with multimodal support for uploaded documents. Every answer cites the exact Article or Section, and every pipeline technique is measured by a built-in eval lab.

**Status:** Phase 1 complete (corpus & indexing). See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design and phase-wise plan.

## Quick start

```bash
cp .env.example .env          # add GROQ_API_KEY and MISTRAL_API_KEY
uv sync                       # install dependencies
docker compose up -d          # Postgres 16 + pgvector (schema applied automatically)
uv run python -m lexrag.db.session   # (re)apply schema, check connection
uv run pytest                 # smoke tests
```

### Build the index

```bash
uv run python scripts/download_corpus.py                         # 4 official PDFs → data/corpus/
uv run python scripts/ingest.py --dry-run --strategies fixed,recursive,structure_aware,parent_child
uv run python scripts/ingest.py --strategies structure_aware --context structural
```

Each run writes one **index version** per strategy (e.g. `structure_aware+ctx_struct@v1`), so different chunking strategies live side by side in the `chunks` table for comparison. Embeddings and LLM context prefixes are cached in Postgres; re-runs are free.

| Act | Provisions parsed |
|---|---|
| Constitution of India | 496 articles (470 operative + 26 omitted), Preamble, 12 Schedules |
| Bharatiya Nyaya Sanhita, 2023 | 358 sections |
| Bharatiya Nagarik Suraksha Sanhita, 2023 | 531 sections |
| Bharatiya Sakshya Adhiniyam, 2023 | 170 sections |

To use Neon instead of local Postgres, set `DATABASE_URL` to the Neon connection string and run `uv run python -m lexrag.db.session` once.

## Layout

```
lexrag/
  config/      model + retrieval settings
  db/          schema.sql, SQLAlchemy session
  ingestion/   parsers, statute structure, chunkers, contextual prefixes, cached embeddings, indexer
  storage/     ObjectStore: local disk (dev) or Supabase Storage (prod)
  legacy/      v0 multi-document RAG prototype (FAISS + LCEL), kept as the eval baseline
  utils/ prompts/ model/ logger/ exceptions/
scripts/download_corpus.py   fetch the statute PDFs
scripts/ingest.py            parse → chunk → contextualize → embed → index
scripts/cli_chat.py          interactive chat with the v0 pipeline
tests/                pytest suite
```

## History

v0 was a multi-document chat prototype (FAISS + LangChain). LexRAG grows it into a deployed, evaluated system; the v0 pipeline lives on in `lexrag/legacy/` as the baseline every improvement is measured against.
