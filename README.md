# LexRAG

Advanced, evaluated RAG over Indian law (Constitution, BNS, BNSS, BSA), with multimodal support for uploaded documents. Every answer cites the exact Article or Section, and every pipeline technique is measured by a built-in eval lab.

**Status:** Phase 6: web app (FastAPI + SSE chat, uploads, Eval Lab), Docker image and CI are done; the public deploy is next. Phase 5 (advanced RAG: query planning, multi-query, decomposition, corrective RAG in LangGraph) is built, and its end-to-end eval is still running. See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design and phase-wise plan.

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

### Ask a question

```bash
uv run python scripts/ask.py "What is the punishment for murder?"
uv run python scripts/ask.py "What is the GST on cars?" --trace           # see routing, CRAG grades, refusal
uv run python scripts/retrieve.py "right to life" --pipelines baseline,full   # compare retrieval only
```

```
The punishment for murder is death or imprisonment for life, and the offender is also liable to a fine [1].

answerable=True  grounded=True  confidence=high  citations=1  dropped=0
  [1] Section 103, BNS   match=100.0  "Whoever commits murder shall be punished with death or imprisonment for life, and [...]"
```

Every quote is checked against the cited source (exact, then fuzzy ≥ 90); the reference ("Section 103, BNS")
comes from the chunk, never from the model. Questions the sources don't cover get *"The provided sources do not
cover this."*

### Run the web app

```bash
uv run uvicorn api.main:app --reload          # http://localhost:8000  (Ask · My documents · Eval lab)
# or the production image, with the local database:
docker compose --profile app up --build
```

| Route | What it does |
|---|---|
| `POST /api/chat` | SSE: a `stage` event per pipeline step (route, retrieved provisions, CRAG grades), then the verified `answer` |
| `POST /api/upload` · `GET /api/uploads` | Upload PDF/TXT/MD (20 MB, 200 pages, 5 per session); indexed in the background, private to the session, deleted after 24 h |
| `GET /api/chunks/{id}` · `GET /api/documents/{id}/source` | Citation popover text · original document (signed URL) |
| `POST /api/feedback` | 👍/👎 on an answer |
| `GET /api/eval/ladder` · `/api/eval/runs/{id}` · `/api/eval/calibration` | Eval Lab data |
| `GET /api/health` · `/api/stats` · `/api/config` | Health · usage (queries, 👍 rate, p50/p95 latency) · pipelines |

Rate limits: 30 messages per 10 minutes per session, and 60 per client IP.

To use Neon instead of local Postgres, set `DATABASE_URL` to the Neon connection string and run `uv run python -m lexrag.db.session` once.

## Deploy (Render + Neon + Supabase, all free tier)

1. **Neon:** create a project, enable `vector` (the app runs `CREATE EXTENSION` itself), copy the connection string.
   Index the corpus into it once from your machine:
   ```bash
   export DATABASE_URL=<neon url>
   uv run python scripts/ingest.py --strategies parent_child --context structural   # step6_reorder / full
   uv run python scripts/ingest.py --strategies recursive                           # baseline
   uv run python -m evals.testset load                                              # eval set (CI gate, Eval Lab)
   ```
2. **Supabase:** create a project; copy the URL and the `service_role` key (server-side only). Run
   `STORAGE_BACKEND=supabase uv run python -m lexrag.storage.supabase_store` to create the private buckets.
3. **Render:** New → Blueprint → this repo (`render.yaml`). Enter `GROQ_API_KEY`, `MISTRAL_API_KEY`,
   `DATABASE_URL`, `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY`. Health check: `/api/health`.
4. **GitHub secrets** (for the CI eval gate and hourly upload cleanup): `EVAL_DATABASE_URL` (Neon),
   `MISTRAL_API_KEY`, `GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`.

CI (`.github/workflows/ci.yml`) runs ruff and pytest against a pgvector service, then a retrieval regression gate
on the dev split (`evals/gate.yaml`): a change that drops recall@5, Hit@5 or MRR below the floors fails the build.

## Layout

```
lexrag/
  config/      model + retrieval settings
  db/          schema.sql, SQLAlchemy session
  ingestion/   parsers, statute structure, chunkers, contextual prefixes, cached embeddings, indexer
  retrieval/   dense (pgvector), keyword (tsvector), RRF hybrid, reranker, MMR, parent expansion, YAML pipelines
  query/       planner (route + act filter + decomposition), multi-query, HyDE, query engine
  graph/       LangGraph state machine, corrective RAG (grade → rewrite → retry → refuse)
  generation/  grounded answers (structured output), citation verification, RAG service (streaming)
  db/repo.py   sessions, messages, feedback, llm_calls, stats
  config/pipelines/  baseline (v0) → step0…step10 → full: one technique per step
  storage/     ObjectStore: local disk (dev) or Supabase Storage (prod)
  legacy/      v0 multi-document RAG prototype (FAISS + LCEL), kept as the eval baseline
  utils/ prompts/ model/ logger/ exceptions/
scripts/download_corpus.py   fetch the statute PDFs
scripts/ingest.py            parse → chunk → contextualize → embed → index
scripts/retrieve.py          compare retrieval across pipelines for one query
scripts/ask.py               end-to-end answer with citations
scripts/smoke_generation.py  12-question sanity check (10 in scope, 2 must be refused)
scripts/cli_chat.py          interactive chat with the v0 pipeline
api/                  FastAPI app: chat (SSE), uploads, documents, feedback, eval routes, rate limiting
frontend/             single-page app (vanilla JS, no build step)
evals/                test set, metrics, LLM judge + calibration, runner, report, CI gate (see evals/README.md)
scripts/cleanup_uploads.py   delete uploads older than 24 h (hourly in CI)
Dockerfile · render.yaml · .github/workflows/   image, Render blueprint, CI + cleanup
tests/                pytest suite
```

## History

v0 was a multi-document chat prototype (FAISS + LangChain). LexRAG grows it into a deployed, evaluated system; the v0 pipeline lives on in `lexrag/legacy/` as the baseline every improvement is measured against.
