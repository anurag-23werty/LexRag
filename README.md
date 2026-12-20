# LexRAG

Advanced, evaluated RAG over Indian law (Constitution, BNS, BNSS, BSA), plus chat over your own uploaded PDFs.
Every answer cites the exact Article or Section, every quote is verified against the source text, and every
pipeline technique is measured by a built-in eval lab.

**Live demo:** [lexrag-kn8r.onrender.com](https://lexrag-kn8r.onrender.com/). It runs on free tiers, so the first
load after idle takes about a minute, and answers take about a minute on the shared CPU (about 10 s locally).

## Status

| Area | State |
|---|---|
| Corpus and indexing (structure parser, 4 chunking strategies, cached embeddings) | ✅ Done |
| Retrieval (pgvector + full-text hybrid, RRF, cross-encoder reranking, parent-child, MMR) | ✅ Done |
| Grounded generation (structured output, quote verification, refusals) | ✅ Done |
| Advanced RAG (query planner, multi-query, decomposition, HyDE, corrective RAG in LangGraph) | ✅ Built, evaluated on retrieval |
| Eval framework (test set, retrieval metrics, LLM judge, runner, report, CI gate) | ✅ Done |
| Web app (FastAPI + SSE chat, uploads, feedback, Eval Lab), Docker, CI, deploy | ✅ Done |
| End-to-end eval of the advanced pipelines | 🟡 Partial (free-tier LLM quota) |
| Judge calibration against human labels, human-reviewed test set | 🟡 Tooling built, labels not done |
| Production latency, durable uploads, online evals, multimodal | ⬜ Next (see [Roadmap](#roadmap-to-a-fully-end-to-end-system)) |

Full design and phase plan: [ARCHITECTURE.md](ARCHITECTURE.md).

## How it works

```
question ─► planner (route: law / my uploads / chitchat · act filter · sub-questions)
         ─► retrieve per (sub-)question: pgvector dense + Postgres full-text ─► RRF fusion
         ─► cross-encoder rerank (FlashRank, ONNX) ─► parent expansion ─► long-context reorder
         ─► corrective RAG: grade relevance ─► rewrite + retry (max 2) ─► or refuse
         ─► generate a structured answer ─► verify every quote against its source ─► drop or regenerate
         ─► stream stages + the verified answer to the browser (SSE)
```

Each step is switchable through a YAML pipeline config (`lexrag/config/pipelines/`), so every technique can be
turned on alone and measured.

## Results

An ablation ladder adds one technique per step, measured on 165 questions (138 answerable; factual, comparison,
multi-hop, conversational, unanswerable): 15 hand-written plus 150 LLM-generated from the statutes, not yet
human-reviewed. Full report: [evals/results/latest.md](evals/results/latest.md).

| Step | Recall@5 | Hit@5 | MRR | Multi-hop recall@5 |
|---|---|---|---|---|
| v0 baseline (recursive chunks, dense + MMR) | 60.9 | 70.3 | 62.7 | 36.5 |
| + structure-aware chunks (Article/Section boundaries) | 67.4 | 79.7 | 74.3 | 44.2 |
| + hybrid search (pgvector + Postgres full-text, RRF) | 72.1 | 83.3 | 75.2 | 48.1 |
| + cross-encoder reranking | 89.9 | 97.1 | 86.0 | 65.4 |
| + parent-child chunks, long-context reorder | 88.4 | 95.7 | 86.9 | 61.5 |
| ↳ `production`: same, reranking 20 candidates instead of 30 (**default in the app**) | 90.2 | 97.8 | 87.2 | 65.4 |
| + query decomposition (LLM splits multi-part questions) | **92.4** | **98.6** | **87.2** | **69.2** |
| + router, corrective RAG (`full`) | 92.4 | 98.6 | 86.9 | 69.2 |

End to end on the 31-question dev split (LLM judge `qwen3.8-27b`, a different model family from the
`gpt-oss-20b` generator):

| Pipeline | Answer/refuse correct | Faithfulness | Correctness | Cited the gold provision |
|---|---|---|---|---|
| v0 baseline | 83.9 | 84.6 | 70.2 | 0.0 |
| + grounded generation with verified citations | 83.9 | 92.9 | 67.9 | 81.0 |
| + structure, hybrid, reranking | 87.1 | 90.9 | 76.1 | 100.0 |

**What the numbers say:**
- Reranking is the biggest single gain (+18 points of recall).
- Decomposition is what moves multi-hop questions (61.5 → 69.2).
- Contextual chunk prefixes did *not* help on this corpus. They're kept in the ladder as a measured negative result.
- The judge isn't calibrated against human labels yet, so treat judge scores as indicative, not final.

**Engineering findings from the evals:**
- **Reranker memory and accuracy.** The int8 ONNX reranker quantizes activations over the whole batch, so a
  passage's score depended on its batch-mates, and one 30-passage batch peaked at ~400 MiB. Scoring one passage
  per run cut the container peak from 505 to 309 MiB (it now fits a 512 MB free tier), with equal or better
  recall and about 2× faster reranking.
- **Where the latency really goes.** Per-stage timings showed retrieval takes ~1 s locally (rerank 0.4 s) while
  generation's median is 0.9 s but its tail reaches 55 s: free-tier per-minute token limits and retries after
  failed structured output. Reranking 20 candidates instead of 30 cut rerank time 29% *and* raised recall@5
  (88.4 → 90.2): fewer, better candidates give the cross-encoder fewer chances to promote a wrong one. A smaller
  reranker (TinyBERT) was measured and rejected (recall@5 81.5). Repeated first-turn questions are now served from
  a cache, and the embedding tokenizer is baked into the image so cold starts don't download it.
- **Graceful degradation.** When the embedding API failed (HTTP 402), every question failed. Now hybrid retrieval
  falls back to keyword search + reranking and marks the answer as degraded; permanent HTTP errors fail in 0.5 s
  instead of ~90 s of retries; evals keep the fallback off so an outage can't silently lower the numbers.
- **Silent eval corruption.** Provider rate-limit errors were being caught as "bad output" and turned into
  "not covered" refusals, which made one pipeline look like it refused 84% of questions. Rate limits now abort
  the eval run (and show a "try again" message in the app) instead of being recorded as answers.

## Roadmap to a fully end-to-end system

What's left, in priority order. Each item says why it matters, the plan, and what counts as done.

### 1. Finish the end-to-end eval of the advanced pipelines
- **Why:** retrieval shows decomposition and corrective RAG help, but whether they improve the *final answer*
  is unmeasured. The app's default pipeline (`step6_reorder`) was chosen for cost, not proven best.
- **Plan:** run `step6_reorder`, `step7_multi_query`, `step8_decompose`, `step10_crag` and `full` end to end on
  the dev split. The free Groq tier allows ~200k tokens a day per model, so either spread it over two days or run
  it on a paid tier (estimated $1–3 for the whole run). Every pipeline in one table must use the same generator.
- **Done when:** the end-to-end table covers every rung, and the default pipeline is chosen from it
  (quality vs. latency vs. LLM calls per question).

### 2. Make the judge trustworthy
- **Why:** faithfulness and correctness come from an LLM judge. Without checking it against people, the scores
  can't be fully trusted.
- **Plan:** hand-label 30 answers with `uv run python -m evals.judges.calibrate`, compute Cohen's κ per metric,
  and iterate on the judge prompt.
- **Done when:** κ ≥ 0.6 on faithfulness and correctness, reported in the Eval Lab.

### 3. Human-reviewed test set with a held-out split
- **Why:** 150 of the 165 questions were generated by an LLM and haven't been reviewed, and results so far come
  from the dev split that the pipelines were tuned on.
- **Plan:** review the synthetic questions with `evals/review_cli.py` (fix or drop bad ones), write ~60 golden
  questions by hand (`evals/testset/golden.jsonl`), freeze a test split, and report final numbers on it once.
- **Done when:** the published tables come from a reviewed, held-out test split.

### 4. Production latency
- **Done so far:** per-stage profiling; 20 rerank candidates (faster and more accurate); answer cache for repeated
  questions; tokenizer baked into the image; fast failure on permanent API errors.
- **Still slow because:** generation's tail latency comes from the Groq free tier's per-minute token cap (one
  question plus one retry can exceed it, causing a ~20 s wait), and Render's free plan has very little CPU.
- **Plan:** move generation to a paid tier (fractions of a cent per question), cut wasted calls by making the
  first structured-output attempt succeed more often, and consider a paid instance for CPU.
- **Done when:** p95 under 10 s on the deployed app, measured from `/api/stats`.

### 5. Durable uploads and full CI
- **Why:** the demo stores uploads on the container disk, so they vanish on restart, and the CI retrieval gate
  and hourly upload cleanup are skipped until their secrets are set.
- **Plan:** create a Supabase project, set `STORAGE_BACKEND=supabase` and its keys on Render, and add the GitHub
  secrets (`EVAL_DATABASE_URL`, `MISTRAL_API_KEY`, `GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`).
- **Done when:** uploads survive redeploys, expired ones are deleted hourly, and every push runs the
  retrieval gate against the real index.

### 6. Online evaluation and monitoring
- **Why:** offline evals only cover questions written in advance. Real users ask different things.
- **Plan:** run the faithfulness judge asynchronously on ~10% of production answers, build a review queue from
  👎 feedback and low scores, turn reviewed failures into test set v2, and add a nightly eval workflow. Track
  queries, 👍 rate, p95 latency and cost per query on `/api/stats`. Rotate the API keys used during development.
- **Done when:** production failures flow back into the test set and every change is re-measured on them.

### 7. Multimodal documents
- **Why:** many real documents (reports, judgments, government PDFs) carry meaning in tables and figures that
  text-only RAG misses.
- **Plan:** extract figures and tables (docling), caption figures with a vision model and embed the captions,
  try CLIP/SigLIP image embeddings as an extra retriever, and send the actual image to the model when it's in
  context.
- **Done when:** image recall@k and answer correctness with vs. without images are measured on ~20 figure
  questions.

Smaller clean-ups: fix the lint debt in `lexrag/legacy/` and `lexrag/utils/` (outside the CI lint scope today),
and tick the completed phases in ARCHITECTURE.md.

## Quick start

```bash
cp .env.example .env          # add GROQ_API_KEY and MISTRAL_API_KEY
uv sync                       # install dependencies
docker compose up -d          # Postgres 16 + pgvector (schema applied automatically)
uv run python -m lexrag.db.session   # (re)apply schema, check connection
uv run pytest                 # tests
```

### Build the index

```bash
uv run python scripts/download_corpus.py                         # 4 official PDFs → data/corpus/
uv run python scripts/ingest.py --dry-run --strategies fixed,recursive,structure_aware,parent_child
uv run python scripts/ingest.py --strategies structure_aware --context structural
```

Each run writes one **index version** per strategy (e.g. `structure_aware+ctx_struct@v1`), so different chunking
strategies live side by side in the `chunks` table for comparison. Embeddings and LLM context prefixes are cached
in Postgres, so re-runs are free.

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

### Run the evals

```bash
uv run python -m evals.run --mode retrieval                    # every pipeline, no LLM calls, minutes
uv run python -m evals.run --mode full --split dev             # end to end with the judge (answers cached)
uv run python -m evals.report                                  # → evals/results/latest.md
```

### Run the web app

```bash
npm --prefix web ci && npm --prefix web run build   # the website (Node 24), once or after changing web/
uv run uvicorn api.main:app --reload                # http://localhost:8000
# working on the website: npm --prefix web run dev   # http://localhost:3000, live reload, uses the API on :8000
# or the production image, with the local database:
docker compose --profile app up --build
```

| Route | What it does |
|---|---|
| `POST /api/chat` | SSE: a `stage` event per pipeline step (route, retrieved provisions, CRAG grades), then the verified `answer` |
| `POST /api/upload` · `GET /api/uploads` | Upload PDF/TXT/MD (20 MB, 200 pages, 5 per session); indexed in the background, private to the session, deleted after 24 h |
| `GET /api/chunks/{id}` · `GET /api/documents/{id}/source` | Citation popover text · original document |
| `POST /api/feedback` | 👍/👎 on an answer |
| `GET /api/acts` · `/api/acts/{act}` · `/api/acts/{act}/{slug}` | The acts: contents, and one full section with its neighbours |
| `GET /api/eval/ladder` · `/api/eval/runs/{id}` · `/api/eval/calibration` | Eval Lab data |
| `GET /api/health` · `/api/stats` · `/api/config` | Health · usage (queries, 👍 rate, p50/p95 latency) · pipelines |

Rate limits: 30 messages per 10 minutes per session, and 60 per client IP.

## Deploy (Render + Neon, free tier)

The live demo runs on Render (Docker web service, free plan) with Neon Postgres. Uploads use the container disk
for now; Supabase Storage is supported for durable uploads (roadmap item 5).

1. **Neon:** create a project and copy the connection string. Load the index into it, either by copying an
   already-indexed local database (fastest, no re-embedding):
   ```bash
   docker compose exec -T db pg_dump -U lexrag -d lexrag --no-owner --no-privileges \
     --exclude-table-data=embedding_cache --exclude-table-data=context_cache | psql "<neon url>"
   ```
   or by indexing from scratch:
   ```bash
   export DATABASE_URL=<neon url>
   uv run python scripts/ingest.py --strategies parent_child --context structural   # step6_reorder / full
   uv run python scripts/ingest.py --strategies recursive                           # baseline
   uv run python -m evals.testset load                                              # eval set (Eval Lab, CI gate)
   ```
   Some networks block outbound port 5432; use another network if the connection times out.
2. **Render:** New → Blueprint → this repo (`render.yaml`, branch `main`). Enter `GROQ_API_KEY`,
   `MISTRAL_API_KEY` and `DATABASE_URL` (the Neon string). Check `/api/health` returns `"db": true`.
3. **Optional, durable uploads:** create a Supabase project, run
   `STORAGE_BACKEND=supabase uv run python -m lexrag.storage.supabase_store` to create the private buckets, then
   set `STORAGE_BACKEND=supabase`, `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` on Render.
4. **Optional, CI secrets** (retrieval gate and hourly upload cleanup): `EVAL_DATABASE_URL` (Neon),
   `MISTRAL_API_KEY`, `GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`.

CI (`.github/workflows/ci.yml`) runs ruff and pytest against a pgvector service, then a retrieval regression gate
on the dev split (`evals/gate.yaml`): a change that drops recall@5, Hit@5 or MRR below the floors fails the build.
The gate and the cleanup job skip themselves until their secrets are set.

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
web/                  website: Next.js + TypeScript, exported as static files that FastAPI serves
evals/                test set, metrics, LLM judge + calibration, runner, report, CI gate (see evals/README.md)
scripts/cleanup_uploads.py   delete uploads older than 24 h (hourly in CI)
Dockerfile · render.yaml · .github/workflows/   image, Render blueprint, CI + cleanup
tests/                pytest suite
```

## History

v0 was a multi-document chat prototype (FAISS + LangChain). LexRAG grows it into a deployed, evaluated system;
the v0 pipeline lives on in `lexrag/legacy/` as the baseline every improvement is measured against.
