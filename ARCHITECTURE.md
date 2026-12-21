# LexRAG: Architecture & Build Plan

> An advanced, evaluated RAG system for Indian law (the Constitution of India and the new criminal codes BNS / BNSS / BSA), with a second mode for any uploaded PDF, including its images.
> Every answer cites the exact Article or Section it relies on. Every technique in the pipeline can be switched on or off and is **measured** by a built-in eval lab.

| | |
|---|---|
| **Status** | v0: multi-document RAG prototype (`multi_doc_chat/`) → v1: LexRAG (this document) |
| **Last updated** | 2026-11-20 |
| **Core themes** | Advanced RAG · RAG evaluation · Multimodal RAG · Structured outputs · Production deployment |

---

## Contents
1. [Goals & non-goals](#1-goals--non-goals)
2. [System overview](#2-system-overview)
3. [Data sources & corpus](#3-data-sources--corpus)
4. [Indexing pipeline](#4-indexing-pipeline-offline)
5. [Multimodal pipeline (images, tables)](#5-multimodal-pipeline)
6. [Query-time pipeline](#6-query-time-pipeline-online)
7. [Pipeline configs (ablation-ready)](#7-pipeline-configs)
8. [Data model (Postgres + pgvector)](#8-data-model)
9. [API](#9-api)
10. [Frontend](#10-frontend)
11. [Evaluation framework](#11-evaluation-framework)
12. [Observability & cost control](#12-observability--cost-control)
13. [Deployment & CI/CD](#13-deployment--cicd)
14. [Security & safety](#14-security--safety)
15. [Repository layout](#15-repository-layout)
16. [Tech stack](#16-tech-stack)
17. [Phase-wise build plan](#17-phase-wise-build-plan)
18. [Risks & mitigations](#18-risks--mitigations)
19. [Future work](#19-future-work)

---

## 1. Goals & non-goals

### Goals
- **G1. Grounded legal Q&A.** Answers cite Article/Section numbers with direct quotes. The system refuses when the sources don't contain the answer.
- **G2. Modular advanced RAG.** Chunking, query transformation, retrieval, reranking, corrective loops and generation are each switchable through a YAML config.
- **G3. Measured, not guessed.** Each technique's effect is quantified with retrieval metrics, generation metrics, latency and cost, on a versioned test set, with LLM judges validated against human labels.
- **G4. Multimodal.** Questions about figures, charts and tables in uploaded documents are answered correctly.
- **G5. Live and used.** Deployed publicly, used by real students, with online feedback flowing back into the test set.

### Non-goals (v1)
- Legal advice. The product is an educational lookup tool and shows a disclaimer.
- Case law (court judgements). Statutes only in v1.
- User accounts and multi-tenant billing. v1 uses anonymous session cookies.
- Fine-tuning models.

---

## 2. System overview

```
                                   ┌────────────────────────────────────────────┐
  Users (law students, UPSC        │ Frontend (HTML/JS + Tailwind)              │
  aspirants, anyone with a PDF) ──►│ Chat · Citation popovers · Upload · Eval Lab│
                                   └─────────────────────┬──────────────────────┘
                                                         │ REST + SSE (streamed replies)
                                   ┌─────────────────────▼──────────────────────┐
                                   │ FastAPI (api/)                             │
                                   │ /chat /upload /feedback /eval/* /health    │
                                   │ rate limit · session cookie · input checks │
                                   └──┬──────────────┬───────────────┬──────────┘
                                      │              │               │
                     ┌────────────────▼───┐  ┌───────▼────────┐  ┌───▼──────────────┐
                     │ RAG Graph          │  │ Ingestion      │  │ Eval service     │
                     │ (LangGraph)        │  │ service        │  │ (read results,   │
                     │ route → transform →│  │ parse → chunk →│  │  trigger smoke   │
                     │ retrieve → rerank →│  │ enrich → embed │  │  runs)           │
                     │ grade → generate → │  │ → index        │  │                  │
                     │ verify citations   │  │ (+ images)     │  │                  │
                     └───┬───────────┬────┘  └───────┬────────┘  └────────┬─────────┘
                         │           │               │                    │
             ┌───────────▼──┐  ┌─────▼──────────┐    │                    │
             │ Model layer  │  │ Reranker       │    │                    │
             │ model_loader │  │ bge-reranker / │    │                    │
             │ LLM (Groq)   │  │ Cohere / Jina  │    │                    │
             │ VLM (vision) │  └────────────────┘    │                    │
             │ Embeddings   │                        │                    │
             │ CLIP/SigLIP  │                        │                    │
             └──────────────┘                        │                    │
                         ┌───────────────────────────▼────────────────────▼─────────┐
                         │ PostgreSQL 16 + pgvector (Neon)                          │
                         │ documents · chunks (dense vec, tsvector, clip vec) ·     │
                         │ images · sessions · messages · feedback · traces ·       │
                         │ eval_runs · eval_results · testset                       │
                         └──────────────────────────────────────────────────────────┘
                         ┌──────────────────────┐   ┌───────────────────────────────┐
                         │ Supabase Storage     │   │ LangSmith (traces)            │
                         │ uploaded PDFs, images│   │ GitHub Actions (CI, eval gate)│
                         └──────────────────────┘   └───────────────────────────────┘
```

**Key design decisions**

| Decision | Choice | Why |
|---|---|---|
| Vector store | **pgvector**, replacing the per-session FAISS pickles in v0 | One database for vectors, keyword search, metadata filters, traces and eval results. SQL joins. No unsafe pickle loading |
| Keyword retrieval | Postgres `tsvector` + `ts_rank_cd` | Lexical recall for exact terms ("Section 103", "habeas corpus") without running another service |
| Orchestration | LangChain (existing) + **LangGraph** for the query graph | Corrective-RAG retry loops and routing are naturally a state graph |
| Config-driven pipeline | One YAML file per pipeline variant | The eval runner can sweep configs; ablations need no code changes |
| Structured outputs | Pydantic models everywhere | Citations can be checked mechanically; invalid output is retried |
| Images | Vision-LLM captions as the **primary** path, CLIP/SigLIP as an **experiment** | Captions beat CLIP on charts, diagrams and tables; the eval lab measures this |
| Filtered vector search | pgvector ≥ 0.8 **iterative HNSW scan** (`hnsw.iterative_scan = relaxed_order`), re-sorted by exact distance | HNSW applies `WHERE` filters *after* collecting `ef_search` neighbours, so filtering by `index_version`/`act` silently returned 2 rows instead of k |
| Keyword ranking | OR-ed terms, ranked by **coordination** (distinct query terms matched) then `ts_rank_cd` over a **field-weighted** tsvector (heading A > context prefix B > body D) | Plain `websearch_to_tsquery` ANDs every term and finds nothing for natural questions; weighting moved BNS 103 from rank 13 → 2 for "punishment for murder" |
| Reranker | **FlashRank** `ms-marco-MiniLM-L-12-v2` (ONNX, 34MB, no PyTorch) by default; sentence-transformers cross-encoder as an optional backend | Fits free-tier hosting. Reads only 512 tokens per chunk, which favours short (parent-child) chunks; measured in the eval lab. Scored **one passage per ONNX run with the CPU arena off**: the int8 model quantizes activations over the whole batch, so batching 30 padded passages skewed scores and peaked at ~400 MiB. One-by-one: container peak 505 → 309 MiB (fits the 512 MB free tier), equal-or-better recall@5 (step3 89.5 → 89.9, step6 87.7 → 88.4), ~2× faster |
| Citation references | The LLM cites **source numbers**; the system derives "Section 103, BNS" from the chunk | The model cannot invent a section number. Multi-section chunks are split at headers so a quote is attributed to the right provision |
| Missing citation markers | Verified citations whose `[n]` the model forgot are attached to the most similar answer sentence (`markers_inserted` is reported) | gpt-oss-20b often returned correct quotes but omitted markers; `grounded` stays strict (no dropped quote, no marker to unverified support) |
| Context budget | Top-ranked sources up to 12k characters, applied before long-context reordering | Keeps prompts inside Groq free-tier tokens-per-minute limits; whole-provision parents are long |
| Query planner | **One** structured call returns route, act filter and sub-questions | Three separate calls (router, filter, decomposition) would triple free-tier requests; each field is still switched on or off independently by the pipeline config |
| Act filter guard | The planner's act filter applies **only if the question names an act** (IPC → bns, CrPC → bnss) | A wrong filter silently loses the answer; CRAG retries also drop the filter |
| CRAG grading | **One** call grades all retrieved passages (truncated to 1,500 chars each); none relevant → rewrite in statutory terms → retry (max 2) → refuse *without* generating | Per-passage grading costs 6 requests per question; refusing before generation saves the generator call on out-of-scope questions |
| Transform model | Query transforms and grading on `gpt-oss-120b`, generation on `gpt-oss-20b` | Separate Groq free-tier quotas; transforms are cached in `llm_cache` so eval re-runs and shared ablation steps cost nothing |
| Object storage | **Supabase Storage** (private buckets + signed URLs) | Free tier, S3-compatible API, built-in access policies; keeps binary files out of Postgres and off the stateless API container |

---

## 3. Data sources & corpus

| Corpus | Source | Notes |
|---|---|---|
| Constitution of India (latest amended text) | legislative.gov.in / India Code | Part → Chapter → Article → Clause hierarchy |
| Bharatiya Nyaya Sanhita (BNS), 2023 | India Code | Replaced IPC. Chapters → Sections |
| Bharatiya Nagarik Suraksha Sanhita (BNSS), 2023 | India Code | Replaced CrPC |
| Bharatiya Sakshya Adhiniyam (BSA), 2023 | India Code | Replaced the Evidence Act |
| *(multimodal demo)* Economic Survey / RBI annual report | indiabudget.gov.in / rbi.org.in | Many charts and tables, used to exercise the image pipeline |
| User uploads | `/upload` | PDF, DOCX, TXT, PPTX. Stored per session |

Each statute is stored as a `document` with `doc_type = 'statute'` and `act` metadata (`constitution | bns | bnss | bsa`).

---

## 4. Indexing pipeline (offline)

```
 PDF/DOCX ─► 4.1 Parse ─► 4.2 Structure detection ─► 4.3 Chunk ─► 4.4 Enrich ─► 4.5 Embed ─► 4.6 Index
                │                                                                      ▲
                └── figures/tables ─► §5 Multimodal pipeline ──────────────────────────┘
```

### 4.1 Parse
- **docling** (layout-aware: headings, tables, figures with captions). **PyMuPDF** is the fast fallback for plain text.
- Output: an ordered list of `Block{type: heading|paragraph|table|figure, text, page, bbox}`.

### 4.2 Structure detection (statutes)
- Regexes over headings: `^PART [IVXLC]+`, `^CHAPTER [IVXLC]+`, `^(\d+[A-Z]?)\.\s` (Article/Section numbers).
- Builds a tree: `act → part → chapter → article/section → clause`.
- Every block is tagged with its `structure_path`, e.g. `constitution/part-III/article-21`.

### 4.3 Chunking strategies (switchable)
| Strategy | Description | Expected strength |
|---|---|---|
| `fixed` | Fixed size of N characters with overlap (v0 baseline: 1000/200) | Baseline |
| `recursive` | `RecursiveCharacterTextSplitter` (v0) | Baseline+ |
| `semantic` | Split where the embedding similarity between consecutive sentences drops | Topic-coherent chunks |
| `structure_aware` | One chunk per Article/Section. Long ones are split by clause | Clean citations, highest precision on statutes |
| `parent_child` | Small child chunks (~300 tokens) are what gets searched; their parent (the full Article/Section) is what the LLM sees | Precise retrieval with full context |

### 4.4 Enrichment
- **Contextual retrieval:** for each chunk, an LLM writes 1–2 sentences placing it in its document (e.g. *"This is Article 21 in Part III (Fundamental Rights) of the Constitution, on protection of life and personal liberty."*). This context is prepended **before** embedding and keyword indexing. Results are cached by chunk hash.
- **Metadata:** `act, part, chapter, article_no, section_no, page, heading, chunk_type, parent_id`.

### 4.5 Embed
- Default Qwen3-Embedding-0.6B on Cloudflare Workers AI (1024 dims; `mistral-embed` until December 2026) through the existing `ModelLoader`.
- Ablation: `BAAI/bge-small-en-v1.5` (local, 384 dims).
- Batches of 64, retried with exponential backoff, results cached by `sha256(text + model)`.

### 4.6 Index
- Upsert into `chunks` keyed by `content_hash`. Re-indexing the same file does nothing. *(This fixes the v0 bug where every chunk of a file shared the fingerprint `source::`.)*
- HNSW index on `embedding`, GIN index on `tsv`, B-tree indexes on `(act, article_no)` and `(session_id)`.

---

## 5. Multimodal pipeline

### 5.1 Approaches compared

| Approach | Use in LexRAG | Good for | Weak at |
|---|---|---|---|
| **A. CLIP / SigLIP 2 / jina-clip-v2** (shared image–text vector space) | **Experiment** (ablation) | Photos, natural images | Charts, diagrams with labels, text-heavy images. CLIP's text side only reads 77 tokens |
| **B. Vision-LLM caption → text embedding** | **Default** | Charts, diagrams, screenshots, scanned figures | One LLM call per image at indexing time |
| **C. ColPali / ColQwen2** (page-image late interaction) | Future work | Slide decks, complex layouts | Practically needs a GPU; hard to host on free tiers |

### 5.2 Flow

```
docling blocks
   ├── table  ─► convert to markdown ─► chunk as text (chunk_type='table')       # never embed tables as images
   └── figure ─► crop image (PNG) + caption + page ─► Supabase Storage (bucket: figures)
                     │
         ┌───────────┴────────────────────────────┐
   Path B (default)                         Path A (experiment)
   VLM → ImageDescription (Pydantic):       SigLIP2/CLIP image encoder
   {figure_type, description,               → chunks.clip_embedding
    visible_text, key_values[],
    axes, trend}
   → text = caption + description
     + visible_text
   → Qwen3 embedding → chunks.embedding
   (chunk_type='image', image_id)
```

### 5.3 Query time
1. Hybrid retrieval runs over **all** chunk types, including image-description chunks.
2. *(Path A enabled)* The CLIP text encoder embeds the query → nearest images by `clip_embedding` → merged into the same RRF fusion.
3. If any `chunk_type='image'` is in the final context, the **actual image** is sent to a vision LLM together with the text context.
4. Citations can point to `{doc, page, figure_id}`; the UI shows a thumbnail.

### 5.4 Models (all free or cheap; check current model IDs before use)
| Role | Primary | Fallback |
|---|---|---|
| Captioning / answering (VLM) | Groq Llama 4 Scout (vision) | Mistral Pixtral · Qwen2.5-VL via Ollama (local) |
| Image embeddings | `google/siglip2-base-patch16-224` | `openai/clip-vit-base-patch32` · `jina-clip-v2` (API) |

> **Hosting note:** CLIP/SigLIP need ~600MB+ RAM. Image embeddings are computed **offline** during indexing. At query time, either use the Jina API for the text side or host on Hugging Face Spaces (16GB RAM).

---

## 6. Query-time pipeline (online)

### 6.1 LangGraph state machine

```
            ┌────────┐
 question ─►│ ROUTER │── "chitchat / no retrieval needed" ───────────────────────────► GENERATE (no context)
            └───┬────┘── "uploaded document" ─► scope = session docs
                │ "law" ─► scope = statutes (+ act filter if detected: "under BNS" → act='bns')
                ▼
       ┌──────────────────┐
       │ QUERY TRANSFORM  │  history rewrite (v0) · multi-query (n=3) · HyDE · decomposition
       └────────┬─────────┘
                ▼
       ┌──────────────────┐
       │ RETRIEVE         │  dense top-k ∥ keyword top-k ∥ (CLIP top-k) → RRF fusion → metadata filters
       └────────┬─────────┘
                ▼
       ┌──────────────────┐
       │ POST-RETRIEVE    │  cross-encoder rerank → parent expansion → dedupe → MMR (v0)
       │                  │  → context compression (optional) → long-context reordering
       └────────┬─────────┘
                ▼
       ┌──────────────────┐   all chunks irrelevant       ┌───────────────┐
       │ GRADE (CRAG)     │──────────────────────────────►│ REWRITE QUERY │──► RETRIEVE (max 2 retries)
       │ LLM grades each  │                               └───────────────┘
       │ chunk relevant / │   still nothing after retries ─► answerable=false → refusal
       │ irrelevant       │
       └────────┬─────────┘
                │ relevant chunks
                ▼
       ┌──────────────────┐
       │ GENERATE         │  structured output: GroundedAnswer (+ image inputs if needed)
       └────────┬─────────┘
                ▼
       ┌──────────────────┐
       │ VERIFY CITATIONS │  each quote must appear word for word in its cited chunk;
       │                  │  failing citations are dropped; if none remain → regenerate once
       └────────┬─────────┘
                ▼
           stream to client + write trace
```

### 6.2 Output schema

```python
class Citation(BaseModel):
    chunk_id: int
    act: str | None            # "constitution" | "bns" | ... | None for uploads
    reference: str             # "Article 21", "Section 103(1)", "Figure 3, p.12"
    quote: str                 # exact supporting span from the chunk

class GroundedAnswer(BaseModel):
    answerable: bool
    answer: str                # "The provided sources do not cover this." when answerable=False
    citations: list[Citation]
    confidence: Literal["high", "medium", "low"]
    follow_up_questions: list[str] = []
```

### 6.3 Technique catalogue

| Stage | Technique | Config key | Status in v0 |
|---|---|---|---|
| Query | History-aware rewrite | `query.rewrite` | ✅ exists |
| Query | Multi-query expansion | `query.multi_query: 3` | ✅ Phase 5 |
| Query | HyDE (hypothetical answer embedding) | `query.hyde` | ✅ Phase 5 (side experiment) |
| Query | Decomposition (multi-hop) | `query.decompose` | ✅ Phase 5 |
| Query | Router + metadata filter extraction | `router.enabled` | ✅ Phase 5 |
| Retrieve | Dense | `retrieval.mode=dense` | ✅ (FAISS → pgvector) |
| Retrieve | Keyword (tsvector) | `retrieval.mode=sparse` | ✅ Phase 2 |
| Retrieve | Hybrid (RRF) | `retrieval.mode=hybrid` | ✅ Phase 2 |
| Retrieve | CLIP image search | `multimodal.clip` | Phase 7 |
| Post | MMR | `post.mmr` | ✅ exists |
| Post | Cross-encoder rerank | `rerank.enabled` | ✅ Phase 2 |
| Post | Parent expansion | `chunking.parent_child` | ✅ Phase 2 |
| Post | Long-context reorder | `post.reorder` | ✅ Phase 2 |
| Post | Context compression | `post.compress` | not built (CRAG filtering covers most of it) |
| Control | Corrective RAG (grade + retry) | `crag.enabled` | ✅ Phase 5 |
| Generate | Structured output + citation check | always on | ✅ Phase 3 |

---

## 7. Pipeline configs

`lexrag/config/pipelines/*.yaml`, one per experiment. The baseline reproduces v0 exactly.

```yaml
# baseline.yaml (v0 behaviour)
name: baseline
chunking:   {strategy: recursive, size: 1000, overlap: 200, parent_child: false}
enrich:     {contextual: false}
query:      {rewrite: true, multi_query: 0, hyde: false, decompose: false}
router:     {enabled: false}
retrieval:  {mode: dense, k: 10}
post:       {mmr: {fetch_k: 20, lambda: 0.5}, compress: false}
rerank:     {enabled: false}
crag:       {enabled: false}
multimodal: {captions: false, clip: false}
llm:        {provider: groq, model: openai/gpt-oss-20b, temperature: 0}
```

```yaml
# full.yaml, as built: each ladder step extends the previous one (merged view)
chunking:   {strategy: parent_child, contextual: structural}
retrieval:  {mode: hybrid, k: 30, rrf_k: 60}
rerank:     {enabled: true, backend: flashrank, model: ms-marco-MiniLM-L-12-v2, candidates: 30}
post:       {mmr: null, reorder: true}
query:      {multi_query: 3, decompose: true, hyde: false}
router:     {enabled: true}
crag:       {enabled: true, max_retries: 2, filter: true}
generation: {mode: grounded, max_context_chars: 12000}
final_k: 6
```

**Ablation ladder** as built (each step adds one technique; configs use `extends:` so each file states only its change): `baseline → step0_grounded → step1_structure → step2_hybrid → step3_rerank → step4_contextual → step5_parent_child → step6_reorder → step7_multi_query → step8_decompose → step9_router → step10_crag → full`. Side experiments: `side_dense_only`, `side_sparse_only`, `side_hyde` (later: `bge_small_embeddings`, `clip_vs_captions`).

---

## 8. Data model

```sql
CREATE EXTENSION IF NOT EXISTS vector;

-- Corpus ---------------------------------------------------------------
CREATE TABLE documents (
  id            SERIAL PRIMARY KEY,
  session_id    TEXT,                       -- NULL for the shared statute corpus
  doc_type      TEXT NOT NULL,              -- 'statute' | 'upload'
  act           TEXT,                       -- 'constitution' | 'bns' | 'bnss' | 'bsa'
  title         TEXT, source_url TEXT, file_path TEXT,
  file_hash     TEXT UNIQUE,
  created_at    TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE images (
  id            SERIAL PRIMARY KEY,
  document_id   INT REFERENCES documents(id) ON DELETE CASCADE,
  page          INT, storage_path TEXT, caption TEXT,
  description   JSONB                       -- ImageDescription
);

CREATE TABLE chunks (
  id             SERIAL PRIMARY KEY,
  document_id    INT REFERENCES documents(id) ON DELETE CASCADE,
  index_version  TEXT NOT NULL,             -- e.g. 'structure_aware+ctx@v1': several strategies can coexist
  chunk_type     TEXT NOT NULL DEFAULT 'text',  -- 'text' | 'table' | 'image'
  parent_id      INT REFERENCES chunks(id),
  image_id       INT REFERENCES images(id),
  content        TEXT NOT NULL,             -- what the LLM sees
  context_prefix TEXT,                      -- contextual-retrieval sentence(s)
  structure_path TEXT,                      -- 'constitution/part-III/article-21'
  act TEXT, article_no TEXT, section_no TEXT, page INT,
  content_hash   TEXT NOT NULL,
  embedding      VECTOR(1024),
  clip_embedding VECTOR(768),
  tsv            TSVECTOR GENERATED ALWAYS AS
                 (to_tsvector('english', coalesce(context_prefix,'') || ' ' || content)) STORED,
  UNIQUE (index_version, content_hash)
);
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON chunks USING hnsw (clip_embedding vector_cosine_ops);
CREATE INDEX ON chunks USING gin (tsv);
CREATE INDEX ON chunks (index_version, act, article_no);

-- App ------------------------------------------------------------------
CREATE TABLE sessions (id TEXT PRIMARY KEY, created_at TIMESTAMPTZ DEFAULT now());
CREATE TABLE messages (
  id SERIAL PRIMARY KEY, session_id TEXT REFERENCES sessions(id),
  role TEXT, content TEXT, answer JSONB,    -- GroundedAnswer
  pipeline TEXT, trace_id TEXT, created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE feedback (
  id SERIAL PRIMARY KEY, message_id INT REFERENCES messages(id),
  rating SMALLINT CHECK (rating IN (-1, 1)), reason TEXT, created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE llm_calls (
  id SERIAL PRIMARY KEY, trace_id TEXT, stage TEXT,  -- 'rewrite'|'grade'|'generate'|'judge'|...
  model TEXT, input_tokens INT, output_tokens INT, latency_ms INT, cost_usd NUMERIC(10,6),
  ok BOOLEAN, created_at TIMESTAMPTZ DEFAULT now()
);

-- Evals ----------------------------------------------------------------
CREATE TABLE testset (
  id SERIAL PRIMARY KEY, version TEXT, qtype TEXT,   -- factual|multi_hop|comparison|unanswerable|conversational|figure
  question TEXT, chat_history JSONB, reference_answer TEXT,
  relevant_refs TEXT[],                    -- e.g. {'constitution/article-21','bns/section-103'}
  source TEXT                              -- 'human' | 'synthetic_reviewed' | 'production'
);
CREATE TABLE eval_runs (
  id SERIAL PRIMARY KEY, pipeline TEXT, config JSONB, testset_version TEXT,
  git_sha TEXT, judge_model TEXT, started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ, summary JSONB
);
CREATE TABLE eval_results (
  id SERIAL PRIMARY KEY, run_id INT REFERENCES eval_runs(id), testset_id INT REFERENCES testset(id),
  retrieved_refs TEXT[], answer JSONB, metrics JSONB,  -- {"recall@5":1,"faithfulness":0.83,...}
  latency_ms INT, cost_usd NUMERIC(10,6)
);
```

`index_version` lets several chunking strategies live side by side in one table, so ablations don't need re-ingestion between runs.

### 8.1 Object storage (Supabase Storage)

Binary files never go into Postgres. Postgres stores only the **object key** (`documents.file_path`, `images.storage_path`).

| Bucket | Visibility | Object key pattern | Contents | Lifecycle |
|---|---|---|---|---|
| `corpus` | private | `statutes/{act}/{file_hash}.pdf` | Source statute PDFs, multimodal demo reports | Permanent |
| `uploads` | private | `sessions/{session_id}/{file_hash}.{ext}` | User-uploaded files | Deleted after 24h |
| `figures` | private | `{document_id}/p{page}_{n}.png` | Cropped figures from any document | Same lifetime as the parent document |

- **Access:** only the backend talks to Supabase, using the `service_role` key. That key stays server-side and is never sent to the browser. All buckets are private, with no public URLs.
- **Serving images and PDFs to the browser:** `GET /images/{id}` and the citation "view source" link return a **short-lived signed URL** (5 min) created by the backend.
- **Uploads:** the browser sends the file to FastAPI `/upload`, which validates type, size and page count, uploads it to `uploads/`, and records `documents.file_path`. Background indexing then downloads the file from storage, so the API container stays stateless (Render's disk is temporary).
- **Expiry:** queries ignore uploads older than 24h, and the API deletes them at startup and hourly: it removes `uploads/sessions/*` objects older than 24h, plus their `documents` rows (chunks and figures are removed by `ON DELETE CASCADE`, and figure objects by the same job).
- **Client:** the `supabase` Python SDK (`storage.from_(bucket).upload / create_signed_url / remove`), wrapped in `lexrag/storage/supabase_store.py` behind a small `ObjectStore` interface (`put`, `get`, `signed_url`, `delete`). A `LocalStore` implementation (a folder on disk) is used for local development and tests.
- **Free-tier fit:** 1GB of storage is plenty: the statutes total well under 50MB, and uploads expire after 24h.

---

## 9. API

All routes are served under `/api` (the SPA is at `/`). Answers are structured and verified after generation,
so the stream carries pipeline progress rather than raw tokens: streaming half an answer could show claims that
citation verification later removes.

| Method | Path | Body / query | Returns |
|---|---|---|---|
| POST | `/chat` | `{session_id, message, pipeline?, scope?="law"\|"uploads"}` | SSE: one `stage` event per graph node (route, retrieved provisions, CRAG grades), then an `answer` event (`GroundedAnswer` + sources + trace) |
| POST | `/upload` | multipart files | `{document_ids, chunks, images}`, indexed in the background |
| GET | `/documents/{id}/chunks/{chunk_id}` | | chunk text + metadata (for citation popovers) |
| GET | `/images/{id}` | | 307 redirect to a 5-minute signed Supabase Storage URL |
| GET | `/documents/{id}/source` | | 307 redirect to a signed URL for the original PDF |
| POST | `/feedback` | `{message_id, rating, reason?}` | 204 |
| GET | `/eval/runs` | | list of runs with summary metrics |
| GET | `/eval/runs/{id}` | | per-question results |
| GET | `/eval/compare?runs=1,2,3` | | ablation table data |
| GET | `/health` · `/stats` | | status · users / queries / 👍 rate |

---

## 10. Frontend

A Next.js + TypeScript site (`web/`), exported to static files and served by FastAPI, so there is one container, one origin and no Node process in production.

- **Ask:** streamed answers. Each citation (`Art. 21`, `BNS s. 303`) opens the full section beside the answer with the quoted words highlighted; on phones it opens over the answer. Feedback with an optional reason. Method (standard / thorough / basic) and scope (the acts / my documents) selectors.
- **The acts:** contents, filter and reader for all four acts, with previous/next and a link to the page in the official PDF (`/api/acts`).
- **Documents:** upload files, see when they are ready, then ask about them.
- **Test results:** the ablation table with bars, and a question-by-question view of what each version missed. Runs made before a pipeline change are not presented as the live version.
- "Not legal advice" sits under the question box.

---

## 11. Evaluation framework

### 11.1 Test set (versioned: `testset.version = v1, v2, …`)

| Type | Count | How it's made | Example |
|---|---|---|---|
| factual | 60 | 20 human + 40 synthetic | "What does Article 21 guarantee?" |
| multi_hop | 30 | 10 human + 20 synthetic | "Which BNS section replaced IPC 302 and what is its punishment?" |
| comparison | 20 | human | "How do Articles 14 and 15 differ?" |
| unanswerable | 30 | human (questions that are near the corpus but not answered by it) | "What is the GST rate on cars?" |
| conversational | 20 | human (2–3 turn dialogues) | "…and what about the exceptions to it?" |
| figure | 20 | human, multimodal corpus | "What was the GDP growth trend in Figure 1.3?" |
| **Total** | **~180** | | |

**Synthetic generation** (`evals/testset/build_synthetic.py`): sample chunks (stratified by act and part) → an LLM generates a question, reference answer and relevant references through a structured output → automatic filters (the question must not quote the chunk word for word; it must be answerable from the chunk according to a judge) → **human review** in a small CLI (accept / edit / reject). Only reviewed items enter the test set.

### 11.2 Metrics

| Layer | Metric | Definition | Needs an LLM? |
|---|---|---|---|
| Retrieval | hit@k | ≥1 relevant reference in the top-k | no |
| Retrieval | recall@k | share of relevant references found in the top-k | no |
| Retrieval | MRR | 1 / rank of the first relevant result | no |
| Retrieval | nDCG@k | rank-discounted relevance | no |
| Retrieval | context precision | share of retrieved chunks judged relevant | yes |
| Retrieval | image recall@k | for `figure` questions: correct image in the top-k | no |
| Generation | **faithfulness** | split the answer into atomic claims; share of claims supported by the retrieved context | yes |
| Generation | answer correctness | judge compares against the reference answer (scored 1–5, normalised) | yes |
| Generation | answer relevance | does the answer address the question? | yes |
| Generation | **citation precision** | share of citations whose quote exists in the chunk (string check) **and** supports the claim (judge) | partly |
| Generation | citation recall | share of claims that have at least one citation | yes |
| Generation | **refusal accuracy** | correct refusals on `unanswerable` + correct answers on answerable (reported as precision/recall) | no |
| Multimodal | caption faithfulness | values in the image description actually appear in the image (VLM judge) | yes |
| System | p50 / p95 latency, tokens, $/query, LLM calls/query | from `llm_calls` | no |

All metrics are **implemented from scratch** in `evals/metrics/`, each a short and readable function. A subset is cross-checked against **Ragas** to confirm the implementation agrees.

### 11.3 Judge calibration
1. Hand-label 30 answers for faithfulness and correctness (pass/fail).
2. Run the judge on the same 30.
3. Report **Cohen's κ** and a confusion matrix. A judge is trusted only if κ ≥ 0.6. Otherwise, refine the judge prompt or rubric, or switch to a stronger judge model, and repeat.
4. Use a **different, stronger model** for judging than for generating (e.g. a larger model on Groq), to reduce self-preference bias.

### 11.4 Three evaluation loops

```
 OFFLINE  ─ every config × full test set ─► eval_runs/eval_results ─► Eval Lab + README ablation table
 CI GATE  ─ on every PR: 30-question smoke set × `full` config
            fail if faithfulness, recall@5 or refusal accuracy drops > 3 points vs main
 ONLINE   ─ 👍/👎 on every answer + async faithfulness judge on 10% of production traffic
            → low-scoring / 👎 cases go into a review queue → reviewed ones enter testset v(n+1)
```

### 11.5 Example deliverable (README)

| Pipeline | Recall@5 | MRR | Faithfulness | Correctness | Citation prec. | Refusal acc. | p95 (s) | $/1k q |
|---|---|---|---|---|---|---|---|---|
| baseline (v0) | | | | | | | | |
| + structure_aware | | | | | | | | |
| + hybrid | | | | | | | | |
| + rerank | | | | | | | | |
| + contextual | | | | | | | | |
| + parent_child | | | | | | | | |
| + multi_query | | | | | | | | |
| + crag | | | | | | | | |
| **full** | | | | | | | | |

Plus a breakdown **by question type**: multi-hop and unanswerable questions are where advanced techniques usually show their value.

---

## 12. Observability & cost control

- **LangSmith** tracing on every graph node (the env vars already exist in v0). `trace_id` is stored on `messages`.
- **`llm_calls` table:** tokens, latency and cost per stage. `/stats` and the Eval Lab show $/query and latency per pipeline.
- **Caching:** embeddings (by text hash), contextual prefixes (by chunk hash), rerank scores (by query + chunk hash) and eval answers (by config hash + question ID), so eval reruns are cheap.
- **Budgets:** at most 6 LLM calls per query, a CRAG retry cap of 2, context capped at 6 chunks after reranking, and a per-session rate limit of 30 messages per 10 minutes.
- **Logging:** the existing structured `custom_logger`, with `trace_id` on every line.

---

## 13. Deployment & CI/CD

```
 developer ─► GitHub (PR) ─► Actions: ruff · pytest · eval smoke gate ─► merge to main
                                                                     │
                                                                     ▼
                                              Docker image (multi-stage, uv) ─► Render web service
                                                                                 (or HF Spaces if CLIP is needed at query time)
 Neon Postgres (pgvector) ◄──────────────────────────────────────────────────────┤
 Supabase Storage (buckets: corpus, uploads, figures) ◄─────────────────────────┘
 Scheduled: GitHub Actions nightly full eval on `full` config → posts summary to the Eval Lab
            In-app hourly cleanup of expired uploads (§8.1)
```

- `docker-compose.yml` for local development: `api` + `pgvector/pgvector:pg16`. Storage uses `LocalStore` locally (set `STORAGE_BACKEND=local|supabase`).
- **Secrets:** `GROQ_API_KEY`, `MISTRAL_API_KEY`, `DATABASE_URL`, `LANGCHAIN_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` are kept in Render and GitHub secrets. `.env` exists only locally and is gitignored. The v0 `ApiKeyManager` (ECS-style JSON secret) is kept.
- The statute corpus is indexed **once** by `python -m lexrag.ingest --corpus statutes --index-version <v>` and stored in Neon. The deploy doesn't re-index.

---

## 14. Security & safety

| Risk | Mitigation |
|---|---|
| Prompt injection inside uploaded documents | Retrieved text is wrapped in delimiters marked as *data*. The system prompt forbids following instructions found in it. Upload scope is isolated per session |
| Unsafe deserialization (v0 FAISS `allow_dangerous_deserialization`) | Removed: pgvector replaces the pickle files |
| Malicious or huge uploads | File-type allowlist, 20MB cap, page cap (200), per-session quota; parsing runs in a background task with a timeout |
| Hallucinated legal claims | Mandatory citations + verified quotes + refusal path + a visible disclaimer |
| Leaked API keys | Secrets only in env/secret stores. Pre-commit `gitleaks` hook |
| Abuse / cost blow-up | Rate limits, LLM call budgets, max tokens per response |
| PII in uploads | Uploads expire after 24h (hidden at once, deleted by the API within the hour while it runs). No training on user data. Stated in the UI |
| Leaked storage access | All buckets private. `service_role` key is server-side only. Browser gets 5-minute signed URLs only |

---

## 15. Repository layout

```
LLmops/
├── ARCHITECTURE.md                  ← this file
├── README.md                        # pitch, demo GIF, ablation table, how to run
├── lexrag/                          # renamed from multi_doc_chat/
│   ├── config/
│   │   ├── config.yaml              # models, db, limits
│   │   └── pipelines/               # baseline.yaml, full.yaml, ablation steps…
│   ├── logger/  exceptions/         # v0, kept
│   ├── utils/                       # model_loader (+VLM, CLIP), config_loader, file_io, documents_ops (v0, fixed)
│   ├── prompts/prompt_library.py    # v0 prompts + router, multi_query, hyde, grade, generate, contextualize, caption, judges
│   ├── model/models.py              # GroundedAnswer, Citation, ImageDescription, API DTOs
│   ├── db/  schema.sql · session.py · repo.py
│   ├── storage/  base.py (ObjectStore) · supabase_store.py · local_store.py
│   ├── ingestion/  parsers.py · structure.py · chunkers.py · contextualize.py · images.py · embed.py · indexer.py
│   ├── retrieval/  dense.py · sparse.py · clip.py · hybrid.py · rerank.py · post.py
│   ├── query/      rewrite.py · multi_query.py · hyde.py · decompose.py · router.py
│   ├── generation/ answer.py · citation_check.py
│   ├── graph/      state.py · rag_graph.py
│   └── legacy/     conversational_rag.py   # v0 LCEL chain, kept as the 'baseline' runner
├── evals/
│   ├── testset/   build_synthetic.py · review_cli.py · golden.jsonl
│   ├── metrics/   retrieval.py · faithfulness.py · correctness.py · citation.py · refusal.py · multimodal.py
│   ├── judges/    prompts.py · calibrate.py
│   ├── run.py     report.py
├── api/           main.py · routes/ · deps.py
├── web/           Next.js site: app/ (pages) · components/ · lib/
├── tests/         unit (chunkers, rrf, metrics, citation_check) · api · fixtures/
├── scripts/       download_corpus.py · ingest.py
├── .github/workflows/  ci.yml · nightly_eval.yml
├── Dockerfile · docker-compose.yml · pyproject.toml · uv.lock
```

---

## 16. Tech stack

| Layer | Choice |
|---|---|
| Language / packaging | Python 3.13, `uv` |
| API | FastAPI, Uvicorn, SSE (`sse-starlette`) |
| Orchestration | LangChain (existing), LangGraph |
| LLM (generation) | Groq `openai/gpt-oss-20b` (configurable) |
| LLM (judge) | a stronger, different model (e.g. a larger model on Groq), configurable |
| VLM | Groq Llama 4 Scout (vision) / Mistral Pixtral / Qwen2.5-VL (Ollama) |
| Text embeddings | `mistral-embed` (default), `bge-small-en-v1.5` (ablation) |
| Image embeddings | SigLIP 2 / CLIP ViT-B/32 / jina-clip-v2 (experiment) |
| Reranker | FlashRank `ms-marco-MiniLM-L-12-v2` (default, ONNX); `BAAI/bge-reranker-v2-m3` via sentence-transformers (optional) |
| Parsing | docling, PyMuPDF |
| Database | PostgreSQL 16 + pgvector (Neon in prod, Docker locally), SQLAlchemy |
| Object storage | Supabase Storage (`supabase` Python SDK); local-disk store for dev/tests |
| Eval cross-check | Ragas |
| Tracing | LangSmith |
| Frontend | Next.js (static export), TypeScript, plain CSS |
| CI/CD | GitHub Actions, Docker, Render / HF Spaces |
| Quality | ruff, pytest, pre-commit, gitleaks |

---

## 17. Phase-wise build plan

Estimates assume focused pair-work (you + Claude Code). **Phases 0–6 make up the 2-day MVP**, Phase 7 is Day 3, and Phases 8–9 are ongoing.

### Overview

| Phase | Name | Time | Outcome |
|---|---|---|---|
| 0 | Clean-up & foundations | 2 h | v0 bugs fixed, repo restructured, Postgres running |
| 1 | Corpus & indexing | 4 h | Statutes indexed with 3+ chunking strategies |
| 2 | Retrieval stack | 3 h | Dense, keyword, hybrid, rerank, parent expansion |
| 3 | Grounded generation | 2 h | Structured answers with verified citations; baseline config reproduces v0 |
| 4 | Evaluation framework | 5 h | Test set, metrics, judge calibration, first ablation table |
| 5 | Advanced RAG | 3 h | Router, multi-query, HyDE, decomposition, CRAG in LangGraph |
| 6 | API, UI, deploy | 4 h | Live URL, Eval Lab tab, CI eval gate |
| 7 | Multimodal | 5 h | Image pipeline (captions + CLIP experiment), figure evals |
| 8 | Launch & online evals | ongoing | Real users, feedback loop, testset v2 |
| 9 | Stretch | later | ColPali, fine-tuned embeddings, case law |

### Phase 0: Clean-up & foundations (Day 1, 09:00–11:00)
**Tasks**
- [ ] Create branch `lexrag`. Rename `multi_doc_chat/` → `lexrag/`. Move the v0 chain to `lexrag/legacy/`.
- [ ] Fix v0 bugs: the chunk fingerprint (use a content hash instead of `source::`), the lost original filename in `file_io.py`, the unused `max_tokens` in `model_loader.py`, the duplicated `SUPPORTED_EXTENSIONS`.
- [ ] Complete `pyproject.toml` (langchain-community, langchain-groq, langchain-mistralai, langgraph, fastapi, sqlalchemy, psycopg, pgvector, docling, pymupdf, sentence-transformers, ragas, pytest, ruff).
- [ ] `docker-compose.yml` with `pgvector/pgvector:pg16`. Apply `schema.sql`.
- [ ] `storage/` module: `ObjectStore` interface, `LocalStore`, `SupabaseStore`. Create the Supabase project and the private buckets `corpus`, `uploads`, `figures`.
- [ ] Rotate the exposed Mistral key and fix the `.env` formatting.

**Exit criteria:** `docker compose up` starts the DB, `pytest` passes (smoke test), `uv sync` works on a clean clone.

### Phase 1: Corpus & indexing (Day 1, 11:00–15:00)
**Tasks**
- [ ] `scripts/download_corpus.py`: fetch the Constitution, BNS, BNSS and BSA PDFs.
- [ ] `parsers.py` (docling + PyMuPDF fallback) → `Block` list.
- [ ] `structure.py`: Part/Chapter/Article/Section tree with `structure_path`.
- [ ] `chunkers.py`: `fixed`, `recursive`, `structure_aware`, `parent_child` (`semantic` is optional).
- [ ] `contextualize.py`: contextual-retrieval prefixes, cached.
- [ ] `embed.py` + `indexer.py`: batched, cached, idempotent upserts with `index_version`.
- [ ] Unit tests: the structure parser on 5 known Articles; the chunkers on fixtures.

**Exit criteria:** `SELECT index_version, count(*) FROM chunks GROUP BY 1` shows 3+ strategies. Article 21 is one clean chunk under `structure_aware`.

### Phase 2: Retrieval stack (Day 1, 15:00–18:00)
**Tasks**
- [ ] `dense.py` (pgvector cosine), `sparse.py` (`websearch_to_tsquery` + `ts_rank_cd`).
- [ ] `hybrid.py`: Reciprocal Rank Fusion with configurable `rrf_k`, plus metadata filters (`act`, `session_id`).
- [ ] `rerank.py`: cross-encoder with a local/API switch.
- [ ] `post.py`: parent expansion, dedupe, MMR, long-context reordering.
- [ ] `config/pipelines/*.yaml` + a loader that builds a retriever from a config.

**Exit criteria:** for "right to life", `full` returns Article 21 at rank 1; for "punishment for murder", BNS Section 103 is in the top 3.

### Phase 3: Grounded generation (Day 1, 18:00–20:00)
**Tasks**
- [ ] `GroundedAnswer` / `Citation` Pydantic models. Generation prompt with delimiters marking retrieved text as data.
- [ ] `answer.py` using `with_structured_output`, with 1 retry on validation failure.
- [ ] `citation_check.py`: word-for-word quote matching; drop bad citations; regenerate if none remain.
- [ ] `baseline` config reproduces v0 behaviour through `legacy/`.

**Exit criteria:** 10 manual questions all return valid JSON with verified citations. An out-of-scope question returns `answerable=false`.

**Evening (you, ~2 h):** write **60 golden questions** (factual, comparison, unanswerable, conversational). This is domain-expert work and stays human.

### Phase 4: Evaluation framework (Day 2, 09:00–14:00)
**Tasks**
- [ ] `build_synthetic.py` + `review_cli.py` → about 60 reviewed synthetic questions. Load into `testset` as v1.
- [ ] `metrics/`: retrieval (hit, recall, MRR, nDCG), faithfulness (claim decomposition), correctness, citation precision/recall, refusal accuracy.
- [ ] `judges/calibrate.py`: hand-label 30 answers → Cohen's κ. Iterate on the judge prompt until κ ≥ 0.6.
- [ ] `run.py`: config × testset, parallel, cached, written to `eval_runs` / `eval_results`. `report.py` → markdown table + charts.
- [ ] Run the ablation ladder from baseline up to +contextual.

**Exit criteria:** the first ablation table is in the README with real numbers. The judge κ is reported.

### Phase 5: Advanced RAG (Day 2, 14:00–17:00)
**Tasks**
- [x] `query/planner.py`: law / uploads / chitchat routing, act-filter extraction and decomposition in one structured call.
- [x] `query/multi_query.py`, `query/hyde.py`, `query/engine.py` (multi-query RRF fusion, per-sub-question retrieval, interleaving).
- [x] `graph/rag_graph.py`: the LangGraph state machine with CRAG grade → rewrite → retry (max 2) → refuse.
- [x] Re-run the ablation for `+reorder`, `+multi_query`, `+decompose`, `+router`, `+crag`, plus the `hyde` side experiment.

**Exit criteria:** the full ablation ladder is complete. Multi-hop and unanswerable breakdowns show where CRAG and decomposition help (or don't; report honestly).

### Phase 6: API, UI, deploy (Day 2, 17:00–21:00)
**Tasks**
- [x] FastAPI (`api/`): `/api/chat` (SSE: pipeline stages, then the verified answer), `/api/upload` (background indexing), `/api/feedback`, `/api/eval/*`, `/api/health`, `/api/stats`. Per-session and per-IP rate limiting.
- [x] Frontend (`web/`): Ask (citations open the full section beside the answer with the quote highlighted, pipeline and scope selectors, 👍/👎), reader for the four acts, Documents, Test results (ladder table, chart, per-question drill-down, judge κ).
- [x] Multi-stage Dockerfile (uv, reranker baked in, non-root) + `render.yaml` blueprint. *Deploy itself needs the owner's Render/Neon/Supabase accounts (README → Deploy).*
- [x] API background task: hourly, deleting expired uploads (§8.1).
- [x] `ci.yml`: ruff + pytest (pgvector service) + retrieval regression gate on the dev split (`evals/gate.yaml`).
- [ ] README: live link and demo GIF (after deploy).

**Exit criteria:** a public URL works end to end. A PR that breaks retrieval fails CI.

### Phase 7: Multimodal (Day 3, ~5 h)
**Tasks**
- [ ] `images.py`: extract figures and captions with docling, store images, convert tables to markdown chunks.
- [ ] VLM captioning → `ImageDescription` → embedded as `chunk_type='image'`.
- [ ] *(Experiment)* SigLIP2/CLIP embeddings → `clip_embedding`, plus a CLIP retriever merged into RRF.
- [ ] Generation sends the actual images to the VLM when image chunks are in context. The UI shows thumbnails.
- [ ] Index the multimodal demo corpus (Economic Survey / RBI report). Write 20 `figure` questions.
- [ ] Evals: image recall@k (captions vs CLIP vs both), caption faithfulness, answer correctness with vs without the image.

**Exit criteria:** a multimodal ablation table is in the README. Uploading a PDF with charts allows chart questions with figure citations.

### Phase 8: Launch & online evals (ongoing, week 1+)
**Tasks**
- [ ] Share in law-student and UPSC communities (Telegram/WhatsApp groups, r/LawSchoolIndia, r/UPSC) and in your college groups.
- [ ] Async faithfulness judge on 10% of production answers. Review queue for 👎 and low-scoring answers.
- [ ] Reviewed production failures → testset v2. Re-run evals and report the change.
- [ ] Nightly full eval (`nightly_eval.yml`).
- [ ] Track: weekly active users, queries, 👍 rate, p95 latency, $/query. Shown on `/stats`.

**Exit criteria:** N real users, testset v2 includes production questions, and one improvement was shipped because of online feedback (a good story for interviews).

### Phase 9: Stretch (later)
- ColPali/ColQwen2 page-image retrieval as a third multimodal path.
- Fine-tune a small embedding model on (question, Article) pairs from the test set and synthetic data; compare against mistral-embed.
- Case-law corpus (Supreme Court judgements) with graph links from judgements to the Articles they cite (GraphRAG).
- An MCP server exposing `search_law(query, act)` for use from Claude or other agents.
- Hindi and other Indian-language questions (multilingual embeddings, translation-based retrieval).

### Milestone checklist

| Milestone | Proves (JD mapping) |
|---|---|
| M1: v0 bugs fixed, pgvector | Python backend, SQL |
| M2: chunking + hybrid + rerank | Embeddings, search systems |
| M3: structured cited answers | Prompting, structured outputs |
| M4: eval framework + ablation table | **LLM evals**, RAG pipelines |
| M5: LangGraph CRAG + router | Agents / tool use, picking up new tools |
| M6: live deploy + CI eval gate | Docker / cloud deploys |
| M7: multimodal | Embeddings (cross-modal), VLMs |
| M8: real users + online evals | Side project live and used by real people |

---

## 18. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Groq free-tier rate limits during eval sweeps | Slow ablations | Cache everything, use a 30-question dev subset while iterating, run full sweeps overnight |
| PDF structure parsing is messy (footnotes, amendments, page headers) | Poor `structure_aware` chunks | Clean up page headers and footers. Hand-check 20 Articles. Fall back to `recursive` for unparsed regions |
| LLM judge is unreliable | Misleading metrics | Calibrate against human labels (κ). Use a stronger judge model. Prefer deterministic metrics where possible |
| Synthetic questions are too easy (copy chunk wording) | Inflated scores | Lexical-overlap filter, human review, report human-only and synthetic scores separately |
| CLIP/SigLIP RAM exceeds the free hosting tier | Can't serve CLIP at query time | Offline image embeddings. Jina API or HF Spaces for the query-side text encoder |
| Scope creep | MVP slips | Phases 0–6 are the MVP. Phase 7+ only after the live URL exists |
| Legal accuracy concerns | User trust | Mandatory citations, refusal path, visible disclaimer, link to the official source text |

---

## 19. Future work
See Phase 9. Also: query-level caching, a semantic cache for frequent questions, A/B testing pipelines on live traffic (by session), and per-question-type routing to the cheapest pipeline that meets the quality bar.
