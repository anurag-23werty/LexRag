# Deploying on Render and Neon (free plans)

The live demo runs on Render (Docker web service, free plan) with Neon Postgres. Uploads use the container disk
for now; Supabase Storage is supported for durable uploads ([roadmap](ROADMAP.md), item 5).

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
   uv run python -m evals.testset load                                              # eval set (Test results page, CI gate)
   ```
   Some networks block outbound port 5432; use another network if the connection times out.
2. **Render:** New → Blueprint → this repo (`render.yaml`, branch `main`). Enter `GROQ_API_KEY`,
   `MISTRAL_API_KEY`, `COHERE_API_KEY` and `DATABASE_URL` (the Neon string). Without a Cohere key the app reranks
   on the server, which is far slower on the free plan. Check `/api/health` returns `"db": true`.
3. **Optional, durable uploads:** create a Supabase project, run
   `STORAGE_BACKEND=supabase uv run python -m lexrag.storage.supabase_store` to create the private buckets, then
   set `STORAGE_BACKEND=supabase`, `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` on Render.
4. **Optional, CI secrets** (retrieval gate and hourly upload cleanup): `EVAL_DATABASE_URL` (Neon),
   `MISTRAL_API_KEY`, `GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`.

CI (`.github/workflows/ci.yml`) runs ruff and pytest against a pgvector service, builds the website, then a retrieval regression gate
on the dev split (`evals/gate.yaml`): a change that drops recall@5, Hit@5 or MRR below the floors fails the build.
The gate and the cleanup job skip themselves until their secrets are set.
