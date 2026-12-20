# Multi-stage build: uv resolves the locked environment in the builder; the runtime image gets only the venv,
# the app code and the reranker model (downloaded at build time so cold starts don't fetch 34 MB).
# The website: a static Next.js export, so Node is needed only here and not in the running image.
FROM node:24-slim AS web
WORKDIR /web
ENV NEXT_TELEMETRY_DISABLED=1
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build

FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.26 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY lexrag ./lexrag
COPY api ./api
COPY evals ./evals
RUN uv sync --frozen --no-dev
RUN /app/.venv/bin/python -c "from flashrank import Ranker; Ranker(model_name='ms-marco-MiniLM-L-12-v2', cache_dir='/app/.cache/flashrank')"
# The Mistral embeddings client tokenizes inputs with the Mixtral tokenizer (1.7 MB from Hugging Face): bake it in
# so a cold start doesn't download it, and run offline so nothing reaches for the Hub at request time.
RUN HF_HOME=/app/.cache/hf /app/.venv/bin/python -c "from tokenizers import Tokenizer; Tokenizer.from_pretrained('mistralai/Mixtral-8x7B-v0.1')"

FROM python:3.13-slim
RUN useradd --create-home --uid 1000 app && mkdir -p /app/logs && chown -R app:app /app
WORKDIR /app
COPY --from=builder --chown=app:app /app /app
COPY --from=web --chown=app:app /web/out ./web/out
COPY --chown=app:app scripts ./scripts
USER app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 ENV=production PORT=8000 HF_HOME=/app/.cache/hf HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/api/health', timeout=4)"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
