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
RUN /app/.venv/bin/python -m lexrag.lawgraph build
# The NLI check of answers needs ~350 MB and a full CPU, more than Render's free plan: build with
# --build-arg LEXRAG_NLI=1 and run with LEXRAG_NLI=1 where the server has them (lexrag/generation/nli.py).
ARG LEXRAG_NLI=0
RUN if [ "$LEXRAG_NLI" = "1" ]; then /app/.venv/bin/python -m lexrag.generation.nli; fi

FROM python:3.13-slim
# Install Debian's security fixes: the base image can lag behind them (the ECR scan found glibc, perl, util-linux).
RUN apt-get update && apt-get upgrade -y --no-install-recommends && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 app && mkdir -p /app/logs && chown -R app:app /app
WORKDIR /app
COPY --from=builder --chown=app:app /app /app
COPY --from=web --chown=app:app /web/out ./web/out
COPY --chown=app:app scripts ./scripts
USER app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 ENV=production PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/api/health', timeout=4)"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
