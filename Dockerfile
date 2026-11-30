# syntax=docker/dockerfile:1
# CPU image for public deployment (e.g. Hugging Face Spaces). MySQL and Milvus are external
# services configured through DATABASE_URL / MILVUS_URI / MILVUS_TOKEN at runtime.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache \
    PORT=7860

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /usr/local/bin/uv

WORKDIR /app

# Locked versions for everything except torch: the lock pins the CUDA build, the image uses CPU.
COPY pyproject.toml uv.lock ./
RUN uv export --locked --no-dev --no-hashes --no-annotate --no-emit-project \
        --no-emit-package torch -o /tmp/requirements.txt \
    && grep -vE '^(nvidia-|triton|cuda-)' /tmp/requirements.txt > /tmp/requirements-cpu.txt \
    && pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r /tmp/requirements-cpu.txt \
    && rm /tmp/requirements*.txt

# Bake BGE weights into the image so a cold start does not download 3.3 GB.
ARG BAKE_MODELS=1
RUN if [ "$BAKE_MODELS" = "1" ]; then \
        python -c "from huggingface_hub import snapshot_download as d; d('BAAI/bge-m3'); d('BAAI/bge-reranker-v2-m3')"; \
    fi

COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app
COPY config ./config
COPY evals ./evals
COPY knowledge ./knowledge
COPY mcp_servers ./mcp_servers
COPY reports ./reports
COPY scripts ./scripts
COPY tool_plugins ./tool_plugins

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd -m -u 1000 app \
    && mkdir -p /app/.runtime \
    && chown -R app:app /app /opt/hf-cache 2>/dev/null || chown -R app:app /app
USER app

EXPOSE 7860
CMD ["python", "-m", "scripts.container_entry"]
