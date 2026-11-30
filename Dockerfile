# syntax=docker/dockerfile:1
# Slim container image for public deployment (e.g. Hugging Face Spaces free CPU tier).
# By default (LOCAL_BGE_MODELS=0), BGE embedding & reranking run via RETRIEVAL_BACKEND=api
# so the image avoids ~5 GB of PyTorch + local BGE weights and starts in seconds.
FROM python:3.12-slim

ARG LOCAL_BGE_MODELS=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache \
    RETRIEVAL_BACKEND=api \
    PORT=7860

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN if [ "$LOCAL_BGE_MODELS" = "1" ]; then \
        uv export --locked --no-dev --no-hashes --no-annotate --no-emit-project \
            --no-emit-package torch -o /tmp/requirements.txt \
        && grep -vE '^(nvidia-|triton|cuda-)' /tmp/requirements.txt > /tmp/requirements-filtered.txt \
        && pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu \
        && pip install -r /tmp/requirements-filtered.txt \
        && python -c "from huggingface_hub import snapshot_download as d; d('BAAI/bge-m3'); d('BAAI/bge-reranker-v2-m3')"; \
    else \
        uv export --locked --no-dev --no-hashes --no-annotate --no-emit-project \
            --no-emit-package torch --no-emit-package flagembedding -o /tmp/requirements.txt \
        && grep -viE '^(torch|flagembedding|sentence-transformers|transformers|peft|datasets|accelerate|scipy|scikit-learn|safetensors|tokenizers|huggingface-hub|nvidia-|triton|cuda-)' /tmp/requirements.txt > /tmp/requirements-filtered.txt \
        && pip install -r /tmp/requirements-filtered.txt; \
    fi \
    && rm -f /tmp/requirements*.txt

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
