FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# pip-кеш як BuildKit cache mount: колеса не перекачуються при зміні requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
 && pip install -r requirements.txt

ARG SHIELD_MODEL_REPO=lukovskiy/shield-v3
ARG HF_TOKEN=""

# Ваги запікаються в образ (offline-автономність), але завантажуються рівно ОДИН раз:
# BuildKit cache mount /opt/hf-cache переживає інвалідацію шарів і повторні збірки,
# тож при rebuild великий download (≈1 ГБ) не повторюється — лише копіювання з кешу.
RUN --mount=type=cache,target=/opt/hf-cache \
    HF_TOKEN="${HF_TOKEN}" python -c "\
import os, pathlib; \
from huggingface_hub import snapshot_download; \
snapshot_download(repo_id='${SHIELD_MODEL_REPO}', \
                  local_dir='/app/model', \
                  cache_dir='/opt/hf-cache', \
                  token=os.environ.get('HF_TOKEN') or None); \
assert (pathlib.Path('/app/model') / 'config.json').exists(), 'config.json missing'; \
print('model baked into /app/model')"

ENV SHIELD_MODEL_ID=/app/model \
    SHIELD_MAX_LENGTH=256 \
    SHIELD_THRESHOLD=0.5 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1

COPY app/ ./app/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
