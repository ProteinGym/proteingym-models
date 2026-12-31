FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.13 /uv /uvx /bin/
WORKDIR /opt/program

COPY pyproject.toml uv.lock ./
COPY vendor/ vendor/
RUN uv sync --frozen --no-cache --no-dev --no-install-project
COPY fetch_assets.py upstream.json ./
COPY PROTEINGYM_LICENSE PROSST_LICENSE VENUSREM2_LICENSE ./
RUN HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python fetch_assets.py

COPY README.md ./
COPY src/ src/
RUN uv sync --frozen --no-cache --no-dev --no-editable \
    && mkdir -p /opt/program/output

ENV HF_HUB_OFFLINE=1 \
    HF_MODULES_CACHE=/tmp/hf_modules_cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    UV_NO_SYNC=1 \
    UV_OFFLINE=1 \
    UV_NO_DEV=1 \
    PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["uv", "run", "evedesign-proteingym"]
