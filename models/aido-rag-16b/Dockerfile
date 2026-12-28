FROM python:3.12-slim-bookworm

# C/C++ compiler for sdists in the lock that build from source
RUN apt-get update && apt-get install -y git curl ca-certificates build-essential && rm -rf /var/lib/apt/lists/*

# https://docs.astral.sh/uv/guides/integration/docker/#available-images
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /opt/program

COPY README.md README.md
COPY LICENSE LICENSE
COPY GENBIO_LICENSE GENBIO_LICENSE
COPY APACHE_LICENSE APACHE_LICENSE
COPY Notice Notice
COPY pyproject.toml pyproject.toml
COPY uv.lock uv.lock
COPY src/ src/
RUN uv sync --no-cache

# Structure tokenizer codebook (downloaded at build time, verified by SHA-256)
# plus LLM (hf_cache_dir) and structure encoder (HF_HOME)
RUN mkdir -p /opt/program/data && \
    curl -fL \
        https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/10305771ef3b452fa3908b3ecc45f961f5afff93/proteingym/baselines/AIDO/utils/codebook.pt \
        -o /opt/program/data/codebook.pt && \
    echo "52139fb587368235751a0464fd3be7a6beb0fff2e96a0164012f858702a9bcf8  /opt/program/data/codebook.pt" | sha256sum -c - && \
    uv run --no-sync hf download genbio-ai/AIDO.Protein-RAG-16B-proteingym-dms-zeroshot \
        --cache-dir /opt/program/data/hf_cache && \
    HF_HOME=/opt/program/data/hf_home uv run --no-sync hf download genbio-ai/AIDO.StructureEncoder

ENV AIDO_CODEBOOK_PATH=/opt/program/data/codebook.pt

# structure-encoder cache baked in above
ENV HF_HOME=/opt/program/data/hf_home
# offline: use the baked caches and avoid writing .locks/ to a read-only filesystem
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
# trust_remote_code writes the checkpoint's .py modules here; keep it writable
ENV HF_MODULES_CACHE=/tmp/hf_modules_cache
# deepspeed is only imported (never compiles ops); skip its CUDA toolkit check
ENV DS_IGNORE_CUDA_DETECTION=1

ENTRYPOINT ["uv", "run", "evedesign-proteingym"]