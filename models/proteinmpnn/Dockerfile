FROM python:3.12-slim-bookworm

# C compiler needed by triton to JIT-compile its CUDA kernels at runtime
RUN apt-get update && apt-get install -y git curl ca-certificates build-essential && rm -rf /var/lib/apt/lists/*

# https://docs.astral.sh/uv/guides/integration/docker/#available-images
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /opt/program

# Copy and install dependencies
COPY README.md README.md
COPY LICENSE LICENSE
COPY pyproject.toml pyproject.toml
COPY uv.lock uv.lock
RUN uv sync --no-cache

# checkpoint referenced by model_file_path in the model card
RUN mkdir -p /opt/program/data && \
    curl -L -f --retry 3 --retry-delay 5 https://files.ipd.uw.edu/pub/ligandmpnn/proteinmpnn_v_48_020.pt \
        -o /opt/program/data/proteinmpnn_v_48_020.pt

ENTRYPOINT ["uv", "run", "evedesign-proteingym"]