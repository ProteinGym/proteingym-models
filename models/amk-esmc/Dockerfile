FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /bin/uv
WORKDIR /opt/program

# biotraj ships a Linux wheel for x86-64 but compiles C on arm64.
RUN if [ "$(dpkg --print-architecture)" = arm64 ]; then \
      sed 's|http://deb.debian.org/|https://deb.debian.org/|g' /etc/apt/sources.list.d/debian.sources > /tmp/https.sources && \
      mv /tmp/https.sources /etc/apt/sources.list.d/debian.sources && \
      apt-get -o Acquire::Retries=3 update && \
      apt-get -o Acquire::Retries=3 install -y --no-install-recommends gcc libc6-dev && \
      rm -rf /var/lib/apt/lists/*; \
    fi

ENV HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 \
    HF_HUB_ETAG_TIMEOUT=120 HF_HUB_DOWNLOAD_TIMEOUT=180 UV_HTTP_TIMEOUT=180
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv sync --frozen --no-dev --no-install-project
RUN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv/bin/hf download biohub/ESMC-600M \
    config.json tokenizer.json tokenizer_config.json special_tokens_map.json \
    model.safetensors README.md \
    --revision 45ba85f9664ac065e37fe130fae1ecf43ba92b01 \
    --local-dir data/esmc-600m

COPY README.md ./
COPY LICENSE ESMC_LICENSE APACHE_LICENSE THIRD_PARTY_NOTICE.md ./
COPY src/ src/
RUN uv sync --locked --no-cache --no-dev --no-editable && mkdir -p output
ENV HF_HUB_OFFLINE=1 UV_OFFLINE=1 UV_NO_SYNC=1
ENTRYPOINT ["uv", "run", "evedesign-proteingym"]
