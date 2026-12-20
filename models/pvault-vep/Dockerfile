FROM python:3.12-slim-bookworm

ARG TARGETARCH
ARG PVAULT_VERSION=v0.1.0
ARG HF_MODEL_REV=d339a27c88649a1f2c09e924684015260eae977a

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Fetch and SHA-256 verify the static musl pvault v0.1.0 binary at build time
# while preserving its AGPL-3.0-or-later LICENSE and NOTICE.md inside the image
RUN set -eu; \
    ARCH="${TARGETARCH:-$(uname -m)}"; \
    case "${ARCH}" in \
      amd64|x86_64) \
        TARGET="x86_64-unknown-linux-musl"; \
        EXPECTED_SHA="ea08be2b59bec48d1e80ac0a9492fc55acf3e7288f5e1605043e4e086203af2a" ;; \
      arm64|aarch64) \
        TARGET="aarch64-unknown-linux-musl"; \
        EXPECTED_SHA="c6bf147813fd242a2bb480fd0e08ef8364f6edd819dde6ae609a25cb76cc8019" ;; \
      *) echo "Unsupported architecture=${ARCH}" >&2; exit 1 ;; \
    esac; \
    TAR="pvault-${PVAULT_VERSION}-${TARGET}.tar.gz"; \
    curl -fsSL --retry 3 --retry-delay 5 -o "/tmp/${TAR}" \
      "https://github.com/Rexceltech/pvault/releases/download/${PVAULT_VERSION}/${TAR}"; \
    echo "${EXPECTED_SHA}  /tmp/${TAR}" | sha256sum -c -; \
    tar -xzf "/tmp/${TAR}" -C /tmp; \
    install -m 0755 /tmp/pvault /usr/local/bin/pvault; \
    mkdir -p /opt/program/licenses/pvault; \
    install -m 0644 /tmp/LICENSE /opt/program/licenses/pvault/LICENSE; \
    install -m 0644 /tmp/NOTICE.md /opt/program/licenses/pvault/NOTICE.md; \
    rm -f "/tmp/${TAR}" /tmp/pvault /tmp/LICENSE /tmp/NOTICE.md; \
    /usr/local/bin/pvault --version

# Fetch and SHA-256 verify the pre-trained pvault-VEP weights (21.28 MiB, CC-BY-NC-4.0)
RUN set -eu; \
    mkdir -p /opt/program/weights; \
    curl -fsSL --retry 3 --retry-delay 5 \
      -o /opt/program/weights/pvvep08_v82_poe_c2_fold1.pvvep \
      "https://huggingface.co/Rexceltech/pvault-models/resolve/${HF_MODEL_REV}/pvvep08_v82_poe_c2_fold1.pvvep"; \
    echo "4bc595822dd02e2f2ff6b096299f806257601e40c3ee50da25c2eff61269299b  /opt/program/weights/pvvep08_v82_poe_c2_fold1.pvvep" \
      | sha256sum -c -

# https://docs.astral.sh/uv/guides/integration/docker/#available-images
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

WORKDIR /opt/program

COPY LICENSE LICENSE
COPY MODEL_LICENSE.md MODEL_LICENSE.md
COPY README.md README.md
COPY pyproject.toml pyproject.toml
COPY uv.lock uv.lock
COPY src/ src/
RUN uv sync --frozen --no-cache

# Ensure output bind target exists for container runtimes
RUN mkdir -p /opt/program/output

ENTRYPOINT ["uv", "run", "--no-sync", "evedesign-proteingym"]
