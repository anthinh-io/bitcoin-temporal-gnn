# Google Colab CLI in a Linux container: the CLI has no Windows build.
# Build:  docker build -t colab-cli tools/colab-cli
# Run it through tools/colab-cli/colab (bash) or colab.ps1 (PowerShell), not directly.
FROM python:3.12-slim

# Pin with --build-arg COLAB_CLI_VERSION=x.y.z; empty means latest.
ARG COLAB_CLI_VERSION=

RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/*

# Install the tool outside ~/.local/share so the keyring volume cannot hide it.
ENV UV_TOOL_DIR=/opt/uv/tools \
    UV_TOOL_BIN_DIR=/usr/local/bin

# keyrings.alt: the container has no OS keyring, so the OAuth token goes to a file
# under /root/.local/share/python_keyring (a named Docker volume, never the repo).
RUN pip install --no-cache-dir uv \
    && uv tool install --with keyrings.alt \
       "google-colab-cli${COLAB_CLI_VERSION:+==${COLAB_CLI_VERSION}}"

ENV PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

WORKDIR /workspace
ENTRYPOINT ["colab"]
