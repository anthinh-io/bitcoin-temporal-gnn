FROM python:3.12-slim

ARG COLAB_CLI_VERSION=

RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/*

ENV UV_TOOL_DIR=/opt/uv/tools \
    UV_TOOL_BIN_DIR=/usr/local/bin

RUN pip install --no-cache-dir uv \
    && uv tool install --with keyrings.alt \
       "google-colab-cli${COLAB_CLI_VERSION:+==${COLAB_CLI_VERSION}}"

ENV PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

WORKDIR /workspace
ENTRYPOINT ["colab"]
