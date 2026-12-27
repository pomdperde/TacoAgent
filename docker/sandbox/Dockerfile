# syntax=docker/dockerfile:1.7
#
# TacoAgent command sandbox image.
#
# This image is only a *runtime* for untrusted commands. Isolation is provided
# by the docker run flags in tacoagent.core.container_sandbox (read-only root,
# --network none, --cap-drop ALL, no-new-privileges, pids/memory/cpu limits,
# non-root user, workspace-only mount). The image itself must stay generic.
#
# Build:
#   pwsh scripts/build-sandbox-image.ps1 -Tag tacoagent-sandbox:latest
# or:
#   docker build -t tacoagent-sandbox:latest docker/sandbox
#
# Use:
#   $env:TACO_SANDBOX_MODE = "container"
#   $env:TACO_SANDBOX_IMAGE = "tacoagent-sandbox:latest"

ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="tacoagent-sandbox" \
      org.opencontainers.image.description="Disposable runtime for TacoAgent command execution"

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    TMPDIR=/tmp

# Keep the toolchain deliberately small but sufficient for Python/Node-agnostic
# projects: build a venv, run tests, fetch dependencies, inspect sources.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      curl \
      git \
      jq \
      less \
      make \
      procps \
      ripgrep \
      unzip \
 && rm -rf /var/lib/apt/lists/*

# 65534 is the conventional "nobody" id. The runtime always passes
# --user 65534:65534; override with TACO_SANDBOX_USER when a project needs to
# match a different host uid.
RUN mkdir -p /workspace \
 && chown 65534:65534 /workspace

USER 65534:65534
WORKDIR /workspace

# The runtime overrides the command with `sh -lc <command>`.
CMD ["sh", "-lc", "echo tacoagent-sandbox is ready"]
