#!/usr/bin/env bash
#
# Build and smoke-test the TacoAgent command sandbox image.
#
# Examples:
#   ./scripts/build-sandbox-image.sh
#   ./scripts/build-sandbox-image.sh --tag tacoagent-sandbox:0.1.0
#   ./scripts/build-sandbox-image.sh --base-image registry.local/python:3.12-slim
#   ./scripts/build-sandbox-image.sh --push --skip-smoke-test
#
# The smoke test runs the image with the same hardening flags used at runtime:
# no network, read-only root, dropped capabilities, non-root user.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
CONTEXT="$ROOT_DIR/docker/sandbox"
DOCKERFILE="$CONTEXT/Dockerfile"

TAG="tacoagent-sandbox:latest"
PLATFORM=""
BASE_IMAGE=""
NO_CACHE=0
PUSH=0
SKIP_SMOKE=0

usage() {
    cat <<'EOF'
Usage: scripts/build-sandbox-image.sh [options]

Options:
  --tag NAME:TAG        Image tag (default: tacoagent-sandbox:latest)
  --platform PLATFORM   Target platform, e.g. linux/amd64 (default: host)
  --base-image IMAGE    Override the Dockerfile BASE_IMAGE build arg
  --no-cache            Disable the Docker build cache
  --push                Push the image after a successful build
  --skip-smoke-test     Skip the hardened runtime smoke test
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)
            TAG="${2:?--tag requires a value}"
            shift 2
            ;;
        --tag=*)
            TAG="${1#*=}"
            shift
            ;;
        --platform)
            PLATFORM="${2:?--platform requires a value}"
            shift 2
            ;;
        --platform=*)
            PLATFORM="${1#*=}"
            shift
            ;;
        --base-image)
            BASE_IMAGE="${2:?--base-image requires a value}"
            shift 2
            ;;
        --base-image=*)
            BASE_IMAGE="${1#*=}"
            shift
            ;;
        --no-cache)
            NO_CACHE=1
            shift
            ;;
        --push)
            PUSH=1
            shift
            ;;
        --skip-smoke-test)
            SKIP_SMOKE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! -f "$DOCKERFILE" ]]; then
    echo "Dockerfile not found: $DOCKERFILE" >&2
    exit 1
fi
if ! command -v docker >/dev/null 2>&1; then
    echo "docker CLI not found on PATH" >&2
    exit 1
fi
if ! docker info --format '{{.ServerVersion}}' >/dev/null 2>&1; then
    echo "Docker daemon is not reachable. Start Docker and retry." >&2
    exit 1
fi

build_args=(build -f "$DOCKERFILE" -t "$TAG")
if [[ -n "$PLATFORM" ]]; then
    build_args+=(--platform "$PLATFORM")
fi
if [[ "$NO_CACHE" -eq 1 ]]; then
    build_args+=(--no-cache)
fi
if [[ -n "$BASE_IMAGE" ]]; then
    build_args+=(--build-arg "BASE_IMAGE=$BASE_IMAGE")
fi
build_args+=("$CONTEXT")

echo "[build] docker ${build_args[*]}"
docker "${build_args[@]}"

if [[ "$PUSH" -eq 1 ]]; then
    echo "[push] $TAG"
    docker push "$TAG"
fi

if [[ "$SKIP_SMOKE" -eq 0 ]]; then
    echo "[smoke] running with production hardening flags"
    docker run --rm \
        --network none \
        --read-only \
        --tmpfs /tmp:rw,size=64m \
        --tmpfs /run:rw,size=8m \
        --cap-drop ALL \
        --security-opt no-new-privileges \
        --pids-limit 256 \
        --memory 1g \
        --cpus 1.0 \
        --user 65534:65534 \
        -e HOME=/tmp \
        -w /tmp \
        "$TAG" \
        sh -lc 'python --version && git --version && id -u | grep -qx 65534'
fi

echo "[done] image: $TAG"
docker image inspect "$TAG" --format 'id={{.Id}} size={{.Size}}'

cat <<EOF

Enable the sandbox for TacoAgent:
  export TACO_SANDBOX_MODE=container
  export TACO_SANDBOX_IMAGE='$TAG'
EOF
