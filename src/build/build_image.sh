#!/usr/bin/env bash
# Build or resolve a Docker image for a PR.
#
# Two modes:
#   Mode 1 (reuse): If the target image tag already exists locally, reuse it.
#   Mode 2 (local build): Use the project's Dockerfile with Docker layer cache.
#
# Usage:
#   src/build/build_image.sh --repo vllm-project/vllm --pr 32003
#   src/build/build_image.sh --repo vllm-project/vllm --pr 32003 --arch sm_120
#   src/build/build_image.sh --repo vllm-project/vllm --pr 32003 --force
#
# Output: prints image name to stdout (e.g., infradev-vllm:c188749bcdaa-sm120)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Load .env
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
    source "${PROJECT_ROOT}/.env"
fi

# --- Argument parsing ---
REPO=""
PR_NUMBER=""
ARCH=""
FORCE=false
BASE_CODE=""
TEMP_BUILD_DIR=""
BUILD_CONTEXT=""

COPY_EXCLUDES=(
    --exclude='.git'
    --exclude='.deps'
    --exclude='.ruff_cache'
    --exclude='.pytest_cache'
    --exclude='.mypy_cache'
    --exclude='.cache'
    --exclude='__pycache__'
    --exclude='*.pyc'
    --exclude='*.pyo'
    --exclude='build'
    --exclude='build/'
    --exclude='dist'
    --exclude='dist/'
)

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)      REPO="$2"; shift 2 ;;
        --pr)        PR_NUMBER="$2"; shift 2 ;;
        --arch)      ARCH="$2"; shift 2 ;;
        --force)     FORCE=true; shift ;;
        --base-code) BASE_CODE="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: build_image.sh --repo OWNER/REPO --pr NUMBER [--arch ARCH] [--force] [--base-code DIR]"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "$REPO" || -z "$PR_NUMBER" ]]; then
    echo "Error: --repo and --pr are required" >&2
    exit 1
fi

PROJECT_NAME="${REPO##*/}"

# --- Load project config ---
CONFIG_JSON=$(python3 "${PROJECT_ROOT}/config/config.py" --project "$PROJECT_NAME" 2>/dev/null)

BUILD_CMD=$(echo "$CONFIG_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin).get('docker',{}).get('build_cmd',''))" 2>/dev/null || echo "")
BUILD_DIR=$(echo "$CONFIG_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin).get('docker',{}).get('build_dir','./docker/'))" 2>/dev/null || echo "./docker/")
IMAGE_PREFIX=$(echo "$CONFIG_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin).get('docker',{}).get('image_prefix',''))" 2>/dev/null || echo "")
BUILDER=$(echo "$CONFIG_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin).get('docker',{}).get('builder',''))" 2>/dev/null || echo "")

IMAGE_PREFIX="${IMAGE_PREFIX:-infradev-${PROJECT_NAME}}"

# --- Mode 0: Custom builder dispatch ---
# Projects whose build is too complex for a single `docker build` (Megatron's
# two-tier NGC build, for example) set [docker] builder in their project toml.
# The builder must accept --repo/--pr and print the final image tag as the
# last stdout line. It owns its own caching, so we just call and forward.
if [[ -n "$BUILDER" ]]; then
    # Resolve relative paths against project root (so toml can say
    # builder = "python3 src/build/build_megatron.py --quiet")
    BUILDER_CMD=()
    read -ra BUILDER_CMD <<< "$BUILDER"
    # If the first word looks like a path and is relative, prepend PROJECT_ROOT
    if [[ "${BUILDER_CMD[1]:-}" == *.py || "${BUILDER_CMD[1]:-}" == *.sh ]]; then
        if [[ "${BUILDER_CMD[1]}" != /* ]]; then
            BUILDER_CMD[1]="${PROJECT_ROOT}/${BUILDER_CMD[1]}"
        fi
    elif [[ "${BUILDER_CMD[0]:-}" == *.py || "${BUILDER_CMD[0]:-}" == *.sh ]]; then
        if [[ "${BUILDER_CMD[0]}" != /* ]]; then
            BUILDER_CMD[0]="${PROJECT_ROOT}/${BUILDER_CMD[0]}"
        fi
    fi
    # Forward the caller's already-downloaded snapshot when it gave us one.
    # Dropping it is not merely wasteful: build_megatron.py's no-source-dir
    # branch calls get_gh_token() EAGERLY, before it knows whether it needs to
    # download anything, so an eval on a host with no GitHub credential dies at
    # "GH_TOKEN not set" even though the L1 image is a cache hit and the base
    # tree is already on disk. run_check.sh and check_supplementary.sh both pass
    # --base-code; empty (batch_build.sh, manual calls) keeps the old behaviour.
    BUILDER_EXTRA=()
    if [[ -n "$BASE_CODE" ]]; then
        BUILDER_EXTRA+=(--source-dir "$BASE_CODE")
    fi
    echo "Mode 0: custom builder: ${BUILDER_CMD[*]} --repo $REPO --pr $PR_NUMBER${BASE_CODE:+ --source-dir $BASE_CODE}" >&2
    exec "${BUILDER_CMD[@]}" --repo "$REPO" --pr "$PR_NUMBER" \
        ${BUILDER_EXTRA[@]+"${BUILDER_EXTRA[@]}"}
fi

# --- Look up base_sha ---
BASE_SHA=$(python3 "${PROJECT_ROOT}/src/common/tasks.py" get "$REPO" "$PR_NUMBER" base_sha 2>/dev/null || echo "")

if [[ -z "$BASE_SHA" ]]; then
    echo "Error: PR #${PR_NUMBER} has no task under ${PROJECT_ROOT}/tasks" >&2
    exit 1
fi

# --- Detect CPU + GPU arch ---
CPU_ARCH=$(uname -m)  # x86_64 or aarch64

if [[ -z "$ARCH" ]]; then
    COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' .')
    case "$COMPUTE_CAP" in
        90) ARCH="sm90" ;;
        120) ARCH="sm120" ;;
        *) ARCH="sm${COMPUTE_CAP}" ;;
    esac
fi

# --- Compute target image name ---
TARGET_IMAGE="${IMAGE_PREFIX}:${BASE_SHA:0:12}-${CPU_ARCH}-${ARCH}"

# --- Check if image already exists ---
if [[ "$FORCE" != "true" ]] && docker image inspect "$TARGET_IMAGE" >/dev/null 2>&1; then
    echo "$TARGET_IMAGE"
    exit 0
fi

if [[ -z "$BUILD_CMD" ]]; then
    echo "Error: docker.build_cmd is not configured for project '${PROJECT_NAME}'" >&2
    echo "Error: generic Dockerfile template fallback has been removed" >&2
    exit 1
fi

# --- Download base code if needed ---
if [[ -z "$BASE_CODE" ]]; then
    WORKDIR="/tmp/checker"
    python3 "${PROJECT_ROOT}/src/common/snapshot.py" --repo "$REPO" --pr "$PR_NUMBER" --workdir "$WORKDIR" >&2
    BASE_CODE="${WORKDIR}/${PROJECT_NAME}/${PR_NUMBER}/base"
fi

if [[ ! -d "$BASE_CODE" ]]; then
    echo "Error: base code not found at $BASE_CODE" >&2
    exit 1
fi

cleanup_temp_build_dir() {
    if [[ -n "$TEMP_BUILD_DIR" && -d "$TEMP_BUILD_DIR" ]]; then
        rm -rf "$TEMP_BUILD_DIR"
    fi
}

trap cleanup_temp_build_dir EXIT

prepare_build_context() {
    TEMP_BUILD_DIR="$(mktemp -d "/tmp/infradev-build-${PROJECT_NAME}-${PR_NUMBER}-XXXXXX")"
    tar -C "$BASE_CODE" "${COPY_EXCLUDES[@]}" -cf - . 2>/dev/null | tar -C "$TEMP_BUILD_DIR" -xf -
    BUILD_CONTEXT="$TEMP_BUILD_DIR"
}

bootstrap_git_metadata_if_needed() {
    if [[ -d "$BUILD_CONTEXT/.git" ]]; then
        return 0
    fi

    echo "Bootstrapping temporary .git metadata in $BUILD_CONTEXT" >&2
    (
        cd "$BUILD_CONTEXT"
        git init -q
        git config user.name "infradev"
        git config user.email "infradev@example.com"
        git add -A
        git commit -q -m "snapshot"
    )
}

# --- Mode 2: Local build from Dockerfile ---
if [[ -n "$BUILD_CMD" ]]; then
    prepare_build_context
    BUILD_WORKDIR="${BUILD_CONTEXT}/${BUILD_DIR}"
    if [[ ! -d "$BUILD_WORKDIR" ]]; then
        echo "Error: build_dir not found: $BUILD_DIR (resolved to $BUILD_WORKDIR)" >&2
        exit 1
    fi

    echo "Mode 2: local build in $BUILD_WORKDIR" >&2
    bootstrap_git_metadata_if_needed

    # Map arch to TORCH_CUDA_ARCH_LIST
    case "$ARCH" in
        sm90)  CUDA_ARCH="9.0" ;;
        sm120) CUDA_ARCH="12.0" ;;
        *)     CUDA_ARCH="" ;;
    esac

    (
        cd "$BUILD_WORKDIR"
        if [[ -n "$CUDA_ARCH" ]]; then
            export TORCH_CUDA_ARCH_LIST="$CUDA_ARCH"
        fi
        eval "$BUILD_CMD"
    ) >&2

    # Tag the built image (build_cmd may produce a default tag like vllm:test)
    # Try common default tags
    for default_tag in "vllm:test" "sglang:framework" "${PROJECT_NAME}:test" "${PROJECT_NAME}:latest"; do
        if docker image inspect "$default_tag" >/dev/null 2>&1; then
            docker tag "$default_tag" "$TARGET_IMAGE" >&2
            echo "$TARGET_IMAGE"
            exit 0
        fi
    done

    echo "Error: build_cmd succeeded but no recognizable image tag found" >&2
    exit 1
fi
