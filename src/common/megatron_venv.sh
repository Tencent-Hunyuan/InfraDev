#!/usr/bin/env bash
# Backward-compatible wrapper for existing Megatron callers.
[[ -n "${MEGATRON_VENV_PLAN_FILE:-}" ]] && PERSISTENT_VENV_PLAN_FILE="$MEGATRON_VENV_PLAN_FILE"
[[ -n "${MEGATRON_VENV_DATA_ROOT:-}" ]] && PERSISTENT_VENV_DATA_ROOT="$MEGATRON_VENV_DATA_ROOT"
[[ -n "${MEGATRON_VENV_LINK:-}" ]] && PERSISTENT_VENV_LINK="$MEGATRON_VENV_LINK"
[[ -n "${MEGATRON_VENV_SKIP_SMOKE:-}" ]] && PERSISTENT_VENV_SKIP_SMOKE="$MEGATRON_VENV_SKIP_SMOKE"
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/persistent_venv.sh"
