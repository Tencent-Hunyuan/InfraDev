#!/usr/bin/env bash
# Shared adapter between project config and the schema-1 persistent venv plan.
#
# Call project_env_configure once with the repository root and full config JSON,
# then project_env_emit_plan REPO PR BASE REFERENCE OUT.  All three consumers
# (agent sandbox, probe certification, scoring) use this exact path.

project_env_configure() {
    PROJECT_ENV_ROOT="$1"
    PROJECT_ENV_CONFIG_JSON="$2"
    PROJECT_ENV_BUILDER="$(printf '%s' "$PROJECT_ENV_CONFIG_JSON" | jq -r \
        '.inference.env_plan_builder // "python3 src/build/build_megatron.py"')"
    PROJECT_ENV_RUNTIME_REL="$(printf '%s' "$PROJECT_ENV_CONFIG_JSON" | jq -r \
        '.inference.env_plan_runtime // "src/common/megatron_venv.sh"')"
    PROJECT_ENV_RUNTIME="${PROJECT_ENV_ROOT}/${PROJECT_ENV_RUNTIME_REL}"
    mapfile -t PROJECT_ENV_MANIFESTS < <(
        printf '%s' "$PROJECT_ENV_CONFIG_JSON" | jq -r \
            '.inference.env_manifest_files // ["pyproject.toml","uv.lock"] | .[]'
    )
}

project_env_emit_plan() {
    local repo="$1" pr="$2" base="$3" reference="$4" out="$5"
    local env_source="${base}" manifest_args=() builder=()
    local item

    [[ -n "${PROJECT_ENV_BUILDER:-}" ]] || {
        echo "Error: shared_uv_cache requires inference.env_plan_builder" >&2
        return 1
    }
    [[ -f "${PROJECT_ENV_RUNTIME:-}" ]] || {
        echo "Error: env plan runtime not found: ${PROJECT_ENV_RUNTIME:-<unset>}" >&2
        return 1
    }

    for item in ${PROJECT_ENV_MANIFESTS[@]+"${PROJECT_ENV_MANIFESTS[@]}"}; do
        manifest_args+=(--manifest "$item")
    done
    env_source="$(python3 "${PROJECT_ENV_ROOT}/src/build/env_source_dir.py" \
        --base "$base" --reference "$reference" --explain \
        ${manifest_args[@]+"${manifest_args[@]}"} )" || return 1

    read -ra builder <<< "$PROJECT_ENV_BUILDER"
    if (( ${#builder[@]} == 0 )); then
        echo "Error: empty inference.env_plan_builder" >&2
        return 1
    fi
    # Resolve the script token, normally argv[1] after python3/bash.
    if (( ${#builder[@]} > 1 )) && [[ "${builder[1]}" == *.py || "${builder[1]}" == *.sh ]] \
            && [[ "${builder[1]}" != /* ]]; then
        builder[1]="${PROJECT_ENV_ROOT}/${builder[1]}"
    elif [[ "${builder[0]}" == *.py || "${builder[0]}" == *.sh ]] \
            && [[ "${builder[0]}" != /* ]]; then
        builder[0]="${PROJECT_ENV_ROOT}/${builder[0]}"
    fi

    mkdir -p "$(dirname "$out")"
    if ! "${builder[@]}" --repo "$repo" --pr "$pr" \
            --source-dir "$env_source" --emit-env-plan > "${out}.tmp"; then
        rm -f "${out}.tmp"
        return 1
    fi
    mv "${out}.tmp" "$out"
}
