#!/usr/bin/env bash
# Resolve the host path that gets mounted read-only at /opt/data in a container.
#
# Source this file, then call:
#
#   resolve_test_data_path <project-name> [strict|lenient]
#
# Prints the resolved host path on stdout (empty when the project declares no
# asset). Diagnostics go to stderr. Returns non-zero only in strict mode, when
# the project declares candidates, none of them exists, and the project's
# [assets].test_data_required is true.
#
# WHY THIS EXISTS. The path used to live in a bare MEGATRON_TEST_DATA env var
# with a hardcoded /data/megatron-unit-test-data fallback, duplicated in
# container.sh and prepare_pr.sh. On a host where neither the env var nor that
# fallback path exists, both copies mounted nothing and said nothing -- and
# Megatron's session-scoped autouse `ensure_test_data` fixture then tried to
# download the assets from inside the container, hung on connect, and got killed
# by pytest's --timeout. Every test in the bucket came back as an `error`, which
# is indistinguishable from a real result.
#
# So: the candidate list is config now (config/projects/<p>.toml [assets]), and
# "declared but not found" is loud.
#
# RESOLUTION ORDER
#   1. $MEGATRON_TEST_DATA        -- explicit operator override, always wins.
#                                    An unusable value here is ALWAYS an error,
#                                    in both modes: someone asked for that exact
#                                    path, so ignoring it is the old bug again.
#   2. [assets].test_data_paths   -- first entry that exists on this host.
#
# MODES
#   strict  (default) -- evaluation callers (run_check.sh, check_supplementary.sh).
#                        A missing required asset invalidates every number the
#                        run would produce, so abort before launching anything.
#   lenient           -- inference caller (prepare_pr.sh). The agent sandbox may
#                        run tests for its own feedback, but those results are
#                        not the benchmark's oracle, so a missing asset degrades
#                        rather than invalidates. Warn and mount nothing.

_TEST_DATA_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_TEST_DATA_PROJECT_ROOT="$(cd "${_TEST_DATA_SH_DIR}/../.." && pwd)"

# Is this host path something we know how to mount at /opt/data?
#   directory -> mounted directly
#   *.zip     -> mounted at /tmp/datasets.zip, extracted after launch
_test_data_usable() {
    local p="$1"
    [[ -d "$p" ]] && return 0
    [[ -f "$p" && "$p" == *.zip ]] && return 0
    return 1
}

resolve_test_data_path() {
    local project="${1:-}"
    local mode="${2:-strict}"

    if [[ -z "$project" ]]; then
        echo "resolve_test_data_path: project name is required" >&2
        return 1
    fi

    # --- 1. explicit override ---------------------------------------------
    if [[ -n "${MEGATRON_TEST_DATA:-}" ]]; then
        if _test_data_usable "$MEGATRON_TEST_DATA"; then
            printf '%s\n' "$MEGATRON_TEST_DATA"
            return 0
        fi
        echo "Error: MEGATRON_TEST_DATA='${MEGATRON_TEST_DATA}' is neither a directory" >&2
        echo "       nor a .zip file. Refusing to fall back to the configured" >&2
        echo "       candidates: an explicit override that is silently ignored is" >&2
        echo "       exactly the failure this resolver exists to stop." >&2
        return 1
    fi

    # --- 2. configured candidates -----------------------------------------
    # python3 rather than jq: config.py already requires python3, and this file
    # is sourced by prepare_pr.sh too, which has no jq dependency of its own.
    local cfg
    if ! cfg="$(python3 "${_TEST_DATA_PROJECT_ROOT}/config/config.py" --project "$project" 2>/dev/null)"; then
        echo "Warning: could not load config for project '${project}'; no /opt/data mount." >&2
        return 0
    fi

    local required candidates
    required="$(printf '%s' "$cfg" | python3 -c 'import json,sys; print("true" if json.load(sys.stdin).get("assets",{}).get("test_data_required") else "false")')"
    candidates="$(printf '%s' "$cfg" | python3 -c 'import json,sys; [print(p) for p in (json.load(sys.stdin).get("assets",{}).get("test_data_paths") or []) if p]')"

    # Nothing declared: this project needs no such asset. Silence is correct here.
    [[ -z "$candidates" ]] && return 0

    local candidate
    while IFS= read -r candidate; do
        [[ -n "$candidate" ]] || continue
        if _test_data_usable "$candidate"; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done <<< "$candidates"

    # --- 3. declared but absent -------------------------------------------
    local tried
    tried="$(printf '%s' "$candidates" | sed 's/^/         - /')"
    if [[ "$required" == "true" && "$mode" != "lenient" ]]; then
        {
            echo "Error: ${project} declares [assets].test_data_paths but none of them"
            echo "       exists on this host:"
            echo "$tried"
            echo ""
            echo "       Refusing to run with an empty /opt/data. Megatron's"
            echo "       session-scoped autouse fixture would try to download the"
            echo "       assets inside the container, hang, and report every test in"
            echo "       the bucket as an 'error' -- a result indistinguishable from"
            echo "       a real one."
            echo ""
            echo "       Build the directory (46 MB), then re-run:"
            echo "         mkdir -p /tmp/megatron-unit-test-data"
            echo "         cd /tmp/megatron-unit-test-data"
            echo "         unzip -q -o /path/to/datasets.zip"
            echo "         unzip -q -o /path/to/tokenizers.zip"
            echo ""
            echo "       Or point at an existing copy for this run only:"
            echo "         export MEGATRON_TEST_DATA=/path/to/data"
        } >&2
        return 1
    fi

    {
        echo "Warning: ${project} declares [assets].test_data_paths but none exists:"
        echo "$tried"
        echo "         Continuing without a /opt/data mount; tests that need those"
        echo "         assets will try to download them and probably hang."
    } >&2
    return 0
}

# Resolve the per-PR held-out asset directory that gets mounted read-only at
# /opt/pr-assets in a container.
#
#   resolve_pr_assets <per-pr-dir>
#
# Prints the absolute path of "<per-pr-dir>/assets" on stdout iff that path is a
# non-empty directory; prints nothing otherwise. Returns non-zero only on a
# usage error (no argument).
#
# WHY A SECOND RESOLVER, SEPARATE FROM resolve_test_data_path. /opt/data is one
# host path per PROJECT (Megatron's dataset), chosen from config candidates.
# These assets are per-PR: the optional `assets/` sibling of a PR's held-out
# probes (a tiny committed HF-cache stub, say), decided by the probe author, not
# the project. Folding them into resolve_test_data_path would force the global
# asset's candidate-list / zip / required-abort machinery onto a fixture the
# probe simply ships next to its test file.
#
# WHY IT TAKES A DIRECTORY, NOT (project, pr). The three callers do not agree on
# where the probe dir lives. run_check.sh gets it as --supplementary; the
# inference sandbox reconstructs the production convention
# tasks/<project>-<N>/tests; but check_supplementary.sh
# CERTIFIES against the prior-art tree (experiments/vllm-prior-art/probes/pr_<N>)
# via --tests, which is not the production path at all. So the resolver takes
# whatever dir the caller already has and looks for the `assets/` sibling there.
# The alternative -- reconstructing a fixed root inside here -- would make
# certification look in the wrong place and mount nothing where it matters.
#
# SILENT WHEN ABSENT, mirroring resolve_test_data_path's "nothing declared"
# path: a PR that ships no asset must not abort a caller running under `set -e`.
resolve_pr_assets() {
    local dir="${1:-}"
    if [[ -z "$dir" ]]; then
        echo "resolve_pr_assets: per-PR directory argument is required" >&2
        return 1
    fi
    local assets="${dir%/}/assets"
    # Non-empty guard: an empty assets/ would both mount a useless read-only dir
    # AND read downstream as "assets present" when the author merely forgot to
    # populate it. Treat empty exactly like absent.
    if [[ -d "$assets" && -n "$(ls -A "$assets" 2>/dev/null)" ]]; then
        (cd "$assets" && pwd)
    fi
    return 0
}
