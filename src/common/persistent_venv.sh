#!/usr/bin/env bash
# Schema-1 content-addressed L2 environment preparation. Runs INSIDE the
# container, as root, right after launch_container.
#
# Three-tier environment:
#   L1  thin NGC image           torch/torchvision/triton + CUDA toolchain + uv.
#                                Sets VIRTUAL_ENV=/opt/venv and puts it on PATH
#                                but deliberately does NOT create the directory.
#   L2  /data/venvs/<key>/venv   everything else, built once and reused across
#                                PRs on the shared `infradev-megatron-env`
#                                docker volume.                  <-- this file
#   L3  /workspace/code          per-PR `uv pip install --no-deps -e .`, re-run
#                                per label by run_check.sh::prepare_label_code.
#
# Usage:
#   docker exec <ctr> bash -c \
#     'source /opt/infradev/megatron_venv.sh && persistent_venv_prepare'
#
# Derived from the vLLM side's src/common/persistent_venv.sh. Three deliberate
# departures from that blueprint:
#   * no overlay capture/replay. The vLLM flow tars up the untracked build
#     artifacts an editable install leaves in the workspace; Megatron has none
#     worth carrying (helpers.cpp is compiled by the tests themselves via `make`,
#     is optional=True, and is gitignored).
#   * no "workspace must be a git checkout" precondition. Megatron snapshots are
#     intentionally .git-less — snapshot.py rmtrees it and run_check.sh's
#     COPY_EXCLUDES drops it — so that check would fail 100% of the time here.
#   * `uv venv --system-site-packages`. Mandatory: the venv MUST inherit NGC's
#     torch/triton/cuDNN instead of resolving PyPI copies that would shadow the
#     CUDA-matched build. Its other half is the
#     `--no-install-package` skip list applied to `uv sync` below; removing
#     either one silently breaks the tier.
#
# The venv key is NOT computed here. `the configured project planner` owns it
# and run_check.sh mounts the JSON read-only at /opt/infradev/env_plan.json.
# A second bash implementation of the same hash would drift the day someone edits
# the recipe, and the failure mode (wrong venv reused) is silent.

set -euo pipefail

PERSISTENT_VENV_PLAN_FILE="${PERSISTENT_VENV_PLAN_FILE:-/opt/infradev/env_plan.json}"
PERSISTENT_VENV_DATA_ROOT="${PERSISTENT_VENV_DATA_ROOT:-/data}"
# Downstream (pytest, torchrun, `python -m`) reaches the venv through this
# path, which L1 already baked into PATH/VIRTUAL_ENV. Repointing one symlink is
# what makes the whole scheme a zero-change drop-in for the test commands.
PERSISTENT_VENV_LINK="${PERSISTENT_VENV_LINK:-/opt/venv}"

# The subset of a Megatron source tree that `uv sync` needs in order to read the
# root project's metadata (its version is dynamic, computed from package_info).
# Mirrors L2_STUB_FILES in src/build/the project environment planner — keep the two in step.
PERSISTENT_VENV_RECIPE_FILES=(
    "pyproject.toml"
    "uv.lock"
    "README.md"
    "megatron/core/__init__.py"
    "megatron/core/package_info.py"
)

# Plan fields live in globals on purpose: every install helper below reads them,
# and this file is sourced into a throwaway `bash -c` shell, so there is no
# long-lived environment to pollute.
PERSISTENT_PLAN_VENV_KEY=""
PERSISTENT_PLAN_L1_IMAGE=""
PERSISTENT_PLAN_NGC_IMAGE=""
PERSISTENT_PLAN_TE_VERSION=""
PERSISTENT_PLAN_PYTHON_TAG=""
PERSISTENT_PLAN_RECIPE_SHA256=""
PERSISTENT_PLAN_PROJECT_DIR=""
PERSISTENT_PLAN_INDEX_URL=""
PERSISTENT_PLAN_PROJECT_NAME="megatron"
PERSISTENT_PLAN_VENV_MODE="venv"
PERSISTENT_PLAN_SYSTEM_SITE_PACKAGES="true"
PERSISTENT_PLAN_L3_INSTALL_CMD=""
PERSISTENT_PLAN_ENV=()
PERSISTENT_PLAN_LINK_PATHS=()
PERSISTENT_PLAN_WRITE_FILES=()
PERSISTENT_PLAN_SYNC_EXTRAS=()
PERSISTENT_PLAN_SYNC_GROUPS=()
PERSISTENT_PLAN_SKIP_PACKAGES=()
PERSISTENT_PLAN_RECIPE_FILES=()
PERSISTENT_PLAN_PYTHONPATH_ENTRIES=()
PERSISTENT_PLAN_WHEEL_NAMES=()
PERSISTENT_PLAN_WHEEL_URLS=()
PERSISTENT_PLAN_PYTEST_PACKAGES=()
PERSISTENT_PLAN_INSTALL_CMDS=()
PERSISTENT_PLAN_L2_SMOKE_CHECKS=()


# ---------------------------------------------------------------------------
# Interpreter / locking primitives
# ---------------------------------------------------------------------------

persistent_venv_python() {
    # Never resolve `python3` through PATH in this file. L1 puts /opt/venv/bin
    # first, and /opt/venv is the very symlink we are about to repoint — it can
    # point at a venv we just deleted (dangling, every call fails) or at a stale
    # one (which would happily report ITS base interpreter, defeating the
    # pyvenv.cfg check that exists precisely to catch that case).
    local candidate
    for candidate in /usr/bin/python3 /usr/local/bin/python3; do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    echo "Error: no system python3 found at /usr/bin or /usr/local/bin" >&2
    return 1
}

persistent_venv_py() {
    local py
    py="$(persistent_venv_python)"
    "$py" "$@"
}

persistent_venv_env_python() {
    local venv_dir="$1"
    for candidate in "${venv_dir}/bin/python" "${venv_dir}/bin/python3"; do
        [[ -x "$candidate" ]] && { printf '%s\n' "$candidate"; return 0; }
    done
    echo "Error: no Python interpreter in persistent environment ${venv_dir}" >&2
    return 1
}

persistent_venv_lock() {
    local lock_file="$1"

    PERSISTENT_VENV_LOCK_MODE=""
    PERSISTENT_VENV_LOCK_DIR=""
    mkdir -p "$(dirname "$lock_file")"

    if command -v flock >/dev/null 2>&1; then
        exec 9>"$lock_file"
        flock 9
        PERSISTENT_VENV_LOCK_MODE="flock"
        return 0
    fi

    # flock is present in every NGC image we target; the mkdir fallback is kept
    # from the blueprint so a stripped-down base can still serialise builders
    # instead of two of them interleaving writes into the same venv directory.
    PERSISTENT_VENV_LOCK_DIR="${lock_file}.d"
    while ! mkdir "$PERSISTENT_VENV_LOCK_DIR" 2>/dev/null; do
        sleep 1
    done
    PERSISTENT_VENV_LOCK_MODE="mkdir"
}

persistent_venv_unlock() {
    if [[ "${PERSISTENT_VENV_LOCK_MODE:-}" == "flock" ]]; then
        flock -u 9 || true
        exec 9>&- || true
    elif [[ "${PERSISTENT_VENV_LOCK_MODE:-}" == "mkdir" && -n "${PERSISTENT_VENV_LOCK_DIR:-}" ]]; then
        rmdir "${PERSISTENT_VENV_LOCK_DIR}" 2>/dev/null || true
    fi

    PERSISTENT_VENV_LOCK_MODE=""
    PERSISTENT_VENV_LOCK_DIR=""
}


# ---------------------------------------------------------------------------
# Env plan — read only, never produced here
# ---------------------------------------------------------------------------

persistent_venv_plan_vars() {
    # Emits shell assignments (shlex-quoted) on stdout. Kept in its own function
    # rather than inlined into the `$(...)` below because bash 3.2 — still the
    # /bin/bash these scripts get `bash -n`'d against on macOS — mis-parses a
    # heredoc body that contains an apostrophe when the heredoc sits lexically
    # inside a command substitution. Splitting it costs nothing and keeps the
    # syntax check honest.
    local plan_file="$1"

    persistent_venv_py - "$plan_file" <<'PY'
import json
import os
import re
import shlex
import sys

plan_path = sys.argv[1]


def die(msg):
    sys.stderr.write("Error: env plan %s: %s\n" % (plan_path, msg))
    raise SystemExit(1)


if not os.path.exists(plan_path):
    die("not found (run_check.sh must mount it read-only from "
        "`the configured project planner`)")

try:
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)
except (OSError, ValueError) as exc:
    die("unreadable: %s" % exc)

if not isinstance(plan, dict):
    die("top level is %s, expected object" % type(plan).__name__)

# Refuse an unknown schema rather than guess. A future schema=2 that renames
# `skip_packages` would otherwise produce a venv missing its skip flags — i.e.
# PyPI torch installed over NGC's, the exact failure this tier layout forbids.
if plan.get("schema") != 1:
    die("unsupported schema %r (this script implements schema 1)" % plan.get("schema"))

venv_key = str(plan.get("venv_key") or "")
# The key becomes a path component and the target of an `rm -rf`; keep it to the
# charset the project environment planner actually emits (sha256[:16]).
if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{3,}$", venv_key):
    die("venv_key %r is empty or not a safe path component" % venv_key)


def scalar(name, key):
    print("%s=%s" % (name, shlex.quote(str(plan.get(key) or ""))))


def array(name, values):
    print("%s=(%s)" % (name, " ".join(shlex.quote(str(v)) for v in values)))


scalar("PERSISTENT_PLAN_VENV_KEY", "venv_key")
scalar("PERSISTENT_PLAN_L1_IMAGE", "l1_image")
scalar("PERSISTENT_PLAN_NGC_IMAGE", "ngc_image")
scalar("PERSISTENT_PLAN_TE_VERSION", "te_version")
scalar("PERSISTENT_PLAN_PYTHON_TAG", "python_tag")
scalar("PERSISTENT_PLAN_RECIPE_SHA256", "recipe_sha256")
# Optional extensions to the plan, both defaulted below when absent:
#   project_dir  — where the pyproject/uv.lock recipe is mounted
#   index_url    — PyPI mirror (L1 intentionally does not bake UV_INDEX_URL)
scalar("PERSISTENT_PLAN_PROJECT_DIR", "project_dir")
scalar("PERSISTENT_PLAN_INDEX_URL", "index_url")
scalar("PERSISTENT_PLAN_PROJECT_NAME", "project_name")
scalar("PERSISTENT_PLAN_VENV_MODE", "venv_mode")
print(
    "PERSISTENT_PLAN_SYSTEM_SITE_PACKAGES=%s"
    % shlex.quote("true" if plan.get("system_site_packages", True) else "false")
)
scalar("PERSISTENT_PLAN_L3_INSTALL_CMD", "l3_install_cmd")
env_items = plan.get("env") or {}
if not isinstance(env_items, dict):
    die("env must be an object")
array("PERSISTENT_PLAN_ENV", ["%s=%s" % item for item in sorted(env_items.items())])
array("PERSISTENT_PLAN_LINK_PATHS", plan.get("link_paths") or [])
write_files = plan.get("write_files") or {}
if not isinstance(write_files, dict):
    die("write_files must be an object")
array("PERSISTENT_PLAN_WRITE_FILES", ["%s=%s" % item for item in sorted(write_files.items())])

array("PERSISTENT_PLAN_SYNC_EXTRAS", plan.get("sync_extras") or [])
# Empty list => no --group flag at all. PR 1982 has no `no_pypi_wheels` group
# and `uv sync --group no_pypi_wheels` would hard-fail on it.
array("PERSISTENT_PLAN_SYNC_GROUPS", plan.get("sync_groups") or [])
array("PERSISTENT_PLAN_SKIP_PACKAGES", plan.get("skip_packages") or [])
array("PERSISTENT_PLAN_RECIPE_FILES", plan.get("recipe_files") or [])
array("PERSISTENT_PLAN_PYTHONPATH_ENTRIES", plan.get("pythonpath_entries") or [])

wheels = plan.get("external_wheels") or []
for entry in wheels:
    if not isinstance(entry, dict) or not entry.get("url"):
        die("external_wheels entry %r has no url" % (entry,))
array("PERSISTENT_PLAN_WHEEL_NAMES", [w.get("name", "") for w in wheels])
array("PERSISTENT_PLAN_WHEEL_URLS", [w["url"] for w in wheels])

# These two used to be pip-installed over the network at every container launch
# (run_check.sh). They are pure-python and tiny, so they belong in L2 where the
# three label runs share one install.
array(
    "PERSISTENT_PLAN_PYTEST_PACKAGES",
    plan.get("pytest_packages", ["pytest-timeout", "pytest-json-report"]),
)

# When the builder emits an explicit recipe, run it verbatim; the synthesized
# fallback below only exists so this script stays usable against a minimal plan.
array("PERSISTENT_PLAN_INSTALL_CMDS", plan.get("install_cmds") or [])
array("PERSISTENT_PLAN_L2_SMOKE_CHECKS", plan.get("l2_smoke_checks") or [])
PY
}

persistent_venv_load_plan() {
    local plan_file="$1"
    local assignments

    # Read the plan once and materialise every field, so a malformed or missing
    # entry fails here with a named error instead of surfacing as an empty
    # string three functions later.
    #
    # Checked explicitly rather than left to `set -e`: errexit is suspended for
    # anything inside an AND-OR list, so a caller writing `persistent_venv_prepare
    # || warn` would sail past the error and reuse the PREVIOUS plan's globals —
    # i.e. build under one PR's key and evaluate another's.
    if ! assignments="$(persistent_venv_plan_vars "$plan_file")"; then
        echo "Error: could not load env plan ${plan_file}" >&2
        return 1
    fi
    eval "$assignments"
}


persistent_venv_apply_env() {
    local item key value
    for item in ${PERSISTENT_PLAN_ENV[@]+"${PERSISTENT_PLAN_ENV[@]}"}; do
        key="${item%%=*}"
        value="${item#*=}"
        [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || {
            echo "Error: unsafe env-plan variable name: $key" >&2; return 1; }
        printf -v "$key" '%s' "$value"
        export "$key"
    done
}


# ---------------------------------------------------------------------------
# Cache validation
# ---------------------------------------------------------------------------

persistent_venv_validate() {
    # Echoes "ok" on success, or a short machine-ish reason on failure. The
    # reason is surfaced in the ENV_REUSE_JSON telemetry so a cache that keeps
    # missing is diagnosable from the run log alone.
    local venv_dir="$1"
    local ready_file="$2"
    local venv_key="$3"
    local recipe_sha="$4"

    if [[ ! -x "${venv_dir}/bin/python" ]]; then
        printf 'no-venv\n'
        return 1
    fi
    if [[ ! -f "$ready_file" ]]; then
        # Half-built venv from a run that died mid-install: the directory looks
        # plausible but a package may be missing. ready.json is written last and
        # is the only thing that makes a venv reusable.
        printf 'no-ready-marker\n'
        return 1
    fi

    persistent_venv_py - "$venv_dir" "$ready_file" "$venv_key" "$recipe_sha" \
        "$PERSISTENT_PLAN_VENV_MODE" <<'PY'
import json
import os
import sys

venv_dir, ready_file, venv_key, recipe_sha, venv_mode = sys.argv[1:6]


def fail(reason):
    print(reason)
    raise SystemExit(1)


try:
    with open(ready_file, encoding="utf-8") as f:
        ready = json.load(f)
except (OSError, ValueError):
    fail("unreadable-ready-marker")

if ready.get("venv_key") != venv_key:
    fail("venv-key-mismatch")

# recipe_sha256 is advisory: it changes for reasons already folded into
# venv_key, but a mismatch means the two got out of sync and the venv is not
# what the current plan describes.
if recipe_sha and ready.get("recipe_sha256") and ready["recipe_sha256"] != recipe_sha:
    fail("recipe-sha-mismatch")

# pyvenv.cfg records the ABSOLUTE path of the interpreter the venv was built
# from, so an L2 venv is hard-bound to the L1 image that created it. After an L1
# rebuild that path can resolve to a different CPython with the same 3.12 tag:
# every `import` still succeeds while the C-extension ABI silently disagrees,
# and the symptom surfaces as an unrelated segfault deep in a test. A string
# compare here is free; that debugging session is not.
cfg_path = os.path.join(venv_dir, "pyvenv.cfg")
if venv_mode == "prefix":
    if not os.path.exists(os.path.join(venv_dir, "bin", "python")):
        fail("missing-prefix-python")
    print("ok")
    raise SystemExit(0)
if venv_mode == "managed":
    if not os.path.exists(os.path.join(venv_dir, "bin", "python")):
        fail("missing-managed-python")
    print("ok")
    raise SystemExit(0)
if not os.path.exists(cfg_path):
    fail("missing-pyvenv-cfg")
cfg = {}
try:
    with open(cfg_path, encoding="utf-8") as f:
        for line in f:
            key, sep, value = line.partition("=")
            if sep:
                cfg[key.strip()] = value.strip()
except OSError:
    fail("missing-pyvenv-cfg")

# A minor-version change is the unambiguous case, so check it first and by
# itself: same directory, different CPython, and every compiled extension in the
# venv is now unloadable.
cur_version = "%d.%d" % sys.version_info[:2]
cfg_version = cfg.get("version") or cfg.get("version_info") or ""
if cfg_version and ".".join(cfg_version.split(".")[:2]) != cur_version:
    fail("python-version-changed:%s" % cfg_version)

# This snippet runs under the very interpreter handed to `uv venv --python`, so
# ask it where it actually lives rather than trusting the path string we passed.
# Several spellings name the same binary — /usr/bin/python3 is a symlink on NGC
# and a shim on macOS, and venv/uv record whichever one they were handed — so
# accept any of them. Being lenient here costs nothing (venv_key already folds
# in the L1 image id); being falsely strict costs a 20-minute rebuild per run.
exe = getattr(sys, "_base_executable", None) or sys.executable
exe_dirs = {
    os.path.dirname(exe),
    os.path.dirname(os.path.realpath(exe)),
    os.path.dirname(os.path.realpath(sys.executable)),
    os.path.join(sys.base_prefix, "bin"),
}
# uv writes `base-executable` (exact binary); stdlib venv only writes `home`
# (its directory). Prefer the precise one and degrade gracefully.
if cfg.get("base-executable"):
    recorded = cfg["base-executable"]
    if os.path.realpath(recorded) != os.path.realpath(exe):
        fail("base-interpreter-changed:%s" % recorded)
elif cfg.get("home"):
    recorded = cfg["home"]
    if recorded not in exe_dirs and os.path.realpath(recorded) not in exe_dirs:
        fail("base-interpreter-changed:%s" % recorded)
else:
    fail("no-home-in-pyvenv-cfg")

print("ok")
PY
}


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

persistent_venv_stage_recipe() {
    # Copy the deps descriptors out of the (possibly read-only, possibly
    # per-PR-transient) source tree into a scratch dir next to the venv.
    #
    # Two reasons this is not run in place:
    #   1. `uv sync` rewrites uv.lock — it MUST re-resolve here, because
    #      strip_git_deps_from_pyproject removed transformer-engine's git source
    #      and `--frozen` would resurrect it straight from the stale lock.
    #      A `:ro` mount or a bind-mounted /workspace/code both make that write
    #      fail (or, worse, mutate the PR snapshot under evaluation).
    #   2. /workspace/code is wiped and refilled per label; the shared venv must
    #      not depend on whatever happens to be there at sync time.
    local src_dir="$1"
    local dest_dir="$2"
    local rel

    rm -rf "$dest_dir"
    mkdir -p "$dest_dir"
    local recipe_files=("${PERSISTENT_VENV_RECIPE_FILES[@]}")
    if [[ ${#PERSISTENT_PLAN_RECIPE_FILES[@]} -gt 0 ]]; then
        recipe_files=("${PERSISTENT_PLAN_RECIPE_FILES[@]}")
    fi
    for rel in "${recipe_files[@]}"; do
        [[ -e "${src_dir}/${rel}" || -L "${src_dir}/${rel}" ]] || continue
        mkdir -p "${dest_dir}/$(dirname "$rel")"
        cp -a "${src_dir}/${rel}" "${dest_dir}/${rel}"
    done

    if [[ ! -f "${dest_dir}/pyproject.toml" ]]; then
        echo "Error: no pyproject.toml under ${src_dir}; cannot build the L2 venv." >&2
        return 1
    fi
}

persistent_venv_resolve_project_dir() {
    # Where the pyproject/uv.lock recipe lives inside the container. Checked in
    # priority order so an operator override wins, then the plan, then the mount
    # run_check.sh is expected to provide, then the per-PR tree (only populated
    # this early in --interactive / manual debugging flows).
    local candidate
    for candidate in \
        "${PERSISTENT_VENV_PROJECT_DIR:-}" \
        "$PERSISTENT_PLAN_PROJECT_DIR" \
        "/opt/infradev/recipe" \
        "/workspace/code" \
        "/workspace"
    do
        [[ -n "$candidate" && -f "${candidate}/pyproject.toml" ]] || continue
        printf '%s\n' "$candidate"
        return 0
    done

    echo "Error: no pyproject.toml found in any of: \$PERSISTENT_VENV_PROJECT_DIR," \
         "plan.project_dir, /opt/infradev/recipe, /workspace/code, /workspace." >&2
    echo "       run_check.sh must mount the PR's deps descriptors (pyproject.toml," \
         "uv.lock + the two megatron/core stubs) before preparing the L2 venv." >&2
    return 1
}

persistent_venv_has_dependency_group() {
    local project_dir="$1"
    local group="$2"

    persistent_venv_py - "${project_dir}/pyproject.toml" "$group" <<'PY'
import re
import sys

path, group = sys.argv[1:3]

try:
    import tomllib  # NGC 25.09 ships CPython 3.12, so this exists in-container
except ImportError:
    tomllib = None

if tomllib is not None:
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, ValueError):
        raise SystemExit(1)
    raise SystemExit(0 if group in (data.get("dependency-groups") or {}) else 1)

# tomllib is 3.11+. Falling through to "group absent" on an older interpreter
# would silently drop the build-deps pre-pass, so scan the section by hand
# instead — a wrong answer here shows up much later as an isolated-build failure.
section = None
key_re = re.compile(r"""^\s*(["']?)([A-Za-z0-9._-]+)\1\s*=""")
try:
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("["):
                section = stripped.strip("[]").strip()
                continue
            if section != "dependency-groups":
                continue
            match = key_re.match(line)
            if match and match.group(2) == group:
                raise SystemExit(0)
except OSError:
    raise SystemExit(1)

raise SystemExit(1)
PY
}

persistent_venv_run_sync() {
    local project_dir="$1"
    local sync_cmd=(uv sync)
    local item

    # `uv sync` would otherwise install the root project as an editable pointing
    # at $project_dir. L3 owns that install (`uv pip install --no-deps -e .` in
    # /workspace/code, re-run per label because prepare_label_code wipes the
    # tree), and a stale editable baked into the SHARED venv would make every PR
    # import whichever tree existed when the venv was first created.
    sync_cmd+=(--no-install-project)

    for item in ${PERSISTENT_PLAN_SYNC_EXTRAS[@]+"${PERSISTENT_PLAN_SYNC_EXTRAS[@]}"}; do
        sync_cmd+=(--extra "$item")
    done
    for item in ${PERSISTENT_PLAN_SYNC_GROUPS[@]+"${PERSISTENT_PLAN_SYNC_GROUPS[@]}"}; do
        sync_cmd+=(--group "$item")
    done
    # The other half of --system-site-packages: without these
    # uv installs PyPI torch/nvidia-*-cu12 into the venv, where they shadow NGC's
    # CUDA-13 build and every kernel test starts failing for no visible reason.
    for item in ${PERSISTENT_PLAN_SKIP_PACKAGES[@]+"${PERSISTENT_PLAN_SKIP_PACKAGES[@]}"}; do
        sync_cmd+=(--no-install-package "$item")
    done

    # Build-group pre-pass, mirroring the image recipe: packages listed in
    # [tool.uv].no-build-isolation-package compile against whatever is already
    # in the venv, so their build deps have to land first. Conditional because
    # not every PR declares the group and `uv sync --only-group build` is a hard
    # error when it is absent — the same trap as `no_pypi_wheels` on PR 1982.
    if persistent_venv_has_dependency_group "$project_dir" "build"; then
        echo "[persistent-venv]   uv sync --only-group build"
        ( cd "$project_dir" && uv sync --only-group build --no-install-project ) || return 1
    fi

    echo "[persistent-venv]   ${sync_cmd[*]}"
    ( cd "$project_dir" && "${sync_cmd[@]}" ) || return 1
}

persistent_venv_install_external_wheels() {
    local wheelhouse="$1"
    local specs=()
    local url base

    for url in ${PERSISTENT_PLAN_WHEEL_URLS[@]+"${PERSISTENT_PLAN_WHEEL_URLS[@]}"}; do
        base="${url##*/}"
        # Prefer a wheel already staged on the volume, else hand uv the URL.
        #
        # Nothing populates /data/wheelhouse today, and that is deliberate: uv
        # caches remote wheels by URL itself (measured — `wheels-v6/url/<hash>/`
        # plus the unpacked copy in `archive-v0/`, and a second venv installs the
        # same URL successfully under `--offline`). Since UV_CACHE_DIR lives on
        # this same volume, the ~205 MiB causal-conv1d wheel is fetched once and
        # every later venv hardlinks it. A wheelhouse would only duplicate that.
        #
        # The branch stays as a pre-staging hook: drop a matching .whl in here
        # (air-gapped host, or a machine with better connectivity) and it is used
        # verbatim. Filename must match the URL's basename exactly.
        if [[ -f "${wheelhouse}/${base}" ]]; then
            specs+=("${wheelhouse}/${base}")
        else
            specs+=("$url")
        fi
    done

    [[ ${#specs[@]} -gt 0 ]] || return 0

    # --no-deps: `uv sync` already installed these wheels' dependency closure
    # (only the packages themselves were suppressed via --no-install-package, so
    # their deps stayed in the resolution). Resolving deps here is precisely how
    # a PyPI torch would sneak into L2 — mamba-ssm's metadata requires torch.
    echo "[persistent-venv]   uv pip install --no-deps ${specs[*]}"
    uv pip install --no-deps "${specs[@]}"
}

persistent_venv_install_te() {
    local te_version="$1"

    [[ -n "$te_version" ]] || return 0

    # transformer_engine_cu13 ships a manylinux wheel (confirmed to contain
    # sm_80 kernels); transformer_engine_torch is
    # sdist-only but builds with CppExtension over 28 .cpp files and zero .cu —
    # no nvcc needed, and compiling against the torch actually in the container
    # is what makes the cxx11 ABI come out right instead of guessed.
    #
    # --no-build-isolation: that sdist's setup.py imports torch, and an isolated
    # build env would download a multi-GB PyPI torch (wrong CUDA) just to satisfy
    # the import. --no-deps for the same reason as the external wheels above.
    echo "[persistent-venv]   uv pip install transformer_engine_{cu13,torch}==${te_version}"
    uv pip install --no-deps --no-build-isolation \
        "transformer_engine_cu13==${te_version}" \
        "transformer_engine_torch==${te_version}"
}

persistent_venv_install() {
    local venv_dir="$1"
    local project_dir="$2"
    local wheelhouse="${PERSISTENT_VENV_DATA_ROOT}/wheelhouse"
    local cmd

    export VIRTUAL_ENV="$venv_dir"
    export UV_PROJECT_ENVIRONMENT="$venv_dir"
    export PATH="${venv_dir}/bin:${PATH}"

    # An explicit install recipe owns environment creation. This lets a project
    # install a private Python (for example a uv-managed CPython) before any
    # venv interpreter exists, while the Megatron fallback retains its original
    # system-site-packages creation path.
    if [[ ${#PERSISTENT_PLAN_INSTALL_CMDS[@]} -gt 0 ]]; then
        # Trusted input: the plan is generated by the project environment planner and mounted
        # read-only by run_check.sh, so `eval` here is running our own recipe.
        for cmd in "${PERSISTENT_PLAN_INSTALL_CMDS[@]}"; do
            echo "[persistent-venv]   \$ ${cmd}"
            ( cd "$project_dir" && eval "$cmd" ) || return 1
        done
        return 0
    fi

    # Fallback recipe, in this order. Each step depends on the
    # previous one's resolution, so the order is load-bearing: sync populates the
    # dependency closure, then the three installs layer packages that uv sync was
    # explicitly told to skip.
    persistent_venv_run_sync "$project_dir" || return 1
    persistent_venv_install_external_wheels "$wheelhouse" || return 1
    persistent_venv_install_te "$PERSISTENT_PLAN_TE_VERSION" || return 1

    if [[ ${#PERSISTENT_PLAN_PYTEST_PACKAGES[@]} -gt 0 ]]; then
        # test_cmd passes --timeout/--json-report; without these plugins pytest
        # aborts with "unrecognized arguments" before running a single test.
        echo "[persistent-venv]   uv pip install ${PERSISTENT_PLAN_PYTEST_PACKAGES[*]}"
        uv pip install "${PERSISTENT_PLAN_PYTEST_PACKAGES[@]}" || return 1
    fi
}

persistent_venv_write_ready() {
    local ready_file="$1"
    local venv_key="$2"
    local recipe_sha="$3"
    local l1_image="$4"
    local te_version="$5"

    persistent_venv_py - "$ready_file" "$venv_key" "$recipe_sha" "$l1_image" \
                       "$te_version" <<'PY'
import json
import os
import sys
import time

ready_file, venv_key, recipe_sha, l1_image, te_version = sys.argv[1:6]

payload = {
    "schema": 1,
    "venv_key": venv_key,
    "recipe_sha256": recipe_sha,
    "l1_image": l1_image,
    "te_version": te_version,
    # Informational: the pyvenv.cfg comparison above is the authoritative check,
    # but having the path in the marker makes a stale-venv report readable.
    "base_python": os.path.realpath(
        getattr(sys, "_base_executable", None) or sys.executable
    ),
    "created_at": int(time.time()),
}

# Write-then-rename: a builder killed mid-write must not leave a truncated
# marker that reads as "this venv is complete".
tmp_path = ready_file + ".tmp"
with open(tmp_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, sort_keys=True)
os.replace(tmp_path, ready_file)
PY
}

# TEMPORARY (infradev) — cuBLAS floor for prebuilt transformer-engine >= 2.13.
#
# THE PROBLEM. The recipe installs TE from a prebuilt PyPI wheel instead of building
# the git rev the PR pins (30 min/variant). NVIDIA built the 2.13 / 2.14 wheels against
# a newer CUDA than the L1 image carries: their libtransformer_engine.so references
#     cublasLtGroupedMatrixLayoutInit_internal@libcublasLt.so.13
# which is first exported by cuBLAS 13.2.0.9 (verified: 13.0.2.14 — what NGC 25.09
# ships — and 13.1.0.3 / 13.1.1.3 export no `grouped` symbols at all). The TE wheel
# declares NO CUDA dependency, so nothing catches it at install time; it surfaces as
# `OSError: undefined symbol` on the first `import transformer_engine`. Upstream does
# not hit it because it compiles TE against the image's own CUDA.
#
# THE FIX. Install a new-enough cuBLAS into the venv and dlopen it RTLD_GLOBAL at
# interpreter start, before anything imports torch and binds the image's 13.0 copy.
# A .pth is used rather than LD_LIBRARY_PATH so it holds for every process that uses
# this venv, including bare `docker exec python -m pytest`.
#
# SCOPE. Gated on the symptom, not on a version list: it fires only when this venv's
# TE actually fails with that symbol, so the tasks on TE <= 2.12 are
# untouched and TE 2.14 (PRs 3936, 4113) is covered for free.
#
# REMOVE IT WHEN either the L1 image moves to an NGC release carrying cuBLAS >= 13.2,
# or the recipe builds TE from the pinned git rev (`--te-mode git`).
PERSISTENT_CUBLAS_FIX_VERSION="${PERSISTENT_CUBLAS_FIX_VERSION:-13.2.0.9}"

persistent_venv_fix_te_cublas() {
    local venv_dir="$1"
    local py="${venv_dir}/bin/python"
    local err site_packages

    [[ -x "$py" ]] || return 0
    "$py" -c 'import transformer_engine' >/dev/null 2>&1 && return 0

    err="$("$py" -c 'import transformer_engine' 2>&1)"
    case "$err" in
        *cublasLtGrouped*) ;;
        # Any other import failure is not ours to paper over — let the smoke check
        # report it verbatim instead of installing 400 MB of cuBLAS for nothing.
        *) return 0 ;;
    esac

    echo "[persistent-venv]   [cublas-fix] TE needs cuBLAS >= ${PERSISTENT_CUBLAS_FIX_VERSION}" \
         "(image ships 13.0.2.14); installing it into the venv"
    uv pip install --python "$py" --no-deps \
        "nvidia-cublas==${PERSISTENT_CUBLAS_FIX_VERSION}" >/dev/null || return 1

    site_packages="$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
        || return 1

    cat > "${site_packages}/_infradev_cublas_preload.py" <<'PYEOF'
"""TEMPORARY infradev shim — see persistent_venv_fix_te_cublas in
src/common/persistent_venv.sh for why this exists and when to delete it.

Loads the venv's cuBLAS RTLD_GLOBAL at interpreter start so the prebuilt
transformer_engine >= 2.13 wheel resolves libcublasLt.so.13 to that copy instead of
the older one in the container image. Must never raise: it runs for every process.
"""

import os

if os.environ.get("INFRADEV_NO_CUBLAS_PRELOAD") != "1":
    try:
        import ctypes
        import glob

        _libdir = os.path.join(os.path.dirname(__file__), "nvidia", "cu13", "lib")
        # libcublasLt first: libcublas.so.13 has a DT_NEEDED on it, and loading Lt
        # explicitly stops the linker from satisfying that from the image's 13.0 copy.
        for _pattern in ("libcublasLt.so.13", "libcublas.so.13"):
            for _path in sorted(glob.glob(os.path.join(_libdir, _pattern))):
                ctypes.CDLL(_path, mode=ctypes.RTLD_GLOBAL)
    except Exception:  # noqa: BLE001 — must not break interpreter startup
        pass
PYEOF

    # `00_` so site processes it before any .pth that might import torch (which would
    # bind the image's cuBLAS first and make this preload a no-op).
    printf 'import _infradev_cublas_preload\n' \
        > "${site_packages}/00_infradev_cublas_preload.pth"

    if ! "$py" -c 'import transformer_engine' >/dev/null 2>&1; then
        echo "Error: cuBLAS ${PERSISTENT_CUBLAS_FIX_VERSION} preload did not fix the TE" \
             "import. Original error was:" >&2
        echo "$err" | tail -3 >&2
        return 1
    fi
    echo "[persistent-venv]   [cublas-fix] ok — transformer_engine imports"
}

persistent_venv_smoke_check() {
    local venv_dir="$1"
    local check

    if [[ ${#PERSISTENT_PLAN_L2_SMOKE_CHECKS[@]} -gt 0 ]]; then
        local smoke_pythonpath="${PYTHONPATH:-}"
    if [[ "$PERSISTENT_PLAN_VENV_MODE" == "prefix" || \
          "$PERSISTENT_PLAN_VENV_MODE" == "isolated" ]]; then
            local pyver
            pyver="$("$(persistent_venv_python)" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
            smoke_pythonpath="${venv_dir}/lib/python${pyver}/site-packages:${smoke_pythonpath}"
        fi
        for check in "${PERSISTENT_PLAN_L2_SMOKE_CHECKS[@]}"; do
            echo "[persistent-venv]   [smoke] ${check}"
            ( PATH="${venv_dir}/bin:${PATH}" \
              PYTHONPATH="$smoke_pythonpath" \
              VIRTUAL_ENV="$venv_dir" \
              UV_PROJECT_ENVIRONMENT="$venv_dir" \
              bash -c "$check" ) || return 1
        done
        return 0
    fi

    # Ported from the leaf image's build-time import checks, which were deleted
    # along with the leaf tier. torch proves --system-site-packages
    # actually wired NGC's dist-packages into the venv; transformer_engine proves
    # the L2 TE install did not shadow it with a half-built copy. Both are silent
    # failures otherwise — the first test to touch a kernel pays for them.
    #
    # `import megatron` is deliberately NOT checked here: it belongs to L3
    # (/workspace/code), which run_check.sh only populates per label, and
    # prepare_label_code already asserts its resolution path.
    "${venv_dir}/bin/python" - <<'PY'
import torch
import transformer_engine

print("  [smoke] torch=%s cuda=%s" % (torch.__version__, torch.version.cuda))
print("  [smoke] transformer_engine=%s"
      % getattr(transformer_engine, "__version__", "unknown"))
PY
}

persistent_venv_emit_json() {
    persistent_venv_py - "$@" <<'PY'
import json
import sys

status, reason, venv_key, venv_dir, l1_image, te_version, setup_ms = sys.argv[1:8]

print(
    "ENV_REUSE_JSON="
    + json.dumps(
        {
            "enabled": True,
            "status": status,
            "reason": reason,
            "mode": "persistent_l2_venv",
            "venv_key": venv_key,
            "venv_dir": venv_dir,
            "l1_image": l1_image,
            "te_version": te_version,
            "setup_ms": int(setup_ms),
        }
    )
)
PY
}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

persistent_venv_prepare() {
    local plan_file="${1:-$PERSISTENT_VENV_PLAN_FILE}"
    local base_python reuse_root venv_dir ready_file lock_file project_dir
    local start_ns end_ns setup_ms
    # `status` (the obvious name) is read-only in zsh, which turns any attempt to
    # source this file outside bash into an inscrutable failure.
    local venv_status="reuse"
    local reason=""

    base_python="$(persistent_venv_python)" || return 1

    if ! command -v uv >/dev/null 2>&1; then
        # L1 installs uv; if it is missing the image is not the one this script
        # was written for, so say that instead of quietly bootstrapping a
        # different (likely newer, likely incompatible) uv over the network.
        echo "Error: uv not found on PATH. The L1 image must provide it" \
             "(see generate_l1_dockerfile in src/build/the project environment planner)." >&2
        return 1
    fi

    start_ns=$(date +%s%N)

    persistent_venv_load_plan "$plan_file" || return 1
    persistent_venv_apply_env || return 1

    reuse_root="${PERSISTENT_VENV_DATA_ROOT}/venvs/${PERSISTENT_PLAN_VENV_KEY}"
    venv_dir="${reuse_root}/venv"
    ready_file="${reuse_root}/ready.json"
    lock_file="${reuse_root}/.lock"

    # On the volume the link mode MUST be hardlink. We
    # overwrite whatever was inherited rather than defaulting it — a `copy`
    # leaking in from the image recipe would silently re-materialise every wheel
    # per venv, and the content-addressed /data/cache stops buying anything.
    # Hardlinking only works because cache and venvs share one filesystem, which
    # is exactly why both live under /data.
    export UV_CACHE_DIR="${PERSISTENT_VENV_DATA_ROOT}/cache"
    export UV_LINK_MODE="hardlink"
    # Byte-compiling every module into the shared venv adds minutes to a cold
    # build and inflates the volume, to save an import cost that the first pytest
    # run pays once anyway.
    unset UV_COMPILE_BYTECODE
    if [[ -n "$PERSISTENT_PLAN_INDEX_URL" ]]; then
        # L1 deliberately bakes no UV_INDEX_URL (it would pin every future build
        # to one mirror); the plan carries it per run instead.
        export UV_INDEX_URL="${UV_INDEX_URL:-$PERSISTENT_PLAN_INDEX_URL}"
    fi
    # uv's default HTTP timeout is 30s, which is a per-request deadline, not a
    # stall detector. This plan pulls several very large wheels
    # (transformer-engine-cu13 ~201MiB, mamba-ssm ~335MiB), so on any link slower
    # than roughly 7 MiB/s the TE download dies with "network timeout. Try
    # increasing UV_HTTP_TIMEOUT" and the whole venv is discarded. Raise it
    # rather than making the build host-dependent.
    export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"

    mkdir -p "$UV_CACHE_DIR" "${PERSISTENT_VENV_DATA_ROOT}/wheelhouse" "$reuse_root"

    # Always take the lock, including on the cache-hit path. Validation is
    # milliseconds against a container launch, and the alternative (blueprint's
    # check-then-lock fast path) can read a ready.json that another builder is
    # in the middle of replacing.
    persistent_venv_lock "$lock_file"
    trap 'persistent_venv_unlock' RETURN

    reason="$(persistent_venv_validate "$venv_dir" "$ready_file" \
        "$PERSISTENT_PLAN_VENV_KEY" "$PERSISTENT_PLAN_RECIPE_SHA256")" \
        && reason=""

    if [[ -n "$reason" ]]; then
        venv_status="create"
        echo "[persistent-venv] MISS ${PERSISTENT_PLAN_VENV_KEY} (${reason}); building L2 venv..."

        project_dir="$(persistent_venv_resolve_project_dir)" || return 1
        echo "[persistent-venv]   recipe source: ${project_dir}"

        # Deliberately NOT `rm -rf "$reuse_root"`: the lock file lives inside it.
        # Unlinking a held lock lets the next waiter create a
        # fresh one and build concurrently into the same directory.
        rm -f "$ready_file"
        rm -rf "$venv_dir"

        # Every step below is checked explicitly instead of leaning on `set -e`,
        # for the same reason as the plan load: a caller that writes
        # `persistent_venv_prepare || warn` suspends errexit for this whole
        # function, and falling through to write_ready would publish a
        # half-installed venv to the SHARED volume — every later PR with this
        # key would then reuse it and fail in unrelated ways.
        persistent_venv_stage_recipe "$project_dir" "${reuse_root}/recipe" || return 1

        # --system-site-packages: see the header. --python pins the interpreter
        # instead of letting uv discover one via PATH, where /opt/venv/bin sits
        # first and could chain the new venv onto a stale one; it also keeps the
        # pyvenv.cfg check above comparing against the interpreter we asked for.
        #
        # Create it when the plan carries no install_cmds, and ALSO whenever the plan
        # wants the image's site-packages. A plan that does carry install_cmds normally
        # lets `uv sync` create the venv, but uv sync has no way to ask for
        # --system-site-packages, so gating creation on install_cmds alone left the
        # Megatron path with a venv that could not see the NGC image's torch. Its plan
        # skips torch/torchvision/triton on purpose because they come from the image, so
        # the first source build after that died with "This package needs Torch to build"
        # (transformer-engine-torch 2.11.0), and the plan's own `import torch` smoke check
        # would have failed immediately after. Creating it up front is what megatron_venv.sh
        # did unconditionally before the two paths were merged; uv sync then populates the
        # venv that already exists at UV_PROJECT_ENVIRONMENT instead of making its own.
        if [[ ${#PERSISTENT_PLAN_INSTALL_CMDS[@]} == 0 \
              || "$PERSISTENT_PLAN_SYSTEM_SITE_PACKAGES" == "true" ]]; then
            local venv_args=(venv "$venv_dir" --seed --python "$base_python")
            if [[ "$PERSISTENT_PLAN_SYSTEM_SITE_PACKAGES" == "true" ]]; then
                venv_args+=(--system-site-packages)
            fi
            uv "${venv_args[@]}" >/dev/null || return 1
        fi

        if ! persistent_venv_install "$venv_dir" "${reuse_root}/recipe"; then
            echo "Error: L2 venv install failed for ${PERSISTENT_PLAN_VENV_KEY}." \
                 "Leaving it unmarked so the next run rebuilds from scratch." >&2
            return 1
        fi

        local write_spec write_path write_value
        for write_spec in ${PERSISTENT_PLAN_WRITE_FILES[@]+"${PERSISTENT_PLAN_WRITE_FILES[@]}"}; do
            write_path="${write_spec%%=*}"
            write_value="${write_spec#*=}"
            [[ -n "$write_path" && "$write_path" != "$write_spec" ]] || {
                echo "Error: invalid env-plan write_files entry" >&2; return 1; }
            mkdir -p "$(dirname "$write_path")"
            printf '%s' "$write_value" > "$write_path"
        done

        local link_spec link_path link_target
        for link_spec in ${PERSISTENT_PLAN_LINK_PATHS[@]+"${PERSISTENT_PLAN_LINK_PATHS[@]}"}; do
            link_path="${link_spec%%=*}"
            link_target="${link_spec#*=}"
            [[ -n "$link_path" && -n "$link_target" && "$link_path" != "$link_spec" ]] || {
                echo "Error: invalid env-plan link_paths entry: $link_spec" >&2; return 1; }
            mkdir -p "$(dirname "$link_path")"
            ln -sfn "$link_target" "$link_path"
        done

        persistent_venv_write_ready "$ready_file" "$PERSISTENT_PLAN_VENV_KEY" \
            "$PERSISTENT_PLAN_RECIPE_SHA256" "$PERSISTENT_PLAN_L1_IMAGE" \
            "$PERSISTENT_PLAN_TE_VERSION" || return 1
    else
        echo "[persistent-venv] HIT ${PERSISTENT_PLAN_VENV_KEY}"
    fi

    # TEMPORARY: repair the TE >= 2.13 / cuBLAS 13.0 ABI mismatch before the smoke
    # check runs, on BOTH paths — a cache hit built before this shim existed needs it
    # too, and the check below is exactly what would otherwise fail. No-op unless this
    # venv's TE really fails with that symbol.
    if [[ -n "$PERSISTENT_PLAN_TE_VERSION" ]] && ! persistent_venv_fix_te_cublas "$venv_dir"; then
        rm -f "$ready_file"
        echo "Error: L2 venv ${PERSISTENT_PLAN_VENV_KEY} needs a newer cuBLAS for its" \
             "transformer-engine wheel and the shim could not supply it." >&2
        return 1
    fi

    # Smoke-check both paths (a cache hit can be broken too) and do it while the
    # lock is still held: on failure we retract the ready marker, and retracting
    # it unlocked would race a builder that has just published a good one.
    if [[ "${PERSISTENT_VENV_SKIP_SMOKE:-0}" != "1" ]]; then
        if ! persistent_venv_smoke_check "$venv_dir"; then
            rm -f "$ready_file"
            echo "Error: L2 venv ${PERSISTENT_PLAN_VENV_KEY} failed its import smoke" \
                 "check; ready marker retracted so the next run rebuilds it." >&2
            return 1
        fi
    fi

    persistent_venv_unlock
    trap - RETURN

    # Repoint /opt/venv, which L1 already put on PATH / VIRTUAL_ENV, so
    # pytest + torchrun + `python -m` need zero changes. `-n` matters: without it
    # ln would create the link INSIDE the old target directory.
    if [[ -e "$PERSISTENT_VENV_LINK" && ! -L "$PERSISTENT_VENV_LINK" ]]; then
        echo "Error: ${PERSISTENT_VENV_LINK} exists and is not a symlink." \
             "The L1 image must not create it (spec §0.3)." >&2
        return 1
    fi
    mkdir -p "$(dirname "$PERSISTENT_VENV_LINK")"
    ln -sfn "$venv_dir" "$PERSISTENT_VENV_LINK"

    export VIRTUAL_ENV="$PERSISTENT_VENV_LINK"
    export PATH="${PERSISTENT_VENV_LINK}/bin:${PATH}"
    if [[ "$PERSISTENT_PLAN_VENV_MODE" == "prefix" || \
          "$PERSISTENT_PLAN_VENV_MODE" == "isolated" ]]; then
        local pyver
        pyver="$($base_python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
        export PYTHONPATH="${PERSISTENT_VENV_LINK}/lib/python${pyver}/site-packages:${PYTHONPATH:-}"
        local extra_path
        for extra_path in ${PERSISTENT_PLAN_PYTHONPATH_ENTRIES[@]+"${PERSISTENT_PLAN_PYTHONPATH_ENTRIES[@]}"}; do
            export PYTHONPATH="${extra_path}:${PYTHONPATH}"
        done
    fi

    end_ns=$(date +%s%N)
    setup_ms=$(( (end_ns - start_ns) / 1000000 ))

    echo "[persistent-venv] ready: ${PERSISTENT_PLAN_VENV_KEY} -> ${PERSISTENT_VENV_LINK}" \
         "(${venv_status}, ${setup_ms}ms)"
    persistent_venv_emit_json "$venv_status" "$reason" "$PERSISTENT_PLAN_VENV_KEY" \
        "$venv_dir" "$PERSISTENT_PLAN_L1_IMAGE" "$PERSISTENT_PLAN_TE_VERSION" "$setup_ms"
}


# Run the plan's per-source-tree install while holding the same key lock used
# for L2 creation. Editable installs mutate shared site-packages metadata, and
# the plan may also download a base-commit native wheel into /data/wheelhouse.
# Without this lock, concurrent model/evaluation jobs for one PR can interleave
# RECORD writes or race the common temporary wheel pathname.
persistent_venv_run_l3() {
    local workdir="${1:-$PWD}"
    local plan_file="${2:-$PERSISTENT_VENV_PLAN_FILE}"
    local reuse_root lock_file command

    persistent_venv_load_plan "$plan_file" || return 1
    persistent_venv_apply_env || return 1
    reuse_root="${PERSISTENT_VENV_DATA_ROOT}/venvs/${PERSISTENT_PLAN_VENV_KEY}"
    lock_file="${reuse_root}/.lock"
    command="${PERSISTENT_PLAN_L3_INSTALL_CMD:-}"
    [[ -n "$command" ]] \
        || command='uv pip install --no-deps --no-build-isolation -e . -q'

    persistent_venv_lock "$lock_file" || return 1
    if ! (cd "$workdir" && bash -c "$command"); then
        persistent_venv_unlock
        return 1
    fi
    persistent_venv_unlock
}


# Existing harness call sites and the Megatron compatibility wrapper use these
# historical names. Keep them as aliases while the plan schema/runtime itself
# remains project-neutral.
megatron_venv_prepare() { persistent_venv_prepare "$@"; }
megatron_venv_lock() { persistent_venv_lock "$@"; }
megatron_venv_unlock() { persistent_venv_unlock "$@"; }
