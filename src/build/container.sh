#!/usr/bin/env bash
# Docker container lifecycle management.
# Source this file to use the functions.
#
# Functions:
#   launch_container  --name NAME --gpu-ids IDS --image IMAGE [--code-dir DIR]
#                     [--data-dir DIR] [--network NETWORK]
#                     [--volume SPEC]... [--env KEY=VALUE]...
#   exec_in_container --name NAME -- COMMAND [ARGS...]
#   cleanup_container --name NAME

set -euo pipefail

launch_container() {
    local name=""
    local gpu_ids=""
    local code_dir=""
    local data_dir=""
    local image=""
    local network=""
    # Repeatable passthrough flags. The L2 persistent-venv design needs the
    # caller to attach the shared `infradev-megatron-env` volume at /data,
    # drop the env plan JSON in read-only, and set UV_CACHE_DIR/UV_LINK_MODE —
    # none of which belong in this file's hardcoded mount policy because they
    # are decided per run by run_check.sh from config.
    local extra_volumes=()
    local extra_envs=()

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --name)     name="$2"; shift 2 ;;
            --gpu-ids)  gpu_ids="$2"; shift 2 ;;
            --code-dir) code_dir="$2"; shift 2 ;;
            --data-dir) data_dir="$2"; shift 2 ;;
            --image)    image="$2"; shift 2 ;;
            --network)  network="$2"; shift 2 ;;
            --volume)   extra_volumes+=("$2"); shift 2 ;;
            --env)      extra_envs+=("$2"); shift 2 ;;
            *) echo "Unknown option: $1" >&2; return 1 ;;
        esac
    done

    if [[ -z "$name" || -z "$image" ]]; then
        echo "Error: --name and --image are required" >&2
        return 1
    fi
    # A network name reaches docker as its own argv entry so there is no shell
    # injection risk, but a typo'd/empty-ish value here surfaces as an opaque
    # daemon error much later; reject anything that is not a legal docker
    # network name up front.
    if [[ -n "$network" && ! "$network" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
        echo "Error: --network contains unsafe characters" >&2
        return 1
    fi

    # Construct docker run command
    local docker_args=(
        "run" "-d"
        "--name" "$name"
        "--shm-size=16g"
    )
    if [[ -n "$network" ]]; then
        docker_args+=("--network" "$network")
    fi

    # GPU: use --gpus all + visibility env vars instead of the
    # natural --gpus 'device=0,1,...' form. The natural form triggers
    # "cannot set both Count and DeviceIDs on device request" on several
    # docker + nvidia-container-runtime version combinations (the parser
    # internally sets Count = len(DeviceIDs) which the daemon then rejects).
    # The env-var form is the canonical nvidia-docker contract and is
    # bug-free across versions: --gpus all enables GPU support at all.
    #
    # Some site runtimes preserve NVIDIA_VISIBLE_DEVICES in Config.Env but do
    # not use it to prune the injected devices when Docker also supplied a
    # count=-1 DeviceRequest.  CUDA_VISIBLE_DEVICES is therefore set as the
    # runtime-level backstop.  This matters for concurrent benchmark workers:
    # without it, four nominally disjoint jobs can all allocate on GPU 0.
    if [[ -n "$gpu_ids" ]]; then
        docker_args+=(
            --gpus all
            -e "NVIDIA_VISIBLE_DEVICES=${gpu_ids}"
            -e "CUDA_VISIBLE_DEVICES=${gpu_ids}"
        )
    fi

    # Code mount + PYTHONPATH hardening.
    #
    # The leaf image was built with `pip install -e /workspace/.` against the
    # source baked into the image at build time (per src/build/build_megatron.py).
    # When we bind-mount a fresh copy of the same source at /workspace/code,
    # `import megatron` still resolves to /workspace/megatron via the editable
    # install — i.e. the image-baked tree, NOT the host-mounted snapshot.
    #
    # Concrete drift between the two has been observed (a transformer_engine
    # call with an unsupported `retain_pinned_cpu_buffers` kwarg only existed in
    # the image-baked copy). To guarantee tests exercise the EXACT base_sha
    # snapshot in CONTAINER_CODE_DIR, prepend /workspace/code to PYTHONPATH so
    # Python's import resolver finds the host-mounted tree first.
    #
    # The editable install in /workspace remains in place as a fallback (so
    # imports outside the megatron package itself, like utilities the install
    # registers, still work).
    if [[ -n "$code_dir" ]]; then
        docker_args+=(
            "-v" "${code_dir}:/workspace/code"
            "-w" "/workspace/code"
            "-e" "PYTHONPATH=/workspace/code"
        )
    fi

    # Data mount
    if [[ -n "$data_dir" ]]; then
        docker_args+=("-v" "${data_dir}:/workspace/data")
    fi

    # Caller-supplied mounts and env vars, appended after the built-in ones so
    # an explicit --env can deliberately override a default (docker keeps the
    # last -e for a given key).
    #
    # The `${arr[@]+"${arr[@]}"}` dance is not decoration: this file runs under
    # `set -u`, and on bash < 4.4 (notably macOS's system bash 3.2, which is
    # what local smoke tests use) expanding an empty array as "${arr[@]}" is an
    # unbound-variable error that aborts the whole launch. The `+` form expands
    # to nothing at all when the array is unset/empty.
    for volume in ${extra_volumes[@]+"${extra_volumes[@]}"}; do
        docker_args+=("-v" "$volume")
    done

    for env_var in ${extra_envs[@]+"${extra_envs[@]}"}; do
        docker_args+=("-e" "$env_var")
    done

    # Site network config, forwarded only when the host actually sets it.
    #
    # A container gets a fresh network namespace and none of the host's
    # environment, so on a network that reaches PyPI only through a proxy or an
    # internal mirror, every pip inside every container fails with "Network is
    # unreachable" -- and for a prebuilt-image project that is not a warning but
    # the end of the run: [test].pip_bootstrap and the editable install both
    # need an index.
    #
    # These are properties of the host, not of the project or the PR, so they
    # come from the environment (.env is already sourced by the callers) rather
    # than from config/projects/*.toml. Unset means "this host reaches PyPI
    # directly", which is the upstream-CI default and stays untouched.
    #
    # NO_PROXY is forwarded with the proxies because the internal mirror is
    # typically listed in it; sending mirror traffic through the proxy is how
    # you get a working index that is nevertheless unreachable.
    # HF_TOKEN belongs in this list for the same reason as the proxies: it is a
    # property of the host, not of the project or the PR, and a container gets
    # none of the host's environment. Without it every official test that builds
    # a ModelConfig on a gated repo dies with HTTP 401 -- every collected node of
    # tests/v1/spec_decode/test_eagle.py, for example -- while the venv, the GPU
    # and the code under test are fine. That is indistinguishable, from the
    # outside, from the PR being broken.
    #
    # Forwarded to BOTH check_supplementary.sh and run_check.sh, which is the
    # point: certifying against a credential the scoring run does not get would
    # make a probe pass here and 401 there. HUGGING_FACE_HUB_TOKEN is the older
    # spelling and is forwarded too, since libraries differ on which they read.
    #
    # Unset means "this host has no HF credential", which stays the default.
    # The value lives in .env (gitignored) or the host environment -- never in
    # the repository, and never in an evidence file.
    local site_var
    for site_var in PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_TRUSTED_HOST \
                    UV_INDEX_URL UV_DEFAULT_INDEX \
                    HTTP_PROXY HTTPS_PROXY NO_PROXY \
                    http_proxy https_proxy no_proxy \
                    HF_TOKEN HUGGING_FACE_HUB_TOKEN; do
        if [[ -n "${!site_var:-}" ]]; then
            docker_args+=("-e" "${site_var}=${!site_var}")
        fi
    done

    # Megatron unit tests look up /opt/data on first use, otherwise they go
    # download datasets.zip themselves. MEGATRON_TEST_DATA can be either a
    # pre-extracted directory (mounted :ro at /opt/data) or a .zip archive
    # (mounted :ro at /tmp/datasets.zip; the caller must run
    # prepare_megatron_test_data after launch to extract it into /opt/data).
    #
    # There is deliberately NO fallback path here any more. The candidate list
    # lives in config/projects/<p>.toml [assets].test_data_paths and is resolved
    # by src/common/test_data.sh::resolve_test_data_path, which the caller runs
    # before launching. A hardcoded default in this file meant that on a host
    # where it did not exist, the mount was skipped with no message at all --
    # and Megatron then reported a whole bucket of `error`s that looked real.
    # So: unset here means "the caller decided nothing should be mounted", and a
    # value that does not resolve is a hard error rather than a warning.
    local megatron_data="${MEGATRON_TEST_DATA:-}"
    if [[ -z "$megatron_data" ]]; then
        :   # nothing declared for this project; no /opt/data mount
    elif [[ -d "$megatron_data" ]]; then
        docker_args+=("-v" "${megatron_data}:/opt/data:ro")
    elif [[ -f "$megatron_data" && "$megatron_data" == *.zip ]]; then
        local extract_py="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)/extract_megatron_data.py"
        docker_args+=(
            "-v" "${megatron_data}:/tmp/datasets.zip:ro"
            "-v" "${extract_py}:/tmp/extract_megatron_data.py:ro"
        )
    else
        echo "Error: MEGATRON_TEST_DATA='${megatron_data}' is neither a directory nor a" >&2
        echo "       .zip file, so /opt/data cannot be mounted. Fix the path (or the" >&2
        echo "       project's [assets].test_data_paths) rather than running without it." >&2
        return 1
    fi

    # Shared Hugging Face cache, mounted only when the caller declares one.
    #
    # Same contract as MEGATRON_TEST_DATA above: unset means "mount nothing",
    # and a value that does not resolve is a hard error rather than a silent
    # skip, because a cache that quietly is not there looks exactly like a slow
    # network and gets diagnosed as one.
    #
    # Why this exists. Forwarding HF_TOKEN fixes authentication, but a container
    # still starts with an empty cache and re-downloads every checkpoint. That
    # leaves e2e nodes failing on 429 rate limits and download timeouts for the
    # multi-hundred-GB llama4 / deepseek checkpoints -- a bandwidth problem
    # wearing a correctness problem's clothes. Mounting a warm cache removes the
    # download from the measurement.
    #
    # Mounted read-write on purpose: a read-only cache cannot admit a checkpoint
    # the suite legitimately needs next, so the first PR to want a new model
    # fails in a way that looks like the PR's fault. Writes land in the shared
    # cache and benefit every later run.
    #
    # Deliberately NOT forced to HF_HOME. When a PR ships an assets/ dir,
    # [test.asset_env] points HF_HOME at it with HF_HUB_OFFLINE=1, and that
    # per-PR pin must win -- it is the reproducible one. This mount targets the
    # library default, so it applies exactly when no per-PR pin exists.
    local hf_cache="${INFRADEV_HF_CACHE:-}"
    if [[ -z "$hf_cache" ]]; then
        :   # no shared cache declared; containers download as before
    elif [[ -d "$hf_cache" ]]; then
        docker_args+=("-v" "${hf_cache}:/root/.cache/huggingface")
    else
        echo "Error: INFRADEV_HF_CACHE='${hf_cache}' is not a directory, so the" >&2
        echo "       shared Hugging Face cache cannot be mounted. Create it or unset" >&2
        echo "       the variable rather than running with a cache that is not there." >&2
        return 1
    fi

    docker_args+=("$image" "sleep" "infinity")

    echo "Launching container: $name (image: $image)"
    # No `eval`: bash array expansion already preserves each element as a
    # single argv entry, which is exactly what we want for docker. The GPU
    # arguments above carry no literal quote characters, so nothing needs to be
    # stripped again by the shell.
    docker "${docker_args[@]}"
    echo "Container $name started successfully"
}

exec_in_container() {
    local name=""
    local cmd=()

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --name) name="$2"; shift 2 ;;
            --)     shift; cmd=("$@"); break ;;
            *)      echo "Unknown option: $1" >&2; return 1 ;;
        esac
    done

    if [[ -z "$name" || ${#cmd[@]} -eq 0 ]]; then
        echo "Error: --name and command (after --) are required" >&2
        return 1
    fi

    docker exec "$name" "${cmd[@]}"
}

prepare_megatron_test_data() {
    # If MEGATRON_TEST_DATA is a .zip mounted at /tmp/datasets.zip, extract it
    # into /opt/data inside the running container. No-op when MEGATRON_TEST_DATA
    # points at an already-extracted directory (mount handled it) or is unset.
    local name=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --name) name="$2"; shift 2 ;;
            *)      echo "Unknown option: $1" >&2; return 1 ;;
        esac
    done

    if [[ -z "$name" ]]; then
        echo "Error: --name is required" >&2
        return 1
    fi

    # Same contract as launch_container above: no built-in fallback path, so an
    # unset variable means "nothing to extract" rather than "look in /data".
    local megatron_data="${MEGATRON_TEST_DATA:-}"
    if [[ ! -f "$megatron_data" || "$megatron_data" != *.zip ]]; then
        return 0
    fi

    docker exec "$name" python3 /tmp/extract_megatron_data.py
}

cleanup_container() {
    local name=""

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --name) name="$2"; shift 2 ;;
            *)      echo "Unknown option: $1" >&2; return 1 ;;
        esac
    done

    if [[ -z "$name" ]]; then
        echo "Error: --name is required" >&2
        return 1
    fi

    echo "Cleaning up container: $name"
    docker stop "$name" 2>/dev/null || true
    docker rm -f "$name" 2>/dev/null || true
    echo "Container $name removed"
}

# Empty a directory that is (or will be) bind-mounted into a container running
# as root. Leaves the directory itself in place and empty.
#
#   wipe_bind_mount_contents --dir DIR [--image IMAGE] [--guard PREFIX]
#
# Why this is not just `rm -rf "$DIR"`: the eval container runs as root and a
# bind mount does no uid remapping, so every .pyc it writes lands on the host
# owned by uid 0, inside directories also owned by uid 0. Unix deletion
# permission comes from the PARENT directory, never the file, so the invoking
# user cannot unlink any of it. Under `set -e` that turned a leftover from one
# SIGKILLed run into an abort of the NEXT evaluation, before a single test ran.
#
# Fast path first (host-side, no docker), because when the previous container
# did shut down cleanly -- the overwhelmingly common case -- there is nothing
# root-owned and the old behaviour is preserved exactly. Only if entries survive
# do we pay for a container.
#
# The container-side command is `find /w -mindepth 1 -delete`, not `rm -rf`:
#   * `rm -rf /w` empties the tree but then exits 1 with EBUSY on the mount
#     point itself -- the very `set -e` abort this function exists to prevent;
#   * `rm -rf /w/*` silently skips dotfiles (.pytest_cache is really there, so
#     the next run would start from a "clean" tree that is not clean);
#   * a glob over a Megatron tree plus its .pyc files can overflow ARG_MAX.
#
# --guard refuses anything outside PREFIX. Guard rail, not decoration: this is a
# destructive operation and the only thing between a mistyped variable and a
# home directory.
wipe_bind_mount_contents() {
    local dir="" image="" guard=""

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --dir)   dir="$2"; shift 2 ;;
            --image) image="$2"; shift 2 ;;
            --guard) guard="$2"; shift 2 ;;
            *) echo "wipe_bind_mount_contents: unknown option: $1" >&2; return 1 ;;
        esac
    done

    if [[ -z "$dir" ]]; then
        echo "wipe_bind_mount_contents: --dir is required" >&2
        return 1
    fi
    if [[ -n "$guard" ]]; then
        case "$dir" in
            "$guard"/*) ;;
            *) echo "wipe_bind_mount_contents: REFUSING to wipe '$dir'" >&2
               echo "       (outside the permitted prefix '$guard')" >&2
               return 1 ;;
        esac
    fi

    mkdir -p "$dir" || return 1
    [[ -n "$(ls -A "$dir" 2>/dev/null)" ]] || return 0

    find "$dir" -mindepth 1 -delete 2>/dev/null || true
    [[ -n "$(ls -A "$dir" 2>/dev/null)" ]] || return 0

    if [[ -z "$image" ]]; then
        echo "Error: '$dir' still holds entries this user cannot delete (root-owned" >&2
        echo "       leftovers from a killed container), and no --image was given to" >&2
        echo "       retry from inside a container." >&2
        return 1
    fi

    echo "  [wipe] host-side delete left entries behind — root-owned leftovers from a" >&2
    echo "         container that was killed before it could clean up. Retrying as" >&2
    echo "         root inside ${image} ..." >&2
    docker run --rm -v "${dir}:/w" "$image" find /w -mindepth 1 -delete || {
        echo "Error: container-side wipe of '$dir' failed." >&2
        return 1
    }

    if [[ -n "$(ls -A "$dir" 2>/dev/null)" ]]; then
        echo "Error: '$dir' is still not empty after the container-side wipe." >&2
        return 1
    fi
    echo "  [wipe] cleared." >&2
}
