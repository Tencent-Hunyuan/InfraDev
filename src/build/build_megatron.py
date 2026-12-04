#!/usr/bin/env python3
"""Build the L1 image for a Megatron-LM PR and emit its L2 environment plan.

The environment is three tiers; this script owns tier 1 and describes tier 2:

  L1  a single thin image, `infradev-megatron-l1:<ngc-tag>-<recipe-sha12>`.
      NGC PyTorch + uv + git/curl/jq, nothing else. It installs NO Python
      packages and deliberately does not create /opt/venv.
  L2  a per-dependency-set venv on the shared docker volume
      `infradev-megatron-env` (`/data/venvs/<venv_key>/venv`), built inside
      the eval container by src/common/megatron_venv.sh from the JSON plan this
      script emits. `uv venv --system-site-packages` is what lets it inherit
      L1's torch/CUDA stack instead of re-downloading it.
  L3  `uv pip install --no-deps -e .` into /workspace/code, once per label,
      done by run_check.sh.

There is no longer a per-PR "leaf" image: its only content over the base was a
baked editable install that the evaluation bypassed anyway (container.sh exports
PYTHONPATH=/workspace/code — hardening added after a drift between the evaluated
tree and the baked copy was traced to exactly that stale baked copy).

Workflow:
  1. Download the PR's base code snapshot (reuses snapshot.py), or reuse an
     existing one via --source-dir
  2. Read docker/.ngc_version.lts from that snapshot to get the NGC base image
  3. Pull the NGC PyTorch container and build/reuse L1 on top of it
  4. With --emit-env-plan: resolve the TE version, the uv sync flags and the
     external wheel URLs for this PR, and print the plan JSON

Usage:
    # Using PR number (commits from tasks/megatron-<N>/task.toml):
    python build_megatron.py --repo NVIDIA/Megatron-LM --pr 3504

    # Using a commit SHA directly:
    python build_megatron.py --repo NVIDIA/Megatron-LM --sha 08857d9

    # With explicit NGC image override:
    python build_megatron.py --repo NVIDIA/Megatron-LM --pr 3504 \\
        --ngc-image nvcr.io/nvidia/pytorch:25.11-py3

    # Force rebuild even if image exists:
    python build_megatron.py --repo NVIDIA/Megatron-LM --pr 3504 --force

    # Emit the L2 env plan for run_check.sh (JSON on stdout and nothing else):
    python build_megatron.py --repo NVIDIA/Megatron-LM --pr 3504 \\
        --source-dir /tmp/checker/megatron/3504/base --emit-env-plan

Requires:
    - GH_TOKEN environment variable (GitHub personal access token), unless
      --source-dir points at an already-downloaded snapshot
    - Docker installed and running
    - Network access to nvcr.io and github.com
"""

import argparse
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "common"))
import tasks  # noqa: E402

# Single image tier. The tag carries the NGC tag and the L1 recipe hash, and
# nothing PR-specific: every Megatron-LM task pins the same .ngc_version.lts, so
# they share one L1. Per-PR dependency drift is absorbed by the L2 venv key
# (see compute_venv_key), not by a new image.
L1_IMAGE_PREFIX = "infradev-megatron-l1"

# Where the L2 sync context (the stripped pyproject.toml + uv.lock + stub
# package files) is expected to be bind-mounted inside the container. This is
# the plan's `project_dir`, and megatron_venv.sh probes for exactly this path
# when the plan does not name one — keep the two in step.
CONTAINER_PROJECT_DIR = "/opt/infradev/recipe"

# Host-side home of those sync contexts, one directory per venv_key. Not a
# tempdir, because run_check.sh has to bind-mount it for the whole life of the
# eval container; not under data/ either, because it is regenerated verbatim by
# every --emit-env-plan run (it is content-addressed) and has no business
# dirtying `git status`. Losing it costs nothing.
ENV_CTX_ROOT = Path(
    os.environ.get("INFRADEV_ENV_CTX_ROOT", "/tmp/infradev-megatron-env-ctx")
)

# Resolves mamba-ssm / causal-conv1d to their GitHub Releases wheel URLs.
# Required, not optional: without it we cannot tell whether a lock pins those
# packages, and skip-without-wheel leaves them missing — see
# fetch_external_wheel_urls() / ExternalWheelResolutionError.
FETCH_EXTERNAL_WHEELS = Path(__file__).resolve().parent / "fetch_external_wheels.py"

# Optional GitHub clone mirror. Used ONLY for in-container git clones — when uv
# sees `{ git = "https://github.com/..." }` in pyproject.toml (e.g. nemo-run,
# emerging_optimizers, or transformer-engine under te_mode=git), the clone is
# redirected to this host via `git config --global insteadOf`. Empty (the
# default) clones directly from github.com.
GITHUB_MIRROR = os.environ.get("GITHUB_MIRROR", "").rstrip("/")

# uv version to install. Pinned by default to match NVIDIA's Dockerfile.ci.dev
# — newer uv releases reject old TOML field names (e.g. `name` vs `package`)
# that some git-sourced deps like nemo-run still use at their pinned revs.
# When UV_VERSION is set, uv is installed via `pip install uv==<ver>` from
# UV_INDEX_URL (version-pinned, no standalone installer).
# When UV_VERSION="", fall back to UV_INSTALLER_URL (standalone installer).
UV_VERSION = os.environ.get("UV_VERSION", "0.7.2")

# uv installer source (only used when UV_VERSION=""). This path always installs
# the LATEST uv, which may be incompatible with older pinned git deps.
UV_INSTALLER_URL = os.environ.get(
    "UV_INSTALLER_URL", "https://astral.sh/uv/install.sh"
)

# Package index for every install the L2 recipe performs. It is baked into the
# plan's install_cmds rather than into the L1 image's ENV because L1 must stay
# PR- and policy-free: switching indexes should invalidate the venv key, not
# force a 20 GB image rebuild. Point it at a PyPI mirror if PyPI is slow.
UV_INDEX_URL = os.environ.get(
    "UV_INDEX_URL", "https://pypi.org/simple"
)

# ---------------------------------------------------------------------------
# GitHub helpers
# ---------------------------------------------------------------------------

def get_gh_token() -> str:
    token = os.environ.get("GH_TOKEN", "")
    if not token:
        # Try reading from .env
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                line = line.strip()
                if line.startswith("export "):
                    line = line[len("export "):].lstrip()
                if line.startswith("GH_TOKEN="):
                    token = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not token:
        raise RuntimeError(
            "GH_TOKEN not set. Export it or add GH_TOKEN=... to .env"
        )
    return token


def gh_api_get(url: str, token: str) -> dict | list | bytes:
    """Make a GitHub API GET request."""
    req = Request(url, headers={
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "infradev/1.0",
    })
    with urlopen(req, timeout=30) as resp:
        content_type = resp.headers.get("Content-Type", "")
        data = resp.read()
        if "json" in content_type:
            return json.loads(data)
        return data


def download_tarball_gh(repo: str, sha: str, token: str) -> bytes:
    """Download a tarball from GitHub API (authenticated, no CF proxy needed)."""
    url = f"https://api.github.com/repos/{repo}/tarball/{sha}"
    print(f"  Downloading tarball: {repo}@{sha[:12]}...")
    req = Request(url, headers={
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "infradev/1.0",
    })
    try:
        with urlopen(req, timeout=300) as resp:
            return resp.read()
    except URLError as e:
        raise RuntimeError(f"Failed to download tarball: {e}") from e


def extract_tarball(data: bytes, dest: Path):
    """Extract a tarball, stripping the top-level directory."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        members = tar.getmembers()
        if not members:
            raise RuntimeError("Empty tarball")
        prefix = members[0].name.split("/")[0]
        for member in members:
            if member.name.startswith(prefix + "/"):
                member.name = member.name[len(prefix) + 1:]
            elif member.name == prefix:
                continue
            if member.name:
                tar.extract(member, dest, filter="data")
    print(f"  Extracted to: {dest}")


# ---------------------------------------------------------------------------
# PR info lookup
# ---------------------------------------------------------------------------

def find_pr_shas_from_task(repo: str, pr_number: int) -> tuple[str, str]:
    """Look up base_sha and head_sha from tasks/<project>-<pr>/task.toml."""
    row = tasks.find(repo, pr_number)
    if row is None:
        raise FileNotFoundError(f"no task for {repo}#{pr_number} under {tasks.TASKS_DIR}")
    return row["base_sha"], row["head_sha"]


def find_pr_shas_from_api(repo: str, pr_number: int, token: str) -> tuple[str, str]:
    """Look up base_sha and merge_commit_sha from GitHub API."""
    url = f"https://api.github.com/repos/{repo}/pulls/{pr_number}"
    pr_data = gh_api_get(url, token)
    base_sha = pr_data["base"]["sha"]
    # Use merge_commit_sha as reference (the merged state)
    head_sha = pr_data.get("merge_commit_sha") or pr_data["head"]["sha"]
    return base_sha, head_sha


# ---------------------------------------------------------------------------
# NGC image resolution
# ---------------------------------------------------------------------------

def read_ngc_version_from_repo(repo_path: Path) -> str:
    """Read docker/.ngc_version.{dev,lts} from the repo snapshot."""
    candidates = [ ".ngc_version.lts",".ngc_version.dev"]
    for name in candidates:
        version_file = repo_path / "docker" / name
        if version_file.exists():
            image = version_file.read_text().strip().strip('"').strip("'")
            if image:
                print(f"  NGC image from {name}: {image}")
                return image
    raise FileNotFoundError(
        f"No docker/.ngc_version.* found in {repo_path}. "
        "Use --ngc-image to specify manually."
    )


# ---------------------------------------------------------------------------
# Dependency-install policy constants
# ---------------------------------------------------------------------------

# Packages the L1 (NGC) image genuinely provides and that the venv inherits via
# `uv venv --system-site-packages`. Skipping them is *correct reuse*: reinstalling
# the PyPI copy would shadow NGC's CUDA-13/cxx11-ABI build with a mismatched one.
# Do not add or remove entries casually — this list is also the subtraction set
# for `compute_venv_key`'s effective package list.
L1_PROVIDED_PACKAGES = [
    "torch", "torchvision", "triton",
    "transformer-engine", "transformer-engine-torch",
    "transformer-engine-cu12", "transformer-engine-cu13",
    "nvidia-cublas-cu12", "nvidia-cuda-cupti-cu12",
    "nvidia-cuda-nvrtc-cu12", "nvidia-cuda-runtime-cu12",
    "nvidia-cudnn-cu12", "nvidia-cufft-cu12",
    "nvidia-cufile-cu12", "nvidia-curand-cu12",
    "nvidia-cusolver-cu12", "nvidia-cusparse-cu12",
    "nvidia-cusparselt-cu12", "nvidia-nccl-cu12",
]

# NGC does NOT provide these. Skipping them is not reuse — it punches a hole in
# the environment, and the cost has been measured: causal-conv1d missing produced
# 321 test failures, mamba-ssm missing produced 24 collection errors.
# causal-conv1d/mamba-ssm now come from EXTERNAL_WHEELS instead; the three below
# stay omitted for now (no NGC-matched prebuilt wheel exists, and none of them has
# an attributed failure yet).
STILL_OMITTED_PACKAGES = [
    "nv-grouped-gemm",    # legacy path, TE already provides grouped GEMM
    "flash-mla",          # try/except import, git clone + nvcc compile
    "flashinfer-python",  # try/except import, inference only
]

# Packages with no usable PyPI wheel (all target versions are sdist-only, which
# would mean an on-the-spot nvcc compile) but for which upstream publishes an
# NGC-matched wheel on GitHub Releases:
#   <dist>-<version>+cu13torch<ngc_tag>cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
# Consumed by fetch_external_wheels.py, which resolves the exact version from
# uv.lock and downloads into the shared wheelhouse.
EXTERNAL_WHEELS = {
    "causal-conv1d": {"repo": "Dao-AILab/causal-conv1d", "dist": "causal_conv1d"},
    "mamba-ssm":     {"repo": "state-spaces/mamba",      "dist": "mamba_ssm"},
}

# fetch_external_wheels.py's exit codes, mirrored here rather than collapsed into
# `returncode != 0`, because they mean genuinely different things: only the
# network one is worth retrying, and none of them is worth ignoring.
FETCH_WHEELS_EXIT_NOT_FOUND = 1   # ExternalWheelNotFound: no such release asset
FETCH_WHEELS_EXIT_BAD_INPUT = 2   # --lock does not exist
FETCH_WHEELS_EXIT_NETWORK = 3     # HEAD/GET failed after the helper's own retries

# One extra attempt on the network class only. The helper already retries each
# HTTP request 2-3 times internally, so this is the second layer that covers a
# whole-probe failure (e.g. the mirror dropping every connection for a second),
# not a substitute for it.
FETCH_WHEELS_ATTEMPTS = 2

# nvcc target list for EXTERNAL_WHEELS packages that have to be built from sdist
# because their pinned version publishes no asset for this NGC tag (the live
# case: causal-conv1d 1.6.1, whose releases start at NGC 25.11, pinned by PRs
# 3129/3211/3922/3936/4113). Without this, setup.py compiles every architecture
# it knows about.
SDIST_CUDA_ARCH_LIST = "8.0;8.6;9.0"

# Git-sourced deps we want to REMOVE entirely from pyproject in te_mode=ngc.
# NGC preinstalls these, so stripping their dep lines + `[tool.uv.sources]` is
# the only way to stop `uv sync` from trying to clone + build them.
#
# Important: do NOT include packages that appear in `[tool.uv].no-build-isolation-package`
# unless you also want to strip them from that list. If a package is pulled in
# transitively (e.g. flash_mla) and no-build-isolation-package gets stripped,
# uv will try to build it in an isolated env without torch → build fails.
# Keep such packages OUT of this list and they'll still build correctly
# against NGC's torch via --system-site-packages.
NGC_PROVIDED_GIT_PACKAGES = (
    "transformer-engine",
    "transformer-engine-torch",
    "transformer-engine-cu12",
    "transformer-engine-cu13",
)

# The two TE distributions we install ourselves, at the version the PR pins,
# instead of inheriting NGC's. They come OUT of the `uv sync` skip list whenever
# a version could be resolved (see effective_skip_packages).
#   * transformer_engine_cu13 has manylinux wheels for all six target versions,
#     confirmed to contain sm_80 — no nvcc, no CUTLASS, no 30-minute build.
#   * transformer_engine_torch is sdist-only, but it is a CppExtension with 28
#     .cpp files and zero .cu files, so it compiles against whatever torch is
#     visible and gets the cxx11 ABI right by construction.
# `transformer-engine` (metapackage) and `-cu12` stay on the `uv sync` skip list
# unconditionally: letting uv resolve the metapackage name there would drag the
# git source the PR pins back in, and cu12 is the wrong CUDA major for a CUDA-13
# NGC container.
#
# The metapackage is nevertheless INSTALLED, by the explicit `uv pip install` in
# build_l2_install_cmds — TE's import-time sanity check requires it once a core
# package is present. "Skipped in sync" and "not installed" are different
# things; see the comment on that command for the assert it would otherwise hit.
TE_PINNED_PACKAGES = ("transformer-engine-cu13", "transformer-engine-torch")

# Optional PR → TE version override table. Written by a separate task; this file
# must keep working when it is absent, so every read of it is best-effort.
TE_MATRIX_PATH = PROJECT_ROOT / "config" / "megatron_te_matrix.toml"

# Last-resort TE version. Only reached when the PR's own pyproject AND uv.lock
# AND the matrix file all fail to answer, which happens for none of the tasks.
DEFAULT_TE_VERSION = "2.11.0"

# CPython ABI tag per NGC container tag. Needed for the external wheel file
# names (`...-cp312-cp312-linux_x86_64.whl`). NGC 25.09 ships Python 3.12 with
# site-packages under /usr/local/lib/python3.12/dist-packages.
NGC_PYTHON_TAGS = {
    "25.09": "cp312",
}
DEFAULT_PYTHON_TAG = "cp312"

# Extras that reproduce Megatron's own CI install surface. `mlm` pulls the
# megatron.legacy training stack the unit tests import; `dev` pulls pytest & co.
SYNC_EXTRAS = ["dev", "mlm"]

# test_cmd passes --timeout and --json-report; without these two plugins pytest
# aborts with "unrecognized arguments" before running a single test. They used
# to be pip-installed over the network at every container launch — they belong
# in L2, where the three label runs share one install.
PYTEST_PLUGIN_PACKAGES = ["pytest-timeout", "pytest-json-report"]

# Minimal files needed to make `uv sync` succeed against a stub package: uv
# installs the project root editable, and the root package must at least import.
# The real source never enters this context — it arrives at L3 in /workspace/code.
L2_STUB_FILES = [
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "megatron/core/__init__.py",
    "megatron/core/package_info.py",
]


# ---------------------------------------------------------------------------
# Host-side helpers (pyproject mutation, image identity, docker lookup)
# ---------------------------------------------------------------------------

def strip_git_deps_from_pyproject(pyproject_path: Path) -> None:
    """Remove git-sourced deps that NGC already provides.

    Two passes are needed because the same package appears in pyproject.toml in
    two syntactically different shapes:

      1. as a quoted requirement string inside an array
         (`[project.optional-dependencies]`, `[tool.uv].no-build-isolation-package`)
      2. as a BARE table key inside `[tool.uv.sources]`

    Both are validated against tomllib afterwards. Runs on the host so we can
    use tomllib for that validation.
    """
    try:
        import tomllib  # Python 3.11+
    except ImportError:
        tomllib = None

    original = pyproject_path.read_text()

    name_group = "|".join(re.escape(p) for p in NGC_PROVIDED_GIT_PACKAGES)
    # Pass 1 — quoted requirement strings. Matches a line like:
    #                          "transformer-engine[pytorch]>=2.0",
    # or bare:                 "flash_mla",
    # but NOT:                 "transformers>=4.0"    (different package)
    # Character after name must be `[`, version op, or closing `"`.
    line_re = re.compile(
        rf'^\s*"(?:{name_group})(?:\[|[><=!~ ]|").*$',
        re.MULTILINE,
    )
    stripped = line_re.sub("", original)

    # Pass 2 — `[tool.uv.sources]` entries. These start with a bare key, not a
    # quote, so pass 1 walks straight past:
    #     transformer-engine = { git = "https://github.com/NVIDIA/TransformerEngine.git", rev = "release_v2.11" }
    # Leaving it in was the actual bug: uv still resolved TE from the git source
    # and compiled it in-container (recursive submodules incl. CUTLASS, CMake +
    # nvcc, 6 default SM archs, ~30 min), so the prebuilt-wheel route never took
    # effect. Every task's PR carries exactly this line.
    # `-` and `_` are distinct characters in a TOML bare key, so match both
    # spellings. The trailing `\{` keeps us off `[tool.isort]`'s
    # `known_third_party = ["transformer_engine"]` and other array-valued keys.
    source_names = "|".join(
        re.escape(variant)
        for pkg in NGC_PROVIDED_GIT_PACKAGES
        for variant in (pkg, pkg.replace("-", "_"))
    )
    source_re = re.compile(
        rf'^(?:{source_names})\s*=\s*\{{.*$',
        re.MULTILINE,
    )
    stripped = source_re.sub("", stripped)

    if tomllib is not None:
        try:
            tomllib.loads(stripped)
        except Exception as e:
            raise RuntimeError(
                f"Stripped pyproject.toml no longer parses as TOML: {e}. "
                f"The regex in strip_git_deps_from_pyproject likely needs "
                f"an update for new upstream formatting."
            ) from e

    pyproject_path.write_text(stripped)


def compute_recipe_sha256(recipe_text: str) -> str:
    """Full sha256 of a generated Dockerfile.

    Stamped onto the built image as `org.infradev.recipe-sha256` so a running
    container can be traced back to the exact recipe that produced it. Mirrors
    RECIPE_LABEL on the vLLM side.
    """
    return hashlib.sha256(recipe_text.encode()).hexdigest()


def compute_venv_key(
    l1_image_id: str,
    te_version: str,
    effective_packages: list[tuple[str, str]],
    recipe_text: str,
) -> str:
    """Identity of an L2 venv on the shared volume. Returns sha256[:16].

    effective_packages: the sorted [(name, version)] pairs parsed out of uv.lock,
    minus the L1_PROVIDED_PACKAGES entries. Those 19 live in the NGC
    site-packages and are never installed into the venv, so letting their
    versions perturb the key would fragment the cache for no reason.

    `l1_image_id` must be part of the key: a venv's `pyvenv.cfg` records the
    absolute path of the base interpreter, so a venv is hard-bound to the L1
    image that created it. Reusing one across L1 images can import fine and
    still be ABI-wrong — a silent failure we must make impossible by construction.
    """
    payload = json.dumps(
        {
            "l1_image_id": l1_image_id,
            "te_version": te_version,
            # Normalize to lists: tuples round-trip through JSON as lists anyway,
            # and sorting here means callers don't have to remember to.
            "packages": [list(pkg) for pkg in sorted(effective_packages)],
            # Hash rather than embed: the recipe is multi-KB and only its
            # identity matters.
            "recipe_sha256": compute_recipe_sha256(recipe_text),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def image_exists(tag: str) -> bool:
    """Return True if a Docker image with this tag exists locally."""
    result = subprocess.run(
        ["docker", "image", "inspect", tag],
        capture_output=True,
    )
    return result.returncode == 0


# ---------------------------------------------------------------------------
# Environment identity: NGC tag, Python ABI, TE version, locked dependencies
# ---------------------------------------------------------------------------

def ngc_tag_from_image(ngc_image: str) -> str:
    """`nvcr.io/nvidia/pytorch:25.09-py3` -> `25.09`.

    The bare tag is what both the L1 image name and the external wheel URLs
    (`+cu13torch25.09cxx11abiTRUE`) are keyed on, so it has to be derived the
    same way in both places.
    """
    name, sep, tag = ngc_image.rpartition(":")
    # No colon, or the colon belongs to a registry port (`host:5000/img`).
    if not sep or "/" in tag:
        tag = "latest"
    return re.sub(r"-py3.*$", "", tag)


def resolve_python_tag(ngc_tag: str) -> str:
    """CPython ABI tag of an NGC container. Table lookup, not detection.

    Detecting it would mean running the container, and every caller needs the
    value before anything is running. Unknown tags fall back to cp312 rather
    than failing: a wrong guess surfaces immediately as a 404 on the wheel URL,
    which is a much clearer error than "unsupported NGC tag".
    """
    return NGC_PYTHON_TAGS.get(ngc_tag, DEFAULT_PYTHON_TAG)


# uv.lock emits `name` then `version` as the first two keys of every
# `[[package]]` block. The single block without a `version` is the editable root
# project (megatron-core), which this regex therefore skips for free — correct,
# since the root is installed at L3, not into the L2 venv.
_LOCK_PACKAGE_RE = re.compile(
    r'^\[\[package\]\]\s*\nname = "([^"]+)"\nversion = "([^"]+)"',
    re.MULTILINE,
)

# The TE git pin as it appears in `[tool.uv.sources]`. Only some PRs use a
# `release_vX.Y` rev; the others pin a bare commit SHA, which is why
# resolve_te_version has to fall through to uv.lock.
_TE_SOURCE_REV_RE = re.compile(
    r'^transformer[-_]engine\s*=\s*\{[^\n]*?rev\s*=\s*"release_v(\d+(?:\.\d+)*)"',
    re.MULTILINE,
)

# uv.lock records the *resolved* TE version even for SHA-pinned revs, as
# `2.12.0+5671fd36` (upstream version + short rev). Verified to reproduce the
# known PR→TE matrix for every task.
_TE_LOCK_VERSION_RE = re.compile(
    r'^\[\[package\]\]\s*\nname = "transformer-engine"\nversion = "([^"]+)"',
    re.MULTILINE,
)


def parse_locked_packages(uv_lock_text: str) -> list[tuple[str, str]]:
    """[(name, version)] for every pinned package in a uv.lock.

    Regex rather than a TOML parser because `tomllib` is 3.11+ and this file is
    expected to run on 3.10 hosts. We only need two scalar fields per block, not
    a tree.
    """
    return [(m.group(1), m.group(2)) for m in _LOCK_PACKAGE_RE.finditer(uv_lock_text)]


def has_dependency_group(pyproject_text: str, group: str) -> bool:
    """Is `group` declared under `[dependency-groups]`?

    Every `uv sync --group X` / `--only-group X` has to be gated on this: uv
    hard-errors on an unknown group. PR 1982 is the live example — it has no
    `no_pypi_wheels` group where the other 19 do — and the `build` group is
    equally optional in principle.

    Section-aware rather than a bare `^X\\s*=` line probe, so a same-named key in
    some other table (`[tool.foo] build = ...`) cannot answer for it. No tomllib:
    that is 3.11+ and this file is expected to run on 3.10 hosts.
    """
    section = None
    key_re = re.compile(r'^\s*(["\']?)([A-Za-z0-9._-]+)\1\s*=')
    for line in (pyproject_text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped.strip("[]").strip()
            continue
        if section != "dependency-groups":
            continue
        m = key_re.match(line)
        if m and m.group(2) == group:
            return True
    return False


def te_version_from_matrix(pr_number: int | None) -> tuple[str | None, str | None]:
    """Best-effort read of config/megatron_te_matrix.toml -> (pr, default).

    Hand-scanned instead of parsed for two reasons: `tomllib` is 3.11+, and the
    file is optional — it is maintained separately and may not exist yet. Any
    problem reading it yields (None, None) so the caller falls through to the
    built-in default instead of failing a build over an override table.
    """
    if not TE_MATRIX_PATH.exists():
        return None, None
    try:
        text = TE_MATRIX_PATH.read_text()
    except OSError:
        return None, None

    section = ""
    pr_version = None
    default_version = None
    entry_re = re.compile(r'^([A-Za-z0-9_.-]+)\s*=\s*"([^"]+)"$')
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section = line.strip("[]").strip()
            continue
        m = entry_re.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2)
        if section == "pr" and pr_number is not None and key == str(pr_number):
            pr_version = value
        elif section == "default" and key == "version":
            default_version = value
    return pr_version, default_version


def _normalize_te_version(raw: str) -> str:
    """`2.11` -> `2.11.0`, `2.12.0+5671fd36` -> `2.12.0`.

    PyPI has no local-version segments for transformer_engine_cu13, and the
    `release_vX.Y` tags omit the patch component, so both shapes have to be
    normalized to the three-component release the wheel is published under.
    """
    parts = raw.split("+", 1)[0].split(".")
    while len(parts) < 3:
        parts.append("0")
    return ".".join(parts[:3])


def resolve_te_version(
    pyproject_text: str, uv_lock_text: str, pr_number: int | None = None
) -> str:
    """Which transformer-engine release this PR expects. Four sources, in order.

    1. `[tool.uv.sources]`'s `rev = "release_vX.Y"` in the PR's own pyproject —
       the PR author's explicit statement of intent.
    2. uv.lock's resolved `transformer-engine` version. Needed because many PRs
       pin a bare commit SHA that carries no version at all.
    3. config/megatron_te_matrix.toml, the manual override table.
    4. DEFAULT_TE_VERSION.

    NOTE the ordering constraint at the call site: source 1 lives on exactly the
    line `strip_git_deps_from_pyproject` deletes, so the version must be
    resolved from the ORIGINAL pyproject text, before stripping.
    """
    m = _TE_SOURCE_REV_RE.search(pyproject_text or "")
    if m:
        return _normalize_te_version(m.group(1))

    m = _TE_LOCK_VERSION_RE.search(uv_lock_text or "")
    if m:
        return _normalize_te_version(m.group(1))

    pr_version, default_version = te_version_from_matrix(pr_number)
    if pr_version:
        return _normalize_te_version(pr_version)
    if default_version:
        return _normalize_te_version(default_version)
    return DEFAULT_TE_VERSION


def effective_skip_packages(
    te_mode: str,
    te_version: str | None = None,
    wheel_backed: set[str] | None = None,
) -> list[str]:
    """The `--no-install-package` list handed to `uv sync`. Three groups:

    * L1_PROVIDED_PACKAGES — reuse. NGC's builds are inherited through
      `--system-site-packages`; a PyPI copy would shadow them with the wrong
      CUDA/ABI variant.
    * STILL_OMITTED_PACKAGES — holes we accept for now.
    * EXTERNAL_WHEELS keys that resolved to a release wheel (`wheel_backed`) —
      these ARE installed, just not by `uv sync`. Letting uv resolve them means
      the PyPI sdist and an in-container nvcc build, which is the entire reason
      EXTERNAL_WHEELS exists; and the release wheel we install afterwards
      carries a `+cu13torch25.09...` local segment that uv would read as a
      version mismatch and "repair" by rebuilding the sdist.
      `--no-install-package` binds `uv sync` only, so the later
      `uv pip install <wheel-url>` is untouched by it.

    The `wheel_backed` gate is load-bearing, not defensive. Skip-without-wheel
    is the one combination that leaves a package absent from the venv entirely,
    and it is reachable in practice: causal-conv1d 1.6.1 publishes assets for
    NGC 25.11+ only, so the five tasks pinning it (3129, 3211, 3922,
    3936, 4113) have no wheel on NGC 25.09. Those fall out of this list and back
    into `uv sync`'s hands, which builds the sdist under
    `[tool.uv].no-build-isolation-package` against NGC's torch — correct by
    construction, and paid once per venv_key because the result lands on the
    shared volume.

    Passing `wheel_backed=None` keeps every EXTERNAL_WHEELS key skipped. That is
    only for callers that have already established every one of them resolved.

    Conditionally removed (te_mode=ngc with a resolved version): the two TE
    distributions we pin ourselves. `transformer-engine` (metapackage) and
    `-cu12` always stay — see TE_PINNED_PACKAGES.
    """
    externals = (
        list(EXTERNAL_WHEELS)
        if wheel_backed is None
        else [pkg for pkg in EXTERNAL_WHEELS if pkg in wheel_backed]
    )
    skip = (
        list(L1_PROVIDED_PACKAGES)
        + list(STILL_OMITTED_PACKAGES)
        + externals
    )
    if te_mode == "ngc" and te_version:
        skip = [pkg for pkg in skip if pkg not in TE_PINNED_PACKAGES]
    return skip


class ExternalWheelResolutionError(RuntimeError):
    """The mamba-ssm / causal-conv1d wheel probe could not be carried out.

    Deliberately fatal rather than a warning, because a package that `uv sync`
    is told to skip and that no later command installs is simply absent, with no
    downstream detector: the plan's smoke_checks assert torch /
    transformer_engine / megatron only, and run_check.sh happily scores the PR
    against the hole. The price is measured (321 test failures for a missing
    causal-conv1d, 24 collection errors for a missing mamba-ssm) and would be
    attributed to the AI patch. Worse, the resolution result feeds install_cmds
    feeds recipe_text feeds venv_key, so a degraded environment gets its OWN key
    and is cached on the shared volume as a permanent second variant.

    What this does NOT cover: a locked package whose (version, NGC tag) pair has
    no published asset at all. That is a permanent upstream fact rather than a
    failure — see effective_skip_packages — and is handled by falling back to an
    sdist build. This exception is for the cases where we could not find out:
    the helper is missing, cannot read the lock, or the network is down.
    """


def _wheel_probe_detail(stderr: str) -> str:
    """Last non-empty stderr line of the helper — its own error message."""
    lines = [line for line in (stderr or "").strip().splitlines() if line.strip()]
    return lines[-1] if lines else "(no stderr)"


def fetch_external_wheel_urls(
    uv_lock_path: Path, ngc_tag: str
) -> list[dict[str, str]]:
    """Resolve the mamba-ssm / causal-conv1d release wheels for this lock.

    Delegates to fetch_external_wheels.py in --dry-run mode: we only need the
    URLs here, and the download belongs in the container where /data/wheelhouse
    and the uv cache live.

    Returns one entry per EXTERNAL_WHEELS package this lock pins. `url` is the
    release asset when one exists and None when the release publishes nothing
    for this (version, NGC tag, python tag) triple — the helper is invoked with
    --allow-missing so the two are distinguishable. A None means "let `uv sync`
    build the sdist"; see effective_skip_packages.

    Every other failure raises ExternalWheelResolutionError — including the
    helper being absent, which used to warn. It cannot be a warning: the helper
    owns the uv.lock parse, so without it we cannot even tell whether this PR
    pins the two packages, and guessing "it doesn't" is exactly the silent hole.
    An empty list is a legitimate answer only when the helper ran and reported
    that the lock pins neither of them.
    """
    if not FETCH_EXTERNAL_WHEELS.exists():
        raise ExternalWheelResolutionError(
            f"{FETCH_EXTERNAL_WHEELS.name} not found at {FETCH_EXTERNAL_WHEELS}. "
            f"It is checked in next to this file; its absence is a broken "
            f"checkout, not a supported configuration."
        )

    last_rc = None
    last_stderr = ""
    for attempt in range(1, FETCH_WHEELS_ATTEMPTS + 1):
        # New tempdir per attempt: --dry-run writes nothing, but --dest is
        # required and a stale one would outlive a retry.
        with tempfile.TemporaryDirectory(prefix="infradev-megatron-wheels-") as dest:
            cmd = [
                sys.executable, str(FETCH_EXTERNAL_WHEELS),
                "--lock", str(uv_lock_path),
                "--ngc-tag", ngc_tag,
                "--dest", dest,
                "--dry-run",
                "--allow-missing",
            ]
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=300
                )
            except OSError as e:
                # Could not even spawn the interpreter. Retrying will not help.
                raise ExternalWheelResolutionError(
                    f"could not run {FETCH_EXTERNAL_WHEELS.name}: {e}"
                ) from e
            except subprocess.TimeoutExpired as e:
                # Treat as the network class: the probe is the only thing in
                # there that can block for minutes.
                rc, stdout = FETCH_WHEELS_EXIT_NETWORK, ""
                last_stderr = f"timed out after {e.timeout}s"
            else:
                rc, stdout = proc.returncode, proc.stdout
                last_stderr = (proc.stderr or "").strip()

        if rc == 0:
            wheels = []
            for line in stdout.splitlines():
                parts = line.rstrip().split("\t")
                if len(parts) != 3:
                    continue
                # "-" is --allow-missing's sentinel for "no such asset".
                url = None if parts[2] == "-" else parts[2]
                wheels.append(
                    {"name": parts[0], "version": parts[1], "url": url}
                )
            return wheels

        last_rc = rc
        if rc == FETCH_WHEELS_EXIT_NETWORK and attempt < FETCH_WHEELS_ATTEMPTS:
            print(
                f"  [external-wheels] network failure "
                f"({_wheel_probe_detail(last_stderr)}); "
                f"retrying ({attempt}/{FETCH_WHEELS_ATTEMPTS - 1})...",
                file=sys.stderr,
            )
            time.sleep(2.0 * attempt)
            continue
        break

    if last_rc == FETCH_WHEELS_EXIT_NOT_FOUND:
        # Unreachable via this caller (we always pass --allow-missing, which
        # turns the no-asset case into a "-" row and exit 0), so reaching it
        # means the helper raised ExternalWheelNotFound from somewhere that
        # ignores the flag. Kept as a distinct branch rather than folded into
        # "unexpected" so that regression is legible if it ever happens.
        hint = (
            "the helper reported a missing asset despite --allow-missing. That "
            "flag is supposed to downgrade exactly this case to an sdist build, "
            "so the two have drifted apart — check resolve_external_wheels."
        )
    elif last_rc == FETCH_WHEELS_EXIT_BAD_INPUT:
        hint = (
            f"the helper could not read {uv_lock_path}. build_env_plan only "
            f"calls it when that file exists, so this points at a truncated or "
            f"unreadable sync context."
        )
    elif last_rc == FETCH_WHEELS_EXIT_NETWORK:
        hint = (
            f"network failure after {FETCH_WHEELS_ATTEMPTS} attempts. This one "
            f"is retryable: re-run once connectivity to github.com is back."
        )
    else:
        hint = "unexpected exit code; see the helper's own output below."

    # The helper's full stderr, not just its last line: ExternalWheelNotFound is
    # multi-line and its most useful sentence ("release X publishes wheels for
    # NGC tags ...") sits above the list of URLs it tried.
    detail = last_stderr or "(no stderr)"
    raise ExternalWheelResolutionError(
        f"{FETCH_EXTERNAL_WHEELS.name} exited {last_rc} for {uv_lock_path} "
        f"(ngc_tag={ngc_tag}).\n"
        f"  {hint}\n"
        + "\n".join(f"  | {line}" for line in detail.splitlines())
    )


# ---------------------------------------------------------------------------
# L1 image recipe
# ---------------------------------------------------------------------------

def _uv_install_block() -> str:
    """The `RUN` line(s) that put `uv` on PATH inside the image.

    Priority, highest to lowest:
      1. UV_VERSION set  -> `pip install uv==<ver>` from UV_INDEX_URL (recommended)
      2. UV_INSTALLER_URL set -> run its installer script (always latest uv)
      3. both empty -> official astral.sh installer (needs astral.sh access)
    """
    if UV_VERSION:
        return (
            "RUN pip install --no-cache-dir "
            f"-i {shlex.quote(UV_INDEX_URL)} "
            f"'uv=={UV_VERSION}' && uv --version"
        )
    if UV_INSTALLER_URL:
        return f"RUN curl -LsSf {UV_INSTALLER_URL} | sh"
    return (
        "ARG UV_VERSION_DEFAULT=0.7.2\n"
        "RUN curl -LsSf https://astral.sh/uv/${UV_VERSION_DEFAULT}/install.sh | sh"
    )


def generate_l1_dockerfile(ngc_image: str) -> str:
    """Dockerfile for the L1 image: toolchain only, zero Python packages.

    Deliberately absent:
      * `uv venv` and `/opt/venv`. The directory is a symlink created at run
        time by megatron_venv.sh (`ln -sfn /data/venvs/<key>/venv /opt/venv`).
        The ENV vars below are set anyway so pytest, torchrun and `python -m`
        pick the venv up with zero downstream changes the moment it exists.
      * every `COPY`. L1 is PR-independent by construction; anything PR-specific
        forks the image per PR, which is precisely the cost this tier removes.
      * `UV_LINK_MODE`. Inside an image layer it must be `copy`, on the volume it
        must be `hardlink`, and L1 installs nothing — the only uv runs that
        matter are the run-time ones on the volume. Baking `copy` here would
        silently defeat the hardlink-from-cache populate.

    Must not be removed:
      * `ENV PIP_CONSTRAINT=""` — NGC ships a constraint file pinning its own
        torch stack; left in place it makes every later resolution unsatisfiable.
      * the UV_VERSION pin — newer uv rejects the old TOML field names that
        nemo-run still uses at the rev these PRs pin.
      * the GITHUB_MIRROR `insteadOf` rule — uv's internal git client honours
        global git config, and this is the single redirect point for the
        git-sourced deps (nemo-run, emerging_optimizers, ...).
    """
    # apt first: the mirror rule below needs `git` to already exist, and `jq`
    # is what run_check.sh uses to read the env plan inside the container.
    git_mirror_line = (
        f'RUN git config --global url."{GITHUB_MIRROR}/".insteadOf "https://github.com/"'
        if GITHUB_MIRROR
        else "# GITHUB_MIRROR not set: git clones go direct to github.com"
    )

    return f"""\
FROM {ngc_image}

ENV PIP_CONSTRAINT=""
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \\
    apt-get install -y --no-install-recommends git curl jq && \\
    rm -rf /var/lib/apt/lists/*

{git_mirror_line}

{_uv_install_block()}
ENV PATH="/root/.local/bin:${{PATH}}"

# venv activation contract: /opt/venv does NOT exist in this image. It becomes a
# symlink to the L2 venv on the shared volume at container start; until then
# these three vars simply point at nothing, which is harmless.
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${{PATH}}"
ENV UV_PROJECT_ENVIRONMENT=/opt/venv

CMD ["bash"]
"""


def ensure_l1_image(ngc_image: str, force: bool = False) -> str:
    """Build (or reuse) the L1 image. Returns its tag.

    Identity is (NGC image, L1 recipe) and nothing else — no pyproject, no
    uv.lock, no PR. Every task pins the same `.ngc_version.lts`, so one
    L1 serves the whole benchmark; per-PR dependency drift lands on a fresh L2
    venv key instead of a fresh multi-GB image.
    """
    recipe_text = generate_l1_dockerfile(ngc_image)
    recipe_sha = compute_recipe_sha256(recipe_text)
    l1_tag = f"{L1_IMAGE_PREFIX}:{ngc_tag_from_image(ngc_image)}-{recipe_sha[:12]}"

    if not force and image_exists(l1_tag):
        print(f"  [l1] cache hit: {l1_tag}")
        return l1_tag

    print(f"\n[l1] Building: {l1_tag}")
    print(f"  FROM {ngc_image}")
    subprocess.run(["docker", "pull", ngc_image], check=True)

    # Empty build context: the recipe has no COPY, so there is nothing to send
    # to the daemon and no reason to touch the PR snapshot.
    with tempfile.TemporaryDirectory(prefix="infradev-megatron-l1-") as tmp:
        l1_ctx = Path(tmp)
        dockerfile_path = l1_ctx / "Dockerfile"
        dockerfile_path.write_text(recipe_text)

        # A build container gets a fresh network namespace and none of the
        # host's environment, so on a network that reaches PyPI only through a
        # proxy every RUN that installs anything dies with "Network is
        # unreachable" -- including the uv install at step 6, before the image
        # has any Python packages at all.
        #
        # The daemon's own `proxies` setting in daemon.json does not cover this:
        # it applies to `docker run`, while the classic builder used here needs
        # the proxy passed per build.
        #
        # http_proxy and friends are PREDEFINED build args. They need no ARG in
        # the recipe and, crucially, they do not become part of the recipe text
        # -- so l1_tag, which is keyed on sha256(recipe_text), is identical on a
        # proxied host and a direct one. A host that reaches PyPI directly sets
        # none of them and passes nothing.
        proxy_args = []
        for name in ("http_proxy", "https_proxy", "no_proxy",
                     "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
            value = os.environ.get(name, "")
            if value:
                proxy_args += ["--build-arg", f"{name}={value}"]

        subprocess.run(
            [
                "docker", "build",
                "-t", l1_tag,
                "--label", f"org.infradev.recipe-sha256={recipe_sha}",
                *proxy_args,
                "-f", str(dockerfile_path),
            ]
            + [
                item
                for name in (
                    "http_proxy",
                    "https_proxy",
                    "no_proxy",
                    "HTTP_PROXY",
                    "HTTPS_PROXY",
                    "NO_PROXY",
                )
                if (value := os.environ.get(name))
                for item in ("--build-arg", f"{name}={value}")
            ]
            + ["."],
            cwd=str(l1_ctx),
            check=True,
        )

    print(f"[l1] Built: {l1_tag}")
    return l1_tag


# ---------------------------------------------------------------------------
# L2 install recipe (executed on the volume by megatron_venv.sh, not by docker)
# ---------------------------------------------------------------------------

def build_l2_install_cmds(
    has_uv_lock: bool,
    has_build_group: bool,
    skip_packages: list[str],
    sync_extras: list[str],
    sync_groups: list[str],
    te_mode: str,
    te_version: str,
    external_wheels: list[dict[str, str]],
    sdist_externals: list[dict[str, str]] | None = None,
) -> list[str]:
    """The ordered shell commands that populate one L2 venv.

    Execution contract, matching what src/common/megatron_venv.sh provides when
    it evaluates this list:

      * run in order, aborting on the first non-zero exit;
      * cwd is the mounted sync context (the plan's `project_dir`);
      * VIRTUAL_ENV and UV_PROJECT_ENVIRONMENT already point at the venv being
        populated. They must NOT be left at L1's default of /opt/venv: that
        symlink still points at the previous PR's venv (or at nothing), so a
        rebuild would write into the venv it is replacing.

    Only UV_INDEX_URL is set per command, because the mirror is policy this file
    owns rather than something the caller can be expected to know.

    Order is load-bearing: `uv sync` prunes whatever it does not know about, so
    everything installed out-of-band (external wheels, pinned TE, pytest
    plugins) has to come after it.
    """
    env = f'UV_INDEX_URL="{UV_INDEX_URL}"'
    # The root project is installed at L3 (`uv pip install --no-deps -e .` in
    # /workspace/code, re-run per label because prepare_label_code wipes the
    # tree). Baking an editable pointing at the sync context into the SHARED
    # venv would make every later PR import whichever tree created the venv.
    no_project = "--no-install-project"

    # When a locked external has no release wheel, `uv sync` compiles its CUDA
    # extension. Left alone, causal-conv1d's setup.py emits every architecture
    # it knows about — tens of minutes of nvcc for SMs no evaluation machine
    # has. Pinning the list keeps it to the three generations the benchmark
    # actually runs on (compute capability 8.0, 8.6 and 9.0) and is why this
    # fallback is a one-time cost per venv_key rather than a per-PR tax.
    sync_env = env
    if sdist_externals:
        sync_env = f'{env} TORCH_CUDA_ARCH_LIST="{SDIST_CUDA_ARCH_LIST}"'

    cmds = []
    if has_uv_lock:
        if has_build_group:
            # Build backends first, exactly as the old base image did: the
            # packages in [tool.uv].no-build-isolation-package compile against
            # whatever is already in the venv, so setuptools/pybind11 have to
            # land before them. Conditional for the same reason `--group
            # no_pypi_wheels` is: uv hard-errors on a group the PR never declared.
            cmds.append(f"{env} uv sync --only-group build {no_project}")

        parts = [sync_env, "uv sync", no_project]
        parts += [f"--extra {extra}" for extra in sync_extras]
        parts += [f"--group {group}" for group in sync_groups]
        parts += [f"--no-install-package {pkg}" for pkg in skip_packages]
        cmds.append(" ".join(parts))
    else:
        # Pre-uv.lock PRs (none of the tasks). Mirrors the pip path
        # the old base image used, stub editable and all.
        extras = ",".join(sync_extras)
        cmds.append(
            f'{env} uv pip install --no-build-isolation --editable ".[{extras}]"'
        )
        cmds.append(
            f"{env} uv pip install coverage nltk wrapt 'pytest==8.3.5' pytest-mock "
            f"pytest-cov pytest-random-order pytest-asyncio pygithub pydantic "
            f"tensorboard pyyaml"
        )

    if external_wheels:
        urls = " ".join(f'"{wheel["url"]}"' for wheel in external_wheels)
        # --no-deps: uv sync already installed these wheels' dependency closure
        # (only the packages themselves were suppressed). Resolving deps here is
        # how a PyPI torch sneaks into L2 — mamba-ssm's metadata requires torch.
        cmds.append(f"{env} uv pip install --no-deps {urls}")

    if te_mode == "ngc" and te_version:
        # --no-build-isolation is mandatory for transformer_engine_torch: it is
        # sdist-only and its setup.py imports torch to build a CppExtension, so
        # an isolated build env would download a multi-GB PyPI torch (wrong CUDA)
        # just to satisfy that import.
        # --no-deps for the same reason as above, plus it keeps the CUDA-13
        # nvidia-* wheels out of the venv; NGC already provides those libraries
        # system-wide, and duplicating them is how ABI mismatches start.
        # All THREE distributions, matching NVIDIA's own
        # `pip install transformer-engine[pytorch,core_cu13]==VERSION`.
        #
        # The `transformer-engine` metapackage is not optional despite being
        # nearly empty: transformer_engine/common/__init__.py runs
        # sanity_checks_for_pypi_installation() at import, and once a core
        # package (here _cu13) is present that check hard-asserts BOTH
        #     _is_package_installed_from_wheel("transformer_engine")
        #     version("transformer-engine") == <core version>
        # Installing only _cu13 + _torch fails the first assert with
        # "Could not find `transformer-engine` PyPI package." — observed, and
        # caught by the plan's TE smoke check.
        #
        # It carries the same transformer_engine/*.py tree as _cu13 (identical
        # sources; NVTE_BUILD_METAPACKAGE only drops ext_modules and
        # package_data), so co-installing them is the upstream-supported
        # configuration rather than a file conflict.
        #
        # It stays on the `uv sync` --no-install-package list all the same:
        # that flag binds `uv sync` only, and letting uv resolve the name there
        # would reach for the git source the PR pins. Same split as
        # causal-conv1d / mamba-ssm — suppressed in sync, installed by hand.
        cmds.append(
            f"{env} uv pip install --no-deps --no-build-isolation "
            f'"transformer-engine=={te_version}" '
            f'"transformer_engine_cu13=={te_version}" '
            f'"transformer_engine_torch=={te_version}"'
        )

    cmds.append(f"{env} uv pip install {' '.join(PYTEST_PLUGIN_PACKAGES)}")
    return cmds


def build_smoke_checks(te_mode: str, te_version: str) -> list[str]:
    """The import assertions the deleted leaf image used to bake in.

    They were `RUN python -c ...` lines in the leaf Dockerfile. Running them in
    the real eval container instead is strictly stronger: the leaf's
    `import transformer_engine` was satisfied by NGC's copy in system
    site-packages, so it passed even when the intended TE install had done
    nothing at all. Hence the version assertion — a silent pass here is exactly
    the failure mode these checks exist to catch.

    Ordering matters. `import megatron` only resolves once L3 has run (or
    PYTHONPATH=/workspace/code is populated), so it goes last and the caller
    must run this list after prepare_label_code, not immediately after venv prep.
    """
    checks = [
        'python -c "import torch; '
        "print(f'torch={torch.__version__}, cuda={torch.version.cuda}')\"",
    ]

    te_probe = "import transformer_engine.pytorch; "
    if te_mode == "ngc" and te_version:
        checks.append(
            'python -c "'
            + "import importlib.metadata as md; "
            + te_probe
            + "got = md.version('transformer_engine_cu13').split('+')[0]; "
            + "print('transformer_engine_cu13', got); "
            + "assert got == '" + te_version + "', "
            + "'TE version mismatch: got ' + got + ', want " + te_version + "'"
            + '"'
        )
    else:
        checks.append('python -c "' + te_probe + "print('transformer_engine OK')\"")

    checks.append('python -c "import megatron; print(\'megatron-core OK\')"')
    return checks


def generate_base_dockerfile(l1_image: str, install_cmds: list[str]) -> str:
    """Render the L2 install recipe as Dockerfile-shaped text.

    Demoted, deliberately: this text is never fed to `docker build` any more —
    L2 is a venv on a volume, not an image. It survives for two reasons.

      1. It is the `recipe_text` input to compute_venv_key. Folding the rendered
         commands in (rather than a hand-maintained summary) is what guarantees
         that editing the skip lists, the extras or the TE policy moves the venv
         key; the FROM line does the same for anything that moves the L1 tag,
         UV_VERSION included. Before recipe text entered the hash, such edits
         produced an identical identity and the change silently never shipped.
      2. It is a readable audit artifact; build_env_plan drops a copy next to
         the sync context as recipe.dockerfile.

    Consequence worth stating: `install_cmds` is the single source of truth. Do
    not describe the install here in prose — render it.
    """
    body = "\n".join(f"RUN {cmd}" for cmd in install_cmds)
    return f"""\
# NOT a buildable Dockerfile: rendered from the L2 install plan for hashing and
# auditing only. The real execution happens inside the eval container, against
# /data/venvs/<venv_key>/venv, driven by src/common/megatron_venv.sh.
FROM {l1_image}

WORKDIR {CONTAINER_PROJECT_DIR}

{body}
"""


# ---------------------------------------------------------------------------
# Build orchestration
# ---------------------------------------------------------------------------

def prepare_l2_sync_context(source_dir: Path, ctx_dir: Path):
    """Copy only the deps descriptors + stub package files.

    This directory is what `uv sync` runs against inside the container: the
    PR's pyproject.toml/uv.lock (after the host-side git-dep strip) plus just
    enough of megatron/core for the editable root install to succeed. The real
    source deliberately never enters it — that is L3's job, and mixing the two
    is what let a stale baked copy shadow the workspace before.
    """
    if ctx_dir.exists():
        shutil.rmtree(ctx_dir)
    ctx_dir.mkdir(parents=True)
    for rel_path in L2_STUB_FILES:
        src = source_dir / rel_path
        if not src.exists():
            continue
        dst = ctx_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def build_env_plan(
    source_dir: Path,
    ngc_image: str,
    te_mode: str = "ngc",
    pr_number: int | None = None,
    force: bool = False,
) -> dict:
    """Ensure L1 exists, then describe the L2 venv this PR needs.

    Returns the plan dict that `--emit-env-plan` serialises to stdout and
    run_check.sh mounts into the container at /opt/infradev/env_plan.json.
    megatron_venv.sh reads it and never recomputes the key itself — one owner
    for the identity function, on the host, where the inputs live.
    """
    l1_tag = ensure_l1_image(ngc_image, force=force)
    ngc_tag = ngc_tag_from_image(ngc_image)
    python_tag = resolve_python_tag(ngc_tag)

    with tempfile.TemporaryDirectory(prefix="infradev-megatron-l2-") as tmp:
        ctx = Path(tmp) / "project"
        prepare_l2_sync_context(source_dir, ctx)

        pyproject = ctx / "pyproject.toml"
        uv_lock = ctx / "uv.lock"
        pyproject_text = pyproject.read_text() if pyproject.exists() else ""
        uv_lock_text = uv_lock.read_text() if uv_lock.exists() else ""

        # Resolve TE BEFORE stripping: the `rev = "release_vX.Y"` we prefer sits
        # on exactly the `[tool.uv.sources]` line the strip deletes.
        te_version = resolve_te_version(pyproject_text, uv_lock_text, pr_number)

        if te_mode == "ngc" and pyproject.exists():
            strip_git_deps_from_pyproject(pyproject)

        has_uv_lock = uv_lock.exists()

        # Probe the STRIPPED file so the group detection matches what uv will
        # actually resolve.
        stripped_text = pyproject.read_text() if pyproject.exists() else ""
        has_no_pypi_group = has_dependency_group(stripped_text, "no_pypi_wheels")
        has_build_group = has_dependency_group(stripped_text, "build")

        sync_groups = ["no_pypi_wheels"] if has_no_pypi_group else []
        probed = (
            fetch_external_wheel_urls(uv_lock, ngc_tag) if has_uv_lock else []
        )
        external_wheels = [w for w in probed if w["url"]]
        sdist_externals = [
            {"name": w["name"], "version": w["version"]}
            for w in probed
            if not w["url"]
        ]

        # Only wheel-backed externals may be suppressed from `uv sync`; the rest
        # stay in its resolution so it builds them from sdist. See
        # effective_skip_packages — skip-without-installer is the one
        # combination that silently leaves a package out of the venv.
        skip_packages = effective_skip_packages(
            te_mode, te_version, {w["name"] for w in external_wheels}
        )

        for entry in sdist_externals:
            print(
                f"  [external-wheels] {entry['name']}=={entry['version']}: no "
                f"NGC {ngc_tag} asset; `uv sync` will build it from sdist "
                f"(minutes, once per venv_key)",
                file=sys.stderr,
            )

        # Belt and braces: after the partition above this set is empty by
        # construction. It fires only if the helper's stdout got truncated or
        # polluted — precisely the case that would otherwise slip through as a
        # silently smaller list, i.e. a package both skipped and never installed.
        locked_external = {
            name.lower().replace("_", "-")
            for name, _version in parse_locked_packages(uv_lock_text)
        } & set(EXTERNAL_WHEELS)
        accounted = {w["name"] for w in external_wheels} | {
            e["name"] for e in sdist_externals
        }
        unaccounted = sorted(locked_external - accounted)
        if unaccounted:
            raise ExternalWheelResolutionError(
                f"uv.lock pins {', '.join(unaccounted)} but the wheel probe "
                f"returned no row for them — neither a URL nor a missing-asset "
                f"marker. Its stdout was truncated or polluted; refusing to emit "
                f"a plan that cannot say how those packages get installed."
            )

        install_cmds = build_l2_install_cmds(
            has_uv_lock=has_uv_lock,
            has_build_group=has_build_group,
            skip_packages=skip_packages,
            sync_extras=SYNC_EXTRAS,
            sync_groups=sync_groups,
            te_mode=te_mode,
            te_version=te_version,
            external_wheels=external_wheels,
            sdist_externals=sdist_externals,
        )
        recipe_text = generate_base_dockerfile(l1_tag, install_cmds)

        # Subtract exactly the L1-provided set: those live in NGC's
        # site-packages and never enter the venv, so their versions must not
        # fragment the key.
        provided = set(L1_PROVIDED_PACKAGES)
        effective_packages = [
            (name, version)
            for name, version in parse_locked_packages(uv_lock_text)
            if name not in provided
        ]
        venv_key = compute_venv_key(l1_tag, te_version, effective_packages, recipe_text)

        # Publish the sync context under its key so run_check.sh can bind-mount
        # it READ-ONLY. `uv sync` does have to rewrite uv.lock (the strip above
        # left it stale), but it never writes here: megatron_venv.sh copies these
        # files onto the shared volume first and syncs the copy. Keeping the
        # mount :ro is what stops one PR's rebuild from mutating a directory that
        # another PR may be reading — the path is keyed by venv_key, which PRs
        # share.
        #
        # Re-materialised rather than reused-if-present ON PURPOSE. venv_key
        # hashes the resolved dependency set and the install recipe, NOT these
        # files' bytes, so two PRs can legitimately share a key while shipping
        # different pyproject.toml text (measured: 1913 vs 1989, 2000 vs 2690).
        # Whoever emits the plan must therefore leave ITS OWN files here.
        ctx_home = ENV_CTX_ROOT / venv_key
        project_dir = ctx_home / "project"
        ctx_home.mkdir(parents=True, exist_ok=True)
        if project_dir.exists():
            shutil.rmtree(project_dir)
        shutil.copytree(ctx, project_dir)
        (ctx_home / "recipe.dockerfile").write_text(recipe_text)

    print(f"  [l2] venv_key={venv_key} te={te_version} "
          f"packages={len(effective_packages)} wheels={len(external_wheels)} "
          f"no_pypi_wheels={'yes' if has_no_pypi_group else 'no'}")

    return {
        "schema": 1,
        "l1_image": l1_tag,
        "ngc_image": ngc_image,
        "ngc_tag": ngc_tag,
        "venv_key": venv_key,
        "te_version": te_version,
        "python_tag": python_tag,
        "external_wheels": external_wheels,
        # EXTERNAL_WHEELS packages this lock pins that have NO release asset for
        # this NGC tag, so `uv sync` builds them from sdist instead. Recorded
        # because it is the difference between "fast venv" and "venv with a
        # multi-minute nvcc build in it", and because a reader comparing
        # external_wheels against uv.lock would otherwise read the shorter list
        # as a hole. Empty for most tasks.
        "sdist_externals": sdist_externals,
        "skip_packages": skip_packages,
        "sync_extras": list(SYNC_EXTRAS),
        "sync_groups": sync_groups,
        "recipe_sha256": compute_recipe_sha256(recipe_text),
        # --- beyond the minimum contract, needed to actually execute it ---
        # In-container path where megatron_venv.sh looks for the sync context.
        # The host side of that bind mount is host_project_dir, which
        # run_check.sh passes to `--volume` with :ro. Read-only is correct and
        # deliberate: uv does re-lock (the strip left uv.lock stale), but
        # megatron_venv_stage_recipe copies these files to
        # /data/venvs/<key>/recipe first and runs `uv sync` there. Dropping the
        # :ro would let a rebuild mutate a context shared by every PR with this
        # venv_key.
        #
        # Read only on a cache MISS. On a HIT megatron_venv_prepare never touches
        # it — the venv is already built.
        "project_dir": CONTAINER_PROJECT_DIR,
        "host_project_dir": str(project_dir),
        "index_url": UV_INDEX_URL,
        "pytest_packages": list(PYTEST_PLUGIN_PACKAGES),
        "install_cmds": install_cmds,
        "install_cmds_contract": (
            "run in order, abort on first failure; cwd = project_dir; "
            "VIRTUAL_ENV and UV_PROJECT_ENVIRONMENT must already point at the "
            "venv being populated"
        ),
        # Run these AFTER the L3 editable install (import megatron needs it),
        # once per label, before pytest.
        "smoke_checks": build_smoke_checks(te_mode, te_version),
    }


def build_image(ngc_image: str, force: bool = False) -> str:
    """Everything docker still builds for a PR: the L1 image. Returns its tag.

    The per-PR leaf image is gone. Its only content over the shared base was a
    baked `uv pip install -e .`, and the evaluation never used it —
    container.sh exports PYTHONPATH=/workspace/code (hardening added once a drift
    was traced to exactly that stale baked copy), so the workspace always won.
    The leaf images were pure disk.
    """
    return ensure_l1_image(ngc_image, force=force)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build the L1 image for a Megatron-LM PR / emit its env plan",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Build image for PR #3504 (looks up SHAs from its task.toml):
  python build_megatron.py --repo NVIDIA/Megatron-LM --pr 3504

  # Build from a specific commit SHA:
  python build_megatron.py --repo NVIDIA/Megatron-LM --sha 08857d9

  # Override NGC image:
  python build_megatron.py --repo NVIDIA/Megatron-LM --pr 3504 \\
      --ngc-image nvcr.io/nvidia/pytorch:25.11-py3

  # Emit the L2 env plan against an existing snapshot (JSON on stdout only):
  python build_megatron.py --repo NVIDIA/Megatron-LM --pr 3504 \\
      --source-dir /tmp/checker/megatron/3504/base --emit-env-plan
""",
    )
    parser.add_argument("--repo", default="NVIDIA/Megatron-LM",
                        help="GitHub repo (default: NVIDIA/Megatron-LM)")
    parser.add_argument("--pr", type=int, help="PR number")
    parser.add_argument("--sha", help="Commit SHA (alternative to --pr)")
    parser.add_argument("--ngc-image",
                        help="Override NGC base image (auto-detected from repo if omitted)")
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/megatron-build"),
                        help="Working directory for code download")
    parser.add_argument("--source-dir", type=Path,
                        help="Use this already-extracted snapshot instead of downloading "
                             "one (skips GH_TOKEN and the tarball fetch entirely)")
    parser.add_argument("--force", action="store_true",
                        help="Force rebuild of the L1 image")
    parser.add_argument("--force-base", action="store_true",
                        help="Alias of --force, kept for callers that predate the "
                             "removal of the base/leaf split")
    parser.add_argument("--use-ref", action="store_true",
                        help="Build from reference (post-PR) code instead of base (pre-PR)")
    parser.add_argument("--te-mode", choices=["ngc", "git"], default="ngc",
                        help="ngc (default): install the PR's pinned transformer-engine "
                             "from prebuilt wheels on top of NGC's CUDA stack. "
                             "git: build TE from the rev pinned in pyproject.toml (slow, "
                             "~30min, matches NVIDIA CI bit-for-bit).")
    parser.add_argument("--quiet", action="store_true",
                        help="Route all progress output to stderr and print only the L1 "
                             "image tag to stdout. Use when invoked from build_image.sh.")
    parser.add_argument("--emit-env-plan", action="store_true",
                        help="Print the L2 environment plan (JSON) to stdout and nothing "
                             "else. Builds/reuses L1 as a side effect.")
    args = parser.parse_args()

    if not args.pr and not args.sha and not args.source_dir:
        parser.error("Either --pr, --sha or --source-dir is required")

    # Two different stdout contracts, one fd. Keep them apart explicitly rather
    # than letting a caller get a tag where it expected JSON.
    if args.quiet and args.emit_env_plan:
        parser.error(
            "--quiet and --emit-env-plan are mutually exclusive: --quiet's stdout "
            "is a bare image tag (build_image.sh depends on that), "
            "--emit-env-plan's is a JSON document"
        )

    # In --quiet / --emit-env-plan mode, route ALL stdout (Python + subprocesses)
    # to stderr so the ONLY thing on the original stdout is the final payload
    # (build_image.sh contract: stdout=tag; run_check.sh contract: stdout=JSON).
    # Subprocess fd inheritance is at the OS level — Python's sys.stdout
    # reassignment alone is NOT enough, because `subprocess.run(["docker", ...])`
    # writes to OS fd 1 and bypasses Python's file objects. We snapshot fd 1
    # first (so we can write the payload at the end), then dup2(2,1) to make
    # subsequent fd 1 writes (from subprocesses) go to stderr instead.
    _saved_stdout_fd = None
    if args.quiet or args.emit_env_plan:
        _saved_stdout_fd = os.dup(1)
        sys.stdout.flush()
        os.dup2(2, 1)
        sys.stdout = sys.stderr

    # --- Resolve code snapshot ---
    target_sha = args.sha
    if args.source_dir:
        # run_check.sh already has the base snapshot on disk; re-downloading it
        # per eval costs a 100 MB tarball for a directory we are holding.
        code_dir = args.source_dir
        if not code_dir.is_dir():
            parser.error(f"--source-dir does not exist: {code_dir}")
        print(f"=== Using snapshot {code_dir} ===\n")
    else:
        token = get_gh_token()
        if args.pr:
            print(f"=== Building image for {args.repo} PR #{args.pr} ===\n")
            try:
                base_sha, head_sha = find_pr_shas_from_task(args.repo, args.pr)
                print(f"  SHAs from task.toml: base={base_sha[:12]}, head={head_sha[:12]}")
            except FileNotFoundError:
                print("  no task.toml for this PR, querying GitHub API...")
                base_sha, head_sha = find_pr_shas_from_api(args.repo, args.pr, token)
                print(f"  SHAs from API: base={base_sha[:12]}, head={head_sha[:12]}")
            target_sha = head_sha if args.use_ref else base_sha
        else:
            print(f"=== Building image for {args.repo}@{target_sha[:12]} ===\n")

        repo_name = args.repo.split("/")[-1]
        code_dir = args.workdir / repo_name / target_sha[:12]

        if code_dir.exists():
            print(f"  Code already downloaded: {code_dir}")
        else:
            print(f"  Downloading code for {target_sha[:12]}...")
            tarball_data = download_tarball_gh(args.repo, target_sha, token)
            extract_tarball(tarball_data, code_dir)

    # --- Resolve NGC base image ---
    if args.ngc_image:
        ngc_image = args.ngc_image
        print(f"  NGC image (override): {ngc_image}")
    else:
        ngc_image = read_ngc_version_from_repo(code_dir)

    force = args.force or args.force_base

    # --- Env plan mode: L1 + the L2 description, JSON on the saved fd ---
    if args.emit_env_plan:
        plan = build_env_plan(
            source_dir=code_dir,
            ngc_image=ngc_image,
            te_mode=args.te_mode,
            pr_number=args.pr,
            force=force,
        )
        sys.stdout.flush()
        os.write(_saved_stdout_fd, (json.dumps(plan, indent=2) + "\n").encode())
        os.close(_saved_stdout_fd)
        return

    # --- Build ---
    l1_tag = build_image(ngc_image=ngc_image, force=force)

    # --- Summary ---
    if args.quiet:
        # Emit ONLY the L1 tag on the *original* stdout (saved fd) — this is the
        # contract build_image.sh relies on. Use os.write because fd 1 has been
        # remapped to stderr; the saved fd is the only handle still pointing to
        # the launcher's $(...) capture pipe.
        sys.stdout.flush()
        os.write(_saved_stdout_fd, f"{l1_tag}\n".encode())
        os.close(_saved_stdout_fd)
    else:
        print(f"\n{'=' * 60}")
        print(f"  L1 image:    {l1_tag}")
        print(f"  NGC base:    {ngc_image}")
        print(f"  TE mode:     {args.te_mode}")
        print(f"  Repo:        {args.repo}")
        if args.pr:
            print(f"  PR:          #{args.pr}")
        if target_sha:
            print(f"  SHA:         {target_sha}")
        print(f"  Code:        {code_dir}")
        print(f"{'=' * 60}")
        if args.pr:
            selector = f"--pr {args.pr}"
        elif target_sha:
            selector = f"--sha {target_sha}"
        else:
            selector = f"--source-dir {code_dir}"
        print("\nThe L1 image installs no Python packages: the venv is built on the")
        print("shared volume at run time. To see what would be installed:")
        print(f"  python {Path(__file__).name} --repo {args.repo} {selector} "
              f"--emit-env-plan")


if __name__ == "__main__":
    try:
        main()
    except ExternalWheelResolutionError as exc:
        # A traceback here would bury the one line the operator needs, and this
        # failure is a fact about the PR's pins / the network, not a bug in this
        # script. Exit non-zero with nothing on the saved stdout fd, so
        # run_check.sh's `> env_plan.json.tmp` capture stays empty and its own
        # "refusing to launch a container with no L2 venv" guard fires.
        print(f"\nError: external wheel resolution failed: {exc}", file=sys.stderr)
        sys.exit(1)
