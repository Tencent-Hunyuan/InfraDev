#!/usr/bin/env python3
"""Fetch mamba-ssm / causal-conv1d wheels from their GitHub Releases pages.

Why this exists
---------------
Both packages ship **sdist only** on PyPI for every version the Megatron-LM
tasks lock to. Installing them from PyPI therefore means nvcc-compiling
CUDA kernels inside the container (tens of minutes, needs the full toolchain).
Skipping them instead — which the old `CUDA_COMPILE_SKIP_PACKAGES` list did —
leaves holes that the test suite walks straight into: measured 321 failures
attributable to a missing causal-conv1d and 24 errors to a missing mamba-ssm.

Upstream does publish prebuilt wheels, just not to PyPI: each GitHub release
carries a matrix of `+cu13torch<NGC>cxx11abiTRUE` wheels built against a
specific **NGC PyTorch container**. Those are exactly the ABI we need, so we
download them straight from the release assets and hand the local paths to
`uv pip install`.

Two naming facts that are easy to get wrong (both verified against live URLs):

  * The `torch25.09` component is the **NGC container tag**, not an upstream
    torch version. It comes from `docker/.ngc_version.*`, i.e. the same string
    that feeds `--ngc-tag`.
  * The `+` is a literal character in the URL path. GitHub allows `+` in asset
    names and does *not* want it percent-encoded, so never run these URLs
    through `quote()`.

Release tag prefixes are inconsistent across (and historically within) these
two repos, so we probe both `v<version>` and `<version>`. As of this writing
all five resolvable targets use the `v` prefix, but the bare form costs one
extra HEAD and protects against a future release that drops it.

Coverage is **not** guaranteed for every (version, NGC tag) pair — upstream
only builds wheels for the NGC tags that were current when the release was
cut. Concretely, causal-conv1d 1.6.1 starts at `torch25.11`; it has no 25.09
wheel at all. That is precisely why a miss here raises instead of silently
degrading to "package absent": a silent skip is what produced the 321/24
failure counts in the first place.

Usage
-----
    python3 src/build/fetch_external_wheels.py \\
        --lock /path/to/uv.lock --ngc-tag 25.09 --dest /data/wheelhouse

    # Resolve + HTTP HEAD only, download nothing:
    python3 src/build/fetch_external_wheels.py \\
        --lock /path/to/uv.lock --ngc-tag 25.09 --dest /data/wheelhouse --dry-run

stdout is machine-readable: one `<name>\\t<version>\\t<local-path-or-url>` line
per package. All progress/diagnostic chatter goes to stderr so callers can do
`$(fetch_external_wheels.py ...)` without filtering.

Compatibility
-------------
This module must stay importable on **Python 3.9**: it is called from build
hosts that predate the 3.10+ syntax `build_megatron.py` already uses. That
means no `X | Y` annotations and no `tomllib` — uv.lock is parsed with `re`
(we only need two `name`/`version` pairs, not a real TOML tree).
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from http.client import HTTPException
from typing import Dict, List, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

# Packages with no usable PyPI wheel but an NGC-matched wheel on GitHub
# Releases. Mirrors `EXTERNAL_WHEELS` in build_megatron.py — keep the two in
# sync if either grows an entry.
#
# Deliberately NOT here: nv-grouped-gemm, flash-mla, flashinfer-python. None of
# them publishes NGC-matched release wheels, and none has an attributed test
# failure today, so they stay in the "still omitted" bucket.
EXTERNAL_WHEELS = {
    "causal-conv1d": {"repo": "Dao-AILab/causal-conv1d", "dist": "causal_conv1d"},
    "mamba-ssm": {"repo": "state-spaces/mamba", "dist": "mamba_ssm"},
}

# NGC 25.09 ships CPython 3.12; the asset matrix keys off that. Overridable via
# --python-tag for the day we move to an NGC image with a different interpreter.
DEFAULT_PYTHON_TAG = "cp312"

# The benchmark only ever runs on x86_64 hosts. Upstream also publishes
# linux_aarch64 assets, so this is a constant rather than an assumption baked
# into the template.
WHEEL_PLATFORM = "linux_x86_64"

WHEEL_FILENAME_TEMPLATE = (
    "{dist}-{version}+cu13torch{ngc_tag}cxx11abiTRUE"
    "-{python_tag}-{python_tag}-{platform}.whl"
)

GITHUB_HOST = "https://github.com"
WHEEL_URL_TEMPLATE = GITHUB_HOST + "/{repo}/releases/download/{tag}/{filename}"

# Optional release-asset proxies. Deliberately NOT build_megatron.py's
# GITHUB_MIRROR: these are two different channels with two different URL
# grammars, and a host that serves one may refuse the other.
#
#   git clone      GITHUB_MIRROR + `git config --global insteadOf`
#                  host swap:  https://github.com/X  ->  https://<mirror>/X
#
#   release asset  this list, applied by hand
#                  prefix:     https://github.com/X  ->  https://<proxy>/https://github.com/X
#
# insteadOf rewrites git protocol operations only; a release asset is a plain
# HTTPS GET that git never sees, so a slow link to github.com needs this
# explicit rewrite for the ~205 MiB mamba-ssm wheel. The first proxy that
# answers wins, and github.com remains the authoritative fallback.
#
# A comma-separated list; empty (the default) always goes direct.
GITHUB_RELEASE_PROXIES = [
    p.strip().rstrip("/")
    for p in os.environ.get("GITHUB_RELEASE_PROXIES", "").split(",")
    if p.strip()
]

# Order matters: the first prefix that yields a live URL wins.
TAG_PREFIXES = ("v", "")

HTTP_TIMEOUT = 30
DOWNLOAD_TIMEOUT = 600
USER_AGENT = "infradev/1.0"


class ExternalWheelNotFound(RuntimeError):
    """No release asset matches (package, version, ngc_tag).

    Raised — never swallowed — because the whole point of this module is to
    stop shipping environments with silently missing CUDA extensions.
    """


# ---------------------------------------------------------------------------
# uv.lock parsing
# ---------------------------------------------------------------------------

def canonical_name(name):
    # type: (str) -> str
    """PEP 503 normalization, so `mamba_ssm` and `mamba-ssm` compare equal."""
    return re.sub(r"[-_.]+", "-", name).strip().lower()


_NAME_RE = re.compile(r'^name\s*=\s*"([^"]+)"\s*$')
_VERSION_RE = re.compile(r'^version\s*=\s*"([^"]+)"\s*$')


def parse_locked_versions(lock_text, names=None):
    # type: (str, Optional[Sequence[str]]) -> Dict[str, str]
    """Extract `{canonical_name: version}` from a uv.lock body.

    Hand-rolled instead of tomllib because this file has to import on 3.9 (see
    module docstring). The parse is a deliberate under-approximation of TOML:
    we only track whether we are inside a top-level `[[package]]` table and
    pick up its `name` / `version` keys.

    The anchoring is load-bearing. uv.lock mentions these packages in three
    other places — `[package.metadata].requires-dist`, the `dependencies` array
    of every dependent, and the `[manifest].overrides` table — all of which
    write `{ name = "mamba-ssm", ... }` as *indented* inline tables. Requiring
    the key at column 0, plus resetting state on every `[`-prefixed header,
    keeps those from being mistaken for a package declaration (and, worse, from
    pairing a name with the neighbouring package's version).
    """
    wanted = None
    if names is not None:
        wanted = set(canonical_name(n) for n in names)

    found = {}  # type: Dict[str, str]
    in_package = False
    current_name = None  # type: Optional[str]

    for line in lock_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and not stripped.startswith("[["):
            # Sub-table such as [package.metadata] / [package.optional-dependencies]
            # ends the part of the block where bare `name =` / `version =` live.
            in_package = False
            current_name = None
            continue
        if stripped == "[[package]]":
            in_package = True
            current_name = None
            continue
        if stripped.startswith("[["):
            in_package = False
            current_name = None
            continue
        if not in_package:
            continue

        match = _NAME_RE.match(line)
        if match:
            current_name = canonical_name(match.group(1))
            continue
        match = _VERSION_RE.match(line)
        if match and current_name:
            if wanted is None or current_name in wanted:
                found[current_name] = match.group(1)
            current_name = None

    return found


def normalize_ngc_tag(value):
    # type: (str) -> str
    """Accept `25.09`, `nvcr.io/nvidia/pytorch:25.09-py3`, or `25.09-py3`.

    Callers hold the full image string (that is what `.ngc_version.*` contains)
    and it is an easy slip to forward it verbatim. Normalizing here beats
    debugging a 404 on a URL containing `torchnvcr.io/nvidia/pytorch:25.09-py3`.
    """
    tag = value.strip()
    if ":" in tag:
        tag = tag.rsplit(":", 1)[1]
    if tag.endswith("-py3"):
        tag = tag[: -len("-py3")]
    return tag


# ---------------------------------------------------------------------------
# URL construction and probing
# ---------------------------------------------------------------------------

def wheel_filename(name, version, ngc_tag, python_tag=DEFAULT_PYTHON_TAG,
                   platform=WHEEL_PLATFORM):
    # type: (str, str, str, str, str) -> str
    """Asset filename. Identical across tag prefixes — only the tag differs.

    Normalizes `ngc_tag` here rather than trusting callers: this is the single
    funnel every URL passes through, and normalize_ngc_tag is idempotent.
    """
    entry = EXTERNAL_WHEELS[canonical_name(name)]
    return WHEEL_FILENAME_TEMPLATE.format(
        dist=entry["dist"], version=version, ngc_tag=normalize_ngc_tag(ngc_tag),
        python_tag=python_tag, platform=platform,
    )


def candidate_urls(name, version, ngc_tag, python_tag=DEFAULT_PYTHON_TAG,
                   platform=WHEEL_PLATFORM):
    # type: (str, str, str, str, str) -> List[str]
    """All plausible asset URLs for one package, most likely first.

    Two axes: the tag prefix (upstream is inconsistent about the leading "v")
    and the host. Mirror before direct within each prefix, so the common case
    costs a single probe while a mirror outage still falls through to
    github.com instead of failing the build.
    """
    entry = EXTERNAL_WHEELS[canonical_name(name)]
    filename = wheel_filename(
        name, version, ngc_tag, python_tag=python_tag, platform=platform
    )
    direct = [
        WHEEL_URL_TEMPLATE.format(
            repo=entry["repo"],
            tag="{0}{1}".format(prefix, version),
            filename=filename,
        )
        for prefix in TAG_PREFIXES
    ]
    # Proxies first, ACROSS both tag prefixes, then github.com. Grouping this
    # way (rather than interleaving per prefix) lets resolve_wheel_url finish
    # without touching github.com at all when the proxies agree the asset is
    # absent — worth ~4 minutes of timeouts per package on a host where
    # github.com is unreachable.
    urls = []
    for url in direct:
        urls.extend(proxied_urls(url))
    urls.extend(direct)
    return urls


def proxied_urls(url):
    # type: (str) -> List[str]
    """Every proxy rewrite of a github.com URL, in preference order.

    Prefix grammar, not a host swap: the proxy keeps the full original URL as
    its path. Empty list when no proxy is configured or the URL is not a
    github.com one.
    """
    if not url.startswith(GITHUB_HOST + "/"):
        return []
    return ["{0}/{1}".format(proxy, url) for proxy in GITHUB_RELEASE_PROXIES]


def is_proxied(url):
    # type: (str) -> bool
    """True for URLs served through a proxy rather than github.com itself."""
    return any(url.startswith(proxy + "/") for proxy in GITHUB_RELEASE_PROXIES)


class _NoRedirect(HTTPRedirectHandler):
    """Turn GitHub's 302-to-CDN into an HTTPError instead of following it.

    urllib does not preserve the HEAD method across a redirect — it reissues
    the request as GET — so a naive "HEAD with redirects" existence probe would
    start pulling a 100+ MB wheel body just to learn the asset exists. github.com
    answers 302 for a live asset and 404 for a missing one, which is all the
    signal we need, so we stop at the first hop.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_probe_opener = build_opener(_NoRedirect)

# HEAD first because it is the cheapest correct probe, GET as the fallback.
# Observed in the wild: some networks/middleboxes drop the HEAD outright and
# urllib surfaces `RemoteDisconnected` before any status line arrives, while
# the identical GET returns a clean 302. Since we never follow the redirect,
# the GET fallback transfers no more bytes than the HEAD would have.
_PROBE_METHODS = ("HEAD", "GET")


def probe_url(url, timeout=HTTP_TIMEOUT, attempts=2):
    # type: (str, int, int) -> Optional[bool]
    """Tri-state existence probe. True = present, False = definitive 404,
    None = could not tell (timeout, 403, 5xx, DNS failure, ...).

    The third state is the whole point. "The network is down" and "upstream
    never built this wheel" demand opposite reactions from the operator —
    retry versus change the pinned version — and a boolean forces the caller
    to guess. It matters most for proxies, which answer 403 to an unrecognised
    User-Agent and rate-limit under load without either meaning anything about
    the asset.

    Callers escalate: any True wins; failing that, any definitive False from a
    reachable host proves absence; only if every candidate returned None is it
    actually a network failure.
    """
    last_error = None
    for method in _PROBE_METHODS:
        for attempt in range(attempts):
            req = Request(url, method=method, headers={
                "User-Agent": USER_AGENT,
                "Accept": "*/*",
            })
            try:
                with _probe_opener.open(req, timeout=timeout) as resp:
                    status = resp.getcode()
            except HTTPError as exc:
                status = exc.code
            # OSError is load-bearing here, not defensive padding. A socket
            # read timeout surfaces as TimeoutError, which is an OSError sibling
            # of URLError rather than a subclass. Without OSError in this tuple
            # a slow release mirror escapes the tri-state probe entirely,
            # bypasses --allow-missing, and aborts env-plan generation instead
            # of being reported as an indeterminate network result.
            except (URLError, HTTPException, OSError) as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    time.sleep(1.0 * (attempt + 1))
                continue
            if status == 404:
                return False
            if 200 <= status < 400:
                # 302 == GitHub redirecting to the release CDN, i.e. present.
                # A proxy answers 200/206 instead; both mean present.
                return True
            # 403 (proxy rejecting the UA), 429, 5xx: says nothing about the
            # asset, so do not let it masquerade as absence.
            _note_probe_failure(url, "HTTP {0}".format(status))
            return None
    _note_probe_failure(url, str(last_error))
    return None


def _note_probe_failure(url, reason):
    # type: (str, str) -> None
    """Say which candidate was skipped and why.

    On stderr, always: when the eventual answer is ExternalWheelNotFound, the
    operator needs to distinguish "every proxy was down" from "the asset really
    is missing", and that distinction only exists in these lines.
    """
    host = url.split("/")[2] if "//" in url else url
    print("[external-wheels] skip {0}: {1}".format(host, reason), file=sys.stderr)


def _available_ngc_tags(repo, version, attempts=3):
    # type: (str, str, int) -> List[str]
    """Best-effort list of NGC tags this release *does* have wheels for.

    Only used to enrich the failure message — telling the operator that
    causal-conv1d 1.6.1 starts at torch25.11 saves exactly the round of manual
    asset-list poking that discovering it cost the first time.

    Everything here is swallowed on failure (rate limit, no token, offline) and
    degrades to an empty list: an unavailable *hint* must never replace the
    real ExternalWheelNotFound. The retries exist because the API read is one
    shot over a possibly flaky link and a truncated body would silently cost
    us the hint.
    """
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    token = os.environ.get("GH_TOKEN", "")
    if token:
        headers["Authorization"] = "token {0}".format(token)

    for prefix in TAG_PREFIXES:
        api = "https://api.github.com/repos/{0}/releases/tags/{1}{2}".format(
            repo, prefix, version
        )
        for attempt in range(attempts):
            try:
                req = Request(api, headers=headers)
                with urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            except Exception:
                time.sleep(0.5 * (attempt + 1))
                continue
            names = [a.get("name", "") for a in payload.get("assets", [])]
            tags = sorted(set(
                re.findall(r"cu\d+torch([0-9.]+)cxx11abi", " ".join(names))
            ))
            if tags:
                return tags
            break  # release exists but ships no NGC wheels; try the other prefix
    return []


def resolve_wheel_url(name, version, ngc_tag, python_tag=DEFAULT_PYTHON_TAG,
                      verify=True):
    # type: (str, str, str, str, bool) -> str
    """Return the first candidate URL that exists (or the first, unverified).

    `verify=False` skips the HEAD round-trips; it is for callers that only need
    a deterministic URL for hashing into the env plan and will discover a 404
    at install time anyway.
    """
    ngc_tag = normalize_ngc_tag(ngc_tag)
    urls = candidate_urls(name, version, ngc_tag, python_tag=python_tag)
    if not verify:
        return urls[0]

    # Escalation over the whole candidate list, not per-URL. Rationale: on a
    # host that cannot reach github.com at all, a per-URL "unreachable => raise"
    # turns the five PRs pinning causal-conv1d 1.6.1 (genuinely absent for NGC
    # 25.09) into a hard build failure, when the proxies already answered a
    # clean 404 and the correct action is the sdist fallback.
    saw_definitive_absence = False
    proxy_verdicts = []
    for url in urls:
        proxied = is_proxied(url)
        if not proxied and proxy_verdicts and all(v is False for v in proxy_verdicts):
            # Every reachable proxy answered a clean 404 for every tag prefix.
            # They are serving github.com's own 404, so asking github.com again
            # can only confirm it — and on a host that cannot reach github.com
            # that confirmation costs minutes of timeouts and then throws away
            # the answer we already have. A wrong call here degrades to an sdist
            # build, never to a missing package.
            break
        state = probe_url(url)
        if state is True:
            return url
        if state is False:
            saw_definitive_absence = True
        if proxied:
            proxy_verdicts.append(state)

    if not saw_definitive_absence:
        # Nothing answered at all — proxies down AND github.com unreachable.
        # Emphatically not ExternalWheelNotFound: telling the operator to go
        # change a pinned version because their network is down is the single
        # most expensive wrong answer this module can give.
        raise URLError(
            "could not probe any candidate for {0}=={1} (NGC {2}/{3}); every "
            "proxy and github.com itself failed. See the skip lines above. "
            "This is a connectivity failure, not a missing wheel — retry, or "
            "set GITHUB_RELEASE_PROXIES to a reachable mirror.".format(
                name, version, ngc_tag, python_tag
            )
        )

    entry = EXTERNAL_WHEELS[canonical_name(name)]
    hint = ""
    tags = _available_ngc_tags(entry["repo"], version)
    if tags:
        hint = (
            " Release {0} publishes wheels for NGC tags {1} — {2} is not among "
            "them, so either pin a different {3} version or move the benchmark "
            "to a covered NGC image."
        ).format(version, ", ".join(tags), ngc_tag, name)
    raise ExternalWheelNotFound(
        "No GitHub release wheel for {name}=={version} on NGC {ngc}/{py}.{hint}\n"
        "Tried:\n  {urls}".format(
            name=name, version=version, ngc=ngc_tag, py=python_tag,
            hint=hint, urls="\n  ".join(urls),
        )
    )


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_wheel(url, dest_dir, attempts=3):
    # type: (str, str, int) -> str
    """Download `url` into `dest_dir`, idempotently. Returns the local path.

    Two pieces of paranoia, both earned by the size of these files (the
    causal-conv1d wheel is ~205 MiB) and by where they land:

      * Stream to `<name>.part` and `os.replace` only after the body is fully
        read. The wheelhouse lives on the shared /data volume, so a build
        killed mid-transfer would otherwise leave a truncated file that every
        later run treats as a cache hit — surfacing much later as a zip error
        during `uv pip install`, nowhere near the real cause.
      * Compare the byte count against Content-Length. A connection dropped
        cleanly mid-body does not always raise, and a wheel that is 90% there
        is worse than one that is absent.
    """
    filename = url.rsplit("/", 1)[1]
    final_path = os.path.join(dest_dir, filename)
    if os.path.exists(final_path) and os.path.getsize(final_path) > 0:
        print("  [cached] {0}".format(filename), file=sys.stderr)
        return final_path

    if not os.path.isdir(dest_dir):
        os.makedirs(dest_dir)

    tmp_path = final_path + ".part"
    last_error = None
    for attempt in range(attempts):
        print("  [get] {0}".format(url), file=sys.stderr)
        try:
            req = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(req, timeout=DOWNLOAD_TIMEOUT) as resp:
                expected = resp.headers.get("Content-Length")
                with open(tmp_path, "wb") as fh:
                    shutil.copyfileobj(resp, fh, 1024 * 256)
            got = os.path.getsize(tmp_path)
            if expected is not None and got != int(expected):
                raise HTTPException(
                    "truncated download: got {0} of {1} bytes".format(got, expected)
                )
        except (URLError, HTTPException, OSError) as exc:
            last_error = exc
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            print("  [retry {0}/{1}] {2}".format(attempt + 1, attempts, exc),
                  file=sys.stderr)
            if attempt + 1 < attempts:
                time.sleep(2.0 * (attempt + 1))
            continue
        os.replace(tmp_path, final_path)
        print(
            "  [ok] {0} ({1:.1f} MiB)".format(
                filename, os.path.getsize(final_path) / (1024.0 * 1024.0)
            ),
            file=sys.stderr,
        )
        return final_path

    raise URLError("failed to download {0} after {1} attempts: {2}".format(
        url, attempts, last_error))


# ---------------------------------------------------------------------------
# High-level API (also the integration point for build_megatron.py)
# ---------------------------------------------------------------------------

def resolve_external_wheels(lock_path, ngc_tag, python_tag=DEFAULT_PYTHON_TAG,
                            verify=True, allow_missing=False):
    # type: (str, str, str, bool, bool) -> List[Dict[str, str]]
    """Build the `external_wheels` array of the env plan.

    Returns `[{"name": ..., "version": ..., "url": ...}, ...]`, sorted by name.
    The sort is not cosmetic: this list is hashed into `venv_key`, and dict
    iteration order from the lock file would otherwise make the key depend on
    where uv happened to write the packages.

    Packages absent from uv.lock are simply not returned — a PR that does not
    depend on mamba-ssm should not drag it in.

    A package that *is* locked but has no matching release wheel raises
    ExternalWheelNotFound, unless `allow_missing` is set, in which case it comes
    back with `url=None`. That is not a softened error: "this (version, NGC tag)
    pair has no published asset" is a real, permanent property of the upstream
    release — causal-conv1d 1.6.1 publishes for NGC 25.11+ only, so the five
    tasks that pin it can never be served from a wheel on NGC 25.09.
    The caller's answer is to drop it from `uv sync`'s --no-install-package list
    and let uv build the sdist against NGC's torch, which the L2 volume then
    caches for good. Distinguishing this from a network failure is the whole
    point of the flag: only one of the two is worth retrying.
    """
    with open(lock_path, "r", encoding="utf-8") as fh:
        lock_text = fh.read()

    versions = parse_locked_versions(lock_text, EXTERNAL_WHEELS.keys())
    resolved = []
    for name in sorted(versions):
        version = versions[name]
        try:
            url = resolve_wheel_url(
                name, version, ngc_tag, python_tag=python_tag, verify=verify
            )
        except ExternalWheelNotFound:
            if not allow_missing:
                raise
            url = None
        resolved.append({"name": name, "version": version, "url": url})
    return resolved


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    # type: (Optional[Sequence[str]]) -> int
    parser = argparse.ArgumentParser(
        description="Fetch NGC-matched mamba-ssm / causal-conv1d wheels from "
                    "GitHub Releases (they are sdist-only on PyPI).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Populate the shared wheelhouse for NGC 25.09:
  python3 src/build/fetch_external_wheels.py \\
      --lock /tmp/megatron-build/Megatron-LM/abc123/uv.lock \\
      --ngc-tag 25.09 --dest /data/wheelhouse

  # Just resolve + HEAD-check the URLs:
  python3 src/build/fetch_external_wheels.py \\
      --lock ./uv.lock --ngc-tag nvcr.io/nvidia/pytorch:25.09-py3 \\
      --dest /data/wheelhouse --dry-run
""",
    )
    parser.add_argument("--lock", required=True,
                        help="Path to the PR snapshot's uv.lock")
    parser.add_argument("--ngc-tag", required=True,
                        help="NGC container tag, e.g. 25.09 (a full "
                             "nvcr.io/...:25.09-py3 image string is accepted too)")
    parser.add_argument("--dest", required=True,
                        help="Wheelhouse directory to download into")
    parser.add_argument("--python-tag", default=DEFAULT_PYTHON_TAG,
                        help="CPython ABI tag of the NGC image (default: %(default)s)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Resolve + HTTP HEAD only; download nothing and "
                             "print the remote URL instead of a local path")
    parser.add_argument("--allow-missing", action="store_true",
                        help="A locked package with no matching release asset "
                             "is reported as a '-' in the location column and "
                             "exits 0, instead of exiting 1. The caller is then "
                             "expected to let `uv sync` build it from sdist. "
                             "Network failures still exit 3 either way.")
    args = parser.parse_args(argv)

    if not os.path.exists(args.lock):
        print("error: uv.lock not found: {0}".format(args.lock), file=sys.stderr)
        return 2

    ngc_tag = normalize_ngc_tag(args.ngc_tag)
    print("[external-wheels] lock={0} ngc={1} py={2}".format(
        args.lock, ngc_tag, args.python_tag), file=sys.stderr)

    try:
        wheels = resolve_external_wheels(
            args.lock, ngc_tag, python_tag=args.python_tag, verify=True,
            allow_missing=args.allow_missing,
        )
    except ExternalWheelNotFound as exc:
        print("error: {0}".format(exc), file=sys.stderr)
        return 1
    except (URLError, HTTPException, OSError) as exc:
        # Distinct exit code: the operator should retry, not go hunting for a
        # different package version.
        print("error: network failure while probing release assets: {0}".format(exc),
              file=sys.stderr)
        return 3

    if not wheels:
        print("[external-wheels] none locked; nothing to do", file=sys.stderr)
        return 0

    for wheel in wheels:
        if wheel["url"] is None:
            # --allow-missing only. Announce it loudly on stderr: the caller
            # turns this into an in-container nvcc build, which is minutes of
            # wall clock the operator should be able to attribute.
            print(
                "[external-wheels] {0}=={1}: no asset for NGC {2}/{3}; caller "
                "must fall back to building the sdist".format(
                    wheel["name"], wheel["version"], ngc_tag, args.python_tag),
                file=sys.stderr,
            )
            print("{0}\t{1}\t-".format(wheel["name"], wheel["version"]))
            continue
        if args.dry_run:
            location = wheel["url"]
        else:
            try:
                location = download_wheel(wheel["url"], args.dest)
            except (URLError, HTTPException, OSError) as exc:
                print("error: download failed for {0}: {1}".format(wheel["url"], exc),
                      file=sys.stderr)
                return 3
        # stdout stays strictly machine-readable — see module docstring.
        print("{0}\t{1}\t{2}".format(wheel["name"], wheel["version"], location))

    return 0


if __name__ == "__main__":
    sys.exit(main())
