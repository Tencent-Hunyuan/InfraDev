#!/usr/bin/env python3
"""Bucket sharding helpers for per-test-bucket pytest runs.

Mirrors NVIDIA Megatron-LM's official CI bucket layout
(tests/test_utils/recipes/h100/unit-tests.yaml) and the parent-child
de-duplication logic of tests/unit_tests/find_test_cases.py.

Two CLI subcommands consumed by run_check.sh:

  list                  Print buckets one-per-line in the order they should run
                        (leaves first, parents last) — leaves never need
                        --ignore flags, parents need ignores for their kids.

  ignores TARGET ...    Print space-joined `--ignore=PATH` flags for the
                        target bucket: for each OTHER bucket that is a CHILD
                        of TARGET, emit an --ignore for that child. Suitable
                        for substitution into the pytest command.

  merge REPORT_JSON OUT Read N per-bucket report.json files (positional args
                        after `merge`), merge them into one label-level
                        report.json written to OUT. Tolerates missing/broken
                        bucket reports; the merged summary preserves enough
                        for score.py.

Examples:
    python bucket_helper.py list --project megatron
    python bucket_helper.py ignores --project megatron \\
        --target tests/unit_tests/dist_checkpointing/
    python bucket_helper.py merge --out /tmp/merged.json \\
        /tmp/bucket1/report.json /tmp/bucket2/report.json ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "config"))

# Reuse the project's existing config loader.
from config import load_config  # noqa: E402


def _norm(path: str) -> str:
    """Normalize a bucket path for prefix-matching.

    - Trailing slashes stripped (so `dir/` and `dir` compare equal as a parent).
    - No leading slash assumed (paths are repo-relative).
    """
    p = path.rstrip("/")
    return p


def is_child(child: str, parent: str) -> bool:
    """True iff `child` is strictly under `parent` in the directory tree.

    A bucket is its own child? No — strict descent. A `.py` file's
    "directory" is its containing path; a directory bucket's children include
    any subpath under it.
    """
    c = _norm(child)
    p = _norm(parent)
    if c == p:
        return False
    # Use path-component matching, not raw string startswith — otherwise
    # "/foo/barbaz" would match "/foo/bar".
    return c.startswith(p + "/")


def compute_ignores(target: str, all_buckets: Iterable[str]) -> list[str]:
    """Children of `target` from `all_buckets` that should be excluded."""
    return sorted({_norm(b) for b in all_buckets if is_child(b, target)})


def order_buckets(buckets: list[str]) -> list[str]:
    """Order so leaves (deeper paths / single files) come first, parents last.

    Rationale: when run sequentially, leaves cover their specific cases first
    with full coverage; the catch-all parent runs at the end picking up
    everything not yet covered. This matches Megatron's official ordering.
    """
    return sorted(buckets, key=lambda b: (-_norm(b).count("/"), _norm(b)))


def load_test_buckets(project: str) -> list[str]:
    cfg = load_config(project)
    buckets = cfg.get("test", {}).get("test_buckets", []) or []
    return [_norm(b) for b in buckets if b]


# ---------- subcommand: list ----------

def cmd_list(args) -> int:
    buckets = load_test_buckets(args.project)
    if not buckets:
        # Empty = single-bucket fallback; emit nothing so the shell can detect.
        return 0
    for b in order_buckets(buckets):
        print(b)
    return 0


# ---------- subcommand: ignores ----------

def cmd_ignores(args) -> int:
    buckets = load_test_buckets(args.project)
    ignores = compute_ignores(args.target, buckets)
    # Emit a single line of space-joined --ignore= flags. Empty when none.
    print(" ".join(f"--ignore={i}" for i in ignores))
    return 0


# ---------- subcommand: merge ----------

def _empty_summary() -> dict:
    return {"passed": 0, "failed": 0, "error": 0, "skipped": 0, "total": 0}


def _add(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + v
    return out


def cmd_merge(args) -> int:
    """Merge N bucket reports into one label-level report.

    Output schema mirrors pytest-json-report enough for score.py to consume:
      {
        "summary": {passed, failed, error, skipped, total},
        "tests": [ ... ],
        "buckets": { bucket_name: {summary, status, ... }, ... },
        "_note": "merged from N buckets"
      }
    """
    merged_summary = _empty_summary()
    all_tests: list = []
    buckets_meta: dict = {}
    notes: list[str] = []

    for path in args.report_paths:
        bucket_name = Path(path).parent.name or path
        if not Path(path).exists():
            buckets_meta[bucket_name] = {
                "status": "missing",
                "summary": _empty_summary(),
            }
            notes.append(f"missing: {bucket_name}")
            continue
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            buckets_meta[bucket_name] = {
                "status": "broken",
                "error": str(e),
                "summary": _empty_summary(),
            }
            notes.append(f"broken: {bucket_name} ({e})")
            continue

        bsum = data.get("summary", _empty_summary())
        # Normalize keys we care about (pytest-json-report uses these names).
        bsum_norm = {k: int(bsum.get(k, 0)) for k in
                     ("passed", "failed", "error", "skipped", "total")}
        # If total is missing, recompute from parts.
        if not bsum_norm["total"]:
            bsum_norm["total"] = sum(
                bsum_norm[k] for k in ("passed", "failed", "error", "skipped"))

        merged_summary = _add(merged_summary, bsum_norm)
        bucket_status = "ok" if bsum_norm["total"] > 0 else "empty"
        if data.get("_note"):
            bucket_status = "reconstructed"
        buckets_meta[bucket_name] = {
            "status": bucket_status,
            "summary": bsum_norm,
            "_note": data.get("_note"),
        }

        for t in data.get("tests", []) or []:
            t.setdefault("_bucket", bucket_name)
            all_tests.append(t)

    out = {
        "summary": merged_summary,
        "tests": all_tests,
        "buckets": buckets_meta,
        "_note": f"merged from {len(args.report_paths)} bucket(s)" +
                 (" — " + "; ".join(notes) if notes else ""),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    return 0


# ---------- argparse ----------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="List buckets in run order")
    pl.add_argument("--project", required=True)
    pl.set_defaults(func=cmd_list)

    pi = sub.add_parser("ignores", help="Compute --ignore flags for a bucket")
    pi.add_argument("--project", required=True)
    pi.add_argument("--target", required=True, help="Bucket path to compute ignores FOR")
    pi.set_defaults(func=cmd_ignores)

    pm = sub.add_parser("merge", help="Merge per-bucket reports into one")
    pm.add_argument("--out", required=True)
    pm.add_argument("report_paths", nargs="+")
    pm.set_defaults(func=cmd_merge)

    args = p.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
