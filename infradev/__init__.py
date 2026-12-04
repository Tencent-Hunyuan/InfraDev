"""Command-line helpers for InfraDev."""

from __future__ import annotations

import sys
from collections.abc import Sequence

__version__ = "1.0.0"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the top-level ``infradev`` command."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "pipeline":
        args.pop(0)
    elif args and args[0] not in {"-h", "--help"}:
        print("usage: infradev pipeline ...", file=sys.stderr)
        return 2

    if not args:
        args = ["--help"]

    from .pipeline import main as pipeline_main

    return pipeline_main(args)


__all__ = ["__version__", "main"]
