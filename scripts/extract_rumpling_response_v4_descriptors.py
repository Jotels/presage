#!/usr/bin/env python3
"""Extract the outcome-blind PRESAGE v4 response-descriptor library.

    uv run --frozen python scripts/extract_rumpling_response_v4_descriptors.py run \
        --runtime "$RUNTIME" \
        --out "$RUNTIME/analysis/response_descriptor_library_v1" \
        --workers 32

    # verify a frozen library against its manifest
    ... verify --out <dir>

Reads only the frozen v4 plan, per-node results and the v3-contract
descriptor table (for a sigma cross-check). Never reads outcomes, never
writes outside --out, never launches a calculation. CPU-heavy: run it
through Slurm (scripts/submit_rumpling_response_v4_descriptors.sh), not on
a login node.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from presage.ingest.hashing import sha256_file
from presage.response_v4.pipeline import MANIFEST, run_pipeline


def _workers(value: int | None) -> int:
    if value:
        return value
    return int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))


def cmd_run(args: argparse.Namespace) -> int:
    repo = Path(__file__).resolve().parents[1]
    manifest = run_pipeline(
        runtime_root=args.runtime,
        out_root=args.out,
        repo_root=repo,
        workers=_workers(args.workers),
        root_filter=args.root_filter,
    )
    print(json.dumps(manifest["counts"], indent=2))
    print(f"candidates: {manifest['n_candidates']}; manifest: {args.out / MANIFEST}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    manifest = json.loads((args.out / MANIFEST).read_text())
    bad = []
    for rel, sha in manifest["outputs_sha256"].items():
        path = args.out / rel
        if not path.is_file() or sha256_file(path) != sha:
            bad.append(rel)
    if bad:
        print(f"MISMATCH in {len(bad)} file(s): {bad[:10]}")
        return 1
    print(f"OK: {len(manifest['outputs_sha256'])} files match {MANIFEST}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--runtime", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--workers", type=int, default=None)
    run.add_argument(
        "--root-filter",
        default=None,
        help="regex on root keys; restricts the run (smoke tests only)",
    )
    run.set_defaults(func=cmd_run)
    verify = sub.add_parser("verify")
    verify.add_argument("--out", type=Path, required=True)
    verify.set_defaults(func=cmd_verify)
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
