#!/usr/bin/env python3
"""VLA speedrun trainer — frozen π0.5 LoRA on a hackable data mixture.

Two execution modes:

  --smoke-mode    Validate the mixture's schema + allowlist + cheat-detection
                  without loading model/data. Catches mixture/transform/schema
                  bugs in the RC offline gate before any GPU spend.

  (default)       Full training run. Requires the full harness materialized:
                    - vendored src/openpi/ (model + tokenizer + adapters)
                    - π0.5 base checkpoint at gs://openpi-assets/checkpoints/pi05_base
                    - held-out eval shards under eval_shards/
                  Writes bench_results/<--out> on success.

The local skeleton ships only --smoke-mode. Full mode raises a structured
SystemExit pointing back to the HARNESS PREREQUISITE in the RC spec.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from data_mixture import (  # noqa: E402
    MixtureValidationError,
    load_mixture,
    validate_against_registry,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mixture", required=True, help="path to mixture.yaml")
    ap.add_argument(
        "--smoke-mode",
        action="store_true",
        help="Validate schema + mixture + allowlist without loading model/data.",
    )
    ap.add_argument(
        "--out",
        default="bench_results/candidate.json",
        help="(full mode only) output JSON path for run metrics.",
    )
    args = ap.parse_args()

    mixture = load_mixture(args.mixture)
    try:
        validate_against_registry(mixture)
    except MixtureValidationError as e:
        raise SystemExit(f"FAIL: {e}") from None

    print(
        f"OK: mixture validates ({len(mixture['sources'])} sources, T={mixture['temperature']:.3f})"
    )
    for s, w in zip(mixture["sources"], mixture["normalized_weights"], strict=True):
        print(f"  {w:.4f}  {s['repo_id']}")

    if args.smoke_mode:
        print("\nSmoke mode: schema + mixture + allowlist OK; skipping model load + training.")
        return 0

    raise SystemExit(
        "FAIL: full training not implemented in skeleton harness.\n"
        "  Requires:\n"
        "    - vendored src/openpi/ (currently a placeholder dir)\n"
        "    - π0.5 base checkpoint download\n"
        "    - held-out eval shards under eval_shards/\n"
        "  See HARNESS PREREQUISITE in rc/specs/vla-speedrun.yaml for the full contract.\n"
        "  This skeleton supports --smoke-mode for offline-gate validation only."
    )


if __name__ == "__main__":
    sys.exit(main())
