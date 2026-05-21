#!/usr/bin/env python3
"""Score a candidate VLA speedrun run vs a frozen baseline mixture.

Score formula (kept in sync with rc/specs/vla-speedrun.yaml `compare` step):

  quality_ratio = baseline.final_held_out_fm_loss / candidate.final_held_out_fm_loss
  step_ratio    = baseline.steps_to_target / candidate.steps_to_target  (1.0 if either side missing)
  HARD GATE     : if candidate.final_held_out_fm_loss > baseline*(1+loss_tol) → score = 0
  score         = w_quality*min(quality_ratio, q_cap) + w_step*min(step_ratio, s_cap)

Side effects:
  * Always appends one row to --history (jsonl).
  * Promotes --best iff candidate score > best.score.
  * If --assert-score-geq is set and score is below, exits non-zero.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


REQUIRED_FIELDS: frozenset[str] = frozenset({"final_held_out_fm_loss"})


def load_run(p: str | Path) -> dict[str, Any]:
    path = Path(p)
    if not path.exists():
        raise SystemExit(f"FAIL: {path} does not exist")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise SystemExit(f"FAIL: {path} is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise SystemExit(f"FAIL: {path} must contain a JSON object, got {type(data).__name__}")
    missing = REQUIRED_FIELDS - set(data)
    if missing:
        raise SystemExit(f"FAIL: {path} missing required fields: {sorted(missing)}")
    return data


def score(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    w_quality: float,
    w_step: float,
    q_cap: float,
    s_cap: float,
    loss_tol: float,
) -> dict[str, Any]:
    b_loss = float(baseline["final_held_out_fm_loss"])
    c_loss = float(candidate["final_held_out_fm_loss"])
    if c_loss <= 0 or b_loss <= 0:
        raise SystemExit(f"FAIL: non-positive loss (baseline={b_loss}, candidate={c_loss})")

    # Hard gate: regression beyond loss_tol nukes the score.
    if c_loss > b_loss * (1.0 + loss_tol):
        return {
            "score": 0.0,
            "quality_ratio": b_loss / c_loss,
            "step_ratio": None,
            "gated_out": True,
            "reason": f"loss regressed > {loss_tol * 100:.1f}% (baseline={b_loss:.4f}, candidate={c_loss:.4f})",
        }

    quality_ratio = b_loss / c_loss

    b_steps = baseline.get("steps_to_target")
    c_steps = candidate.get("steps_to_target")
    if (
        isinstance(b_steps, (int, float))
        and isinstance(c_steps, (int, float))
        and b_steps > 0
        and c_steps > 0
    ):
        step_ratio: float = b_steps / c_steps
    else:
        step_ratio = 1.0  # neutral on step axis when target not hit on one or both runs

    score_val = w_quality * min(quality_ratio, q_cap) + w_step * min(step_ratio, s_cap)

    return {
        "score": score_val,
        "quality_ratio": quality_ratio,
        "step_ratio": step_ratio,
        "gated_out": False,
        "reason": None,
    }


def append_history(path: str | Path, row: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(row) + "\n")


def promote_best(best_path: str | Path, row: dict[str, Any]) -> bool:
    p = Path(best_path)
    prev_score = -1.0
    if p.exists():
        try:
            prev = json.loads(p.read_text())
            prev_score = float(prev.get("score", -1.0))
        except (json.JSONDecodeError, ValueError, TypeError):
            prev_score = -1.0
    if row["score"] > prev_score:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(row, indent=2) + "\n")
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--best", required=True)
    ap.add_argument("--history", required=True)
    ap.add_argument("--w-quality", type=float, default=0.7)
    ap.add_argument("--w-step", type=float, default=0.3)
    ap.add_argument("--q-cap", type=float, default=1.20)
    ap.add_argument("--s-cap", type=float, default=2.0)
    ap.add_argument("--loss-tol", type=float, default=0.02)
    ap.add_argument("--assert-score-geq", type=float, default=None)
    args = ap.parse_args()

    baseline = load_run(args.baseline)
    candidate = load_run(args.candidate)

    result = score(
        baseline,
        candidate,
        w_quality=args.w_quality,
        w_step=args.w_step,
        q_cap=args.q_cap,
        s_cap=args.s_cap,
        loss_tol=args.loss_tol,
    )

    row = {
        "ts": int(time.time()),
        "baseline_path": str(args.baseline),
        "candidate_path": str(args.candidate),
        "baseline_loss": float(baseline["final_held_out_fm_loss"]),
        "candidate_loss": float(candidate["final_held_out_fm_loss"]),
        "baseline_steps_to_target": baseline.get("steps_to_target"),
        "candidate_steps_to_target": candidate.get("steps_to_target"),
        "score": result["score"],
        "quality_ratio": result["quality_ratio"],
        "step_ratio": result["step_ratio"],
        "gated_out": result["gated_out"],
        "reason": result["reason"],
        "weights": {
            "quality": args.w_quality,
            "step": args.w_step,
            "q_cap": args.q_cap,
            "s_cap": args.s_cap,
            "loss_tol": args.loss_tol,
        },
    }

    append_history(args.history, row)
    promoted = promote_best(args.best, row)

    step_disp = f"{result['step_ratio']:.4f}" if result["step_ratio"] is not None else "n/a"
    print(
        f"score = {result['score']:.4f}  "
        f"quality_ratio = {result['quality_ratio']:.4f}  "
        f"step_ratio = {step_disp}"
    )
    if result["gated_out"]:
        print(f"  HARD GATE: {result['reason']}")
    if promoted:
        print("  promoted to best.json")

    if args.assert_score_geq is not None and result["score"] < args.assert_score_geq:
        raise SystemExit(
            f"FAIL: score {result['score']:.4f} < required {args.assert_score_geq:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
