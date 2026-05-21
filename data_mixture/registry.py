"""Closed allowlist of source repos a contributor may use in mixture.yaml.

Structural anti-cheat: HELDOUT_REPO_IDS must be disjoint from ALLOWLIST so a
contributor cannot reference held-out evaluation embodiments in training.
The offline `mixture-allowlist` check enforces this invariant.

To extend: add a repo_id to ALLOWLIST only if it satisfies the harness's
fixed (cameras, action_dim, fps) schema — see openpi src/openpi/policies/
adapters for what each LeRobot dataset can be mapped to.
"""

from __future__ import annotations

# LeRobot dataset repo IDs that share π0.5's schema after the harness's
# per-source policy adapter (cameras: base_0_rgb / left_wrist_0_rgb /
# right_wrist_0_rgb where present; action_dim ≤ 32; padding handled by
# PadStatesAndActions(32)).
ALLOWLIST: frozenset[str] = frozenset(
    {
        "lerobot/bridge_orig",
        "lerobot/libero_10",
        "lerobot/libero_goal",
        "lerobot/libero_object",
        "lerobot/libero_spatial",
        "lerobot/droid_100",
        "lerobot/fractal20",
        "lerobot/toto",
        "lerobot/roboturk",
        "lerobot/jaco_play",
        "lerobot/berkeley_cable_routing",
        "lerobot/nyu_door_opening_surprising_effectiveness",
    }
)

# Held-out embodiments — NEVER in ALLOWLIST. Used only by eval/heldout.py.
HELDOUT_REPO_IDS: frozenset[str] = frozenset(
    {
        "lerobot/aloha_pen_uncap",
        "lerobot/aloha_static_thread_velcro",
    }
)

# Structural invariant — fails import if the disjointness is ever violated.
_overlap = ALLOWLIST & HELDOUT_REPO_IDS
if _overlap:
    raise AssertionError(
        f"registry invariant violated: held-out repos in allowlist: {sorted(_overlap)}"
    )
del _overlap


class MixtureValidationError(ValueError):
    """Raised when a mixture violates the allowlist or references held-out repos."""


def validate_against_registry(mixture: dict) -> None:
    """Single source of truth for the cheat-detection rule.

    Both train_speedrun.py and the offline `mixture-allowlist` check call this.
    Raises MixtureValidationError on any violation; returns None on success.
    """
    repos = [s["repo_id"] for s in mixture["sources"]]
    bad = [r for r in repos if r not in ALLOWLIST]
    if bad:
        raise MixtureValidationError(f"non-allowlisted repos: {bad}")
    leak = [r for r in repos if r in HELDOUT_REPO_IDS]
    if leak:
        raise MixtureValidationError(f"CHEAT DETECTED — held-out repos in mixture: {leak}")
