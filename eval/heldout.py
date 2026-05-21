"""Held-out validation suite — three stages.

Stage 1 (default leaderboard gate): mean flow-matching loss on a held-out
  embodiment shard. ~30s per eval at training-step intervals.
Stage 2: L1 action regression after flow-ODE integration on the same shard.
Stage 3: optional LIBERO closed-loop rollout (~5 min, single seed).

This module is a stub in the local skeleton — full implementation requires
vendored src/openpi/ model + held-out eval shards. train_speedrun.py
--smoke-mode does NOT invoke this; it is only used in the GPU bench path.
"""

from __future__ import annotations

STAGES: tuple[str, ...] = ("flow_matching_loss", "l1_action_regression", "libero_success")


def stage1_fm_loss(*args, **kwargs):
    raise NotImplementedError("stage1_fm_loss requires vendored openpi + π0.5 base checkpoint")


def stage2_l1_action(*args, **kwargs):
    raise NotImplementedError("stage2_l1_action requires vendored openpi + flow ODE solver")


def stage3_libero_rollout(*args, **kwargs):
    raise NotImplementedError("stage3_libero_rollout requires libero env + π0.5 inference policy")
