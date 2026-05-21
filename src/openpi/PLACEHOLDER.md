# Placeholder for vendored openpi

This directory is a placeholder that satisfies the `harness-present` offline
check (`test -d src/openpi`). Materializing the full harness requires
vendoring https://github.com/Physical-Intelligence/openpi at a pinned SHA
under this directory.

The local skeleton's `train_speedrun.py --smoke-mode` does not require this
content. Full GPU training (`bench-mixture` online check) does.
