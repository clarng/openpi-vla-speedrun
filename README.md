# openpi-vla-speedrun — harness skeleton

Companion to `rc/specs/vla-speedrun.yaml` in `clarng/ags`. Local skeleton
under `.local/rc/repos/` until pushed to `clarng/openpi-vla-speedrun`.

## Layout

```
mixture.yaml                 # the only file RC may edit
train_speedrun.py            # smoke mode = schema+allowlist; full mode = full FT (placeholder)
compare_runs.py              # score candidate.json vs baseline.json, promote best, append history
data_mixture/
  __init__.py
  loader.py                  # mixture.yaml → {temperature, sources, normalized_weights}
  registry.py                # ALLOWLIST + HELDOUT_REPO_IDS (disjoint by construction)
eval/
  __init__.py
  heldout.py                 # 3-stage validation suite (stubs in skeleton)
bench_results/
  baseline.json              # invariant, placeholder until real uniform-mixture run
  candidate.json             # written by train_speedrun.py per run (gitignored)
  best.json                  # rolling best across history (gitignored)
  history.jsonl              # append-only log (gitignored)
eval_shards.lock             # head+tail+size of pinned held-out shards
eval_shards/                 # the actual shard files (gitignored / LFS)
src/openpi/                  # placeholder; vendor PI openpi here for real GPU runs
```

## Offline checks (mirror rc/specs/vla-speedrun.yaml)

```bash
# 1. harness-present
test -d src/openpi && test -f train_speedrun.py && test -f data_mixture/loader.py \
  && test -f data_mixture/registry.py && test -f eval/heldout.py \
  && test -f compare_runs.py && test -f bench_results/baseline.json \
  && test -f eval_shards.lock && echo 'OK harness present'

# 2. mixture-schema
python -c "from data_mixture.loader import load_mixture; m=load_mixture('mixture.yaml'); print('OK', sum(m['normalized_weights']))"

# 3. mixture-allowlist
python -c "
import yaml
from data_mixture.registry import ALLOWLIST, HELDOUT_REPO_IDS
m = yaml.safe_load(open('mixture.yaml'))
repos = [s['repo_id'] for s in m['sources']]
assert all(r in ALLOWLIST for r in repos), [r for r in repos if r not in ALLOWLIST]
assert not any(r in HELDOUT_REPO_IDS for r in repos)
print('OK')
"

# 4. eval-shards-pinned (head+tail+size, fast)
# 5. baseline-cached
# 6. smoke-mode
python train_speedrun.py --mixture mixture.yaml --smoke-mode
```
