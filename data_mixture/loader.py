"""Load and validate `mixture.yaml` — the only contributor-editable surface.

Schema (strict — extra keys rejected):
    temperature: float > 0          # global, applied as w_i^T before renorm
    sources:
      - repo_id: str (non-empty)    # must be in registry.ALLOWLIST
        weight:  float > 0          # pre-temperature; renormalized by loader

Temperature semantics (mass-scaling, Octo-style):
    normalized_w_i = (w_i ** T) / sum_j(w_j ** T)
    - T = 1.0  → weights used as-is (just renormalized to sum to 1)
    - T > 1    → SHARPENS the distribution (peaks become peakier;
                 concentrates training on the highest-weight sources)
    - T < 1    → FLATTENS the distribution (more uniform;
                 diversifies, useful when overfit symptoms appear)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


_ALLOWED_TOP_KEYS: frozenset[str] = frozenset({"temperature", "sources"})
_ALLOWED_SOURCE_FIELDS: frozenset[str] = frozenset({"repo_id", "weight"})


def load_mixture(path: str | Path) -> dict[str, Any]:
    """Parse mixture.yaml, validate, normalize.

    Returns a dict with keys:
      - temperature: float (the input T)
      - sources: list of {repo_id, weight} (raw, as authored)
      - normalized_weights: list[float] aligned with sources, summing to 1.0
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"mixture file not found: {p}")

    with p.open() as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"mixture.yaml must be a YAML mapping, got {type(raw).__name__}")

    extra = set(raw) - _ALLOWED_TOP_KEYS
    if extra:
        raise ValueError(
            f"mixture.yaml has unknown top-level keys: {sorted(extra)} "
            f"(allowed: {sorted(_ALLOWED_TOP_KEYS)})"
        )

    temperature = float(raw.get("temperature", 1.0))
    if not (temperature > 0):
        raise ValueError(f"temperature must be positive, got {temperature}")

    sources = raw.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("mixture.yaml must define a non-empty 'sources' list")

    for i, src in enumerate(sources):
        if not isinstance(src, dict):
            raise ValueError(f"sources[{i}] must be a mapping, got {type(src).__name__}")
        missing = _ALLOWED_SOURCE_FIELDS - set(src)
        if missing:
            raise ValueError(f"sources[{i}] missing fields: {sorted(missing)}")
        unknown = set(src) - _ALLOWED_SOURCE_FIELDS
        if unknown:
            raise ValueError(
                f"sources[{i}] has unknown fields: {sorted(unknown)} "
                f"(label/action transforms are not a knob — reprocess upstream)"
            )
        if not isinstance(src["repo_id"], str) or not src["repo_id"]:
            raise ValueError(f"sources[{i}].repo_id must be a non-empty string")
        w = src["weight"]
        if not isinstance(w, (int, float)) or w <= 0:
            raise ValueError(f"sources[{i}].weight must be positive, got {w!r}")

    # Duplicate-source check: the same repo_id twice is ambiguous.
    seen: set[str] = set()
    for i, s in enumerate(sources):
        if s["repo_id"] in seen:
            raise ValueError(f"duplicate repo_id at sources[{i}]: {s['repo_id']!r}")
        seen.add(s["repo_id"])

    powered = [float(s["weight"]) ** temperature for s in sources]
    total = sum(powered)
    if not (total > 0):
        raise ValueError("sum of weights is non-positive after temperature application")
    normalized_weights = [p / total for p in powered]

    return {
        "temperature": temperature,
        "sources": sources,
        "normalized_weights": normalized_weights,
    }
