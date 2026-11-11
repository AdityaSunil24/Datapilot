"""Answer-key scoring and interval estimates shared by the experiments (unit-tested)."""
from __future__ import annotations

import math


def decimals(label: str) -> int:
    return len(label.split(".")[1]) if "." in label else 0


def matches(computed: float | None, label: str) -> bool:
    """Tolerance rule from docs/EVALUATION_PROTOCOL.md: |computed - label| <= 0.5 * 10**-d (d = decimals in the label)."""
    if computed is None or isinstance(computed, bool) or not math.isfinite(float(computed)):
        return False
    return abs(float(computed) - float(label)) <= 0.5 * 10 ** (-decimals(label)) * (1 + 1e-12) + 1e-12


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))
