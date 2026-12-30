from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple


def bootstrap_ci(values: Sequence[float], n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> Tuple[float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, mean, mean
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(len(values))] for _ in values]
        stats.append(sum(sample) / len(sample))
    stats.sort()
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return mean, lo, hi


def classify_mode(alpha_mean: float, ci: Tuple[float, float],
                  theta1: float = 0.3, theta2: float = 0.7,
                  n_components: int = 5) -> str:
    if n_components < 4:
        return "Insufficient"
    _, lo, hi = ci
    if alpha_mean < theta1 and hi < theta1:
        return "Oracle"
    if alpha_mean > theta2 and lo > theta2:
        return "Agent"
    if lo >= theta1 and hi <= theta2:
        return "Hybrid"
    return "Indeterminate"


def calibrate(profiles: List[Dict], theta_grid: Optional[Sequence[float]] = None
              ) -> Tuple[float, float]:
    if theta_grid is None:
        theta_grid = [i / 20 for i in range(4, 16)]
    best = (0.3, 0.7)
    best_score = -1.0
    for i, t1 in enumerate(theta_grid):
        for t2 in theta_grid[i + 1:]:
            score = sum(
                1.0 for p in profiles
                if classify_mode(p["alpha"], (p["alpha"], p["alpha"] - 1e-9,
                                              p["alpha"] + 1e-9), t1, t2,
                                 n_components=p.get("n_components", 5))
                == p["mode"])
            if score > best_score:
                best_score = score
                best = (t1, t2)
    return best


def sensitivity_weights(components: Dict[str, float],
                        base_weights: Optional[Dict[str, float]] = None,
                        n_draws: int = 200, seed: int = 0
                        ) -> Dict[str, float]:
    import math
    import random as _r
    avail = {k: v for k, v in components.items() if v is not None}
    if not avail:
        return {"max_dev": 0.0, "alpha_range": (0.0, 0.0)}
    if base_weights is None:
        base_weights = {k: 1.0 / len(avail) for k in avail}
    base_alpha = sum(base_weights[k] * v for k, v in avail.items()) / \
        sum(base_weights[k] for k in avail)
    rng = _r.Random(seed)
    lo, hi = base_alpha, base_alpha
    for _ in range(n_draws):
        ws = [rng.expovariate(1.0) for _ in avail]
        s = sum(ws)
        alpha = sum((w / s) * v for w, (k, v) in zip(ws, avail.items()))
        lo, hi = min(lo, alpha), max(hi, alpha)
    return {"max_dev": max(base_alpha - lo, hi - base_alpha),
            "alpha_range": (lo, hi)}




