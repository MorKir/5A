from __future__ import annotations

import math
import random
from collections import Counter
from typing import Hashable, List, Sequence, Tuple


def entropy(counts: Sequence[int]) -> float:
    n = sum(counts)
    if n <= 0:
        return 0.0
    return -sum((c / n) * math.log(c / n) for c in counts if c > 0)


def empirical_mi(pairs: List[Tuple[Hashable, Hashable]]) -> float:
    if not pairs:
        return 0.0
    n = len(pairs)
    cx, cy, cxy = Counter(), Counter(), Counter()
    for x, y in pairs:
        cx[x] += 1
        cy[y] += 1
        cxy[(x, y)] += 1
    h_x = entropy(cx.values())
    h_y = entropy(cy.values())
    h_xy = entropy(cxy.values())
    return h_x + h_y - h_xy


def shuffle_mi(pairs: List[Tuple[Hashable, Hashable]], seed: int = 0,
               n_perm: int = 5) -> float:
    if len(pairs) < 2:
        return 0.0
    rng = random.Random(seed)
    ys = [y for _, y in pairs]
    total = 0.0
    for _ in range(n_perm):
        rng.shuffle(ys)
        total += empirical_mi([(pairs[i][0], ys[i]) for i in range(len(pairs))])
    return total / n_perm


def normalized_mi(pairs: List[Tuple[Hashable, Hashable]],
                  n_intentions: int, seed: int = 0) -> float:
    if n_intentions <= 1 or not pairs:
        return 0.0
    raw = empirical_mi(pairs)
    shuf = shuffle_mi(pairs, seed=seed)
    val = (raw - shuf) / math.log(n_intentions)
    return max(0.0, min(1.0, val))


