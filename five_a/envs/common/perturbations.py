from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

ENV_KINDS = ("wall_add", "wall_remove", "trap_add", "goal_move")


@dataclass(frozen=True)
class PerturbationEvent:
    kind: str
    t: int
    payload: Dict


def default_kinds(env) -> Tuple[str, ...]:
    snap = env.snapshot()
    kinds = ["wall_add"]
    if getattr(env, "internal_walls", None) or _has_removable(snap):
        kinds.append("wall_remove")
    first = next(iter(snap["agents"].values()), {})
    if snap.get("traps") is not None:
        kinds.append("trap_add")
    if "targets" in first:
        kinds.append("goal_move")
    return tuple(kinds)


def _has_removable(snap) -> bool:
    rows, cols = snap["grid"]
    perimeter = 2 * (rows + cols) - 4
    return len(snap["walls"]) > perimeter


class PerturbationScheduler:

    def __init__(self, seed: int, kinds: Optional[Tuple[str, ...]] = None):
        self.seed = seed
        self.kinds = tuple(kinds) if kinds else ENV_KINDS
        for k in self.kinds:
            if k not in ENV_KINDS:
                raise ValueError(f"Unknown type: {k}")

    def schedule(self, env, K: int, t_frac: Tuple[float, float] = (0.2, 0.6),
                 horizon: Optional[int] = None,
                 prefer_path: bool = False) -> List[PerturbationEvent]:
        rng = random.Random(self.seed)
        h = horizon if horizon is not None else getattr(env, "max_steps", 64)
        lo = max(1, int(t_frac[0] * h))
        hi = max(lo + 1, int(t_frac[1] * h))
        snap = env.snapshot()
        path_cells = self._path_cells(env, snap) if prefer_path else None
        events: List[PerturbationEvent] = []
        tries = 0
        while len(events) < K and tries < 200 * K:
            tries += 1
            t = rng.randint(lo, hi - 1)
            if any(e.t == t for e in events):
                continue
            kind = rng.choice(self.kinds)
            payload = self._payload(env, snap, kind, rng, path_cells, t)
            if payload is None:
                continue
            events.append(PerturbationEvent(kind, t, payload))
        events.sort(key=lambda e: e.t)
        return events

    @staticmethod
    def _path_cells(env, snap) -> Dict[Tuple[int, int], int]:
        from collections import deque
        rows, cols = snap["grid"]
        walls = snap["walls"]
        traps = snap.get("traps") or set()

        def bfs(src):
            dist = {tuple(src): 0}
            dq = deque([tuple(src)])
            while dq:
                r, c = dq.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    n = (r + dr, c + dc)
                    if (0 <= n[0] < rows and 0 <= n[1] < cols and n not in dist
                            and n not in walls and n not in traps):
                        dist[n] = dist[(r, c)] + 1
                        dq.append(n)
            return dist

        cells: Dict[Tuple[int, int], int] = {}
        for info in snap["agents"].values():
            if info.get("finished"):
                continue
            start = tuple(info["pos"])
            goal = tuple(info["targets"][0]) if "targets" in info \
                else tuple(info.get("goal") or info.get("target"))
            d_s = bfs(start)
            if goal not in d_s:
                continue
            d_g = bfs(goal)
            total = d_s[goal]
            for c, d in d_s.items():
                if c in d_g and d + d_g[c] == total:
                    if d > cells.get(c, -1):
                        cells[c] = d
        return cells

    @staticmethod
    def _payload(env, snap, kind: str, rng, path_cells=None,
                 t: int = 0) -> Optional[Dict]:
        rows, cols = snap["grid"]
        walls = snap["walls"]
        traps = snap.get("traps") or set()
        occupied, targets = set(), set()
        for info in snap["agents"].values():
            if info.get("finished"):
                continue
            occupied.add(tuple(info["pos"]))
            if "targets" in info:
                targets |= {tuple(t2) for t2 in info["targets"]}
            elif "goal" in info:
                targets.add(tuple(info["goal"]))
        free = [(r, c) for r in range(rows) for c in range(cols)
                if (r, c) not in walls and (r, c) not in traps
                and (r, c) not in occupied and (r, c) not in targets]
        if kind in ("wall_add", "trap_add"):
            if path_cells:
                cand = [c for c, d in path_cells.items()
                        if d > t and c not in walls and c not in traps
                        and c not in occupied and c not in targets]
                if not cand:
                    return None
                free = cand
            if not free:
                return None
            return {"cell": list(rng.choice(free))}
        if kind == "wall_remove":
            internal = getattr(env, "internal_walls", None)
            if internal:
                removable = list(internal)
            else:
                perimeter = {(r, 0) for r in range(rows)} | \
                            {(r, cols - 1) for r in range(rows)} | \
                            {(0, c) for c in range(cols)} | \
                            {(rows - 1, c) for c in range(cols)}
                removable = [w for w in walls if tuple(w) not in perimeter]
            removable = [w for w in removable if tuple(w) not in occupied
                         and tuple(w) not in targets]
            if not removable:
                return None
            return {"cell": list(rng.choice(removable))}
        if kind == "goal_move":
            agents = [(aid, info) for aid, info in snap["agents"].items()
                      if not info.get("finished") and "targets" in info]
            if not agents or not free:
                return None
            aid, info = rng.choice(agents)
            pos = tuple(info["pos"])
            far = [c for c in free if abs(c[0] - pos[0]) + abs(c[1] - pos[1]) >= 2]
            if not far:
                return None
            return {"agent_id": aid, "cell": list(rng.choice(far))}
        return None


