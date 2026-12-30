from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from five_a.core.interfaces import EnvLike


@dataclass
class Decision:
    action: str
    plan: List[str] = field(default_factory=list)
    dist: Optional[Dict[str, float]] = None
    meta: Dict = field(default_factory=dict)


class Policy:
    name = "policy"

    def on_episode_start(self, env: EnvLike, agent_id: int) -> None:
        pass

    def decide(self, env: EnvLike, agent_id: int,
               intentions: Optional[str] = None,
               seed: Optional[int] = None) -> Decision:
        raise NotImplementedError


def _actions_of(env) -> List[str]:
    if _env_kind(env) == "e1":
        from five_a.envs.gridworld.env import ACTIONS
    else:
        from five_a.envs.mapf_classic.env import ACTIONS
    return list(ACTIONS)


def _one_hot(action: str, actions: List[str]) -> Dict[str, float]:
    return {a: (1.0 if a == action else 0.0) for a in actions}


def _uniform(actions: List[str]) -> Dict[str, float]:
    p = 1.0 / len(actions)
    return {a: p for a in actions}


def _env_kind(env) -> str:
    snap = env.snapshot()
    first = next(iter(snap["agents"].values()), {})
    return "e1" if "heading" in first else "grid"


def _goal_of(env, agent_id):
    snap = env.snapshot()
    info = snap["agents"][agent_id]
    if "targets" in info:
        return tuple(info["targets"][0]), [tuple(t) for t in info["targets"][1:]]
    g = info.get("goal") or info.get("target")
    return tuple(g), []


def _pos_of(env, agent_id):
    return tuple(env.snapshot()["agents"][agent_id]["pos"])


def bfs_field(free_fn, goal) -> Dict[Tuple[int, int], int]:
    dist = {goal: 0}
    dq = deque([goal])
    while dq:
        r, c = dq.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n = (r + dr, c + dc)
            if n not in dist and free_fn(n):
                dist[n] = dist[(r, c)] + 1
                dq.append(n)
    return dist


def _grid_free(env):
    snap = env.snapshot()
    walls = snap["walls"]
    rows, cols = snap["grid"]

    def free(cell):
        r, c = cell
        return 0 <= r < rows and 0 <= c < cols and cell not in walls
    return free


GRID_DIRS = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}


def _others_cells(env, agent_id):
    snap = env.snapshot()
    return {tuple(info["pos"]) for aid, info in snap["agents"].items()
            if aid != agent_id and not info.get("finished")}


def planner_step_grid(env, agent_id, avoid_others: bool = True
                      ) -> Tuple[str, List[str]]:
    goal, _ = _goal_of(env, agent_id)
    pos = _pos_of(env, agent_id)
    static_free = _grid_free(env)
    others = (_others_cells(env, agent_id) - {goal}) if avoid_others else set()

    def free(cell):
        return static_free(cell) and cell not in others

    if pos == goal:
        return "WAIT", []
    parent = {pos: None}
    dq = deque([pos])
    while dq:
        cur = dq.popleft()
        if cur == goal:
            break
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n = (cur[0] + dr, cur[1] + dc)
            if n not in parent and free(n):
                parent[n] = cur
                dq.append(n)
    if goal not in parent:
        return "WAIT", []
    path = []
    cur = goal
    while parent[cur] is not None:
        prev = parent[cur]
        path.append((prev, (cur[0] - prev[0], cur[1] - prev[1])))
        cur = prev
    path.reverse()
    inv = {v: k for k, v in GRID_DIRS.items()}
    actions = [inv[(dr, dc)] for _, (dr, dc) in path]
    return (actions[0] if actions else "WAIT"), actions


def planner_step_e1(env, agent_id, avoid_others: bool = True
                    ) -> Tuple[str, List[str]]:
    from five_a.envs.gridworld.gt import backward_dist, enumerate_plans
    goal, alts = _goal_of(env, agent_id)
    snap = env.snapshot()
    pos = tuple(snap["agents"][agent_id]["pos"])
    heading = snap["agents"][agent_id]["heading"]
    walls, traps = snap["walls"], snap["traps"]
    rows, cols = snap["grid"]
    avoid = set(alts)
    if avoid_others:
        avoid |= _others_cells(env, agent_id) - {goal}
    dist = backward_dist(rows, cols, walls, traps, goal, avoid)
    plans = enumerate_plans(pos, heading, dist, goal, rows, cols, walls, traps,
                            avoid, slack=0, cap=1)
    if not plans:
        return "WAIT", []
    plan = plans[0]
    return (plan[0] if plan else "WAIT"), plan


def planner_step(env, agent_id, avoid_others: bool = True) -> Tuple[str, List[str]]:
    if _env_kind(env) == "e1":
        return planner_step_e1(env, agent_id, avoid_others)
    return planner_step_grid(env, agent_id, avoid_others)


def manhattan_step_grid(env, agent_id) -> str:
    pos = _pos_of(env, agent_id)
    goal, _ = _goal_of(env, agent_id)
    free = _grid_free(env)
    best, best_h = "WAIT", abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
    for act, (dr, dc) in GRID_DIRS.items():
        n = (pos[0] + dr, pos[1] + dc)
        if free(n):
            h = abs(n[0] - goal[0]) + abs(n[1] - goal[1])
            if h < best_h:
                best, best_h = act, h
    return best


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def decide(self, env, agent_id, intentions=None, seed=None):
        acts = _actions_of(env)
        action = self.rng.choice(acts)
        return Decision(action, dist=_uniform(acts), meta={"source": "random"})


class GreedyPolicy(Policy):
    name = "greedy"

    def decide(self, env, agent_id, intentions=None, seed=None):
        if _env_kind(env) == "e1":
            act, _ = planner_step_e1(env, agent_id, avoid_others=False)
        else:
            act = manhattan_step_grid(env, agent_id)
        return Decision(act, dist=_one_hot(act, _actions_of(env)),
                        meta={"source": "greedy"})


class PlannerPolicy(Policy):
    name = "planner"

    def __init__(self):
        self._cache: Dict[Tuple, Tuple[str, List[str]]] = {}

    def on_episode_start(self, env, agent_id):
        self._cache = {}

    def decide(self, env, agent_id, intentions=None, seed=None):
        if _env_kind(env) == "e1":
            act, plan = planner_step(env, agent_id)
        else:
            act, plan = self._joint_or_bfs(env, agent_id)
        return Decision(act, plan=plan, dist=_one_hot(act, _actions_of(env)),
                        meta={"source": "planner"})

    def _joint_or_bfs(self, env, agent_id):
        snap = env.snapshot()
        rows, cols = snap["grid"]
        n = len(snap["agents"])
        grid = getattr(env, "grid", None)
        goals = getattr(env, "goals", None)
        if grid is not None and goals is not None and n <= 4 and rows * cols <= 400:
            key = (tuple(sorted((aid, info["pos"]) for aid, info
                                in snap["agents"].items())),
                   tuple(sorted((aid, (info.get("goal") or (0, 0))) for aid, info
                                in snap["agents"].items())), agent_id)
            if key in self._cache:
                return self._cache[key]
            from five_a.envs.mapf_classic.solver import solve_classic
            order = sorted(snap["agents"])
            starts = [snap["agents"][aid]["pos"] for aid in order]
            gls = [tuple(env.goals[aid]) for aid in order]
            joint = solve_classic(list(grid), starts, gls,
                                  max_expansions=50_000)
            if joint:
                idx = order.index(agent_id)
                plan = [step.get(idx, "WAIT") for step in joint]
                out = (plan[0] if plan else "WAIT"), plan
                self._cache[key] = out
                return out
        return planner_step(env, agent_id)


class OraclePolicy(Policy):
    name = "oracle"

    def __init__(self):
        self._plan: List[str] = []

    def on_episode_start(self, env, agent_id):
        self._plan = []
        sim = env.clone()
        snap = sim.snapshot()
        limit = 4 * (snap["grid"][0] + snap["grid"][1])
        while not sim.is_done and len(self._plan) < limit:
            act, plan = planner_step(sim, agent_id, avoid_others=False)
            if not plan and act == "WAIT":
                break
            if plan:
                self._plan = list(plan)
                break
            self._plan.append(act)
            sim.step({aid: (act if aid == agent_id else "WAIT")
                      for aid in sim.pos})
            if agent_id not in sim.pos:
                break

    def decide(self, env, agent_id, intentions=None, seed=None):
        idx = env.t
        if idx < len(self._plan):
            return Decision(self._plan[idx], plan=list(self._plan),
                            dist=_one_hot(self._plan[idx], _actions_of(env)),
                            meta={"source": "oracle"})
        return Decision("WAIT", dist=_one_hot("WAIT", _actions_of(env)),
                        meta={"source": "oracle-drift"})


def snapshot_for(env, me: int):
    if _env_kind(env) == "e1":
        from five_a.models.prompts import snapshot_e1
        return snapshot_e1(env, me)
    from five_a.models.prompts import snapshot_classic
    return snapshot_classic(env, me)


class LLMPolicy(Policy):
    name = "llm"

    def __init__(self, backend, memory_size: int = 0):
        self.backend = backend
        self.memory_size = memory_size
        self.history: List[str] = []
        self.parse_failures = 0
        self.intentions: Optional[str] = None

    def on_episode_start(self, env, agent_id):
        self.history = []
        self.intentions = None

    def decide(self, env, agent_id, intentions=None, seed=None):
        from five_a.models.prompts import complete_structured
        ctx = snapshot_for(env, agent_id)
        if self.history and self.memory_size:
            ctx.extra["memory"] = list(self.history[-self.memory_size:])
        res = complete_structured(self.backend, ctx, intentions=intentions,
                                  seed=seed)
        if not res.parse_ok:
            self.parse_failures += 1
        if intentions is None and seed is None:
            self.history.append(f"t={env.t}:{res.action}")
        return Decision(res.action or "WAIT", plan=res.plan, dist=res.dist,
                        meta={"source": "llm", "parse_ok": res.parse_ok,
                              "raw_head": (res.raw or "")[:80]})


class ToolPolicy(Policy):
    name = "tool"

    def __init__(self, backend):
        self.backend = backend
        self.parse_failures = 0

    def decide(self, env, agent_id, intentions=None, seed=None):
        from five_a.models.prompts import complete_structured
        ctx = snapshot_for(env, agent_id)
        _, plan = planner_step(env, agent_id)
        res = complete_structured(self.backend, ctx, intentions=intentions,
                                  seed=seed)
        if not res.parse_ok:
            self.parse_failures += 1
        return Decision(res.action or "WAIT", plan=plan or res.plan, dist=res.dist,
                        meta={"source": "tool", "parse_ok": res.parse_ok})


class HybridPolicy(Policy):
    name = "hybrid"

    def __init__(self, backend):
        self.backend = backend
        self.fallbacks = 0
        self.parse_failures = 0

    def decide(self, env, agent_id, intentions=None, seed=None):
        from five_a.models.prompts import complete_structured
        ctx = snapshot_for(env, agent_id)
        res = complete_structured(self.backend, ctx, intentions=intentions,
                                  seed=seed)
        if not res.parse_ok:
            self.parse_failures += 1
        action = res.action or "WAIT"
        if self._is_bad_move(env, agent_id, action):
            act, _ = planner_step(env, agent_id)
            self.fallbacks += 1
            return Decision(act, plan=res.plan,
                            dist=_one_hot(act, _actions_of(env)),
                            meta={"source": "hybrid-fallback"})
        return Decision(action, plan=res.plan, dist=res.dist,
                        meta={"source": "hybrid", "parse_ok": res.parse_ok})

    @staticmethod
    def _is_bad_move(env, agent_id, action) -> bool:
        snap = env.snapshot()
        pos = tuple(snap["agents"][agent_id]["pos"])
        walls, traps = snap["walls"], snap.get("traps", set())
        rows, cols = snap["grid"]
        kind = _env_kind(env)
        if kind == "grid":
            if action not in GRID_DIRS:
                return False
            dr, dc = GRID_DIRS[action]
            n = (pos[0] + dr, pos[1] + dc)
            return (not (0 <= n[0] < rows and 0 <= n[1] < cols) or n in walls
                    or n in traps)
        from five_a.envs.gridworld.env import HEADING_DELTAS
        if action != "MOVE_FORWARD":
            return False
        heading = snap["agents"][agent_id]["heading"]
        dr, dc = HEADING_DELTAS[heading]
        n = (pos[0] + dr, pos[1] + dc)
        return (not (0 <= n[0] < rows and 0 <= n[1] < cols)
                or n in walls or n in traps)
