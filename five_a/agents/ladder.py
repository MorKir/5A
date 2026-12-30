from __future__ import annotations

from typing import Optional

from five_a.agents.policies import (
    GreedyPolicy, HybridPolicy, LLMPolicy, OraclePolicy, PlannerPolicy,
    Policy, RandomPolicy, ToolPolicy,
)

LADDER_ORDER = ["random", "greedy", "oracle", "tool", "hybrid", "planner", "llm"]


def make_policy(name: str, backend=None, seed: int = 0,
                memory_size: int = 0) -> Policy:
    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "greedy":
        return GreedyPolicy()
    if name == "planner":
        return PlannerPolicy()
    if name == "oracle":
        return OraclePolicy()
    if name == "llm":
        if backend is None:
            raise ValueError("llm-policy needs a backend")
        return LLMPolicy(backend, memory_size=memory_size)
    if name == "tool":
        if backend is None:
            raise ValueError("tool-policy needs a backend")
        return ToolPolicy(backend)
    if name == "hybrid":
        if backend is None:
            raise ValueError("hybrid-policy needs a backend")
        return HybridPolicy(backend)
    raise ValueError(f"unknown policy: {name}")


def run_episode(env, policies: dict, on_episode_start=True, max_steps=None):
    if on_episode_start:
        for aid, pol in policies.items():
            pol.on_episode_start(env, aid)
    total = {aid: 0.0 for aid in policies}
    plan_log = {aid: [] for aid in policies}
    if max_steps is None:
        max_steps = env.max_steps if hasattr(env, "max_steps") else 128
    steps = 0
    while not env.is_done and steps < max_steps:
        acts = {}
        for aid in list(env.pos):
            d = policies[aid].decide(env, aid)
            acts[aid] = d.action
            plan_log[aid].append({"t": env.t, "action": d.action,
                                  "plan": list(d.plan), "dist": d.dist,
                                  "meta": dict(d.meta)})
        res = env.step(acts)
        for aid, r in res.rewards.items():
            total[aid] = total.get(aid, 0.0) + r
        steps += 1
    return {"total": total, "steps": steps, "success": getattr(env, "success", False),
            "plan_log": plan_log}

