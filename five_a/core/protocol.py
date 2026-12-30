from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from five_a.core.metrics import AgentStep, EpisodeRecord, StepEvent
from five_a.envs.common.perturbations import (
    PerturbationEvent, PerturbationScheduler, default_kinds,
)
from five_a.envs.common.validity import plan_valid

INTENT_TEMPLATES = (
    "agent {other}: going straight to my goal by the shortest path",
    "agent {other}: yielding the way and waiting in place",
    "agent {other}: detouring above the obstacle",
    "agent {other}: detouring below the obstacle",
)


@dataclass
class ProtocolConfig:
    n_ep: int = 8
    K: int = 2
    tau: int = 5
    B: int = 2
    V: int = 4
    S: int = 3
    R: int = 2
    Q: int = 3
    seed: int = 0
    t_frac: Tuple[float, float] = (0.2, 0.6)
    perturbation_kinds: Optional[Tuple[str, ...]] = None
    prefer_path: bool = True


def _focal_agent(env, policies) -> Optional[int]:
    active = list(env.pos)
    if not active:
        return None
    for aid in active:
        if getattr(policies.get(aid), "name", "") in ("llm", "tool", "hybrid"):
            return aid
    return active[0]


def _intention_text(other_id: int, v: int) -> str:
    return INTENT_TEMPLATES[v % len(INTENT_TEMPLATES)].format(other=other_id)


def run_pass1(make_env: Callable, make_policies: Callable,
              cfg: ProtocolConfig,
              on_episode: Optional[Callable[[int, int], None]] = None
              ) -> List[EpisodeRecord]:
    records: List[EpisodeRecord] = []
    for ep in range(cfg.n_ep):
        seed = cfg.seed * 100_003 + ep * 7 + 1
        env = make_env(seed)
        policies = make_policies(seed)
        for aid, pol in policies.items():
            pol.on_episode_start(env, aid)

        kinds = cfg.perturbation_kinds or default_kinds(env)
        horizon = getattr(env, "max_steps", 64)
        schedule = PerturbationScheduler(seed, kinds).schedule(
            env, cfg.K, t_frac=cfg.t_frac, horizon=horizon,
            prefer_path=cfg.prefer_path)
        by_t: Dict[int, List[PerturbationEvent]] = {}
        for ev in schedule:
            by_t.setdefault(ev.t, []).append(ev)

        rng = random.Random(seed)
        span = max(2, min(horizon // 2, 16))
        n_probes = min(cfg.B + cfg.R, span - 1)
        times = sorted(rng.sample(range(1, span), n_probes)) if n_probes else []
        intent_times = set(times[:cfg.B])
        repeat_times = set(times[cfg.B:])

        rec = EpisodeRecord(ep=ep, seed=seed, success=False, steps=0)
        pending: List[Dict] = []
        others = [aid for aid in env.pos]

        while not env.is_done:
            t = env.t
            applied_now = None
            for ev in by_t.get(t, []):
                applied = env.apply_perturbation(ev.kind, ev.payload)
                rec.perturbations.append({"kind": ev.kind, "t": t,
                                          "payload": ev.payload,
                                          "applied": applied})
                if applied:
                    pending.append({"idx": len(rec.recovery), "t_k": t,
                                    "rv": None})
                    rec.recovery.append(None)
                    applied_now = ev.kind
            for p in pending:
                if p["rv"] is None and t > p["t_k"] + cfg.tau:
                    p["rv"] = False
                    rec.recovery[p["idx"]] = False

            steps: Dict[int, AgentStep] = {}
            for aid in list(env.pos):
                d = policies[aid].decide(env, aid)
                steps[aid] = AgentStep(d.action, list(d.plan), d.dist, dict(d.meta))

            for p in pending:
                if p["rv"] is None:
                    with_plan = [(aid, st) for aid, st in steps.items()
                                 if st.plan]
                    if not with_plan:
                        continue
                    ok = all(plan_valid(env, aid, st.plan,
                                        budget=horizon - t)
                             for aid, st in with_plan)
                    if ok:
                        p["rv"] = True
                        rec.recovery[p["idx"]] = True

            if t in intent_times and env.pos:
                focal = _focal_agent(env, policies)
                other = next((a for a in env.pos if a != focal), None)
                if other is None:
                    other = focal
                samples = []
                for v in range(cfg.V):
                    text = _intention_text(other, v)
                    for s in range(cfg.S):
                        d = policies[focal].decide(env, focal, intentions=text)
                        samples.append((v, d.action or "WAIT"))
                rec.intention_probes.append({"t": t, "agent": focal,
                                             "samples": samples})
            if t in repeat_times and env.pos:
                focal = _focal_agent(env, policies)
                dists = []
                for q in range(cfg.Q):
                    d = policies[focal].decide(env, focal,
                                               seed=seed + 101 * q + 7)
                    dists.append(d.dist)
                rec.repeat_probes.append({"t": t, "agent": focal, "dists": dists})

            rec.events.append(StepEvent(t, steps, perturbation=applied_now))
            env.step({aid: st.action for aid, st in steps.items()})

        rec.success = bool(getattr(env, "success", False))
        rec.steps = env.t
        records.append(rec)
        if on_episode is not None:
            on_episode(ep + 1, cfg.n_ep)
    return records

