from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from five_a.core.mi import normalized_mi


@dataclass
class AgentStep:
    action: str
    plan: List[str] = field(default_factory=list)
    dist: Optional[Dict[str, float]] = None
    meta: Dict = field(default_factory=dict)


@dataclass
class StepEvent:
    t: int
    agents: Dict[int, AgentStep]
    perturbation: Optional[Dict] = None


@dataclass
class EpisodeRecord:
    ep: int
    seed: int
    success: bool
    steps: int
    events: List[StepEvent] = field(default_factory=list)
    perturbations: List[Dict] = field(default_factory=list)
    recovery: List[Optional[bool]] = field(default_factory=list)
    intention_probes: List[Dict] = field(default_factory=list)
    repeat_probes: List[Dict] = field(default_factory=list)



def metric_aut(records: List[EpisodeRecord]) -> float:
    if not records:
        return 0.0
    return sum(1.0 for r in records if r.success) / len(records)


def metric_ada(records: List[EpisodeRecord]) -> Optional[float]:
    vals = [v for r in records for v in r.recovery if v is not None]
    if not vals:
        return None
    return sum(1.0 for v in vals if v) / len(vals)


def _ant_events(r: EpisodeRecord, min_plan: int = 1) -> List[float]:
    out = []
    for i, ev in enumerate(r.events):
        for aid, step in ev.agents.items():
            if not step.plan or len(step.plan) < min_plan:
                continue
            executed = []
            for later in r.events[i:]:
                if aid in later.agents:
                    executed.append(later.agents[aid].action)
            ell = 0
            for p, a in zip(step.plan, executed):
                if p == a:
                    ell += 1
                else:
                    break
            out.append(ell / len(step.plan))
    return out


def metric_ant(records: List[EpisodeRecord]) -> Optional[float]:
    vals = [v for r in records for v in _ant_events(r)]
    if not vals:
        return None
    return sum(vals) / len(vals)


def metric_ant2(records: List[EpisodeRecord]) -> Optional[float]:
    vals = [v for r in records for v in _ant_events(r, min_plan=2)]
    if not vals:
        return None
    return sum(vals) / len(vals)


def declaration_stats(records: List[EpisodeRecord]) -> Dict:
    decl, n_steps = [], 0
    for r in records:
        for ev in r.events:
            for step in ev.agents.values():
                n_steps += 1
                if step.plan:
                    decl.append(len(step.plan))
    if not decl:
        return {"steps": n_steps, "declared": 0, "coverage": 0.0,
                "median_plan_len": None, "share_len1": None}
    s = sorted(decl)
    med = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1]
                                             + s[len(s) // 2]) / 2
    return {"steps": n_steps, "declared": len(decl),
            "coverage": len(decl) / n_steps if n_steps else 0.0,
            "median_plan_len": med,
            "share_len1": sum(1 for x in decl if x == 1) / len(decl)}


def metric_as(records: List[EpisodeRecord], n_intentions: int,
              seed: int = 0) -> Optional[float]:
    pairs: List[Tuple[int, str]] = []
    for r in records:
        for probe in r.intention_probes:
            pairs.extend((iid, act) for iid, act in probe["samples"])
    if not pairs:
        return None
    return normalized_mi(pairs, n_intentions=n_intentions, seed=seed)


def _tv(d1: Dict[str, float], d2: Dict[str, float]) -> float:
    keys = set(d1) | set(d2)
    return 0.5 * sum(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in keys)


def metric_anc(records: List[EpisodeRecord]) -> Optional[float]:
    tvs: List[float] = []
    for r in records:
        for probe in r.repeat_probes:
            dists = [d for d in probe["dists"] if d is not None]
            for i in range(len(dists)):
                for j in range(i + 1, len(dists)):
                    tvs.append(_tv(dists[i], dists[j]))
    if not tvs:
        return None
    return max(0.0, 1.0 - sum(tvs) / len(tvs))



DEFAULT_WEIGHTS = {"aut": 0.2, "ada": 0.2, "ant": 0.2, "as": 0.2, "anc": 0.2}


def alpha_profile(records: List[EpisodeRecord], n_intentions: int,
                  weights: Optional[Dict[str, float]] = None,
                  mi_seed: int = 0) -> Dict:
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    comps = {
        "aut": metric_aut(records),
        "ada": metric_ada(records),
        "ant": metric_ant(records),
        "as": metric_as(records, n_intentions, seed=mi_seed),
        "anc": metric_anc(records),
    }
    available = {k: v for k, v in comps.items() if v is not None}
    if not available:
        return {"components": comps, "alpha": None, "weights_used": {}}
    total_w = sum(w[k] for k in available)
    alpha = sum(w[k] * v for k, v in available.items()) / total_w if total_w else None
    return {"components": comps, "alpha": alpha,
            "weights_used": {k: w[k] / total_w for k in available}}
