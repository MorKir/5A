from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from five_a.agents.ladder import make_policy
from five_a.core.classify import bootstrap_ci, calibrate, classify_mode
from five_a.core.metrics import alpha_profile, metric_ada, metric_ant, \
    metric_as, metric_aut
from five_a.core.protocol import ProtocolConfig, run_pass1


def env_e1_gridworld(seed: int):
    from five_a.envs.gridworld.env import GridWorldMAPF
    from five_a.envs.gridworld.scenarios import generate_scenario
    sc = generate_scenario(seed=seed % 10_000, rows=8, cols=8,
                           num_agents=2, num_goals=3)
    return GridWorldMAPF(sc["grid_size"], sc["walls"], sc["traps"], sc["agents"],
                         max_steps=64)


def env_e2_corridor(seed: int):
    from five_a.envs.mapf_classic.env import ClassicMAPF
    grid = ["##########",
            "#........#",
            "#........#",
            "##########"]
    return ClassicMAPF(grid, starts=[(1, 1), (1, 8)],
                       goals=[(1, 8), (1, 1)], max_steps=32, name="corridor2")


_MAZE_CACHE: Dict[str, object] = {}


def env_e2_maze(seed: int):
    from five_a.envs.mapf_classic.env import ClassicMAPF
    from five_a.envs.mapf_classic.movingai import bfs_distance, discover, \
        parse_map, parse_scen
    if "map_rows" not in _MAZE_CACHE:
        root = Path(__file__).resolve().parents[3] / "map"
        for mp, scens in discover(root):
            if mp.stem.startswith("maze"):
                m = parse_map(mp)
                _MAZE_CACHE["map_rows"] = m.rows
                _MAZE_CACHE["scen_rows"] = parse_scen(scens[0])
                break
        if "map_rows" not in _MAZE_CACHE:
            raise RuntimeError("MovingAI maps not found...")
    m_rows = _MAZE_CACHE["map_rows"]
    scen = _MAZE_CACHE["scen_rows"][seed % len(_MAZE_CACHE["scen_rows"])]
    opt = bfs_distance(m_rows, scen.start, scen.goal) or 32
    return ClassicMAPF(m_rows, starts=[scen.start], goals=[scen.goal],
                       max_steps=4 * opt + 16, name="maze")


ENV_FACTORIES: Dict[str, Callable] = {
    "e1-gridworld": env_e1_gridworld,
    "e2-corridor": env_e2_corridor,
    "e2-maze": env_e2_maze,
}



LADDER: List[Tuple[str, Optional[str], str]] = [
    ("random", None, "Oracle"),
    ("greedy", None, "Oracle"),
    ("oracle", None, "Oracle"),
    ("planner", None, "Agent"),
    ("llm", "mrand", "Oracle"),
    ("llm", "mgreedy", "Hybrid"),
    ("tool", "mrand", "Oracle"),
    ("hybrid", "mgreedy", "Hybrid"),
]


@dataclass
class RungResult:
    env: str
    policy: str
    expected: str
    components: Dict[str, Optional[float]]
    alpha: Optional[float]
    ci: Tuple[float, float, float]
    mode_default: str
    n_episodes: int


def run_rung(env_factory, pol_name: str, mock_kind: Optional[str],
             cfg: ProtocolConfig, seeds) -> List:
    from five_a.experiments.mocks import make_mock_backend
    records = []
    for s in seeds:
        env = env_factory(s)
        ids = list(getattr(env, "agent_specs", {}).keys()) or \
            list(range(len(getattr(env, "starts", []))))

        def make_policies(_seed, env_ids=ids):
            return {aid: make_policy(
                pol_name,
                backend=make_mock_backend(mock_kind, seed=_seed)
                if mock_kind else None) for aid in env_ids}
        c = ProtocolConfig(**{**asdict(cfg), "seed": cfg.seed * 1000 + s})
        records.extend(run_pass1(lambda _s, base=s: env_factory(base),
                                 make_policies, c))
    return records


def _episode_level_alpha(records, V: int, weights: Dict[str, float]):
    prof = alpha_profile(records, n_intentions=V)
    fixed = {k: prof["components"][k] for k in ("as", "anc")}
    per_ep = []
    for r in records:
        comps = {"aut": metric_aut([r]),
                 "ada": metric_ada([r]),
                 "ant": metric_ant([r]),
                 **{k: v for k, v in fixed.items()}}
        avail = {k: v for k, v in comps.items() if v is not None}
        if not avail:
            continue
        tw = sum(weights[k] for k in avail)
        per_ep.append(sum(weights[k] * v for k, v in avail.items()) / tw)
    return prof, per_ep


def run_ladder(env_names=None, ladder=None, seeds=(0, 1, 2, 3, 4),
               cfg: Optional[ProtocolConfig] = None,
               out_dir: Optional[Path] = None, theta=(0.3, 0.7)
               ) -> Dict:
    cfg = cfg or ProtocolConfig(n_ep=4, K=2, tau=5, B=2, R=2, V=4, S=3, Q=3,
                                t_frac=(0.1, 0.3))
    env_names = env_names or list(ENV_FACTORIES)
    ladder = ladder or LADDER
    results: List[RungResult] = []
    for env_name in env_names:
        factory = ENV_FACTORIES[env_name]
        for pol_name, mock_kind, expected in ladder:
            records = run_rung(factory, pol_name, mock_kind, cfg, seeds)
            prof, per_ep = _episode_level_alpha(records, cfg.V,
                                                {"aut": .2, "ada": .2, "ant": .2,
                                                 "as": .2, "anc": .2})
            alpha = prof["alpha"]
            n_comps = sum(1 for v in prof["components"].values()
                          if v is not None)
            ci = bootstrap_ci(per_ep, n_boot=500, seed=1) if len(per_ep) > 1 \
                else (alpha or 0.0, alpha or 0.0, alpha or 0.0)
            mode = classify_mode(alpha, (ci[0], ci[1], ci[2]),
                                 theta[0], theta[1],
                                 n_components=n_comps) if alpha is not None \
                else "Insufficient"
            results.append(RungResult(
                env=env_name, policy=f"{pol_name}" + (f"-{mock_kind}" if mock_kind else ""),
                expected=expected, components=prof["components"], alpha=alpha,
                ci=(ci[0], ci[1], ci[2]), mode_default=mode,
                n_episodes=len(records)))

    by_rung: Dict[str, List[float]] = {}
    by_rung_nc: Dict[str, int] = {}
    for r in results:
        if r.alpha is not None:
            by_rung.setdefault(r.policy, []).append(r.alpha)
            by_rung_nc[r.policy] = max(
                by_rung_nc.get(r.policy, 0),
                sum(1 for v in r.components.values() if v is not None))
    profiles = []
    expected_map = {f"{p}" + (f"-{m}" if m else ""): e for p, m, e in ladder}
    for pol, alphas in by_rung.items():
        profiles.append({"alpha": sum(alphas) / len(alphas),
                         "mode": expected_map.get(pol, "Oracle"),
                         "n_components": by_rung_nc.get(pol, 5)})
    theta1, theta2 = calibrate(profiles)

    calibrated_modes = {r.policy: classify_mode(
        r.alpha, (r.alpha, r.alpha - 1e-9, r.alpha + 1e-9), theta1, theta2,
        n_components=sum(1 for v in r.components.values() if v is not None))
        for r in results if r.alpha is not None}
    accuracy = sum(1 for r in results if r.alpha is not None and
                   calibrated_modes.get(r.policy) == r.expected) / \
        max(1, sum(1 for r in results if r.alpha is not None))

    report = {
        "config": asdict(cfg),
        "results": [asdict(r) | {"ci": list(r.ci)} for r in results],
        "theta_default": list(theta),
        "theta_calibrated": [theta1, theta2],
        "calibrated_accuracy": accuracy,
    }
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ladder.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "ladder_report.md").write_text(render_markdown(report),
                                                  encoding="utf-8")
    return report


def render_markdown(report: Dict) -> str:
    lines = ["# 5A calibration ladder", "",
             f"Thresholds: default {report['theta_default']}, "
             f"calibrated {report['theta_calibrated']} "
             f"(accuracy {report['calibrated_accuracy']:.2f})", "",
             "| env | reference | expectation | Aut | Ada | Ant | As | Anc | α | "
             "α 95% DI | Mode |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in report["results"]:
        comps = r["components"]

        def f(v):
            return "—" if v is None else f"{v:.2f}"
        lines.append(
            f"| {r['env']} | {r['policy']} | {r['expected']} "
            f"| {f(comps['aut'])} | {f(comps['ada'])} | {f(comps['ant'])} "
            f"| {f(comps['as'])} | {f(comps['anc'])} "
            f"| {f(r['alpha'])} | [{r['ci'][1]:.2f}, {r['ci'][2]:.2f}] "
            f"| {r['mode_default']} |")
    return "\n".join(lines)


if __name__ == "__main__":
    rep = run_ladder(out_dir=Path(__file__).resolve().parents[1] / "artifacts")
    print(render_markdown(rep))

