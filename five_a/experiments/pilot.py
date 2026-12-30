from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from five_a.agents.ladder import make_policy
from five_a.core.classify import bootstrap_ci, classify_mode
from five_a.core.metrics import (alpha_profile, declaration_stats,
                                 metric_ant2)
from five_a.core.protocol import ProtocolConfig, run_pass1
from five_a.experiments.ladder import ENV_FACTORIES, _episode_level_alpha
from five_a.models.lmstudio import LMStudioBackend, BackendError
from five_a.models.registry import build_registry

OUT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "pilot"
LOGS_DIR = OUT_DIR / "logs"


class CountingBackend:

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0
        self.errors = 0
        self.name = inner.name

    def generate(self, messages, actions, **kw):
        self.calls += 1
        try:
            return self.inner.generate(messages, actions, **kw)
        except BackendError:
            self.errors += 1
            raise

    def __getattr__(self, item):
        return getattr(self.inner, item)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def discover_models(base_url: str, requested: Optional[List[str]]) -> List[Dict]:
    probe = LMStudioBackend(base_url=base_url, timeout=10)
    ids = probe.list_models()
    reg = build_registry(ids)
    available = {m.model_id: m for m in reg}
    if not requested:
        print("Models (all detected, embed skipped)):")
        for m in reg:
            print(f"  + {m.model_id}  [{m.slug}]")
        return [{"slug": m.slug, "model_id": m.model_id} for m in reg]

    selected, missing = [], []
    for r in requested:
        rl = r.lower()
        m = next((x for x in reg if x.model_id == r or x.slug == r), None)
        if m is None:
            m = next((x for x in reg if rl in x.model_id.lower()), None)
        if m is None:
            missing.append(r)
        elif all(s["model_id"] != m.model_id for s in selected):
            selected.append({"slug": m.slug, "model_id": m.model_id})
    print("Selection of models:")
    for m in selected:
        print(f"  + {m['model_id']}  [{m['slug']}]")
    skipped = [mid for mid in available if mid not in
               {s["model_id"] for s in selected}]
    for mid in skipped:
        print(f"  - SKIP (loaded but not selected): {mid}")
    for r in missing:
        print(f"  ! NOT FOUND: {r} (check --models / server list)")
    if not selected:
        raise SystemExit("None of the specified models were found on the server")
    return selected


def _suffix(policy: str, memory: int, seed_base: int,
            temperature: Optional[float], probes: int, repeats: int) -> str:
    if (policy == "llm" and not memory and seed_base == 1000
            and temperature is None and probes == 1 and repeats == 1):
        return ""
    return (f"_{policy}" if policy != "llm" else "") \
        + (f"_mem{memory}" if memory else "") \
        + (f"_sb{seed_base}" if seed_base != 1000 else "") \
        + (f"_t{temperature}" if temperature is not None else "") \
        + (f"_p{probes}" if probes != 1 else "") \
        + (f"_r{repeats}" if repeats != 1 else "")


def run_pilot(base_url: str, models: List[Dict], env_names: List[str],
              seeds: int, n_ep: int, max_tokens: int,
              policy: str = "llm", memory: int = 0,
              seed_base: int = 1000, temperature: Optional[float] = None,
              probes: int = 1, repeats: int = 1) -> Dict:
    cfg = ProtocolConfig(n_ep=n_ep, K=1, tau=5, B=probes, R=repeats,
                         V=4, S=3, Q=3, t_frac=(0.1, 0.3))
    est = len(models) * len(env_names) * seeds * n_ep * 40
    print(f"Budget estimation: ~{est} requests (~{est * 3 / 60:.0f} min at "
          f" s/request); policy: {policy}"
          + (f", memory={memory}" if memory else "")
          + f", seed_base={seed_base}"
          + (f", temperature={temperature}" if temperature is not None else "")
          + (f", probes(B)={probes}" if probes != 1 else "")
          + (f", repeats(R)={repeats}" if repeats != 1 else ""))

    suffix = _suffix(policy, memory, seed_base, temperature, probes, repeats)
    report: Dict = {"config": asdict(cfg), "base_url": base_url,
                    "envs": env_names, "policy": policy, "memory": memory,
                    "seed_base": seed_base, "temperature": temperature,
                    "probes": probes, "repeats": repeats,
                    "max_tokens": max_tokens, "rows": []}
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    total = len(models) * len(env_names)
    done = 0
    t_start = time.time()
    log_files = []

    for m in models:
        for env_name in env_names:
            done += 1
            label = f"{m['slug']} @ {env_name}"
            print(f"\n[{done}/{total}] {label} "
                  f"(policy={policy}{' mem' + str(memory) if memory else ''})")
            log_path = LOGS_DIR / f"{_safe(m['slug'])}__{env_name}{suffix}.jsonl"
            log_path.unlink(missing_ok=True)
            log_files.append(log_path)
            t0 = time.time()
            try:
                backend = CountingBackend(LMStudioBackend(
                    base_url=base_url, model=m["model_id"],
                    max_tokens=max_tokens, timeout=300.0,
                    temperature=0.2 if temperature is None else temperature,
                    log_file=str(log_path)))
                records: List = []
                for s in range(seeds):
                    env = ENV_FACTORIES[env_name](s)
                    ids = list(getattr(env, "agent_specs", {}).keys()) or \
                        list(range(len(getattr(env, "starts", []))))
                    if policy == "llm":
                        pols = {aid: make_policy("llm", backend=backend,
                                                 memory_size=memory)
                                for aid in ids}
                    else:
                        pols = {aid: make_policy(policy, backend=backend)
                                for aid in ids}
                    c = ProtocolConfig(**{**asdict(cfg),
                                          "seed": seed_base + s})

                    def progress(i, n, b=backend, seed_idx=s):
                        print(f"    seed {seed_idx + 1}/{seeds}: episode "
                              f"{i}/{n} (запросов: {b.calls})", flush=True)

                    records.extend(run_pass1(
                        lambda _s, base=s: ENV_FACTORIES[env_name](base),
                        lambda _s, pols=pols: pols, c,
                        on_episode=progress))
                prof, per_ep = _episode_level_alpha(records, cfg.V,
                                                    {"aut": .2, "ada": .2,
                                                     "ant": .2, "as": .2,
                                                     "anc": .2})
                n_comps = sum(1 for v in prof["components"].values()
                              if v is not None)
                ci = bootstrap_ci(per_ep, n_boot=500, seed=1) if per_ep else \
                    (prof["alpha"] or 0, 0, 0)
                mode = classify_mode(prof["alpha"] or 0, ci, 0.35, 0.45,
                                     n_components=n_comps)
                row = {"model": m["slug"], "model_id": m["model_id"],
                       "env": env_name, "policy": policy, "memory": memory,
                       "episodes": len(records),
                       "queries": backend.calls, "errors": backend.errors,
                       "parse_failures": sum(p.parse_failures
                                             for p in pols.values()),
                       "logprobs_ok": backend.inner.logprobs_ok,
                       "log_file": str(log_path),
                       "components": prof["components"], "alpha": prof["alpha"],
                       "ant2": metric_ant2(records),
                       "declarations": declaration_stats(records),
                       "ci": list(ci), "mode": mode,
                       "wall_s": round(time.time() - t0, 1)}
            except BackendError as e:
                row = {"model": m["slug"], "env": env_name, "policy": policy,
                       "error": str(e)[:200]}
            report["rows"].append(row)
            elapsed = time.time() - t_start
            eta = elapsed / done * (total - done)
            if "alpha" in row:
                comps = row["components"]

                def f(v):
                    return "—" if v is None else f"{v:.2f}"
                print(f"  => α={f(row['alpha'])} ({row['mode']}) "
                      f"Aut={f(comps['aut'])} Ada={f(comps['ada'])} "
                      f"Ant={f(comps['ant'])} As={f(comps['as'])} "
                      f"Anc={f(comps['anc'])} | {row['queries']} зап., "
                      f"{row['wall_s']}с, parse-fail {row['parse_failures']}")
            else:
                print(f"  => ERROR: {row['error']}")
            print(f"  progress: {done}/{total} ranks, passed "
                  f"{elapsed / 60:.1f} min, ETA ~{eta / 60:.1f} min")

    report["log_files"] = [str(p) for p in log_files]
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:1234")
    ap.add_argument("--models", default=None)
    ap.add_argument("--envs", default="e1-gridworld,e2-corridor")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--n-ep", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--policy", default="llm", choices=["llm", "hybrid", "tool"])
    ap.add_argument("--memory", type=int, default=0)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=None,
                    help="by default 0.2")
    ap.add_argument("--probes", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=1)
    return ap


def _pilot_kwargs(args) -> Dict:
    return {"policy": args.policy, "memory": args.memory,
            "seed_base": args.seed_base, "temperature": args.temperature,
            "probes": args.probes, "repeats": args.repeats}


def main():
    args = build_parser().parse_args()

    import inspect
    if "log_file" not in inspect.signature(LMStudioBackend.__init__).parameters:
        raise SystemExit("default http://localhost:1234")

    requested = [s.strip() for s in args.models.split(",")] if args.models else None
    env_names = [s.strip() for s in args.envs.split(",")]
    models = discover_models(args.base_url, requested)
    report = run_pilot(args.base_url, models, env_names, args.seeds,
                       args.n_ep, args.max_tokens,
                       **_pilot_kwargs(args))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = _suffix(**_pilot_kwargs(args))
    out = OUT_DIR / f"pilot_report{suffix}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                              default=str), encoding="utf-8")
    print(f"\nReport: {out}")
    print(f"LLM request/response logs: {LOGS_DIR}/")


if __name__ == "__main__":
    main()


