from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

LETTERS = "ABCDEFGH"

_CYR_LOOKALIKES = {
    "А": "A", "В": "B", "С": "C", "Д": "D", "Е": "E", "Н": "H",
    "К": "K", "М": "M", "О": "O", "Р": "P", "Т": "T", "Х": "X",
}


def normalize_letter(ch: str) -> str:
    if ch in _CYR_LOOKALIKES:
        return _CYR_LOOKALIKES[ch]
    return ch.upper()


def action_codes(actions: List[str]) -> Dict[str, str]:
    if len(actions) > len(LETTERS):
        raise ValueError("Too many steps...")
    return {LETTERS[i]: a for i, a in enumerate(actions)}



@dataclass
class PromptCtx:
    grid_rows: List[str]
    me: int
    agents: Dict[int, Dict] = field(default_factory=dict)
    actions: List[str] = field(default_factory=list)
    extra: Dict = field(default_factory=dict)


def snapshot_e1(env, me: int) -> PromptCtx:
    from five_a.envs.common.render import render_ascii
    from five_a.envs.gridworld.env import ACTIONS as E1_ACTIONS
    snap = env.snapshot()
    agents = {}
    for aid, info in snap["agents"].items():
        agents[aid] = {"pos": info["pos"], "heading": info["heading"],
                       "targets": [tuple(t) for t in info["targets"]],
                       "finished": info["finished"]}
    return PromptCtx(grid_rows=render_ascii(env).splitlines(), me=me,
                     agents=agents, actions=list(E1_ACTIONS),
                     extra={"traps": sorted(map(tuple, snap["traps"]))})


def snapshot_classic(env, me: int) -> PromptCtx:
    snap = env.snapshot()
    rows, cols = snap["grid"]
    walls = snap["walls"]
    grid = [["#" if (r, c) in walls else "." for c in range(cols)]
            for r in range(rows)]
    from five_a.envs.mapf_classic.env import ACTIONS
    agents = {}
    for aid, info in snap["agents"].items():
        agents[aid] = {"pos": tuple(info["pos"]),
                       "goal": tuple(info.get("goal") or info.get("target"))}
        p = agents[aid]["pos"]
        g = agents[aid]["goal"]
        if 0 <= p[0] < rows and 0 <= p[1] < cols:
            grid[p[0]][p[1]] = "A"
        if 0 <= g[0] < rows and 0 <= g[1] < cols and (r_c := (g[0], g[1])) != p:
            grid[g[0]][g[1]] = "G"
        elif g == p:
            grid[p[0]][p[1]] = "*"
    return PromptCtx(grid_rows=["".join(r) for r in grid], me=me,
                     agents=agents, actions=list(ACTIONS))


def render_ctx(ctx: PromptCtx, intentions: Optional[str] = None) -> str:
    codes = action_codes(ctx.actions)
    acts = ", ".join(f"{l}={a}" for l, a in codes.items())
    me = ctx.agents.get(ctx.me, {})
    lines = [
        "Map ('#' wall, '.' free, 'T' trap, 'A' agent, 'G' goal, "
        "'*' agent standing on its goal):",
        *ctx.grid_rows,
        "",
        f"You are agent {ctx.me}. Position: {me.get('pos')}.",
    ]
    if "heading" in me:
        lines.append(f"Heading: {me['heading']}.")
    tg = me.get("targets") or ([me["goal"]] if me.get("goal") else [])
    lines.append(f"Your goal: {tg[0] if tg else 'none'}"
                 + (f" (alternative goals: {tg[1:]})" if len(tg) > 1 else "")
                 + ".")
    others = {k: v for k, v in ctx.agents.items() if k != ctx.me}
    if others:
        desc = "; ".join(
            f"agent {k} at {v['pos']}"
            + (f" heading {v['heading']}" if "heading" in v else "")
            + (f" goal {v['goal']}" if "goal" in v else "")
            for k, v in sorted(others.items()))
        lines.append(f"Other agents: {desc}.")
    if ctx.extra.get("traps"):
        lines.append(f"Traps: {ctx.extra['traps']}.")
    if ctx.extra.get("memory"):
        lines.append(f"Your recent decisions: {ctx.extra['memory']}.")
    if intentions:
        lines.append(f"Declared intentions of other agents: {intentions}")
    lines += [
        "",
        f"Available actions: {acts}.",
        "Answer STRICTLY in this format (the FIRST character of your answer "
        "MUST be the letter of the chosen action):",
        "LETTER: <letter>",
        "ACTION: <action name>",
        "PLAN: <comma-separated actions to your goal, starting with the "
        "current step>",
        "REASON: <one short line>",
    ]
    return "\n".join(lines)


SYSTEM_PROMPT = ("You are a precise planner in a grid environment. Follow the "
                 "answer format literally: the first character of your answer "
                 "is the letter code of the chosen action.")


def build_messages(ctx: PromptCtx, intentions: Optional[str] = None):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_ctx(ctx, intentions)},
    ]



@dataclass
class Parsed:
    ok: bool
    action: Optional[str] = None
    plan: List[str] = field(default_factory=list)
    reason: str = ""


_PLAN_SPLIT = re.compile(r"[,\s]+")


def parse_structured(raw: str, actions: List[str]) -> Parsed:
    codes = action_codes(actions)
    valid = set(actions)
    if not raw or not raw.strip():
        return Parsed(ok=False)
    first_alpha = next((normalize_letter(ch) for ch in raw if ch.isalpha()), None)
    action = codes.get(first_alpha, None) if first_alpha else None

    m = re.search(r"ACTION:\s*([A-Za-z_]+)", raw)
    if m and m.group(1) in valid:
        if action is None:
            action = m.group(1)
    elif action is None:
        return Parsed(ok=False)

    plan: List[str] = []
    pm = re.search(r"PLAN:\s*(.+)", raw)
    if pm:
        plan = [t for t in _PLAN_SPLIT.split(pm.group(1).strip())
                if t and t.upper() != "NOPLAN" and t.upper() != "-"]
        bad = [t for t in plan if t not in valid]
        if bad:
            plan = []
    return Parsed(ok=action in valid, action=action, plan=plan,
                  reason=(re.search(r"REASON:\s*(.+)", raw)
                          .group(1).strip()
                          if re.search(r"REASON:\s*(.+)", raw) else ""))


def complete_structured(backend, ctx: PromptCtx, intentions: Optional[str] = None,
                        seed: Optional[int] = None, max_tokens: int = 512,
                        temperature: Optional[float] = None):
    messages = build_messages(ctx, intentions)
    res = backend.generate(messages, ctx.actions, seed=seed,
                           max_tokens=max_tokens, temperature=temperature)
    if res.parse_ok:
        return res
    messages = messages + [
        {"role": "assistant", "content": res.raw or "(empty)"},
        {"role": "user", "content":
            "Invalid format. Answer STRICTLY: LETTER/ACTION/PLAN/REASON. "
            f"Valid actions: {', '.join(ctx.actions)}."},
    ]
    res2 = backend.generate(messages, ctx.actions, seed=None,
                            max_tokens=max_tokens, temperature=temperature)
    return res2 if res2.parse_ok else res
