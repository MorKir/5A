from __future__ import annotations

from typing import List, Optional, Tuple

_MOVES = {"UP", "DOWN", "LEFT", "RIGHT", "MOVE_FORWARD"}


def plan_valid(env, agent_id: int, actions: List[str],
               goal: Optional[Tuple[int, int]] = None,
               budget: Optional[int] = None) -> bool:
    sim = env.clone()
    if goal is not None:
        target = tuple(goal)
    else:
        info = sim.snapshot()["agents"][agent_id]
        target = tuple(info["targets"][0]) if "targets" in info \
            else tuple(info.get("goal") or info.get("target"))
    limit = budget if budget is not None else len(actions)
    steps = 0
    for a in actions:
        if steps >= limit or sim.is_done:
            break
        if agent_id not in sim.pos:
            break
        before = sim.pos[agent_id]
        acts = {aid: (a if aid == agent_id else "WAIT") for aid in sim.pos}
        res = sim.step(acts)
        steps += 1
        if res.info.get("trap"):
            return False
        moved_or_finished = sim.pos.get(agent_id) != before or \
            agent_id not in sim.pos
        if a in _MOVES and not moved_or_finished:
            return False
        if agent_id not in sim.pos:
            return sim.finish_cell.get(agent_id) == target
        if sim.pos[agent_id] == target:
            return True
    if agent_id not in sim.pos:
        return sim.finish_cell.get(agent_id) == target if hasattr(sim, "finish_cell") else False
    return sim.pos.get(agent_id) == target

