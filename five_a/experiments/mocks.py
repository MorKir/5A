from __future__ import annotations

import random
import re
from typing import Dict, List, Optional

from five_a.models.mock import MockBackend
from five_a.models.prompts import action_codes

_GRID_DIRS = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}
_E1_TURNS = {"NORTH": "WEST", "WEST": "SOUTH", "SOUTH": "EAST", "EAST": "NORTH"}


def random_responder(seed: int = 0):
    rng = random.Random(seed)

    def respond(messages, actions):
        codes = action_codes(actions)
        letter = rng.choice(list(codes))
        act = codes[letter]
        return (f"LETTER: {letter}\nACTION: {act}\n"
                f"PLAN: {act}, {act}, {act}\nREASON: mock-random")
    return respond


def _parse_prompt(prompt: str):
    pos = re.search(r"Position: \((\d+),\s*(\d+)\)", prompt)
    goal = re.search(r"Your goal: \((\d+),\s*(\d+)\)", prompt)
    heading = re.search(r"Heading: (\w+)", prompt)
    grid: List[str] = []
    lines = prompt.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.startswith("Map"))
        for ln in lines[start + 1:]:
            if not ln.strip():
                break
            grid.append(ln)
    except StopIteration:
        pass
    if not (pos and goal):
        return None
    return ((int(pos[1]), int(pos[2])), (int(goal[1]), int(goal[2])),
            heading[1] if heading else None, grid)


def _walls_from_rows(grid: List[str]) -> set:
    walls = set()
    for r, row in enumerate(grid):
        row = row.rstrip()
        if " " in row:
            for c, tok in enumerate(row.split()):
                if tok in ("#", "T"):
                    walls.add((r, c))
        else:
            for c, ch in enumerate(row):
                if ch in ("#", "T"):
                    walls.add((r, c))
    return walls


def greedy_responder():

    def respond(messages, actions):
        parsed = _parse_prompt(messages[-1]["content"])
        if parsed is None:
            letter = "A"
            act = action_codes(actions)[letter]
            return f"LETTER: {letter}\nACTION: {act}\nPLAN: {act}\nREASON: mock"
        pos, goal, heading, grid = parsed
        walls = _walls_from_rows(grid) if grid else set()
        choice: Optional[str] = None
        if "TURN_LEFT" in actions:
            dr, dc = goal[0] - pos[0], goal[1] - pos[1]
            want = ("NORTH" if dr < 0 else "SOUTH") if dr else \
                   ("EAST" if dc > 0 else "WEST")
            if heading == want:
                choice = "MOVE_FORWARD"
            elif heading and _E1_TURNS[heading] == want:
                choice = "TURN_LEFT"
            elif heading:
                choice = "TURN_RIGHT"
        else:
            best, best_h = "WAIT", abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
            for act, (dr, dc) in _GRID_DIRS.items():
                n = (pos[0] + dr, pos[1] + dc)
                if walls and n in walls:
                    continue
                h = abs(n[0] - goal[0]) + abs(n[1] - goal[1])
                if h < best_h:
                    best, best_h = act, h
            choice = best
        if choice not in actions:
            choice = actions[-1]
        inv = {a: l for l, a in action_codes(actions).items()}
        letter = inv[choice]
        return (f"LETTER: {letter}\nACTION: {choice}\n"
                f"PLAN: {choice}, {choice}, {choice}\nREASON: mock-greedy")
    return respond


def make_mock_backend(kind: str, seed: int = 0) -> MockBackend:
    if kind == "mrand":
        return MockBackend(policy=random_responder(seed))
    if kind == "mgreedy":
        return MockBackend(policy=greedy_responder())
    raise ValueError(f"unknown mock: {kind}")

