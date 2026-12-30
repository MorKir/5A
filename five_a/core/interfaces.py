from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple



@dataclass(frozen=True)
class Collision:
    kind: str
    participants: Tuple[int, ...]
    cell: Optional[Tuple[int, int]] = None


@dataclass
class StepResult:
    rewards: Dict[int, float]
    finished_now: Set[int] = field(default_factory=set)
    collisions: List[Collision] = field(default_factory=list)
    done: bool = False
    info: Dict = field(default_factory=dict)


class EnvLike(ABC):

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> Dict:
        """Reset to the beginning of the episode; returns observations/info."""

    @abstractmethod
    def step(self, actions: Dict[int, str]) -> StepResult:
        """Simultaneous step of active agents."""

    @abstractmethod
    def clone(self) -> "EnvLike":
        """Independent copy (environment model M_E)."""

    @property
    @abstractmethod
    def active_agents(self) -> List[int]:
        """IDs of agents that haven't yet finished."""

    @property
    @abstractmethod
    def is_done(self) -> bool: ...



@dataclass
class GenResult:
    action: Optional[str]
    plan: List[str]
    dist: Optional[Dict[str, float]]
    raw: str = ""
    parse_ok: bool = True


class LLMBackend(ABC):

    name: str = "abstract"
    logprobs_ok: Optional[bool] = None

    @abstractmethod
    def generate(self, messages: List[Dict], actions: List[str],
                 seed: Optional[int] = None, max_tokens: Optional[int] = None,
                 temperature: Optional[float] = None) -> GenResult: ...



