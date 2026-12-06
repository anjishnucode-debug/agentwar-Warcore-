"""Game-agnostic action selection orchestration."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from agent.fallback import choose_fallback, NoLegalActionsError

Action = TypeVar("Action")
Observation = TypeVar("Observation")
Scorer = Callable[[Observation, Action], float]


class DecisionEngine:
    """Select a legal action using a supplied scoring function.

    The engine deliberately knows nothing about the game's state schema.
    """

    def __init__(self, scorer: Scorer, fallback: Callable[[Sequence[Action]], Action] = choose_fallback):
        self.scorer = scorer
        self.fallback = fallback

    def choose_action(self, observation: Observation, legal_actions: Sequence[Action]) -> Action:
        if not legal_actions:
            raise NoLegalActionsError("The caller supplied no legal actions.")

        best_action: Action | None = None
        best_score = -math.inf

        try:
            for action in legal_actions:
                score = float(self.scorer(observation, action))
                if not math.isfinite(score):
                    continue
                if score > best_score:
                    best_score = score
                    best_action = action
        except Exception:
            # Fail closed to a known legal action rather than crashing the caller.
            return self.fallback(legal_actions)

        if best_action is None:
            return self.fallback(legal_actions)
        return best_action
