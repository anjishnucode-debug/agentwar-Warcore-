"""Greedy strategy backed by a caller-provided evaluator."""
from collections.abc import Sequence
from typing import Callable, TypeVar

A = TypeVar("A")
O = TypeVar("O")


def choose_greedy(observation: O, legal_actions: Sequence[A],
                  score_action: Callable[[O, A], float]) -> A:
    if not legal_actions:
        raise ValueError("legal_actions must not be empty")
    return max(legal_actions, key=lambda action: score_action(observation, action))
