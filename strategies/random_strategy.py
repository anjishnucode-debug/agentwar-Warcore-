"""Random legal-action baseline with an injectable RNG."""
import random
from collections.abc import Sequence
from typing import TypeVar

A = TypeVar("A")


def choose_random(legal_actions: Sequence[A], rng: random.Random | None = None) -> A:
    if not legal_actions:
        raise ValueError("legal_actions must not be empty")
    return (rng or random).choice(list(legal_actions))
