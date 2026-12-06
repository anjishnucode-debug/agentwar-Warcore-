"""Game-agnostic opponent action frequency tracking."""
from __future__ import annotations

from collections import Counter


class OpponentModel:
    """Track observed action-label frequencies independently per opponent."""

    def __init__(self) -> None:
        self._histories: dict[str, Counter[str]] = {}

    @staticmethod
    def _validate_nonempty(value: str, name: str) -> None:
        """Raise ValueError when a required string is empty or whitespace."""
        if not value.strip():
            raise ValueError(f"{name} must not be empty.")

    def record_action(self, opponent_id: str, action_label: str) -> None:
        """Record one observed action for an opponent."""
        self._validate_nonempty(opponent_id, "opponent_id")
        self._validate_nonempty(action_label, "action_label")
        self._histories.setdefault(opponent_id, Counter())[action_label] += 1

    def get_total_observations(self, opponent_id: str) -> int:
        """Return the number of actions recorded for an opponent."""
        self._validate_nonempty(opponent_id, "opponent_id")
        return sum(self._histories.get(opponent_id, {}).values())

    def get_action_frequency(self, opponent_id: str, action_label: str) -> int:
        """Return how many times an opponent used an action label."""
        self._validate_nonempty(opponent_id, "opponent_id")
        self._validate_nonempty(action_label, "action_label")
        return self._histories.get(opponent_id, {}).get(action_label, 0)

    def get_action_probability(self, opponent_id: str, action_label: str) -> float:
        """Return an action's observed frequency divided by total observations."""
        self._validate_nonempty(opponent_id, "opponent_id")
        self._validate_nonempty(action_label, "action_label")
        total = self.get_total_observations(opponent_id)
        if total == 0:
            return 0.0
        return self.get_action_frequency(opponent_id, action_label) / total

    def get_action_distribution(self, opponent_id: str) -> dict[str, float]:
        """Return a new mapping of observed action labels to probabilities."""
        self._validate_nonempty(opponent_id, "opponent_id")
        history = self._histories.get(opponent_id)
        if not history:
            return {}
        total = sum(history.values())
        return {label: count / total for label, count in history.items()}

    def get_most_frequent_action(self, opponent_id: str) -> str | None:
        """Return the most observed action, or None when history is empty.

        When counts tie, the action observed first is returned.
        """
        self._validate_nonempty(opponent_id, "opponent_id")
        history = self._histories.get(opponent_id)
        if not history:
            return None
        return max(history, key=history.get)

    def reset_opponent(self, opponent_id: str) -> None:
        """Clear one opponent's observations; unknown opponents are ignored."""
        self._validate_nonempty(opponent_id, "opponent_id")
        self._histories.pop(opponent_id, None)

    def reset_all(self) -> None:
        """Clear observations for every opponent."""
        self._histories.clear()
