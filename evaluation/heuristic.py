"""Generic weighted-feature evaluator.

Game-specific code is responsible for extracting meaningful features.
"""
from collections.abc import Mapping


def weighted_score(features: Mapping[str, float], weights: Mapping[str, float]) -> float:
    """Return sum(feature[name] * weights[name]); missing features count as 0."""
    total = 0.0
    for name, weight in weights.items():
        total += float(features.get(name, 0.0)) * float(weight)
    return total


def score_action_features(observation, action, feature_extractor, weights) -> float:
    """Convenience adapter around a game-specific feature extractor."""
    features = feature_extractor(observation, action)
    return weighted_score(features, weights)
