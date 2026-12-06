"""Tiny generic demonstration; this is not the AGENTWARS game."""
from agent.decision_engine import DecisionEngine

# Toy example: action values are known only for demonstration.
def score_action(observation, action):
    return action["immediate_reward"] - observation["risk_weight"] * action["risk"]


if __name__ == "__main__":
    observation = {"risk_weight": 2}
    legal_actions = [
        {"name": "rush", "immediate_reward": 10, "risk": 4},
        {"name": "steady", "immediate_reward": 7, "risk": 1},
        {"name": "wait", "immediate_reward": 3, "risk": 0},
    ]
    engine = DecisionEngine(score_action)
    chosen = engine.choose_action(observation, legal_actions)
    print("Chosen toy action:", chosen["name"])
