# agentwar-Warcore-
A modular, game-agnostic Python decision-agent framework developed for the AGENTWARS competition.

# WARCORE

A small, game-agnostic decision-agent toolkit for AGENTWARS preparation.

**Important:** WARCORE is not the official AGENTWARS SDK and does not assume the mystery game's rules, action schema, or runtime protocol. When the organisers provide the SDK, connect it through `adapters/` and replace the example scoring logic with game-specific logic.

## Requirements
- Python 3.10+
- No third-party packages required for the core toolkit.
- Tests use Python's built-in `unittest`.

## Quick start

From this directory:

```powershell
python -m unittest discover -s tests -v
python examples/demo.py
```

## Design

- `agent/decision_engine.py`: orchestrates action selection.
- `agent/fallback.py`: safe fallback when scoring fails or actions are absent.
- `strategies/greedy.py`: chooses the highest-scoring legal action.
- `strategies/random_strategy.py`: reproducible random baseline.
- `evaluation/heuristic.py`: generic feature-weight scoring helper.
- `adapters/`: placeholders for the official SDK's input/output contract.
- `tests/`: tests for generic behaviour.
- `examples/`: illustrative local demo; not an AGENTWARS game simulation.

## Core contract

The engine accepts:
1. an observation object (opaque to the core engine), and
2. a sequence of legal actions supplied by the caller.

A scoring function receives `(observation, action)` and returns a finite numeric score. The engine returns one of the supplied legal actions. If there are no legal actions, it raises `NoLegalActionsError`; it does not invent an action.

## Integrating the official SDK

1. Read the official starter agent and API docs first.
2. Implement `parse_observation()` in `adapters/input_adapter.py`.
3. Obtain legal actions exactly as documented by the SDK. Do not assume the SDK provides them.
4. Implement `format_action()` in `adapters/output_adapter.py`.
5. Wire the official callback/entry point to `DecisionEngine`.
6. Test against the official mock server.
7. Keep stdout clean if the SDK uses stdout as a machine-readable channel; send diagnostics to stderr only if the SDK permits it.

## Deliberately not included

No assumed game rules, fabricated action schema, network calls, LLM calls, training pipeline, or unverified SDK protocol. Minimax, MCTS, and multiplayer search should only be added after the revealed game mechanics and simulator make them appropriate.
