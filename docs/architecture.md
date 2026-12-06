# WARCORE architecture

The core receives an observation and a caller-supplied legal-action list. A
scoring callback evaluates each action. The engine returns the highest-scoring
finite result, or falls back to the first legal action if evaluation fails.

The core intentionally does not know:
- the AGENTWARS protocol,
- the mystery game's rules,
- how observations are represented,
- how legal actions are obtained,
- how actions must be serialized.

Those details belong in the SDK adapter after the official kit is released.
