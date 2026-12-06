import unittest

from agent.decision_engine import DecisionEngine
from agent.fallback import NoLegalActionsError, choose_fallback


class DecisionEngineTests(unittest.TestCase):
    def test_selects_highest_scoring_legal_action(self):
        actions = ["a", "b", "c"]
        engine = DecisionEngine(lambda obs, action: {"a": 1, "b": 5, "c": 2}[action])
        self.assertEqual(engine.choose_action({}, actions), "b")

    def test_tie_keeps_first_action(self):
        engine = DecisionEngine(lambda obs, action: 3)
        self.assertEqual(engine.choose_action({}, ["first", "second"]), "first")

    def test_invalid_scores_fall_back(self):
        engine = DecisionEngine(lambda obs, action: float("nan"))
        self.assertEqual(engine.choose_action({}, ["safe", "other"]), "safe")

    def test_scorer_exception_falls_back(self):
        def broken(obs, action):
            raise RuntimeError("test error")
        engine = DecisionEngine(broken)
        self.assertEqual(engine.choose_action({}, ["safe", "other"]), "safe")

    def test_empty_actions_raise(self):
        engine = DecisionEngine(lambda obs, action: 1)
        with self.assertRaises(NoLegalActionsError):
            engine.choose_action({}, [])


if __name__ == "__main__":
    unittest.main()
