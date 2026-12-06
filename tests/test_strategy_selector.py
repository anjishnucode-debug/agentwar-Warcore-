import unittest

from agent.fallback import NoLegalActionsError
from agent.strategy_selector import StrategySelector


class StrategySelectorTests(unittest.TestCase):
    def test_successful_strategy_selection(self):
        selector = StrategySelector(
            {"pick": lambda observation, legal: "chosen"},
            lambda observation: "pick",
        )
        self.assertEqual(selector.choose_action({}, ["chosen", "other"]), "chosen")

    def test_switches_strategies(self):
        selector = StrategySelector(
            {
                "first": lambda observation, legal: "a",
                "second": lambda observation, legal: "b",
            },
            lambda observation: observation["strategy"],
        )
        self.assertEqual(
            selector.choose_action({"strategy": "first"}, ["a", "b"]), "a"
        )
        self.assertEqual(
            selector.choose_action({"strategy": "second"}, ["a", "b"]), "b"
        )

    def test_unknown_strategy_name_falls_back(self):
        selector = StrategySelector({}, lambda observation: "missing")
        self.assertEqual(selector.choose_action({}, ["safe", "other"]), "safe")

    def test_illegal_strategy_action_falls_back(self):
        selector = StrategySelector(
            {"pick": lambda observation, legal: "illegal"},
            lambda observation: "pick",
        )
        self.assertEqual(selector.choose_action({}, ["safe", "other"]), "safe")

    def test_strategy_exception_falls_back(self):
        def broken(observation, legal):
            raise RuntimeError("test error")

        selector = StrategySelector({"broken": broken}, lambda observation: "broken")
        self.assertEqual(selector.choose_action({}, ["safe", "other"]), "safe")

    def test_empty_legal_actions_raise(self):
        selector = StrategySelector({}, lambda observation: "missing")
        with self.assertRaises(NoLegalActionsError):
            selector.choose_action({}, [])


if __name__ == "__main__":
    unittest.main()
