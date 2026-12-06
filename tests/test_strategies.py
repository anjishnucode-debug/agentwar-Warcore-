import random
import unittest

from strategies.greedy import choose_greedy
from strategies.random_strategy import choose_random


class StrategyTests(unittest.TestCase):
    def test_greedy(self):
        self.assertEqual(choose_greedy(None, [1, 2, 3], lambda o, a: a), 3)

    def test_random_returns_legal_action(self):
        actions = ["x", "y"]
        result = choose_random(actions, random.Random(7))
        self.assertIn(result, actions)

    def test_random_rejects_empty_actions(self):
        with self.assertRaises(ValueError):
            choose_random([])


if __name__ == "__main__":
    unittest.main()
