import unittest

from evaluation.opponent_model import OpponentModel


class OpponentModelTests(unittest.TestCase):
    def setUp(self):
        self.model = OpponentModel()

    def test_records_and_counts_actions_per_opponent(self):
        self.model.record_action("one", "attack")
        self.model.record_action("one", "defend")
        self.model.record_action("one", "attack")
        self.model.record_action("two", "defend")

        self.assertEqual(self.model.get_total_observations("one"), 3)
        self.assertEqual(self.model.get_total_observations("two"), 1)
        self.assertEqual(self.model.get_action_frequency("one", "attack"), 2)
        self.assertEqual(self.model.get_action_frequency("two", "attack"), 0)

    def test_action_probability(self):
        self.model.record_action("opponent", "attack")
        self.model.record_action("opponent", "defend")
        self.model.record_action("opponent", "attack")

        self.assertAlmostEqual(
            self.model.get_action_probability("opponent", "attack"), 2 / 3
        )
        self.assertAlmostEqual(
            self.model.get_action_probability("opponent", "defend"), 1 / 3
        )
        self.assertEqual(
            self.model.get_action_probability("opponent", "unknown"), 0.0
        )

    def test_action_distribution_is_safe_from_external_mutation(self):
        self.model.record_action("opponent", "attack")
        self.model.record_action("opponent", "defend")
        self.model.record_action("opponent", "attack")

        distribution = self.model.get_action_distribution("opponent")
        self.assertEqual(distribution, {"attack": 2 / 3, "defend": 1 / 3})
        distribution["attack"] = 0.0
        distribution["external"] = 1.0
        self.assertEqual(
            self.model.get_action_distribution("opponent"),
            {"attack": 2 / 3, "defend": 1 / 3},
        )

    def test_most_frequent_action_and_first_observed_tie(self):
        self.assertIsNone(self.model.get_most_frequent_action("opponent"))

        self.model.record_action("opponent", "defend")
        self.model.record_action("opponent", "attack")
        self.assertEqual(self.model.get_most_frequent_action("opponent"), "defend")

        self.model.record_action("opponent", "attack")
        self.assertEqual(self.model.get_most_frequent_action("opponent"), "attack")

    def test_empty_history_results(self):
        self.assertEqual(self.model.get_total_observations("unknown"), 0)
        self.assertEqual(self.model.get_action_frequency("unknown", "attack"), 0)
        self.assertEqual(
            self.model.get_action_probability("unknown", "attack"), 0.0
        )
        self.assertEqual(self.model.get_action_distribution("unknown"), {})
        self.assertIsNone(self.model.get_most_frequent_action("unknown"))

    def test_reset_individual_opponent(self):
        self.model.record_action("one", "attack")
        self.model.record_action("two", "defend")

        self.model.reset_opponent("one")

        self.assertEqual(self.model.get_total_observations("one"), 0)
        self.assertEqual(self.model.get_total_observations("two"), 1)

    def test_reset_all_opponents(self):
        self.model.record_action("one", "attack")
        self.model.record_action("two", "defend")

        self.model.reset_all()

        self.assertEqual(self.model.get_total_observations("one"), 0)
        self.assertEqual(self.model.get_total_observations("two"), 0)

    def test_rejects_empty_opponent_ids(self):
        with self.assertRaises(ValueError):
            self.model.record_action("", "attack")
        with self.assertRaises(ValueError):
            self.model.get_total_observations("   ")
        with self.assertRaises(ValueError):
            self.model.reset_opponent("")

    def test_rejects_empty_action_labels(self):
        with self.assertRaises(ValueError):
            self.model.record_action("opponent", "")
        with self.assertRaises(ValueError):
            self.model.get_action_frequency("opponent", "  ")
        with self.assertRaises(ValueError):
            self.model.get_action_probability("opponent", "")


if __name__ == "__main__":
    unittest.main()
