import math
import unittest

from evaluation.state_evaluator import StateEvaluator


class StateEvaluatorTests(unittest.TestCase):
    def test_evaluates_weighted_sum(self):
        evaluator = StateEvaluator({"score": 2.0, "risk": -1.0})
        self.assertEqual(evaluator.evaluate({"score": 4.0, "risk": 2.0}), 6.0)

    def test_missing_features_are_zero(self):
        evaluator = StateEvaluator({"score": 10.0, "risk": -3.0})
        self.assertEqual(evaluator.evaluate({"score": 2.0}), 20.0)
        self.assertEqual(evaluator.evaluate({}), 0.0)

    def test_unweighted_features_do_not_affect_result(self):
        evaluator = StateEvaluator({"score": 2.0})
        self.assertEqual(evaluator.evaluate({"score": 3.0, "other": 100.0}), 6.0)

    def test_updates_add_and_replace_weights(self):
        evaluator = StateEvaluator({"score": 2.0})
        evaluator.update_weights({"score": 3.0, "risk": -1.0})
        self.assertEqual(evaluator.evaluate({"score": 2.0, "risk": 1.0}), 5.0)
        self.assertEqual(evaluator.weights, {"score": 3.0, "risk": -1.0})

    def test_constructor_copies_input_weights(self):
        weights = {"score": 2.0}
        evaluator = StateEvaluator(weights)
        weights["score"] = 99.0
        self.assertEqual(evaluator.evaluate({"score": 3.0}), 6.0)

    def test_weights_property_returns_a_copy(self):
        evaluator = StateEvaluator({"score": 2.0})
        returned_weights = evaluator.weights
        returned_weights["score"] = 99.0
        self.assertEqual(evaluator.evaluate({"score": 3.0}), 6.0)

    def test_rejects_non_finite_initial_weights(self):
        for weight in (math.nan, math.inf, -math.inf):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                StateEvaluator({"score": weight})

    def test_rejects_non_finite_updated_weights_without_partial_update(self):
        evaluator = StateEvaluator({"score": 2.0})
        with self.assertRaises(ValueError):
            evaluator.update_weights({"score": 5.0, "risk": math.inf})
        self.assertEqual(evaluator.weights, {"score": 2.0})

    def test_rejects_non_finite_feature_values(self):
        evaluator = StateEvaluator({"score": 1.0})
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluator.evaluate({"score": value})

    def test_rejects_non_finite_unweighted_feature_values(self):
        evaluator = StateEvaluator({"score": 1.0})
        with self.assertRaises(ValueError):
            evaluator.evaluate({"score": 2.0, "unused": math.nan})

    def test_rejects_overflowed_weighted_sum(self):
        evaluator = StateEvaluator({"score": 1e308})
        with self.assertRaisesRegex(ValueError, "Weighted feature score must be finite"):
            evaluator.evaluate({"score": 1e308})


if __name__ == "__main__":
    unittest.main()
