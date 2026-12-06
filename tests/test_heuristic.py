import unittest
from evaluation.heuristic import weighted_score


class HeuristicTests(unittest.TestCase):
    def test_weighted_score(self):
        self.assertEqual(weighted_score({"score": 4, "risk": 2},
                                        {"score": 2, "risk": -1}), 6)

    def test_missing_feature_defaults_to_zero(self):
        self.assertEqual(weighted_score({}, {"score": 10}), 0)


if __name__ == "__main__":
    unittest.main()
