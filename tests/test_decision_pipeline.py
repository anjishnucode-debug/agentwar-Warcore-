from collections.abc import Mapping
from typing import get_type_hints
import unittest

from agent.decision_pipeline import DecisionPipeline, OpponentContext
from agent.fallback import NoLegalActionsError
from evaluation.opponent_model import OpponentModel
from evaluation.state_evaluator import StateEvaluator


class DecisionPipelineTests(unittest.TestCase):
    def make_pipeline(
        self,
        strategies=None,
        selection_policy=None,
        feature_extractor=None,
        opponent_context=None,
        evaluator=None,
    ):
        return DecisionPipeline(
            strategies=strategies or {},
            selection_policy=selection_policy or (lambda observation, context: "pick"),
            feature_extractor=feature_extractor or (
                lambda observation, action, context: {}
            ),
            state_evaluator=evaluator or StateEvaluator({"value": 1.0}),
            opponent_context=opponent_context,
        )

    def test_extracts_features_and_scores_each_candidate_in_order(self):
        extracted = []
        received = []

        def extract(observation, action, context):
            extracted.append((observation, action, context))
            return {"value": action * 2}

        def strategy(observation, legal_actions, scores, context):
            received.append((legal_actions, scores))
            return legal_actions[1]

        pipeline = self.make_pipeline(
            strategies={"pick": strategy},
            feature_extractor=extract,
            evaluator=StateEvaluator({"value": 3.0}),
        )
        observation = object()
        legal_actions = [2, 1, 3]

        result = pipeline.choose_action(observation, legal_actions)

        self.assertEqual(result, 1)
        self.assertEqual([item[1] for item in extracted], legal_actions)
        self.assertTrue(all(item[0] is observation for item in extracted))
        self.assertEqual(received, [(tuple(legal_actions), (12.0, 6.0, 18.0))])

    def test_scores_are_aligned_with_legal_actions_and_order_is_preserved(self):
        captured = {}

        def strategy(observation, legal_actions, scores, context):
            captured["pairs"] = tuple(zip(legal_actions, scores))
            return legal_actions[0]

        pipeline = self.make_pipeline(strategies={"pick": strategy})
        actions = ["third", "first", "second"]

        self.assertEqual(pipeline.choose_action(None, actions), "third")
        self.assertEqual(
            captured["pairs"],
            (("third", 0.0), ("first", 0.0), ("second", 0.0)),
        )

    def test_selection_policy_can_use_observation_and_opponent_context(self):
        model = OpponentModel()
        model.record_action("opponent", "defend")
        selected = []

        def policy(observation, context):
            selected.append(context.get_most_frequent_action("opponent"))
            return observation["strategy"]

        strategies = {
            "first": lambda observation, actions, scores, context: actions[0],
            "second": lambda observation, actions, scores, context: actions[1],
        }
        pipeline = self.make_pipeline(
            strategies=strategies,
            selection_policy=policy,
            opponent_context=model,
        )

        result = pipeline.choose_action({"strategy": "second"}, ["a", "b"])

        self.assertEqual(result, "b")
        self.assertEqual(selected, ["defend"])

    def test_strategy_receives_opponent_context_without_pipeline_mutation(self):
        model = OpponentModel()
        model.record_action("opponent", "attack")
        received = []

        def strategy(observation, actions, scores, context):
            received.append(context.get_action_frequency("opponent", "attack"))
            return actions[0]

        pipeline = self.make_pipeline(
            strategies={"pick": strategy}, opponent_context=model
        )

        self.assertEqual(pipeline.choose_action(None, ["legal"]), "legal")
        self.assertEqual(received, [1])
        self.assertEqual(model.get_total_observations("opponent"), 1)

    def test_opponent_distribution_uses_read_only_mapping_interface(self):
        declared_return = get_type_hints(
            OpponentContext.get_action_distribution
        )["return"]
        self.assertEqual(declared_return, Mapping[str, float])

        model = OpponentModel()
        model.record_action("opponent", "attack")
        distribution: Mapping[str, float] = model.get_action_distribution("opponent")
        self.assertIsInstance(distribution, Mapping)
        self.assertEqual(dict(distribution.items()), {"attack": 1.0})

    def test_unknown_strategy_falls_back_to_first_legal_action(self):
        pipeline = self.make_pipeline(
            selection_policy=lambda observation, context: "missing"
        )
        self.assertEqual(pipeline.choose_action(None, ["safe", "other"]), "safe")

    def test_illegal_strategy_result_falls_back(self):
        pipeline = self.make_pipeline(
            strategies={
                "pick": lambda observation, actions, scores, context: "illegal"
            }
        )
        self.assertEqual(pipeline.choose_action(None, ["safe", "other"]), "safe")

    def test_strategy_exception_falls_back(self):
        def broken(observation, actions, scores, context):
            raise RuntimeError("strategy failed")

        pipeline = self.make_pipeline(strategies={"pick": broken})
        self.assertEqual(pipeline.choose_action(None, ["safe", "other"]), "safe")

    def test_feature_extraction_exception_falls_back(self):
        def broken(observation, action, context):
            raise RuntimeError("feature extraction failed")

        pipeline = self.make_pipeline(
            strategies={
                "pick": lambda observation, actions, scores, context: actions[-1]
            },
            feature_extractor=broken,
        )
        self.assertEqual(pipeline.choose_action(None, ["safe", "other"]), "safe")

    def test_evaluation_exception_falls_back(self):
        class BrokenEvaluator(StateEvaluator):
            def evaluate(self, features):
                raise RuntimeError("evaluation failed")

        pipeline = self.make_pipeline(
            strategies={
                "pick": lambda observation, actions, scores, context: actions[-1]
            },
            evaluator=BrokenEvaluator({}),
        )
        self.assertEqual(pipeline.choose_action(None, ["safe", "other"]), "safe")

    def test_empty_legal_actions_raise_existing_error(self):
        policy_called = []
        pipeline = self.make_pipeline(
            selection_policy=lambda observation, context: policy_called.append(True)
        )

        with self.assertRaises(NoLegalActionsError):
            pipeline.choose_action(None, [])
        self.assertEqual(policy_called, [])

    def test_generic_observation_and_action_objects(self):
        class Observation:
            pass

        class Action:
            pass

        observation = Observation()
        first, second = Action(), Action()
        features_by_action = {id(first): 1.0, id(second): 2.0}
        pipeline = self.make_pipeline(
            strategies={
                "pick": lambda obs, actions, scores, context: actions[1]
            },
            feature_extractor=lambda obs, action, context: {
                "value": features_by_action[id(action)]
            },
        )

        self.assertIs(pipeline.choose_action(observation, [first, second]), second)


if __name__ == "__main__":
    unittest.main()
