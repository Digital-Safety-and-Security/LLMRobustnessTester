import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from robustness_testing import CrossEncoderDistance, InferenceCrossEncoder, TextEmbeddingDistance, TextInput


class EmbeddingModel:
    def __init__(self, model_name, similarity_fn_name):
        self.metric = similarity_fn_name

    def encode(self, texts, *, convert_to_tensor):
        vectors = {"left": [3, 0], "right": [0, 4], "opposite": [-4, 0], "zero": [0, 0]}
        return torch.tensor([vectors[text] for text in texts], dtype=torch.float64)

    def similarity(self, left, right):
        scores = {
            "cosine": lambda: torch.nn.functional.cosine_similarity(left, right, dim=0),
            "dot": lambda: torch.dot(left, right),
            "euclidean": lambda: -(left - right).norm(),
            "manhattan": lambda: -(left - right).abs().sum(),
        }
        return scores[self.metric]().reshape(1, 1)


class SemanticDistanceTests(unittest.TestCase):
    left = TextInput("left")
    right = TextInput("right")

    def test_embedding_metrics(self):
        factory = Mock(side_effect=EmbeddingModel)
        with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=factory)}):
            for metric, expected in {
                "cosine": 1, "dot": 5, "euclidean": 5, "manhattan": 7,
                "normalized_euclidean": math.sqrt(2) / 2, "angular": 0.5,
            }.items():
                with self.subTest(metric=metric):
                    distance = TextEmbeddingDistance("custom-embedding", metric)
                    self.assertEqual(factory.call_args.args, ("custom-embedding",))
                    self.assertAlmostEqual(distance(self.left, self.right), expected)
                    self.assertAlmostEqual(distance(self.left, self.left), 0)
            self.assertEqual(distance(self.left, TextInput("opposite")), 1)
            with self.assertRaisesRegex(ValueError, "nonzero norms"):
                distance(self.left, TextInput("zero"))
            with self.assertRaisesRegex(ValueError, "Unknown metric"):
                TextEmbeddingDistance(metric="invalid")

    def test_cross_encoder_instruction_and_scalar_logit(self):
        model = Mock(num_labels=1, config=SimpleNamespace(num_labels=2))
        model.predict.side_effect = lambda pairs, activation_fn, **kwargs: activation_fn(torch.tensor([math.log(3)]))
        factory = Mock(return_value=model)
        with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(CrossEncoder=factory)}):
            distance = CrossEncoderDistance("custom-cross-encoder", instruction="Compare these texts")
            self.assertAlmostEqual(distance(self.left, self.right), 0.25, delta=1e-6)
            factory.assert_called_once_with("custom-cross-encoder")
            self.assertEqual(model.predict.call_args.args[0], [("left", "right")])
            self.assertEqual(model.predict.call_args.kwargs["prompt"], "Compare these texts")
            self.assertAlmostEqual(CrossEncoderDistance()(self.left, self.right), 0.25, delta=1e-6)
            self.assertIsNone(model.predict.call_args.kwargs["prompt"])
            model.num_labels = 3
            with self.assertRaisesRegex(ValueError, "single-logit"):
                distance(self.left, self.right)

    def test_nli_softmax_label_lookup_and_aggregations(self):
        model = Mock(config=SimpleNamespace(num_labels=3, id2label={0: "neutral", 1: "contradiction", 2: "ENTAILMENT"}))

        def predict(pairs, *, activation_fn, apply_softmax, **kwargs):
            self.assertTrue(apply_softmax)
            probabilities = {"left": [0.1, 0.1, 0.8], "right": [0.3, 0.5, 0.2]}
            logits = torch.tensor([probabilities[first] for first, _ in pairs]).log()
            return activation_fn(logits).softmax(dim=1)

        model.predict.side_effect = predict
        with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(CrossEncoder=Mock(return_value=model))}):
            for aggregation, expected in {"avg": 0.5, "min": 0.8, "geo": 0.6}.items():
                with self.subTest(aggregation=aggregation):
                    distance = InferenceCrossEncoder(aggregation=aggregation)
                    self.assertAlmostEqual(distance(self.left, self.right), expected)
                    self.assertEqual(model.predict.call_args.args[0], [("left", "right"), ("right", "left")])
                    self.assertAlmostEqual(distance(self.right, self.left), expected)
            model.config.id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
            with self.assertRaisesRegex(ValueError, "Set entailment_index"):
                InferenceCrossEncoder()
            self.assertAlmostEqual(InferenceCrossEncoder(entailment_index=2)(self.left, self.right), 0.5)
            with self.assertRaisesRegex(ValueError, "valid class index"):
                InferenceCrossEncoder(entailment_index=3)
