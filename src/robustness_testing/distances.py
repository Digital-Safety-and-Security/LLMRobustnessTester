import math

import editdistance

from robustness_testing import Distance
from robustness_testing.core import RobustnessObject

class EditDistance(Distance):
    def distance(self, left: RobustnessObject[str], right: RobustnessObject[str]) -> float:
        """Return the edit distance between two strings."""
        return float(editdistance.eval(left.value, right.value))

class WordEditDistance(Distance):
    def distance(self, left: RobustnessObject[str], right: RobustnessObject[str]) -> float:
        """Return the edit distance between two strings, computed at the word level."""
        left_words = left.value.lower().split()
        right_words = right.value.lower().split()
        return float(editdistance.eval(left_words, right_words))


class TextEmbeddingDistance(Distance[RobustnessObject[str]]):
    """Compare two texts with a Sentence Transformer and a selected metric."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", metric: str = "cosine") -> None:
        similarity = {
            "cosine": "cosine", "dot": "dot", "euclidean": "euclidean", "manhattan": "manhattan",
            "normalized_euclidean": "euclidean", "angular": "cosine",
        }
        if metric not in similarity:
            raise ValueError(f"Unknown metric {metric!r}. Choose from {', '.join(similarity)}.")
        from sentence_transformers import SentenceTransformer

        self.metric = metric
        self.model = SentenceTransformer(model_name, similarity_fn_name=similarity[metric])

    def distance(self, left: RobustnessObject[str], right: RobustnessObject[str]) -> float:
        embeddings = self.model.encode([left.value, right.value], convert_to_tensor=True)
        if self.metric in {"cosine", "angular", "normalized_euclidean"}:
            norms = embeddings.norm(dim=1, keepdim=True)
            if not (norms > 0).all() or not norms.isfinite().all():
                raise ValueError("Embedding normalization requires finite, nonzero norms")
            if self.metric == "normalized_euclidean":
                embeddings = embeddings / norms
        first, second = embeddings
        if self.metric == "dot":
            # The dot product induces the norm sqrt((u-v)·(u-v)).
            difference = first - second
            return math.sqrt(float(self.model.similarity(difference, difference)[0, 0]))
        score = float(self.model.similarity(first, second)[0, 0])
        if self.metric in {"cosine", "angular"}:
            if not math.isfinite(score):
                raise ValueError("Cosine similarity must be finite")
            cosine = max(-1.0, min(1.0, score))
            return math.acos(cosine) / math.pi if self.metric == "angular" else 1.0 - cosine
        return -score / 2 if self.metric == "normalized_euclidean" else -score


class CrossEncoderDistance(Distance[RobustnessObject[str]]):
    """Score an ordered text pair with a single-logit CrossEncoder."""

    def __init__(self, model_name: str = "cross-encoder/stsb-roberta-base", *, instruction: str | None = None) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)
        self.instruction = instruction

    def _predict(self, pairs: list[tuple[str, str]], **kwargs):
        if self.instruction:
            # shortcut: 5.2 lacks native CrossEncoder prompts. Use predict(prompt=...) once the minimum version supports it.
            pairs = [(f"{self.instruction}\n{first}", second) for first, second in pairs]
        return self.model.predict(pairs, show_progress_bar=False, **kwargs)

    @staticmethod
    def _complement(score: float) -> float:
        if not 0 <= score <= 1:
            raise ValueError(f"Expected a score in [0, 1], got {score}")
        return 1.0 - score

    def distance(self, left: RobustnessObject[str], right: RobustnessObject[str]) -> float:
        from torch.nn import Sigmoid

        if self.model.config.num_labels != 1:
            raise ValueError("CrossEncoderDistance requires a single-logit model")
        scores = self._predict([(left.value, right.value)], activation_fn=Sigmoid())
        return self._complement(float(scores[0]))


class InferenceCrossEncoder(CrossEncoderDistance):
    """Compare texts by combining entailment probabilities in both directions."""

    def __init__(
        self, model_name: str = "cross-encoder/nli-deberta-v3-small", *,
        aggregation: str = "avg", instruction: str | None = None, entailment_index: int | None = None,
    ) -> None:
        if aggregation not in {"avg", "min", "geo"}:
            raise ValueError("aggregation must be 'avg', 'min', or 'geo'")
        super().__init__(model_name, instruction=instruction)
        self.aggregation = aggregation
        config = self.model.config
        if config.num_labels < 2:
            raise ValueError("InferenceCrossEncoder requires a multi-class NLI model")
        if entailment_index is None:
            indices = [
                index for index, label in config.id2label.items()
                if label.strip().casefold() == "entailment"
            ]
            if len(indices) != 1:
                raise ValueError("Expected one entailment label in the model config. Set entailment_index explicitly.")
            entailment_index = int(indices[0])
        if type(entailment_index) is not int or not 0 <= entailment_index < config.num_labels:
            raise ValueError("entailment_index must be a valid class index")
        self.entailment_index = entailment_index

    def distance(self, left: RobustnessObject[str], right: RobustnessObject[str]) -> float:
        from torch.nn import Identity

        scores = self._predict(
            [(left.value, right.value), (right.value, left.value)],
            activation_fn=Identity(), apply_softmax=True,
        )
        first, second = (float(row[self.entailment_index]) for row in scores)
        if not (0 <= first <= 1 and 0 <= second <= 1):
            raise ValueError("Expected entailment probabilities in [0, 1]")
        if self.aggregation == "min":
            return 1.0 - min(first, second)
        if self.aggregation == "geo":
            return 1.0 - math.sqrt(first * second)
        return 1.0 - (first + second) / 2
