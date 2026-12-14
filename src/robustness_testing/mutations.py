from __future__ import annotations

import random
import re
from functools import cached_property
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Callable, cast

if TYPE_CHECKING:
    from textattack.shared import AttackedText
    from textattack.transformations import Transformation

from robustness_testing import Mutation, Distance, Input
from robustness_testing.distances import WordEditDistance


class RandomWordsMutation(Mutation):
    def __init__(
            self,
            transformation: Transformation | type[Transformation] | str,
            distance: Distance = WordEditDistance()
        ) -> None:
        super().__init__(distance)
        self._transformation = transformation

    @cached_property
    def transformation(self) -> Transformation:
        # Load model weights and dictionaries only when this swap is used.
        swap = self._transformation
        if not isinstance(swap, (str, type)):
            return swap
        transformations = import_module("textattack.transformations")
        if isinstance(swap, str):
            swap = getattr(transformations, swap)
        try:
            return swap()
        except FileNotFoundError as error:
            if (swap is not getattr(transformations, "WordSwapHomoglyphSwap", None)
                    or Path(error.filename or "").name != "intentional_homoglyphs.txt"):
                raise
            # shortcut: TextAttack 0.3.11 omits its search-only table, remove when it ships the file.
            fallback = swap.__new__(swap)
            transformations.WordSwapDifferentialEvolution.__init__(fallback)
            fallback.random_one = False
            fallback.homos = dict(zip("-9876543210'abcdefghijklmnopqrstuvwxyz",
                                      "˗৭Ȣ𝟕бƼᏎƷᒿlO`ɑЬϲԁе𝚏ɡհіϳ𝒌ⅼｍոорԛⲅѕ𝚝սѵԝ×уᴢ"))
            fallback.homos_intentional = {char: [glyph] for char, glyph in fallback.homos.items()}
            return fallback

    def mutate_multiple(self, source: Input[str], epsilon: float) -> list[Input[str]]:
        """Return mutations changing up to ``epsilon`` words in ``source``."""
        return self._mutate_words(source, epsilon, sample_one=False)

    def mutate(self, source: Input[str], epsilon: float) -> Input[str]:
        return self._mutate_words(source, epsilon, sample_one=True)[0]

    def _mutate_words(self, source, epsilon, *, sample_one):
        attacked_text = import_module("textattack.shared").AttackedText
        num_swaps = int(epsilon)
        assert float(num_swaps) - epsilon == 0.0, f"epsilon must be an integer, got {epsilon}"
        if num_swaps <= 0:
            return [source]

        make_input = cast(Callable[[str], Input[str]], type(source))
        transformation = self.transformation
        differential_swap = getattr(import_module("textattack.transformations"), "WordSwapDifferentialEvolution", ())
        if isinstance(transformation, differential_swap):
            # Invisible characters can split TextAttack tokens, so keep the original word boundaries.
            parts = re.split(r"(\S+)", source.value)
            indices = range(1, len(parts), 2)
            for i in random.sample(indices, min(num_swaps, len(indices))):
                replacements = transformation(attacked_text(parts[i]))
                if replacements:
                    parts[i] = random.choice(replacements).text
            return [make_input("".join(parts))]

        words = attacked_text(source.value).words
        indices = random.sample(range(len(words)), min(num_swaps, len(words)))
        current_sentences = [source.value]
        # Right-to-left edits keep earlier TextAttack token indices stable.
        for i in sorted(indices, reverse=True):
            new_sentences = []
            for current_sentence in current_sentences:
                at = attacked_text(current_sentence)
                transformed_texts = transformation(at, indices_to_modify=[i])
                if transformed_texts and sample_one:
                    # Sampling one path avoids a Cartesian product at larger epsilon values.
                    new_sentences.append(random.choice(transformed_texts).text)
                elif transformed_texts:
                    new_sentences.extend([t.text for t in transformed_texts])
                else:
                    new_sentences.append(current_sentence)
            current_sentences = new_sentences

        return [make_input(sentence) for sentence in current_sentences]


random_word_swap_how_net_mutation = RandomWordsMutation(transformation="WordSwapHowNet", distance=WordEditDistance())
random_word_swap_qwerty_mutation = RandomWordsMutation(transformation="WordSwapQWERTY", distance=WordEditDistance())
random_word_swap_embedding_mutation = RandomWordsMutation(transformation="WordSwapEmbedding", distance=WordEditDistance())
random_word_swap_homoglyph_swap_mutation = RandomWordsMutation(transformation="WordSwapHomoglyphSwap", distance=WordEditDistance())
random_word_swap_invisible_characters_mutation = RandomWordsMutation(transformation="WordSwapInvisibleCharacters", distance=WordEditDistance())
random_word_swap_deletions_mutation = RandomWordsMutation(transformation="WordSwapDeletions", distance=WordEditDistance())
random_word_swap_reorderings_mutation = RandomWordsMutation(transformation="WordSwapReorderings", distance=WordEditDistance())
random_word_swap_inflections_mutation = RandomWordsMutation(transformation="WordSwapInflections", distance=WordEditDistance())
random_word_swap_neighboring_character_swap_mutation = RandomWordsMutation(transformation="WordSwapNeighboringCharacterSwap", distance=WordEditDistance())
random_word_swap_random_character_deletion_mutation = RandomWordsMutation(transformation="WordSwapRandomCharacterDeletion", distance=WordEditDistance())
random_word_swap_random_character_insertion_mutation = RandomWordsMutation(transformation="WordSwapRandomCharacterInsertion", distance=WordEditDistance())
random_word_swap_random_character_substitution_mutation = RandomWordsMutation(transformation="WordSwapRandomCharacterSubstitution", distance=WordEditDistance())
random_word_swap_word_net_mutation = RandomWordsMutation(transformation="WordSwapWordNet", distance=WordEditDistance())
random_word_swap_masked_lm_mutation = RandomWordsMutation(transformation="WordSwapMaskedLM", distance=WordEditDistance())
random_word_swap_contract_mutation = RandomWordsMutation(transformation="WordSwapContract", distance=WordEditDistance())
random_word_swap_extend_mutation = RandomWordsMutation(transformation="WordSwapExtend", distance=WordEditDistance())
random_word_swap_change_number_mutation = RandomWordsMutation(transformation="WordSwapChangeNumber", distance=WordEditDistance())
random_word_swap_change_location_mutation = RandomWordsMutation(transformation="WordSwapChangeLocation", distance=WordEditDistance())
random_word_swap_change_name_mutation = RandomWordsMutation(transformation="WordSwapChangeName", distance=WordEditDistance())
random_chinese_homophone_character_swap_mutation = RandomWordsMutation(transformation="ChineseHomophoneCharacterSwap", distance=WordEditDistance())
random_chinese_morphonym_character_swap_mutation = RandomWordsMutation(transformation="ChineseMorphonymCharacterSwap", distance=WordEditDistance())
random_chinese_word_swap_how_net_mutation = RandomWordsMutation(transformation="ChineseWordSwapHowNet", distance=WordEditDistance())
random_chinese_word_swap_masked_lm_mutation = RandomWordsMutation(transformation="ChineseWordSwapMaskedLM", distance=WordEditDistance())


def random_word_swap_gradient_based_mutation(model_wrapper, top_n: int = 1) -> RandomWordsMutation:
    """Build a gradient swap using the caller's TextAttack model wrapper."""
    transformation = getattr(import_module("textattack.transformations"), "WordSwapGradientBased")
    return RandomWordsMutation(transformation=transformation(model_wrapper, top_n=top_n), distance=WordEditDistance())
