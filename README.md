# Robustness Testing Architecture

This starter project defines abstract Python contracts for robustness testing of
generative AI models and other systems under test.

The core abstractions are:

- `Input`: an abstract typed input object, such as natural language, an image,
  or a temporal formula.
- `Output`: an abstract typed output object.
- `Distance`: an abstract distance over two inputs or two outputs of the same
  concrete class.
- `Mutation`: an abstract perturbation of an input that must remain within an
  epsilon ball under a configured distance.
- `SUT`: an abstract system under test mapping an input object to an output
  object.
- `Mutator`: generates annotated mutation datasets from text inputs while
  preserving reference outputs and arbitrary source columns.
- `Tester`: loads prepared inputs, invokes a black-box pipeline, compares its
  outputs to references and original-input outputs, and searches epsilon bounds.

Concrete domains should subclass these contracts and implement only the
domain-specific pieces. For example, a natural-language robustness benchmark
could define `TextInput`, `TextOutput`, `EmbeddingDistance`, `ParaphraseMutation`,
and `ChatModelSUT`.

## Quick Example

```python
from dataclasses import dataclass
from numbers import Real

from robustness_testing import Distance, Input, Mutation, Output, SUT


@dataclass(frozen=True)
class TextInput(Input[str]):
    text: str

    @property
    def value(self) -> str:
        return self.text


@dataclass(frozen=True)
class TextOutput(Output[str]):
    text: str

    @property
    def value(self) -> str:
        return self.text


class LengthDistance(Distance[TextInput]):
    def distance(self, left: TextInput, right: TextInput) -> Real:
        return abs(len(left.value) - len(right.value))


class IdentityMutation(Mutation[TextInput]):
    def mutate(self, source: TextInput, epsilon: float) -> TextInput:
        return source


class EchoSUT(SUT[TextInput, TextOutput]):
    def run(self, input_object: TextInput) -> TextOutput:
        return TextOutput(input_object.value)


distance = LengthDistance()
mutation = IdentityMutation(distance)
sut = EchoSUT()

mutated = mutation(TextInput("hello"), epsilon=0.0)
output = sut(mutated)
```

Run the tests with:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests
```

## Preparing mutation datasets

`robustness_testing.mutator.Mutator` works with an injected `Mutation` instance,
including project-specific mutations and distances. It does not run a model or
interpret expected outputs. The default text wrapper is `TextInput`; pass an
`input_factory` callable to use your own `Input` subclass.

```python
from robustness_testing import Mutator, RandomWordsMutation, WordEditDistance

mutation = RandomWordsMutation("WordSwapQWERTY", distance=WordEditDistance())
mutator = Mutator(mutation, metadata={"Transformation": "WordSwapQWERTY"})
rows = mutator.mutate(
    [{"input": "The light must stay on", "expected_output": "some reference"}],
    max_distance=1, num_mutations=5, max_attempts=100,
)
mutator.mutate_csv("inputs.csv", "mutated.csv", max_distance=1, num_mutations=5)
```

The CSV method expects an `input` column by default and preserves every other
column, including any reference outputs. It adds `Original_Input`, per-row
`Input_Distance_To_Original_Input`, the maximum input distance, sample count and
number, and mutation/distance labels. Column names can be adapted with
`input_column` and `original_input_column`. Labels default to fully qualified
class names; optional `metadata` labels record CLI aliases and transformations.
Only changed inputs are collected. `max_attempts` (default 100, positive integer)
caps the total number of mutation calls **per original input**, not per sample.
Each attempt starts from the original input. Unchanged results are discarded
and retried until `num_mutations` samples have been collected or the budget is
exhausted. Repeated changed samples still count; uniqueness is not guaranteed.
On exhaustion, a warning reports the shortfall and the collected rows are
returned, possibly none. `Num_Mutations` remains the requested count;
`Mutation_Number` numbers accepted samples consecutively from 1.
`mutate_csv()` accepts the same `max_attempts` argument. The CSV schema is
unchanged; an original with no successful mutations has no rows in that CSV.

The batch example uses the same class and standard-library CSV handling:

```bash
python -m pip install -e .
python examples/mutate_batch.py inputs.csv mutated.csv --max-distance 1 -n 5 --transformation WordSwapQWERTY
python examples/mutate_batch.py inputs.csv mutated.csv --max-distance 1 -n 5 --max-attempts 200
```

Use `--input-column text` for a differently named source column. TextAttack
resources are loaded only when its mutation is invoked. `Mutator` itself uses
only the standard library and does not import TextAttack or pandas.

Use `--transformation` with `WordSwapInvisibleCharacters`,
`WordSwapHomoglyphSwap`, `WordSwapDeletions`, or `WordSwapReorderings` to sample
one replacement per selected word while preserving the original whitespace.

`examples/mutate_single.py` demonstrates mutating one `TextInput` directly. It
creates a `WordEditDistance` and `RandomWordsMutation`, applies a TextAttack
transformation within epsilon 3, and prints the original and mutated text. This
small example uses TextAttack/Flair directly; unlike `mutate_batch.py`, it does
not read or write CSV files.

## Testing a black-box pipeline

```python
from robustness_testing import Tester, WordEditDistance

def pipeline(text, row_data):
    # Pass only the context your model needs; references are for evaluation.
    return text.upper()

tester = Tester(pipeline, WordEditDistance())
inputs = tester.load_inputs(["mutated.csv"])
result = tester.run(inputs, epsilon=2)
search = tester.run(
    inputs, mode="search-epsilon", output_distance_threshold=3,
    min_epsilon=1, epsilon_step="double", max_iterations=5,
    threshold_check="individual", clear_cache_each_iteration=True,
)
```

The callable receives an input text and its dataset row, including any context
columns. Default columns are `input`, `Original_Input`, and `expected_output`;
all three names are configurable. Prepared datasets use `Mutator`'s mutation
metadata. Generated and expected values are wrapped in `TextOutput` by default;
inject `output_factory` and optionally `reference_factory` for structured values
or project-specific `Output` subclasses. Inject any library or project-specific
`Distance`. `batch_pipeline(rows)` is optional and useful for model reuse; it
must return one generated value per row in the same order.

`run()` returns final `Results`, an `Iterations` history, the maximum tested
passing epsilon, and a stop reason. In `max-delta` mode, `Iterations[0]`
contains all three output-distance estimates: `Max_Delta`, `Average_Delta`,
and `Percentile_Delta`, regardless of `threshold_check`. The percentile uses
`max_exceedance_percentage` (default 5), also recorded in the observation as
`Max_Exceedance_Percentage`. Search observations include these same estimates;
`threshold_check` only selects `Checked_Delta` for threshold decisions.
The example prints this summary as JSON in either mode; no additional pipeline
calls are needed to compute the three estimates. Results preserve source columns and add
`Expected_Output`, `Generated_Output`, the output-distance measure, and distances
to both expected and original outputs. Each original runs once per call to
`run()` by default, with independent caches between runs. In epsilon search,
`clear_cache_each_iteration=True` reruns all inputs selected at that epsilon,
including each original baseline, which is useful for nondeterministic pipelines.
Baselines are excluded from the
maximum and global mutation-row average; thresholds are inclusive. Invalid
output distances remain unavailable and cannot establish a passing bound.
Search continues when originals have no changed samples, even if there are no
changed samples at all yet. Distances are computed over changed samples only;
`Benchmarks_Without_Mutations` records missing coverage but does not prevent an
epsilon from passing. Passing requires at least one changed sample and the
checked distance to stay within the threshold. NaN and None output distances are
ignored in statistics by default, but counted in `Unavailable_Output_Distances`.
If none remain, statistics stay unset and search continues without declaring a
passing bound. Set `run(stop_on_nan=True)` (or `--stop-on-nan` in the example)
to restore stopping on unavailable distances. Infinity still exceeds any finite
threshold under individual/average checks. Summaries record the policy in `Stop_On_NaN`.
Use `threshold_check="percentile", max_exceedance_percentage=5` to continue
epsilon search while at most 5% of individual mutated result rows have distance
to the original output strictly above the configured output threshold. Search
stops at the first iteration exceeding this percentage. Exactly 5% passes, and
distances equal to the output threshold are within it. The percentage accepts
values from 0 to 100 and defaults to 5. The example runner exposes these as
`--threshold-check percentile --max-exceedance-percentage 5`.

To compare allowances on the same samples, pass a tuple or list to the API.

```python
result = tester.run(
    inputs, mode="search-epsilon", output_distance_threshold=3,
    threshold_check="percentile", max_exceedance_percentage=(5, 10),
)
for percentage, outcome in result["Percentile_Searches"].items():
    print(percentage, outcome["Max_Passing_Observed_Input_Distance"],
          outcome["Iteration_Count"], outcome["Stop_Reason"])
```

In both modes each observation's `Percentiles` maps percentage strings
(e.g. `"5"` and `"10"`) to `Percentile_Delta` and `Threshold_Holds`.
The shared percentile search runs until the largest allowance fails or
another stopping condition applies. Each `Percentile_Searches` entry covers
only the prefix through that allowance's first failure. Later observations
cannot restore a failed search. The scalar fields describe the largest
allowance for percentile checks and the smallest for other checks.
Passing a single number preserves single-allowance behaviour.

Repeated mutation rows count separately; baselines are excluded. Unavailable
distances do not count as exceedances but stay in the mutated-row denominator,
matching the reporting criterion. Thus with missing distances this is not a
guarantee that 95% have known within-threshold outputs. No usable distances
still means no passing bound, and `stop_on_nan=True` retains its stopping rule.
Infinite distances count as exceedances and can be tolerated within the budget.
Percentile observations include `Percentile_Delta` (also `Checked_Delta`),
`Max_Exceedance_Percentage`, `Outputs_Above_Threshold`, and
`Outputs_Above_Threshold_Percentage`. The percentile delta is the smallest
non-negative observed-distance cutoff meeting the percentage budget, without
interpolation; it is compared to the configured output threshold.
Bounds are empirical over the sampled inputs, not universal guarantees.

For fresh sampling at every search step, supply
`generate_mutations(epsilon, iteration)`, returning prepared rows using a
`Mutator` or another generator. Previous observations are retained. Without a
generator, search is limited by each original's recorded generation coverage.
By default, once a changed input has been evaluated, the search stops before
running the pipeline on a fresh batch that fails to increase the largest
observed input distance. This includes an empty batch. Initial empty batches
do not trigger the rule. A random sample can miss attainable changes, so this
is an empirical stopping rule. Use `stop_on_input_distance_plateau=False` in
`Tester.run()` to continue sampling at larger budgets.

Each iteration reports the requested `Epsilon` and the cumulative
`Max_Observed_Input_Distance` over changed inputs (null before any changes).
`Max_Tested_Passing_Epsilon` and `Max_Passing_Observed_Input_Distance` give
these values at the last passing step. The summary records the setting in
`Stop_On_Input_Distance_Plateau`. When `Stop_Reason` is
`input_distance_plateau`, `Plateau_Iteration`, `Plateau_Epsilon` and
`Plateau_Batch_Max_Input_Distance` describe the skipped batch. It is excluded
from `Iterations` and `Results` and does not trigger the callback.

An optional `on_iteration(iteration, epsilon, results, observation)` callback
can save result CSVs and add file paths to the observation; no storage format is
imposed on model-specific results.

Optionally set `run(wall_time_limit_hours=24)` (or `--wall-time-limit-hours 24`
in the example) to bound an epsilon search. The default is no time limit.
Time includes mutation generation, pipeline/model setup and distance calculations
inside `run()`. At expiry the current iteration is aborted; completed iterations,
their results and the last passing epsilon are retained. The returned
`Stop_Reason` is `wall-time limit exceeded`; `Aborted_Iteration`, `Aborted_Epsilon`
and `Wall_Time_Limit_Hours` record the interruption. Incomplete iteration rows
are not returned. Persistence callbacks run without the alarm so files are not
truncated; their elapsed time still counts toward the next iteration's deadline.
If time expires while saving, the completed iteration is retained and no
`Aborted_Iteration` is recorded.
This uses Unix `SIGALRM` in the main thread and cannot share an existing alarm.
Native extensions that do not return control to Python can delay interruption;
this is not a process-killing scheduler limit. Allow extra scheduler time for
saving reports after cancellation.

The example script demonstrates the uppercase callable without LTL or model
dependencies (its inputs need an `expected_output` column):

```bash
python examples/robustness.py --eval-files mutated.csv --epsilon 2
python examples/robustness.py --eval-files eps1.csv eps2.csv eps4.csv --mode search-epsilon --delta 3
```

## Semantic text distances

Install the optional Sentence Transformers dependency with
`python -m pip install -e '.[semantic]'`. All three classes accept pairs of
`TextInput` or pairs of `TextOutput` through the same `Distance` interface used by `Tester`.

```python
from robustness_testing import CrossEncoderDistance, InferenceCrossEncoder, TextEmbeddingDistance

embedding = TextEmbeddingDistance("sentence-transformers/all-MiniLM-L6-v2", metric="angular")
cross_encoder = CrossEncoderDistance("cross-encoder/stsb-roberta-base")
nli = InferenceCrossEncoder("cross-encoder/nli-deberta-v3-small", aggregation="geo")
```

- `TextEmbeddingDistance` defaults to `cosine` (one minus cosine similarity).
  It also supports `euclidean`, `manhattan`, and `dot` (the norm induced by
  the raw dot product, equivalent to Euclidean distance). `normalized_euclidean`
  is half the Euclidean distance between unit vectors, and `angular` is the
  angle divided by π. Both normalized measures range from zero to one.
- `CrossEncoderDistance` returns one minus the sigmoid of a single model logit.
  Pair order is preserved. Pass `instruction` to override the checkpoint's
  default prompt via `CrossEncoder.predict(prompt=...)`. Omit it to use the
  checkpoint's default.
- `InferenceCrossEncoder` applies softmax and reads the entailment class
  probability in both premise–hypothesis orders. It returns one minus the
  arithmetic mean (`avg`, the default), minimum (`min`), or geometric mean
  (`geo`). Set `entailment_index` for checkpoints without a named entailment label.
