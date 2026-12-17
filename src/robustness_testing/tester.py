"""Run black-box pipelines against prepared mutation datasets."""

from __future__ import annotations

import csv
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import signal
import threading
import time
from typing import Any, Callable, Iterable, Mapping
import warnings

from .core import Distance, Output
from .mutator import MUTATION_METADATA_COLUMNS


class _WallTimeLimitExceeded(BaseException):
    # Pipeline handlers catching Exception must not swallow cancellation.
    pass


@contextmanager
def _wall_time_limit(deadline):
    if deadline is None:
        yield
        return
    if not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread():
        raise ValueError("Wall-time limits require a Unix main-thread runner")
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise ValueError("Wall-time limits cannot share an active SIGALRM timer")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _WallTimeLimitExceeded

    def interrupt(signum, frame):
        raise _WallTimeLimitExceeded

    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@dataclass(frozen=True)
class TextOutput(Output[str]):
    text: str

    @property
    def value(self) -> str:
        return self.text


def _percentages(value):
    values = value if isinstance(value, (tuple, list)) else (value,)
    percentages = sorted({Distance.validate_distance_value(p) for p in values})
    if not percentages or percentages[-1] > 100:
        raise ValueError("Provide at least one exceedance percentage between 0 and 100")
    return percentages


def _percentage_key(value):
    return str(value).removesuffix(".0")


def _percentile_search(history, key, stop_reason):
    """Take only the prefix an independent search would have evaluated."""
    passing = None
    count = 0
    for count, step in enumerate(history, 1):
        holds = step["Percentiles"][key]["Threshold_Holds"]
        if holds is False:
            stop_reason = "threshold_exceeded"
            break
        if holds:
            passing = step
    return {
        "Iteration_Count": count,
        "Stop_Reason": stop_reason,
        "Max_Tested_Passing_Epsilon": passing["Epsilon"] if passing else None,
        "Max_Passing_Observed_Input_Distance": passing["Max_Observed_Input_Distance"] if passing else None,
    }


class Tester:
    """Test a callable pipeline(text, row_data) using an injected output distance.

    Factories wrap generated/reference values as Output objects. An optional
    batch_pipeline(rows) avoids per-input model initialization. Mutation
    generation and result persistence remain injectable, domain-specific calls.
    """

    def __init__(
        self, pipeline: Callable, output_distance: Distance, *,
        output_factory: Callable = TextOutput, reference_factory: Callable | None = None,
        input_column: str = "input", expected_output_column: str = "expected_output",
        original_input_column: str = "Original_Input", batch_pipeline: Callable | None = None,
    ):
        if not callable(pipeline) or not isinstance(output_distance, Distance):
            raise TypeError("pipeline must be callable and output_distance must be a Distance")
        if not callable(output_factory) or (reference_factory is not None and not callable(reference_factory)):
            raise TypeError("Output factories must be callable")
        if batch_pipeline is not None and not callable(batch_pipeline):
            raise TypeError("batch_pipeline must be callable")
        self.pipeline = pipeline
        self.batch_pipeline = batch_pipeline
        self.output_distance = output_distance
        self.output_factory = output_factory
        self.reference_factory = reference_factory if reference_factory is not None else output_factory
        self.input_column = input_column
        self.expected_output_column = expected_output_column
        self.original_input_column = original_input_column
        names = (input_column, expected_output_column, original_input_column)
        if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != 3:
            raise ValueError("Input, expected-output, and original-input columns must have distinct non-empty names")
        self._required_columns = {*names, *MUTATION_METADATA_COLUMNS}

    def _validate_inputs(self, inputs: Iterable[Mapping[str, Any]]) -> list[dict]:
        rows, references, measures = [], {}, set()
        for source in inputs:
            row = dict(source)
            if missing := self._required_columns - row.keys():
                raise ValueError(f"Input row is missing columns: {', '.join(sorted(missing))}")
            if not isinstance(row[self.input_column], str) or not isinstance(row[self.original_input_column], str):
                raise TypeError("Input and original-input texts must be strings")
            for column in ("Input_Distance_To_Original_Input", "Max_Input_Distance_To_Original_Input"):
                if isinstance(row[column], bool):
                    raise TypeError(f"{column} must be a finite non-negative distance")
                row[column] = Distance.validate_distance_value(float(row[column]))
            if row["Input_Distance_To_Original_Input"] > row["Max_Input_Distance_To_Original_Input"]:
                raise ValueError("An input distance exceeds its recorded generation limit")
            original = row[self.original_input_column]
            if original in references and references[original] != row[self.expected_output_column]:
                raise ValueError("Each original input must have a single expected output")
            references[original] = row[self.expected_output_column]
            measures.add(row["Input_Distance_Measure"])
            rows.append(row)
        if not rows:
            raise ValueError("Evaluation datasets are empty")
        if len(measures) != 1:
            raise ValueError("All evaluation datasets must use the same input distance measure")
        return rows

    def load_inputs(self, filenames: Iterable[str | Path]) -> list[dict]:
        """Load CSVs produced by Mutator, retaining reference/context columns."""
        inputs = []
        for filename in filenames:
            with Path(filename).open(newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                columns = reader.fieldnames or []
                if not columns or len(set(columns)) != len(columns):
                    raise ValueError(f"{filename}: missing or duplicate CSV column names")
                if missing := self._required_columns - set(columns):
                    raise ValueError(f"{filename} is missing columns: {', '.join(sorted(missing))}")
                rows = list(reader)
                if any(None in row or any(value is None for value in row.values()) for row in rows):
                    raise ValueError(f"{filename}: CSV rows must match the header width")
                inputs.extend(rows)
        return self._validate_inputs(inputs)

    def _evaluate(self, rows: list[dict], original_outputs: dict) -> list[dict]:
        outputs = list(self.batch_pipeline([dict(row) for row in rows])) if self.batch_pipeline is not None else [
            self.pipeline(row[self.input_column], dict(row)) for row in rows
        ]
        if len(outputs) != len(rows):
            raise RuntimeError(f"Pipeline returned {len(outputs)} outputs for {len(rows)} inputs")
        original_outputs.update({
            row[self.original_input_column]: output
            for row, output in zip(rows, outputs)
            if row[self.input_column] == row[self.original_input_column]
        })
        results = []
        for row, output in zip(rows, outputs):
            result = {
                **row, "Expected_Output": row[self.expected_output_column], "Generated_Output": output,
                "Output_Distance_Measure": type(self.output_distance).__name__,
            }
            for column, reference, factory in (
                ("Output_Distance_To_Expected_Output", row[self.expected_output_column], self.reference_factory),
                ("Output_Distance_To_Original_Output", original_outputs[row[self.original_input_column]], self.output_factory),
            ):
                try:
                    result[column] = self.output_distance(self.output_factory(output), factory(reference))
                except ValueError as exc:
                    result[column] = None
                    warnings.warn(f"{column} unavailable for input {row[self.input_column]!r}: {exc}", RuntimeWarning, stacklevel=2)
            results.append(result)
        return results

    @staticmethod
    def summarize(results, epsilon, threshold_check, threshold, *, input_column="input", original_input_column="Original_Input", stop_on_nan=False, max_exceedance_percentage=5):
        if threshold_check not in ("individual", "average", "percentile"):
            raise ValueError("threshold_check must be individual, average, or percentile")
        percentages = _percentages(max_exceedance_percentage)
        max_exceedance_percentage = percentages[-1] if threshold_check == "percentile" else percentages[0]
        mutations = [row for row in results if row[input_column] != row[original_input_column]]
        distances = []
        for row in mutations:
            value = row["Output_Distance_To_Original_Output"]
            value = None if value is None else float(value)
            distances.append(None if value is None or math.isnan(value) else (
                value if value == math.inf else Distance.validate_distance_value(value)
            ))
        missing = sorted({row[original_input_column] for row in results} - {row[original_input_column] for row in mutations})
        unavailable = distances.count(None)
        distances = [value for value in distances if value is not None]
        complete = bool(distances) and not (stop_on_nan and unavailable)
        maximum = max(distances) if complete else None
        average = math.fsum(value / len(distances) for value in distances) if complete else None
        distances.sort(reverse=True)
        percentiles = {}
        for percentage in percentages:
            allowed = math.floor(len(mutations) * percentage / 100)
            delta = (distances[allowed] if allowed < len(distances) else 0.0) if complete else None
            percentiles[_percentage_key(percentage)] = {
                "Percentile_Delta": delta,
                "Threshold_Holds": delta <= threshold if delta is not None and threshold is not None else None,
            }
        percentile_delta = percentiles[_percentage_key(max_exceedance_percentage)]["Percentile_Delta"]
        checked = {"individual": maximum, "average": average, "percentile": percentile_delta}[threshold_check]
        percentile = {}
        if threshold_check == "percentile":
            above = sum(value > threshold for value in distances) if threshold is not None else None
            percentile = {
                "Outputs_Above_Threshold": above,
                "Outputs_Above_Threshold_Percentage": 100 * above / len(mutations) if above is not None and mutations else None,
            }
        return {
            "Epsilon": epsilon, "Max_Delta": maximum, "Average_Delta": average,
            "Max_Observed_Input_Distance": max(
                (float(row["Input_Distance_To_Original_Input"]) for row in mutations
                 if "Input_Distance_To_Original_Input" in row), default=None,
            ),
            "Percentiles": percentiles,
            "Percentile_Delta": percentile_delta, "Max_Exceedance_Percentage": max_exceedance_percentage,
            "Threshold_Check": threshold_check, "Checked_Delta": checked,
            "Output_Distance_Threshold": threshold,
            "Threshold_Holds": checked <= threshold if checked is not None and threshold is not None else None,
            "Mutated_Rows": len(mutations), "Unavailable_Output_Distances": unavailable,
            "Benchmarks_Without_Mutations": missing,
            **percentile,
        }

    def run(
        self, inputs, *, mode="max-delta", epsilon=None, output_distance_threshold=None,
        threshold_check="individual", min_epsilon=1, epsilon_step="double", max_iterations=5,
        generate_mutations=None, on_iteration=None, clear_cache_each_iteration=False, stop_on_nan=False,
        max_exceedance_percentage=5, wall_time_limit_hours=None, stop_on_input_distance_plateau=True,
    ) -> dict:
        """Return final Results and a robustness summary over sampled mutations.

        generate_mutations(epsilon, iteration) returns fresh prepared rows;
        on_iteration(iteration, epsilon, results, observation) can persist them
        and add paths to the observation. Prior samples and baselines are reused.
        By default, after observing a mutation, stop before evaluating a
        fresh batch that does not increase the largest measured input distance.
        Set stop_on_input_distance_plateau=False to keep sampling instead.
        A run has independent caches, including when this Tester is reused.
        NaN/None output distances are ignored unless stop_on_nan is enabled.
        Every observation includes Max_Delta, Average_Delta and Percentile_Delta,
        including the single observation returned by max-delta mode.
        Percentile checks allow max_exceedance_percentage of mutated rows to
        exceed the threshold; unavailable rows stay in this row denominator.
        Supply a list or tuple of percentages for shared observations. The
        largest allowance controls a percentile search. Percentile_Searches
        records each allowance's result up to its own first failure.
        wall_time_limit_hours optionally aborts an in-progress search iteration
        using SIGALRM (Unix/main thread). Only completed iterations are returned.
        Persistence callbacks run without the alarm so saved files stay intact.
        """
        started = time.monotonic()
        if mode not in ("max-delta", "search-epsilon"):
            raise ValueError("mode must be max-delta or search-epsilon")
        if threshold_check not in ("individual", "average", "percentile") or epsilon_step not in ("double", "add-one"):
            raise ValueError("Invalid threshold_check or epsilon_step")
        percentages = _percentages(max_exceedance_percentage)
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        min_epsilon = Distance.validate_distance_value(min_epsilon)
        if min_epsilon == 0:
            raise ValueError("min_epsilon must be positive")
        if epsilon is not None:
            epsilon = Distance.validate_distance_value(epsilon)
        if output_distance_threshold is not None:
            output_distance_threshold = Distance.validate_distance_value(output_distance_threshold)
        search = mode == "search-epsilon"
        if wall_time_limit_hours is not None:
            wall_time_limit_hours = Distance.validate_distance_value(wall_time_limit_hours)
            if not search or wall_time_limit_hours == 0 or not math.isfinite(wall_time_limit_hours * 3600):
                raise ValueError("wall_time_limit_hours must be positive and requires search-epsilon mode")
        deadline = None if wall_time_limit_hours is None else started + wall_time_limit_hours * 3600
        if search and (output_distance_threshold is None or epsilon is not None):
            raise ValueError("Search requires an output threshold and uses min_epsilon, not epsilon")
        if generate_mutations is not None and (not search or not callable(generate_mutations)):
            raise ValueError("generate_mutations must be callable and requires search-epsilon mode")
        if clear_cache_each_iteration and not search:
            raise ValueError("clear_cache_each_iteration requires search-epsilon mode")
        if on_iteration is not None and not callable(on_iteration):
            raise TypeError("on_iteration must be callable")
        rows = self._validate_inputs(inputs)
        originals = {}
        limits = {}
        for row in rows:
            original = row[self.original_input_column]
            if original not in originals:
                originals[original] = {**row, self.input_column: original, "Input_Distance_To_Original_Input": 0.0, "Mutation_Number": 0}
            limits[original] = max(limits.get(original, 0), row["Max_Input_Distance_To_Original_Input"])
        coverage = None if generate_mutations is not None else min(limits.values())
        epsilon = min_epsilon if search else (max(limits.values()) if epsilon is None else epsilon)
        suite = list(originals.values())
        if generate_mutations is None:
            suite.extend(row for row in rows if row[self.input_column] != row[self.original_input_column])
        cached, original_outputs, history, results = {}, {}, [], []
        passing = passing_distance = None
        plateau = {}
        aborted_iteration = None
        reason = "iteration_limit" if search else "completed"
        for iteration in range(1, (max_iterations if search else 1) + 1):
            if coverage is not None and search and epsilon > coverage:
                reason = "dataset_limit"
                break
            try:
                with _wall_time_limit(deadline):
                    if generate_mutations is not None:
                        fresh = list(generate_mutations(epsilon, iteration))
                        fresh = self._validate_inputs(fresh) if fresh else []
                        for row in fresh:
                            original = row[self.original_input_column]
                            if original not in originals or row[self.expected_output_column] != originals[original][self.expected_output_column]:
                                raise ValueError("Generated inputs must preserve the original inputs and reference outputs")
                            if row["Input_Distance_Measure"] != rows[0]["Input_Distance_Measure"] or row["Input_Distance_To_Original_Input"] > epsilon:
                                raise ValueError("Generated input distances must use the configured measure and stay within epsilon")
                        changed = [row for row in fresh if row[self.input_column] != row[self.original_input_column]]
                        previous = history[-1]["Max_Observed_Input_Distance"] if history else None
                        if stop_on_input_distance_plateau and previous is not None:
                            batch_max = max((row["Input_Distance_To_Original_Input"] for row in changed), default=None)
                            if batch_max is None or batch_max <= previous:
                                reason = "input_distance_plateau"
                                plateau = {
                                    "Plateau_Iteration": iteration, "Plateau_Epsilon": epsilon,
                                    "Plateau_Batch_Max_Input_Distance": batch_max,
                                }
                                break
                        suite.extend(changed)
                    if clear_cache_each_iteration:
                        cached.clear()
                        original_outputs.clear()
                    selected = [index for index, row in enumerate(suite) if row["Input_Distance_To_Original_Input"] <= epsilon]
                    pending = [index for index in selected if index not in cached]
                    if pending:
                        cached.update(zip(pending, self._evaluate([suite[index] for index in pending], original_outputs)))
                    iteration_results = [cached[index] for index in selected]
                    observation = self.summarize(iteration_results, epsilon, threshold_check, output_distance_threshold,
                                                 input_column=self.input_column, original_input_column=self.original_input_column,
                                                 stop_on_nan=stop_on_nan, max_exceedance_percentage=percentages)
            except _WallTimeLimitExceeded:
                reason = "wall-time limit exceeded"
                aborted_iteration = iteration
                break
            results = iteration_results
            if on_iteration is not None:
                on_iteration(iteration, epsilon, results, observation)
            history.append(observation)
            if search and observation["Threshold_Holds"]:
                passing = epsilon
                passing_distance = observation["Max_Observed_Input_Distance"]
            if deadline is not None and time.monotonic() >= deadline:
                reason = "wall-time limit exceeded"
                break
            if observation["Checked_Delta"] is None and (not search or (stop_on_nan and observation["Unavailable_Output_Distances"])):
                reason = "incomplete_distances_or_benchmarks"
                break
            if search:
                if observation["Threshold_Holds"] is False:
                    reason = "threshold_exceeded"
                    break
                if iteration < max_iterations:
                    epsilon = Distance.validate_distance_value(epsilon * 2 if epsilon_step == "double" else epsilon + 1)
        summary = {
            "Mode": mode, "Generate_Mutations": generate_mutations is not None,
            "Clear_Cache_Each_Iteration": clear_cache_each_iteration,
            "Stop_On_Input_Distance_Plateau": stop_on_input_distance_plateau,
            **plateau,
            "Stop_On_NaN": stop_on_nan,
            "Max_Exceedance_Percentage": percentages[-1] if threshold_check == "percentile" else percentages[0],
            "Max_Exceedance_Percentages": percentages,
            "Wall_Time_Limit_Hours": wall_time_limit_hours,
            "Aborted_Iteration": aborted_iteration,
            "Aborted_Epsilon": epsilon if aborted_iteration is not None else None,
            "Input_Distance_Measure": rows[0]["Input_Distance_Measure"],
            "Output_Distance_Measure": type(self.output_distance).__name__,
            "Prepared_Input_Coverage_Limit": coverage, "Max_Tested_Passing_Epsilon": passing,
            "Max_Passing_Observed_Input_Distance": passing_distance,
            "Stop_Reason": reason, "Iterations": history, "Results": results,
        }
        if search and threshold_check == "percentile":
            summary["Percentile_Searches"] = {
                key: _percentile_search(history, key, reason)
                for key in map(_percentage_key, percentages)
            }
        return summary
