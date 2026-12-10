"""Recompute Part 2 clipping metrics from saved statistics, without new gradients."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.analysis import aggregate
from experiments.report import table
from src.science import (clipped_difference_squared, clipping_metrics_from_statistics, median_interval,
                         paired_interval)

KEYS = ("mse", "total_bias_squared", "estimator_bias_squared", "shared_bias_squared", "cross_term",
        "noise_floor", "signal_squared", "variance", "rate")


def recompute(source, arrays, multipliers, absolute, reference_draws=None, max_split_distance=None):
    """Metrics for one saved timestep at new thresholds, reference size, or record subset.

    Relative thresholds always multiply the median pooled norm of the full
    reference over all records, so labels mean the same cutoff in every variant.
    """
    methods = [name[:-len("_gram")] for name in arrays.files if name.endswith("_gram")]
    full = arrays["references"]
    anchor = float(np.median(np.sqrt((full[:, 0] + full[:, 1] + 2 * full[:, 2]) / 4)))
    thresholds = {f"{c:g}": c for c in absolute}
    thresholds.update({f"{c:g}x": c * anchor for c in multipliers})
    cutoffs = {**thresholds, "unclipped": float("inf")}
    if reference_draws is None:
        references = full
        products = {m: (arrays[f"{m}_first"], arrays[f"{m}_second"]) for m in methods}
    else:
        if "prefix_draws" not in arrays.files or reference_draws not in arrays["prefix_draws"]:
            raise ValueError(f"No saved reference prefix of {reference_draws} draws")
        position = list(arrays["prefix_draws"]).index(reference_draws)
        references = arrays["prefix_references"][:, position]
        products = {m: (arrays[f"{m}_prefix_first"][:, position], arrays[f"{m}_prefix_second"][:, position])
                    for m in methods}
    paired = "independent_correlated_cross" in arrays.files
    rows = []
    for index, record in enumerate(source["records"]):
        distances = {int(n): value for n, value in record["split_reference_distance"].items()}
        distance = distances[reference_draws or max(distances)]
        if max_split_distance is not None and distance > max_split_distance:
            continue
        row = dict(document_group=record["document_group"], part2={}, paired={})
        for label, cutoff in cutoffs.items():
            row["part2"][label] = {
                m: clipping_metrics_from_statistics(
                    dict(gram=arrays[f"{m}_gram"][index], first=products[m][0][index],
                         second=products[m][1][index], references=references[index]), cutoff)
                for m in methods}
            if paired:
                row["paired"][label] = clipped_difference_squared(
                    arrays["independent_gram"][index], arrays["correlated_gram"][index],
                    arrays["independent_correlated_cross"][index], cutoff)
        rows.append(row)
    if len(rows) < 2:
        raise ValueError("Fewer than two records remain")
    summary, robust = {}, {}
    for label in cutoffs:
        summary[label] = aggregate(rows, lambda r: r["part2"][label], KEYS)
        if paired:
            summary[label]["expected_difference_squared"] = {
                "correlated_vs_independent": paired_interval([r["paired"][label] for r in rows])}
        if "independent" in methods and "correlated" in methods:
            robust[label] = {}
            for key in KEYS:
                delta = np.array([r["part2"][label]["correlated"][key] - r["part2"][label]["independent"][key]
                                  for r in rows])
                robust[label][key] = dict(median_difference=median_interval(delta),
                                          fraction_correlated_lower=float((delta < 0).mean()),
                                          fraction_correlated_higher=float((delta > 0).mean()))
    return dict(time=source["time"], anchor=anchor, thresholds=thresholds, reference_draws=reference_draws,
                max_split_distance=max_split_distance, records_used=len(rows), records_total=len(source["records"]),
                intervals="Pointwise paired record bootstrap of the mean and of the median difference",
                summary=summary, robust=robust)


def flat_rows(result):
    for label, stats in result["summary"].items():
        for metric, methods in stats.items():
            for method, values in methods.items():
                if not method.startswith("leave_one_"):
                    yield dict(threshold=label, absolute=result["thresholds"].get(label), metric=metric,
                               method=method, statistic="mean", value=values[0], low=values[1], high=values[2])
        for metric, values in result["robust"].get(label, {}).items():
            median = values["median_difference"]
            yield dict(threshold=label, absolute=result["thresholds"].get(label), metric=metric,
                       method="correlated_minus_independent", statistic="median", value=median[0],
                       low=median[1], high=median[2],
                       fraction_correlated_lower=values["fraction_correlated_lower"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="analysis output directory holding part2/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--multipliers", type=float, nargs="*", default=[])
    parser.add_argument("--absolute", type=float, nargs="*", default=[])
    parser.add_argument("--reference-draws", type=int, help="use the stream means over this saved prefix")
    parser.add_argument("--max-split-distance", type=float,
                        help="keep records whose reference streams differ by at most this relative distance")
    args = parser.parse_args()
    files = sorted((args.run / "part2").glob("t-*.npz"))
    if not files:
        raise SystemExit("No saved statistics under part2/")
    args.out.mkdir(parents=True, exist_ok=False)
    for file in files:
        source = json.loads(file.with_suffix(".json").read_text())
        multipliers = args.multipliers
        if not multipliers and not args.absolute:
            multipliers = source["config"].get("multipliers", [])
            args.absolute = source["config"].get("absolute_thresholds", [])
        result = recompute(source, np.load(file), multipliers, args.absolute, args.reference_draws,
                           args.max_split_distance)
        result["source"] = str(file)
        (args.out / file.with_suffix(".json").name).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        table(args.out / file.with_suffix(".csv").name, list(flat_rows(result)))
