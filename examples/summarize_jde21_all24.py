#!/usr/bin/env python3
"""
Summarize JDE21 results on BBOB-10D.

Input:
  results/jde21_all24_raw.csv
  results/jde21_all24_curves.csv  optional

Outputs:
  results/jde21_all24_summary.csv
  results/jde21_all24_curve_summary.csv  optional

Run from repository root:
  python examples/summarize_jde21_all24.py
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"

RAW_CSV = RESULTS_DIR / "jde21_all24_raw.csv"
CURVE_CSV = RESULTS_DIR / "jde21_all24_curves.csv"

SUMMARY_CSV = RESULTS_DIR / "jde21_all24_summary.csv"
CURVE_SUMMARY_CSV = RESULTS_DIR / "jde21_all24_curve_summary.csv"


def safe_float(x):
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return float("nan")


def mean(values):
    values = [v for v in values if math.isfinite(v)]
    if not values:
        return float("nan")
    return statistics.mean(values)


def std(values):
    values = [v for v in values if math.isfinite(v)]
    if len(values) <= 1:
        return 0.0
    return statistics.stdev(values)


def median(values):
    values = [v for v in values if math.isfinite(v)]
    if not values:
        return float("nan")
    return statistics.median(values)


def sci(x):
    """Format number for table display."""
    if not math.isfinite(x):
        return "nan"
    return f"{x:.4E}"


def summarize_raw_results():
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Cannot find input file: {RAW_CSV}")

    rows_by_function = defaultdict(list)

    with RAW_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fid = int(row["function_id"])
            rows_by_function[fid].append(row)

    out_fields = [
        "algorithm",
        "function_id",
        "n_runs",
        "mean_final_cost",
        "std_final_cost",
        "mean_best_cost",
        "std_best_cost",
        "median_best_cost",
        "min_best_cost",
        "max_best_cost",
        "mean_fes",
        "mean_std_text",
    ]

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()

        for fid in sorted(rows_by_function):
            rows = rows_by_function[fid]

            algorithm = rows[0].get("algorithm", "JDE21")
            final_costs = [safe_float(r["final_cost"]) for r in rows]
            best_costs = [safe_float(r["best_cost"]) for r in rows]
            fes_values = [safe_float(r["fes"]) for r in rows]

            mean_final = mean(final_costs)
            std_final = std(final_costs)

            mean_best = mean(best_costs)
            std_best = std(best_costs)

            med_best = median(best_costs)
            min_best = min(best_costs)
            max_best = max(best_costs)

            writer.writerow(
                {
                    "algorithm": algorithm,
                    "function_id": fid,
                    "n_runs": len(rows),
                    "mean_final_cost": mean_final,
                    "std_final_cost": std_final,
                    "mean_best_cost": mean_best,
                    "std_best_cost": std_best,
                    "median_best_cost": med_best,
                    "min_best_cost": min_best,
                    "max_best_cost": max_best,
                    "mean_fes": mean(fes_values),
                    "mean_std_text": f"{sci(mean_best)} ± {sci(std_best)}",
                }
            )

    print(f"[OK] Saved summary to: {SUMMARY_CSV}")

    print()
    print("JDE21 summary preview:")
    print("function_id | mean_best_cost ± std_best_cost")
    print("-" * 55)

    with SUMMARY_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            print(
                f"{int(row['function_id']):>11d} | "
                f"{row['mean_std_text']}"
            )


def summarize_curve_results():
    if not CURVE_CSV.exists():
        print()
        print(f"[SKIP] Cannot find curve file: {CURVE_CSV}")
        return

    # key = (function_id, curve_index)
    values_by_key = defaultdict(list)
    fes_by_key = {}

    with CURVE_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fid = int(row["function_id"])
            curve_index = int(row["curve_index"])
            fes_estimated = int(float(row["fes_estimated"]))
            cost = safe_float(row["cost"])

            key = (fid, curve_index)
            values_by_key[key].append(cost)
            fes_by_key[key] = fes_estimated

    out_fields = [
        "algorithm",
        "function_id",
        "curve_index",
        "fes_estimated",
        "n_runs",
        "mean_cost",
        "std_cost",
        "median_cost",
        "min_cost",
        "max_cost",
    ]

    with CURVE_SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()

        for key in sorted(values_by_key):
            fid, curve_index = key
            costs = values_by_key[key]

            writer.writerow(
                {
                    "algorithm": "JDE21",
                    "function_id": fid,
                    "curve_index": curve_index,
                    "fes_estimated": fes_by_key[key],
                    "n_runs": len(costs),
                    "mean_cost": mean(costs),
                    "std_cost": std(costs),
                    "median_cost": median(costs),
                    "min_cost": min(costs),
                    "max_cost": max(costs),
                }
            )

    print()
    print(f"[OK] Saved curve summary to: {CURVE_SUMMARY_CSV}")


def main():
    summarize_raw_results()
    summarize_curve_results()

    print()
    print("Done.")


if __name__ == "__main__":
    main()