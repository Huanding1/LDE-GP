#!/usr/bin/env python3
"""
Summarize DEDDQN / RLDAS benchmark results and build the 4-algorithm
BBOB-10D test-set comparison table.

Run from repository root:
  python examples/summarize_benchmark_and_compare_all4.py

Inputs expected under results/:
  shade_all24_summary.csv or shade_all24_raw.csv
  jde21_all24_summary.csv or jde21_all24_raw.csv
  deddqn_bbob_split_benchmark_raw.csv
  rldas_bbob_split_benchmark_raw.csv
  deddqn_bbob_split_benchmark_train_log.csv
  rldas_bbob_split_benchmark_train_log.csv

Outputs under results/:
  deddqn_bbob_split_benchmark_summary.csv
  rldas_bbob_split_benchmark_summary.csv
  deddqn_vs_rldas_split_benchmark_compare.csv
  deddqn_bbob_split_benchmark_train_summary.csv
  rldas_bbob_split_benchmark_train_summary.csv
  four_algorithms_bbob10d_testset_compare.csv
  four_algorithms_bbob10d_testset_report.txt
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    candidates = []
    candidates.extend(list(here.parents))
    candidates.append(Path.cwd().resolve())
    for c in candidates:
        if (c / "results").exists():
            return c
    # Normal case when this file is saved under examples/.
    return here.parents[1]


REPO_ROOT = find_repo_root()
RESULTS_DIR = REPO_ROOT / "results"

DEDDQN_RAW = RESULTS_DIR / "deddqn_bbob_split_benchmark_raw.csv"
RLDAS_RAW = RESULTS_DIR / "rldas_bbob_split_benchmark_raw.csv"
DEDDQN_TRAIN = RESULTS_DIR / "deddqn_bbob_split_benchmark_train_log.csv"
RLDAS_TRAIN = RESULTS_DIR / "rldas_bbob_split_benchmark_train_log.csv"

DEDDQN_SUMMARY = RESULTS_DIR / "deddqn_bbob_split_benchmark_summary.csv"
RLDAS_SUMMARY = RESULTS_DIR / "rldas_bbob_split_benchmark_summary.csv"
DEDDQN_VS_RLDAS_COMPARE = RESULTS_DIR / "deddqn_vs_rldas_split_benchmark_compare.csv"
DEDDQN_TRAIN_SUMMARY = RESULTS_DIR / "deddqn_bbob_split_benchmark_train_summary.csv"
RLDAS_TRAIN_SUMMARY = RESULTS_DIR / "rldas_bbob_split_benchmark_train_summary.csv"
FOUR_ALGO_COMPARE = RESULTS_DIR / "four_algorithms_bbob10d_testset_compare.csv"
REPORT_TXT = RESULTS_DIR / "four_algorithms_bbob10d_testset_report.txt"

TEST_FUNCTIONS = list(range(9, 25))
ALGORITHMS = ["SHADE", "JDE21", "DEDDQN", "RLDAS"]


# ----------------------------- basic helpers -----------------------------

def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Cannot find input file: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def safe_float(x) -> float:
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return float("nan")


def finite_values(values) -> list[float]:
    out = []
    for v in values:
        fv = safe_float(v)
        if math.isfinite(fv):
            out.append(fv)
    return out


def mean(values) -> float:
    vals = finite_values(values)
    return statistics.mean(vals) if vals else float("nan")


def std(values) -> float:
    vals = finite_values(values)
    if len(vals) <= 1:
        return 0.0
    return statistics.stdev(vals)


def median(values) -> float:
    vals = finite_values(values)
    return statistics.median(vals) if vals else float("nan")


def min_finite(values) -> float:
    vals = finite_values(values)
    return min(vals) if vals else float("nan")


def max_finite(values) -> float:
    vals = finite_values(values)
    return max(vals) if vals else float("nan")


def sci(x) -> str:
    x = safe_float(x)
    if not math.isfinite(x):
        return "nan"
    return f"{x:.4E}"


def ratio(a: float, b: float) -> float:
    a = safe_float(a)
    b = safe_float(b)
    if not math.isfinite(a) or not math.isfinite(b) or abs(b) < 1e-300:
        return float("nan")
    return a / b


# ----------------------------- raw summaries -----------------------------

def summarize_raw_results(raw_path: Path, out_path: Path, expected_algorithm: str) -> list[dict]:
    rows = read_csv(raw_path)
    rows_by_function: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        rows_by_function[int(row["function_id"])].append(row)

    out_rows = []
    for fid in sorted(rows_by_function):
        group = rows_by_function[fid]
        final_costs = [r.get("final_cost", "nan") for r in group]
        best_costs = [r.get("best_cost", "nan") for r in group]
        returns = [r.get("return", "nan") for r in group]
        fes_values = [r.get("fes", "nan") for r in group]
        dimensions = sorted({r.get("dimension", "") for r in group})
        max_fes_values = sorted({r.get("maxFEs", "") for r in group})
        trajectory_num_values = sorted({r.get("trajectory_num", "") for r in group if r.get("trajectory_num", "") != ""})
        trajectory_length_values = sorted({r.get("trajectory_length", "") for r in group if r.get("trajectory_length", "") != ""})
        gp_pop_size_values = sorted({r.get("gp_pop_size", "") for r in group if r.get("gp_pop_size", "") != ""})
        gp_cxpb_values = sorted({r.get("gp_cxpb", "") for r in group if r.get("gp_cxpb", "") != ""})
        gp_mutpb_values = sorted({r.get("gp_mutpb", "") for r in group if r.get("gp_mutpb", "") != ""})

        mean_best = mean(best_costs)
        std_best = std(best_costs)
        out_rows.append(
            {
                "algorithm": group[0].get("algorithm", expected_algorithm),
                "function_id": fid,
                "n_runs": len(group),
                "dimension": ";".join(dimensions),
                "maxFEs": ";".join(max_fes_values),
                "trajectory_num": ";".join(trajectory_num_values),
                "trajectory_length": ";".join(trajectory_length_values),
                "gp_pop_size": ";".join(gp_pop_size_values),
                "gp_cxpb": ";".join(gp_cxpb_values),
                "gp_mutpb": ";".join(gp_mutpb_values),
                "mean_final_cost": mean(final_costs),
                "std_final_cost": std(final_costs),
                "mean_best_cost": mean_best,
                "std_best_cost": std_best,
                "median_best_cost": median(best_costs),
                "min_best_cost": min_finite(best_costs),
                "max_best_cost": max_finite(best_costs),
                "mean_return": mean(returns),
                "std_return": std(returns),
                "mean_fes": mean(fes_values),
                "std_fes": std(fes_values),
                "mean_std_text": f"{sci(mean_best)} ± {sci(std_best)}",
            }
        )

    fields = [
        "algorithm",
        "function_id",
        "n_runs",
        "dimension",
        "maxFEs",
        "trajectory_num",
        "trajectory_length",
        "gp_pop_size",
        "gp_cxpb",
        "gp_mutpb",
        "mean_final_cost",
        "std_final_cost",
        "mean_best_cost",
        "std_best_cost",
        "median_best_cost",
        "min_best_cost",
        "max_best_cost",
        "mean_return",
        "std_return",
        "mean_fes",
        "std_fes",
        "mean_std_text",
    ]
    write_csv(out_path, out_rows, fields)
    print(f"[OK] Saved raw summary: {out_path}")
    return out_rows


# ----------------------------- train summaries -----------------------------

def summarize_train_log(train_path: Path, out_path: Path, expected_algorithm: str) -> list[dict]:
    rows = read_csv(train_path)
    rows_by_train_function: dict[str, list[dict[str, str]]] = defaultdict(list)
    rows_by_train_function["ALL"] = []

    for row in rows:
        fid = row.get("train_function_id", "")
        rows_by_train_function[fid].append(row)
        rows_by_train_function["ALL"].append(row)

    out_rows = []
    ordered_keys = sorted([k for k in rows_by_train_function if k != "ALL"], key=lambda x: int(x)) + ["ALL"]

    for key in ordered_keys:
        group = rows_by_train_function[key]
        if not group:
            continue
        group_sorted = sorted(group, key=lambda r: int(float(r.get("step", "0") or 0)))
        losses = [r.get("loss", "nan") for r in group_sorted]
        gbests = [r.get("gbest_mean", "nan") for r in group_sorted]
        steps = [safe_float(r.get("step", "nan")) for r in group_sorted]
        local_steps = [safe_float(r.get("local_step", "nan")) for r in group_sorted]
        learn_steps = [safe_float(r.get("learn_steps", "nan")) for r in group_sorted]
        trajectory_num_values = sorted({r.get("trajectory_num", "") for r in group_sorted if r.get("trajectory_num", "") != ""})
        trajectory_length_values = sorted({r.get("trajectory_length", "") for r in group_sorted if r.get("trajectory_length", "") != ""})
        gp_pop_size_values = sorted({r.get("gp_pop_size", "") for r in group_sorted if r.get("gp_pop_size", "") != ""})
        gp_cxpb_values = sorted({r.get("gp_cxpb", "") for r in group_sorted if r.get("gp_cxpb", "") != ""})
        gp_mutpb_values = sorted({r.get("gp_mutpb", "") for r in group_sorted if r.get("gp_mutpb", "") != ""})

        out_rows.append(
            {
                "algorithm": group_sorted[0].get("algorithm", expected_algorithm),
                "train_function_id": key,
                "n_steps": len(group_sorted),
                "first_step": min_finite(steps),
                "last_step": max_finite(steps),
                "first_local_step": min_finite(local_steps),
                "last_local_step": max_finite(local_steps),
                "last_learn_steps": max_finite(learn_steps),
                "trajectory_num": ";".join(trajectory_num_values),
                "trajectory_length": ";".join(trajectory_length_values),
                "gp_pop_size": ";".join(gp_pop_size_values),
                "gp_cxpb": ";".join(gp_cxpb_values),
                "gp_mutpb": ";".join(gp_mutpb_values),
                "mean_loss": mean(losses),
                "std_loss": std(losses),
                "last_loss": safe_float(group_sorted[-1].get("loss", "nan")),
                "min_loss": min_finite(losses),
                "max_loss": max_finite(losses),
                "mean_gbest_mean": mean(gbests),
                "std_gbest_mean": std(gbests),
                "last_gbest_mean": safe_float(group_sorted[-1].get("gbest_mean", "nan")),
                "min_gbest_mean": min_finite(gbests),
                "max_gbest_mean": max_finite(gbests),
            }
        )

    fields = [
        "algorithm",
        "train_function_id",
        "n_steps",
        "first_step",
        "last_step",
        "first_local_step",
        "last_local_step",
        "last_learn_steps",
        "trajectory_num",
        "trajectory_length",
        "gp_pop_size",
        "gp_cxpb",
        "gp_mutpb",
        "mean_loss",
        "std_loss",
        "last_loss",
        "min_loss",
        "max_loss",
        "mean_gbest_mean",
        "std_gbest_mean",
        "last_gbest_mean",
        "min_gbest_mean",
        "max_gbest_mean",
    ]
    write_csv(out_path, out_rows, fields)
    print(f"[OK] Saved train summary: {out_path}")
    return out_rows


# ----------------------------- comparisons -----------------------------

def rows_to_summary_map(rows: list[dict]) -> dict[int, dict]:
    return {int(r["function_id"]): r for r in rows}


def load_summary_or_summarize(algorithm: str) -> list[dict]:
    """Load summary. If missing, summarize from raw."""
    summary_paths = {
        "SHADE": RESULTS_DIR / "shade_all24_summary.csv",
        "JDE21": RESULTS_DIR / "jde21_all24_summary.csv",
        "DEDDQN": DEDDQN_SUMMARY,
        "RLDAS": RLDAS_SUMMARY,
    }
    raw_paths = {
        "SHADE": RESULTS_DIR / "shade_all24_raw.csv",
        "JDE21": RESULTS_DIR / "jde21_all24_raw.csv",
        "DEDDQN": DEDDQN_RAW,
        "RLDAS": RLDAS_RAW,
    }
    summary_path = summary_paths[algorithm]
    if summary_path.exists():
        return read_csv(summary_path)

    raw_path = raw_paths[algorithm]
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Cannot find {algorithm} summary or raw file. Checked: {summary_path} and {raw_path}"
        )

    print(f"[INFO] {algorithm} summary not found. Summarizing raw file instead: {raw_path}")
    return summarize_raw_results(raw_path, summary_path, algorithm)


def make_deddqn_vs_rldas_compare(deddqn_rows: list[dict], rldas_rows: list[dict]) -> list[dict]:
    deddqn = rows_to_summary_map(deddqn_rows)
    rldas = rows_to_summary_map(rldas_rows)
    out_rows = []

    for fid in TEST_FUNCTIONS:
        if fid not in deddqn or fid not in rldas:
            continue
        deddqn_mean = safe_float(deddqn[fid]["mean_best_cost"])
        rldas_mean = safe_float(rldas[fid]["mean_best_cost"])
        if deddqn_mean < rldas_mean:
            better = "DEDDQN"
        elif rldas_mean < deddqn_mean:
            better = "RLDAS"
        else:
            better = "Tie"

        out_rows.append(
            {
                "function_id": fid,
                "DEDDQN_mean_best_cost": deddqn_mean,
                "DEDDQN_std_best_cost": safe_float(deddqn[fid].get("std_best_cost", "nan")),
                "RLDAS_mean_best_cost": rldas_mean,
                "RLDAS_std_best_cost": safe_float(rldas[fid].get("std_best_cost", "nan")),
                "better_algorithm": better,
                "difference_DEDDQN_minus_RLDAS": deddqn_mean - rldas_mean,
                "ratio_DEDDQN_over_RLDAS": ratio(deddqn_mean, rldas_mean),
            }
        )

    fields = [
        "function_id",
        "DEDDQN_mean_best_cost",
        "DEDDQN_std_best_cost",
        "RLDAS_mean_best_cost",
        "RLDAS_std_best_cost",
        "better_algorithm",
        "difference_DEDDQN_minus_RLDAS",
        "ratio_DEDDQN_over_RLDAS",
    ]
    write_csv(DEDDQN_VS_RLDAS_COMPARE, out_rows, fields)
    print(f"[OK] Saved DEDDQN vs RLDAS compare: {DEDDQN_VS_RLDAS_COMPARE}")
    return out_rows


def make_four_algorithm_compare() -> list[dict]:
    summaries = {
        alg: rows_to_summary_map(load_summary_or_summarize(alg))
        for alg in ALGORITHMS
    }

    out_rows = []
    for fid in TEST_FUNCTIONS:
        values = {}
        for alg, mapping in summaries.items():
            if fid not in mapping:
                raise KeyError(f"Missing function f{fid} for {alg}")
            values[alg] = {
                "mean": safe_float(mapping[fid].get("mean_best_cost", "nan")),
                "std": safe_float(mapping[fid].get("std_best_cost", "nan")),
                "n_runs": mapping[fid].get("n_runs", ""),
                "trajectory_num": mapping[fid].get("trajectory_num", ""),
                "trajectory_length": mapping[fid].get("trajectory_length", ""),
                "gp_pop_size": mapping[fid].get("gp_pop_size", ""),
                "gp_cxpb": mapping[fid].get("gp_cxpb", ""),
                "gp_mutpb": mapping[fid].get("gp_mutpb", ""),
            }

        ranking = sorted(values, key=lambda a: values[a]["mean"])
        best_algorithm = ranking[0]
        ranking_text = " < ".join(ranking)

        row = {"function_id": fid}
        for alg in ALGORITHMS:
            row[f"{alg}_mean_best_cost"] = values[alg]["mean"]
            row[f"{alg}_std_best_cost"] = values[alg]["std"]
            row[f"{alg}_n_runs"] = values[alg]["n_runs"]
            row[f"{alg}_trajectory_num"] = values[alg]["trajectory_num"]
            row[f"{alg}_trajectory_length"] = values[alg]["trajectory_length"]
            row[f"{alg}_gp_pop_size"] = values[alg]["gp_pop_size"]
            row[f"{alg}_gp_cxpb"] = values[alg]["gp_cxpb"]
            row[f"{alg}_gp_mutpb"] = values[alg]["gp_mutpb"]
            row[f"{alg}_mean_std_text"] = f"{sci(values[alg]['mean'])} ± {sci(values[alg]['std'])}"
        row["best_algorithm"] = best_algorithm
        row["best_mean_best_cost"] = values[best_algorithm]["mean"]
        row["ranking_by_mean_best_cost"] = ranking_text
        out_rows.append(row)

    fields = ["function_id"]
    for alg in ALGORITHMS:
        fields.extend(
            [
                f"{alg}_mean_best_cost",
                f"{alg}_std_best_cost",
                f"{alg}_n_runs",
                f"{alg}_trajectory_num",
                f"{alg}_trajectory_length",
                f"{alg}_gp_pop_size",
                f"{alg}_gp_cxpb",
                f"{alg}_gp_mutpb",
                f"{alg}_mean_std_text",
            ]
        )
    fields.extend(["best_algorithm", "best_mean_best_cost", "ranking_by_mean_best_cost"])
    write_csv(FOUR_ALGO_COMPARE, out_rows, fields)
    print(f"[OK] Saved four-algorithm compare: {FOUR_ALGO_COMPARE}")
    return out_rows


# ----------------------------- report -----------------------------

def count_winners(rows: list[dict], key: str = "best_algorithm") -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[str(r[key])] += 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def make_report(deddqn_vs_rldas_rows: list[dict], four_rows: list[dict]) -> None:
    lines = []
    lines.append("BBOB-10D benchmark summary report")
    lines.append("=================================")
    lines.append("")
    lines.append(f"Repo root: {REPO_ROOT}")
    lines.append(f"Test functions: f{TEST_FUNCTIONS[0]}-f{TEST_FUNCTIONS[-1]}")
    lines.append("")

    lines.append("DEDDQN vs RLDAS winners by mean_best_cost:")
    for alg, n in count_winners(deddqn_vs_rldas_rows, "better_algorithm").items():
        lines.append(f"  {alg}: {n}")
    lines.append("")

    lines.append("Four-algorithm winners on test set f9-f24 by mean_best_cost:")
    for alg, n in count_winners(four_rows, "best_algorithm").items():
        lines.append(f"  {alg}: {n}")
    lines.append("")

    lines.append("Per-function best algorithm:")
    for row in four_rows:
        lines.append(
            f"  f{int(row['function_id']):02d}: {row['best_algorithm']} "
            f"({sci(row['best_mean_best_cost'])})"
        )

    REPORT_TXT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Saved report: {REPORT_TXT}")


def print_file_check() -> None:
    print("Input file check")
    print("----------------")
    for path in [
        DEDDQN_RAW,
        RLDAS_RAW,
        DEDDQN_TRAIN,
        RLDAS_TRAIN,
        RESULTS_DIR / "shade_all24_summary.csv",
        RESULTS_DIR / "jde21_all24_summary.csv",
    ]:
        status = "OK" if path.exists() else "MISSING"
        print(f"[{status}] {path}")
    print()


def main() -> None:
    print_file_check()

    deddqn_rows = summarize_raw_results(DEDDQN_RAW, DEDDQN_SUMMARY, "DEDDQN")
    rldas_rows = summarize_raw_results(RLDAS_RAW, RLDAS_SUMMARY, "RLDAS")
    summarize_train_log(DEDDQN_TRAIN, DEDDQN_TRAIN_SUMMARY, "DEDDQN")
    summarize_train_log(RLDAS_TRAIN, RLDAS_TRAIN_SUMMARY, "RLDAS")

    deddqn_vs_rldas_rows = make_deddqn_vs_rldas_compare(deddqn_rows, rldas_rows)
    four_rows = make_four_algorithm_compare()
    make_report(deddqn_vs_rldas_rows, four_rows)

    print()
    print("Done.")
    print("Main output for your report:")
    print(f"  {FOUR_ALGO_COMPARE}")
    print(f"  {REPORT_TXT}")


if __name__ == "__main__":
    main()
