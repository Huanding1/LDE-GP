#!/usr/bin/env python3
"""
DEDDQN benchmark experiment with the BBOB-10D train/test split.

Run from repository root:
  .\\venv\\Scripts\\python.exe examples\\test_deddqn_bbob_split_benchmark.py

Outputs:
  results/deddqn_bbob_split_benchmark_train_log.csv
  results/deddqn_bbob_split_benchmark_raw.csv
  results/deddqn_bbob_split_benchmark_curves.csv
  results/deddqn_bbob10d_trainset_raw.csv
  results/deddqn_bbob10d_trainset_summary.csv
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import numpy as np

_EX = Path(__file__).resolve().parent
if str(_EX) not in sys.path:
    sys.path.insert(0, str(_EX))

from minimal_metabox_env import (
    comparison_user_config,
    load_deddqn_class,
    minimal_first_problem,
    minimal_prepare_config,
    minimal_rollout,
    minimal_run_train_episodes,
    rollout_best_so_far_curve,
    rollout_cost_summary,
    setup_src_path,
)

setup_src_path()

from environment.optimizer import DEDDQN_Optimizer

DEDDQN = load_deddqn_class()


ALGORITHM = "DEDDQN"

TRAIN_FUNCTIONS = [1, 2, 3, 4, 5, 6, 7, 8]
TEST_FUNCTIONS = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
TRAINSET_EVAL_FUNCTIONS = [1, 2, 3, 4, 5, 6, 7, 8]

MAX_FES = 20_000
TEST_RUNS = 51
TRAINSET_EVAL_RUNS = 51
TRAIN_BATCH_SIZE = 16
TRAIN_STEPS_PER_FUNCTION = 100
TOTAL_TRAIN_STEPS = len(TRAIN_FUNCTIONS) * TRAIN_STEPS_PER_FUNCTION
DIM = 10

BASE_SEED = 20260509

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
TRAIN_LOG_CSV = RESULTS_DIR / "deddqn_bbob_split_benchmark_train_log.csv"
RAW_CSV = RESULTS_DIR / "deddqn_bbob_split_benchmark_raw.csv"
CURVE_CSV = RESULTS_DIR / "deddqn_bbob_split_benchmark_curves.csv"
TRAINSET_RAW_CSV = RESULTS_DIR / "deddqn_bbob10d_trainset_raw.csv"
TRAINSET_SUMMARY_CSV = RESULTS_DIR / "deddqn_bbob10d_trainset_summary.csv"
TRAINSET_COMPARE_CSV = RESULTS_DIR / "deddqn_vs_rldas_trainset_compare.csv"
RLDAS_TRAINSET_SUMMARY_CSV = RESULTS_DIR / "rldas_bbob10d_trainset_summary.csv"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def prepare_problem(problem):
    if not hasattr(problem, "T1"):
        problem.T1 = 0
    if not hasattr(problem, "T2"):
        problem.T2 = 0
    return problem


def make_train_config():
    user_cfg = comparison_user_config(
        agent_subdir="deddqn_bbob_split_benchmark",
        max_learning_step=TOTAL_TRAIN_STEPS,
        train_batch_size=TRAIN_BATCH_SIZE,
    )
    user_cfg["user_train_problem_list"] = TRAIN_FUNCTIONS
    user_cfg["user_test_problem_list"] = TEST_FUNCTIONS

    cfg, train_set, test_set = minimal_prepare_config(
        user_cfg,
        train_name="deddqn_bbob_split_benchmark",
        max_fes=MAX_FES,
    )
    cfg.seed = BASE_SEED
    cfg.random_seed = BASE_SEED
    return cfg, train_set, test_set


def make_single_problem(function_id: int, seed: int):
    user_cfg = comparison_user_config(
        agent_subdir=f"deddqn_benchmark_problem_f{function_id}",
        max_learning_step=1,
        train_batch_size=1,
    )
    user_cfg["user_train_problem_list"] = [function_id]
    user_cfg["user_test_problem_list"] = [function_id]

    cfg, train_set, _ = minimal_prepare_config(
        user_cfg,
        train_name=f"deddqn_benchmark_problem_f{function_id}",
        max_fes=MAX_FES,
    )
    cfg.seed = seed
    cfg.random_seed = seed

    problem = minimal_first_problem(train_set)
    return prepare_problem(problem)


def scalar_from_obj(obj) -> float:
    try:
        arr = np.asarray(obj, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return float("nan")
        return float(arr[0])
    except Exception:
        return float("nan")


def mean_from_obj(obj) -> float:
    try:
        arr = np.asarray(obj, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return float("nan")
        return float(arr.mean())
    except Exception:
        return float("nan")


def first_finite_mean(info: dict, keys: tuple[str, ...]) -> float:
    for key in keys:
        val = mean_from_obj(info.get(key, None))
        if np.isfinite(val):
            return val
    return float("nan")


def curve_fes_estimate(idx: int, n_points: int) -> int | str:
    if n_points <= 0:
        return ""
    return int(round((idx + 1) * MAX_FES / n_points))


def curve_from_rollout_cost(cost_obj) -> list[float]:
    curve = rollout_best_so_far_curve(cost_obj)
    if len(curve) <= 1:
        return []
    return curve


def finite_float_values(values) -> list[float]:
    out = []
    for value in values:
        try:
            x = float(value)
        except Exception:
            continue
        if np.isfinite(x):
            out.append(x)
    return out


def mean_or_nan(values) -> float:
    vals = finite_float_values(values)
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def std_or_zero(values) -> float:
    vals = finite_float_values(values)
    if len(vals) <= 1:
        return 0.0
    return float(np.std(vals, ddof=1))


def min_or_nan(values) -> float:
    vals = finite_float_values(values)
    if not vals:
        return float("nan")
    return float(np.min(vals))


def max_or_nan(values) -> float:
    vals = finite_float_values(values)
    if not vals:
        return float("nan")
    return float(np.max(vals))


def write_train_log(rows: list[dict]) -> None:
    fields = [
        "algorithm",
        "row_type",
        "step",
        "train_function_id",
        "local_step",
        "target_learning_step",
        "learn_steps",
        "loss",
        "gbest_mean",
        "done",
        "maxFEs",
        "train_batch_size",
        "train_steps_per_function",
        "total_train_steps",
        "train_functions",
        "test_functions",
    ]
    with TRAIN_LOG_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "algorithm": ALGORITHM,
                    "row_type": "train",
                    "step": row.get("step", ""),
                    "train_function_id": row.get("train_function_id", ""),
                    "local_step": row.get("local_step", ""),
                    "target_learning_step": row.get("target_learning_step", ""),
                    "learn_steps": row.get("learn_steps", ""),
                    "loss": row.get("loss", ""),
                    "gbest_mean": row.get("gbest_mean", ""),
                    "done": row.get("done", ""),
                    "maxFEs": MAX_FES,
                    "train_batch_size": TRAIN_BATCH_SIZE,
                    "train_steps_per_function": TRAIN_STEPS_PER_FUNCTION,
                    "total_train_steps": TOTAL_TRAIN_STEPS,
                    "train_functions": str(TRAIN_FUNCTIONS),
                    "test_functions": str(TEST_FUNCTIONS),
                }
            )


def train_agent(agent, cfg) -> list[dict]:
    train_rows = []
    row_step = 0

    for function_index, train_function_id in enumerate(TRAIN_FUNCTIONS, start=1):
        target_learning_step = function_index * TRAIN_STEPS_PER_FUNCTION
        cfg.max_learning_step = target_learning_step
        agent.config.max_learning_step = target_learning_step

        train_seed = BASE_SEED + train_function_id * 1000
        set_global_seed(train_seed)
        train_problem = make_single_problem(train_function_id, train_seed)

        print(
            f"[TRAIN][{ALGORITHM}] function={train_function_id:02d}, "
            f"target_learning_step={target_learning_step}, seed_base={train_seed}"
        )

        for local_step in range(1, TRAIN_STEPS_PER_FUNCTION + 1):
            result = minimal_run_train_episodes(
                agent,
                cfg,
                train_problem,
                DEDDQN_Optimizer,
                n_steps=1,
                seed_base=train_seed + local_step * 100,
            )[0]
            done, info = result
            row_step += 1
            if row_step == 1:
                print(f"[INFO][{ALGORITHM}] train info keys: {sorted(info.keys())}")

            train_rows.append(
                {
                    "step": row_step,
                    "train_function_id": train_function_id,
                    "local_step": local_step,
                    "target_learning_step": target_learning_step,
                    "learn_steps": info.get("learn_steps", ""),
                    "loss": mean_from_obj(info.get("loss", float("nan"))),
                    "gbest_mean": first_finite_mean(info, ("gbest", "gbest_cost")),
                    "done": bool(done),
                }
            )

            if getattr(agent, "learning_time", 0) >= target_learning_step:
                break

    return train_rows


def write_trainset_summary(raw_rows: list[dict], summary_path: Path) -> None:
    fields = [
        "algorithm",
        "function_id",
        "n_runs",
        "mean_best_cost",
        "std_best_cost",
        "best_best_cost",
        "worst_best_cost",
        "mean_final_cost",
        "std_final_cost",
    ]
    by_function: dict[int, list[dict]] = {}
    for row in raw_rows:
        by_function.setdefault(int(row["function_id"]), []).append(row)

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for function_id in sorted(by_function):
            rows = by_function[function_id]
            best_costs = [r.get("best_cost", "nan") for r in rows]
            final_costs = [r.get("final_cost", "nan") for r in rows]
            writer.writerow(
                {
                    "algorithm": ALGORITHM,
                    "function_id": function_id,
                    "n_runs": len(rows),
                    "mean_best_cost": mean_or_nan(best_costs),
                    "std_best_cost": std_or_zero(best_costs),
                    "best_best_cost": min_or_nan(best_costs),
                    "worst_best_cost": max_or_nan(best_costs),
                    "mean_final_cost": mean_or_nan(final_costs),
                    "std_final_cost": std_or_zero(final_costs),
                }
            )


def read_summary(path: Path) -> dict[int, dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return {int(row["function_id"]): row for row in csv.DictReader(f)}


def write_trainset_compare_if_available(compare_path: Path = TRAINSET_COMPARE_CSV) -> None:
    if not TRAINSET_SUMMARY_CSV.exists() or not RLDAS_TRAINSET_SUMMARY_CSV.exists():
        print(
            "[SKIP] Trainset compare not generated yet because both "
            "DEDDQN and RLDAS trainset summaries are required."
        )
        return

    deddqn = read_summary(TRAINSET_SUMMARY_CSV)
    rldas = read_summary(RLDAS_TRAINSET_SUMMARY_CSV)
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
    with compare_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for function_id in sorted(set(deddqn) & set(rldas)):
            d_mean = float(deddqn[function_id]["mean_best_cost"])
            r_mean = float(rldas[function_id]["mean_best_cost"])
            if d_mean < r_mean:
                better = "DEDDQN"
            elif r_mean < d_mean:
                better = "RLDAS"
            else:
                better = "Tie"
            writer.writerow(
                {
                    "function_id": function_id,
                    "DEDDQN_mean_best_cost": d_mean,
                    "DEDDQN_std_best_cost": deddqn[function_id]["std_best_cost"],
                    "RLDAS_mean_best_cost": r_mean,
                    "RLDAS_std_best_cost": rldas[function_id]["std_best_cost"],
                    "better_algorithm": better,
                    "difference_DEDDQN_minus_RLDAS": d_mean - r_mean,
                    "ratio_DEDDQN_over_RLDAS": d_mean / r_mean if abs(r_mean) > 1e-300 else float("nan"),
                }
            )
    print(f"[OK] Trainset compare saved to: {compare_path}")


def evaluate_trainset(
    agent,
    cfg,
    *,
    functions: list[int] | None = None,
    runs: int | None = None,
    raw_path: Path = TRAINSET_RAW_CSV,
    summary_path: Path = TRAINSET_SUMMARY_CSV,
    compare_path: Path = TRAINSET_COMPARE_CSV,
) -> None:
    functions = TRAINSET_EVAL_FUNCTIONS if functions is None else functions
    runs = TRAINSET_EVAL_RUNS if runs is None else runs
    raw_fields = [
        "algorithm",
        "function_id",
        "run_id",
        "seed",
        "dimension",
        "maxFEs",
        "final_cost",
        "best_cost",
        "return",
        "fes",
        "train_functions",
        "test_functions",
    ]

    raw_rows: list[dict] = []
    with raw_path.open("w", newline="", encoding="utf-8") as raw_f:
        raw_writer = csv.DictWriter(raw_f, fieldnames=raw_fields)
        raw_writer.writeheader()
        print()
        print(f"[TRAINSET-EVAL] Start evaluating trained {ALGORITHM} on f1-f8...")
        for function_id in functions:
            for run_id in range(runs):
                seed = BASE_SEED + 500_000 + function_id * 1000 + run_id
                set_global_seed(seed)
                problem = make_single_problem(function_id, seed)
                print(
                    f"[{ALGORITHM}][TRAINSET] function={function_id:02d}, "
                    f"run={run_id + 1}/{runs}, seed={seed}"
                )
                res = minimal_rollout(agent, cfg, problem, DEDDQN_Optimizer, seed=seed)
                final_cost, best_cost = rollout_cost_summary(res.get("cost"))
                cost_curve = curve_from_rollout_cost(res.get("cost"))
                if cost_curve:
                    final_cost = float(cost_curve[-1])
                    best_cost = float(min(cost_curve))
                row = {
                    "algorithm": ALGORITHM,
                    "function_id": function_id,
                    "run_id": run_id,
                    "seed": seed,
                    "dimension": DIM,
                    "maxFEs": MAX_FES,
                    "final_cost": final_cost,
                    "best_cost": best_cost,
                    "return": scalar_from_obj(res.get("return", float("nan"))),
                    "fes": scalar_from_obj(res.get("fes", float("nan"))),
                    "train_functions": str(TRAIN_FUNCTIONS),
                    "test_functions": str(TEST_FUNCTIONS),
                }
                raw_rows.append(row)
                raw_writer.writerow(row)

    write_trainset_summary(raw_rows, summary_path)
    print(f"[OK] Trainset raw saved to: {raw_path}")
    print(f"[OK] Trainset summary saved to: {summary_path}")
    write_trainset_compare_if_available(compare_path)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    set_global_seed(BASE_SEED)

    cfg, _, _ = make_train_config()
    agent = DEDDQN(cfg)

    print(f"=== {ALGORITHM} BBOB-10D split benchmark ===")
    print(f"train_functions={TRAIN_FUNCTIONS}")
    print(f"test_functions={TEST_FUNCTIONS}")
    print(f"maxFEs={MAX_FES}")
    print(f"train_batch_size={TRAIN_BATCH_SIZE}")
    print(f"train_steps_per_function={TRAIN_STEPS_PER_FUNCTION}")
    print(f"total_train_steps={TOTAL_TRAIN_STEPS}")
    print(f"test_runs={TEST_RUNS}")
    print()

    train_rows = train_agent(agent, cfg)
    write_train_log(train_rows)
    print(f"[OK] Train log saved to: {TRAIN_LOG_CSV}")

    evaluate_trainset(agent, cfg)

    if RAW_CSV.exists() or CURVE_CSV.exists():
        print()
        print(
            "[SKIP] Existing f9-f24 testset result file(s) found; "
            "preserving current testset raw/curves and not overwriting them."
        )
        print(f"Existing raw path: {RAW_CSV}")
        print(f"Existing curve path: {CURVE_CSV}")
        print()
        print("Done.")
        print(f"Train log saved to: {TRAIN_LOG_CSV}")
        print(f"Trainset raw saved to: {TRAINSET_RAW_CSV}")
        print(f"Trainset summary saved to: {TRAINSET_SUMMARY_CSV}")
        return

    raw_fields = [
        "algorithm",
        "function_id",
        "run_id",
        "seed",
        "dimension",
        "maxFEs",
        "final_cost",
        "best_cost",
        "return",
        "fes",
        "train_functions",
        "test_functions",
    ]
    curve_fields = [
        "algorithm",
        "function_id",
        "run_id",
        "seed",
        "curve_index",
        "fes_estimated",
        "cost",
    ]

    warned_no_curve = False
    with RAW_CSV.open("w", newline="", encoding="utf-8") as raw_f, CURVE_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as curve_f:
        raw_writer = csv.DictWriter(raw_f, fieldnames=raw_fields)
        curve_writer = csv.DictWriter(curve_f, fieldnames=curve_fields)
        raw_writer.writeheader()
        curve_writer.writeheader()

        print()
        print(f"[TEST] Start testing trained {ALGORITHM}...")
        for function_id in TEST_FUNCTIONS:
            for run_id in range(TEST_RUNS):
                seed = BASE_SEED + function_id * 1000 + run_id
                set_global_seed(seed)
                problem = make_single_problem(function_id, seed)

                print(
                    f"[{ALGORITHM}] function={function_id:02d}, "
                    f"run={run_id + 1}/{TEST_RUNS}, seed={seed}"
                )

                res = minimal_rollout(agent, cfg, problem, DEDDQN_Optimizer, seed=seed)
                final_cost, best_cost = rollout_cost_summary(res.get("cost"))
                cost_curve = curve_from_rollout_cost(res.get("cost"))
                if cost_curve:
                    final_cost = float(cost_curve[-1])
                    best_cost = float(min(cost_curve))
                elif not warned_no_curve:
                    print(
                        f"[WARN][{ALGORITHM}] rollout cost has only a final/scalar value; "
                        "real best-so-far curves will not be written for such rows."
                    )
                    warned_no_curve = True

                raw_writer.writerow(
                    {
                        "algorithm": ALGORITHM,
                        "function_id": function_id,
                        "run_id": run_id,
                        "seed": seed,
                        "dimension": DIM,
                        "maxFEs": MAX_FES,
                        "final_cost": final_cost,
                        "best_cost": best_cost,
                        "return": scalar_from_obj(res.get("return", float("nan"))),
                        "fes": scalar_from_obj(res.get("fes", float("nan"))),
                        "train_functions": str(TRAIN_FUNCTIONS),
                        "test_functions": str(TEST_FUNCTIONS),
                    }
                )

                n_points = len(cost_curve)
                for idx, cost_value in enumerate(cost_curve):
                    curve_writer.writerow(
                        {
                            "algorithm": ALGORITHM,
                            "function_id": function_id,
                            "run_id": run_id,
                            "seed": seed,
                            "curve_index": idx,
                            "fes_estimated": curve_fes_estimate(idx, n_points),
                            "cost": cost_value,
                        }
                    )

    print()
    print("Done.")
    print(f"Train log saved to: {TRAIN_LOG_CSV}")
    print(f"Raw test results saved to: {RAW_CSV}")
    print(f"Curve data saved to: {CURVE_CSV}")


if __name__ == "__main__":
    main()
