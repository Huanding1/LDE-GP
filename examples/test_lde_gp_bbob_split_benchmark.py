#!/usr/bin/env python3
"""
LDE-GP benchmark experiment with the BBOB-10D train/test split.

Run from repository root:
  .\venv\Scripts\python.exe examples\test_lde_gp_bbob_split_benchmark.py

Outputs:
  results/lde_gp_bbob_split_benchmark_train_log.csv
  results/lde_gp_bbob_split_benchmark_raw.csv
  results/lde_gp_bbob_split_benchmark_curves.csv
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
    load_lde_gp_class,
    minimal_first_problem,
    minimal_head_to_head_rows,
    minimal_prepare_config,
    minimal_run_train_episodes,
    setup_src_path,
)

setup_src_path()

LDE_GP = load_lde_gp_class()


# ===== BBOB-10D paper-style benchmark parameters =====
TRAIN_FUNCTIONS = [1, 2, 3, 4, 5, 6, 7, 8]
TEST_FUNCTIONS = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]

MAX_FES = 20_000
TRAIN_BATCH_SIZE = 16

# 100 vectorized steps * batch size 16 = 1600 training episodes per function.
TRAIN_STEPS_PER_FUNCTION = 100
TOTAL_TRAIN_STEPS = len(TRAIN_FUNCTIONS) * TRAIN_STEPS_PER_FUNCTION

TEST_RUNS = 51

BASE_SEED = 20260502

TRAJECTORY_NUM = 20
TRAJECTORY_LENGTH = 50

# ===== LDE-GP GP parameters =====
GP_POP_SIZE = 24
GP_CXPB = 0.9
GP_MUTPB = 0.2

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

TRAIN_LOG_CSV = RESULTS_DIR / "lde_gp_bbob_split_benchmark_train_log.csv"
RAW_CSV = RESULTS_DIR / "lde_gp_bbob_split_benchmark_raw.csv"
CURVE_CSV = RESULTS_DIR / "lde_gp_bbob_split_benchmark_curves.csv"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def prepare_problem(problem):
    """
    Some problem.eval implementations use T1/T2 timing attributes.
    They are usually prepared by the environment, but setting them here
    makes direct rollout safer.
    """
    if not hasattr(problem, "T1"):
        problem.T1 = 0
    if not hasattr(problem, "T2"):
        problem.T2 = 0
    return problem


def make_train_config():
    """
    Build config for LDE-GP training on all TRAIN_FUNCTIONS.
    """
    user_cfg = comparison_user_config(
        agent_subdir="lde_gp_bbob_split_benchmark",
        max_learning_step=TOTAL_TRAIN_STEPS,
        train_batch_size=TRAIN_BATCH_SIZE,
    )

    user_cfg["user_train_problem_list"] = TRAIN_FUNCTIONS
    user_cfg["user_test_problem_list"] = TEST_FUNCTIONS

    cfg, train_set, test_set = minimal_prepare_config(
        user_cfg,
        train_name="lde_gp_bbob_split_benchmark",
        max_fes=MAX_FES,
    )

    cfg.seed = BASE_SEED
    cfg.random_seed = BASE_SEED

    cfg.TRAJECTORY_NUM = TRAJECTORY_NUM
    cfg.TRAJECTORY_LENGTH = TRAJECTORY_LENGTH

    cfg.gp_pop_size = GP_POP_SIZE
    cfg.gp_cxpb = GP_CXPB
    cfg.gp_mutpb = GP_MUTPB

    return cfg, train_set, test_set


def make_single_problem(function_id: int, seed: int):
    """
    Build one BBOB problem.

    For training, this gives the selected training function.
    For testing, this gives the selected testing function.
    """
    user_cfg = comparison_user_config(
        agent_subdir=f"lde_gp_benchmark_problem_f{function_id}",
        max_learning_step=1,
        train_batch_size=1,
    )

    user_cfg["user_train_problem_list"] = [function_id]
    user_cfg["user_test_problem_list"] = [function_id]

    cfg, train_set, _ = minimal_prepare_config(
        user_cfg,
        train_name=f"lde_gp_benchmark_problem_f{function_id}",
        max_fes=MAX_FES,
    )

    cfg.seed = seed
    cfg.random_seed = seed

    cfg.TRAJECTORY_NUM = TRAJECTORY_NUM
    cfg.TRAJECTORY_LENGTH = TRAJECTORY_LENGTH

    cfg.gp_pop_size = GP_POP_SIZE
    cfg.gp_cxpb = GP_CXPB
    cfg.gp_mutpb = GP_MUTPB

    problem = minimal_first_problem(train_set)
    problem = prepare_problem(problem)

    return problem


def scalar_from_obj(obj) -> float:
    try:
        return float(np.asarray(obj, dtype=np.float64).ravel()[0])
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


def write_train_log(rows):
    fields = [
        "algorithm",
        "row_type",
        "step",
        "train_function_id",
        "local_step",
        "learn_steps",
        "loss",
        "gbest_mean",
        "done",
        "maxFEs",
        "trajectory_num",
        "trajectory_length",
        "train_steps_per_function",
        "total_train_steps",
        "train_functions",
        "test_functions",
        "gp_pop_size",
        "gp_cxpb",
        "gp_mutpb",
    ]

    with TRAIN_LOG_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    "algorithm": "LDE_GP",
                    "row_type": "train",
                    "step": row.get("step", ""),
                    "train_function_id": row.get("train_function_id", ""),
                    "local_step": row.get("local_step", ""),
                    "learn_steps": row.get("learn_steps", ""),
                    "loss": row.get("loss", ""),
                    "gbest_mean": row.get("gbest_mean", ""),
                    "done": row.get("done", ""),
                    "maxFEs": MAX_FES,
                    "trajectory_num": TRAJECTORY_NUM,
                    "trajectory_length": TRAJECTORY_LENGTH,
                    "train_steps_per_function": TRAIN_STEPS_PER_FUNCTION,
                    "total_train_steps": TOTAL_TRAIN_STEPS,
                    "train_functions": str(TRAIN_FUNCTIONS),
                    "test_functions": str(TEST_FUNCTIONS),
                    "gp_pop_size": GP_POP_SIZE,
                    "gp_cxpb": GP_CXPB,
                    "gp_mutpb": GP_MUTPB,
                }
            )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    set_global_seed(BASE_SEED)

    cfg, train_set, _ = make_train_config()

    agent = LDE_GP(cfg)

    print("=== LDE-GP BBOB-10D split benchmark ===")
    print(f"train_functions={TRAIN_FUNCTIONS}")
    print(f"test_functions={TEST_FUNCTIONS}")
    print(f"maxFEs={MAX_FES}")
    print(f"trajectory_num={TRAJECTORY_NUM}")
    print(f"trajectory_length={TRAJECTORY_LENGTH}")
    print(f"train_batch_size={TRAIN_BATCH_SIZE}")
    print(f"train_steps_per_function={TRAIN_STEPS_PER_FUNCTION}")
    print(f"total_train_steps={TOTAL_TRAIN_STEPS}")
    print(f"test_runs={TEST_RUNS}")
    print(f"gp_pop_size={GP_POP_SIZE}")
    print(f"gp_cxpb={GP_CXPB}")
    print(f"gp_mutpb={GP_MUTPB}")
    print()

    print("[TRAIN] Start training LDE-GP on all training functions...")

    train_rows = []
    global_step = 0

    for train_function_id in TRAIN_FUNCTIONS:
        train_seed = BASE_SEED + train_function_id * 1000
        set_global_seed(train_seed)

        train_problem = make_single_problem(train_function_id, train_seed)

        print(
            f"[TRAIN][LDE_GP] function={train_function_id:02d}, "
            f"steps={TRAIN_STEPS_PER_FUNCTION}, seed_base={train_seed}"
        )

        train_results = minimal_run_train_episodes(
            agent,
            cfg,
            train_problem,
            n_steps=TRAIN_STEPS_PER_FUNCTION,
            seed_base=train_seed,
        )

        for local_step, (done, info) in enumerate(train_results, start=1):
            global_step += 1
            if global_step == 1:
                print(f"[INFO][LDE_GP] train info keys: {sorted(info.keys())}")

            loss_val = scalar_from_obj(info.get("loss", float("nan")))
            gbest_mean = first_finite_mean(
                info,
                ("gp_current_best_mean_gbest", "current_best_mean_gbest", "gbest"),
            )

            train_rows.append(
                {
                    "step": global_step,
                    "train_function_id": train_function_id,
                    "local_step": local_step,
                    "learn_steps": info.get("learn_steps", ""),
                    "loss": loss_val,
                    "gbest_mean": gbest_mean,
                    "done": bool(done),
                }
            )

    write_train_log(train_rows)
    print(f"[OK] Train log saved to: {TRAIN_LOG_CSV}")

    raw_fields = [
        "algorithm",
        "function_id",
        "run_id",
        "seed",
        "dimension",
        "maxFEs",
        "trajectory_num",
        "trajectory_length",
        "final_cost",
        "best_cost",
        "return",
        "fes",
        "train_functions",
        "test_functions",
        "gp_pop_size",
        "gp_cxpb",
        "gp_mutpb",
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

    with RAW_CSV.open("w", newline="", encoding="utf-8") as raw_f, \
         CURVE_CSV.open("w", newline="", encoding="utf-8") as curve_f:

        raw_writer = csv.DictWriter(raw_f, fieldnames=raw_fields)
        curve_writer = csv.DictWriter(curve_f, fieldnames=curve_fields)

        raw_writer.writeheader()
        curve_writer.writeheader()

        print()
        print("[TEST] Start testing trained LDE-GP...")

        for function_id in TEST_FUNCTIONS:
            for run_id in range(TEST_RUNS):
                seed = BASE_SEED + function_id * 1000 + run_id

                set_global_seed(seed)

                problem = make_single_problem(function_id, seed)

                print(
                    f"[LDE_GP] function={function_id:02d}, "
                    f"run={run_id + 1}/{TEST_RUNS}, seed={seed}"
                )

                rollout_rows = minimal_head_to_head_rows(
                    agent,
                    cfg,
                    problem,
                    n_steps=0,
                    rollout_seed=seed,
                )

                rollout_row = rollout_rows[-1]

                final_cost = rollout_row.get("rollout_final_cost", float("nan"))
                best_cost = rollout_row.get("rollout_best_cost", float("nan"))
                ret = rollout_row.get("return", float("nan"))
                fes = rollout_row.get("fes", None)
                cost_curve = rollout_row.get("cost_curve", []) or []
                if cost_curve:
                    final_cost = float(cost_curve[-1])
                    best_cost = float(min(cost_curve))

                raw_writer.writerow(
                    {
                        "algorithm": "LDE_GP",
                        "function_id": function_id,
                        "run_id": run_id,
                        "seed": seed,
                        "dimension": 10,
                        "maxFEs": MAX_FES,
                        "trajectory_num": TRAJECTORY_NUM,
                        "trajectory_length": TRAJECTORY_LENGTH,
                        "final_cost": final_cost,
                        "best_cost": best_cost,
                        "return": ret,
                        "fes": fes,
                        "train_functions": str(TRAIN_FUNCTIONS),
                        "test_functions": str(TEST_FUNCTIONS),
                        "gp_pop_size": GP_POP_SIZE,
                        "gp_cxpb": GP_CXPB,
                        "gp_mutpb": GP_MUTPB,
                    }
                )

                n_points = len(cost_curve)

                for idx, cost_value in enumerate(cost_curve):
                    fes_estimated = curve_fes_estimate(idx, n_points)

                    curve_writer.writerow(
                        {
                            "algorithm": "LDE_GP",
                            "function_id": function_id,
                            "run_id": run_id,
                            "seed": seed,
                            "curve_index": idx,
                            "fes_estimated": fes_estimated,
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
