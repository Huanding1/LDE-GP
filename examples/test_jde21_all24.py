#!/usr/bin/env python3
"""
Test JDE21 on all 24 BBOB-10D functions.

Run from repository root:
  python examples/test_jde21_all24.py

Outputs:
  results/jde21_all24_raw.csv
  results/jde21_all24_curves.csv
"""

from __future__ import annotations

import csv
import importlib.util
import random
import sys
import types
from pathlib import Path

import numpy as np

_EX = Path(__file__).resolve().parent
if str(_EX) not in sys.path:
    sys.path.insert(0, str(_EX))

from minimal_metabox_env import (
    comparison_user_config,
    minimal_first_problem,
    minimal_prepare_config,
    setup_src_path,
)

setup_src_path()


# ===== 正式实验参数先集中放这里 =====
MAX_FES = 20_000
FUNCTION_IDS = list(range(1, 25))

# 先用 3 跑通；确认没问题后改成 51
N_RUNS = 51

BASE_SEED = 20260502

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RAW_CSV = RESULTS_DIR / "jde21_all24_raw.csv"
CURVE_CSV = RESULTS_DIR / "jde21_all24_curves.csv"


def load_jde21_class():
    """
    Load JDE21 as metaevobox.baseline.bbo.jde21.

    Direct import like:
      from baseline.bbo.jde21 import JDE21

    may fail because this project uses relative imports under src/.
    """
    repo_root = Path(__file__).resolve().parents[1]
    src = repo_root / "src"

    root = types.ModuleType("metaevobox")
    root.__path__ = [str(src)]
    sys.modules.setdefault("metaevobox", root)

    baseline = types.ModuleType("metaevobox.baseline")
    baseline.__path__ = [str(src / "baseline")]
    sys.modules.setdefault("metaevobox.baseline", baseline)

    bbo = types.ModuleType("metaevobox.baseline.bbo")
    bbo.__path__ = [str(src / "baseline" / "bbo")]
    sys.modules.setdefault("metaevobox.baseline.bbo", bbo)

    env = types.ModuleType("metaevobox.environment")
    env.__path__ = [str(src / "environment")]
    sys.modules.setdefault("metaevobox.environment", env)

    jde21_path = src / "baseline" / "bbo" / "jde21.py"
    spec = importlib.util.spec_from_file_location(
        "metaevobox.baseline.bbo.jde21",
        jde21_path,
        submodule_search_locations=[str(jde21_path.parent)],
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "metaevobox.baseline.bbo"
    sys.modules["metaevobox.baseline.bbo.jde21"] = mod

    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.JDE21


JDE21 = load_jde21_class()


def prepare_problem_for_direct_optimizer(problem):
    """
    JDE21 directly calls problem.eval(x).
    LDE/LDE_GP go through PBO_Env, but JDE21 does not,
    so we initialize timing attributes used inside problem.eval().
    """
    if not hasattr(problem, "T1"):
        problem.T1 = 0
    if not hasattr(problem, "T2"):
        problem.T2 = 0
    return problem


def make_config_and_problem(function_id: int, seed: int):
    """
    Build one config and one BBOB problem for the given function id.
    """
    user_cfg = comparison_user_config(
        agent_subdir=f"jde21_f{function_id}",
        max_learning_step=1,
        train_batch_size=1,
    )

    # JDE21 has no training/test split.
    # We use train list here only to construct the selected BBOB function.
    user_cfg["user_train_problem_list"] = [function_id]
    user_cfg["user_test_problem_list"] = [function_id]

    cfg, train_set, _ = minimal_prepare_config(
        user_cfg,
        train_name=f"jde21_f{function_id}",
        max_fes=MAX_FES,
    )

    # Try to expose seed to config in case the optimizer reads it.
    cfg.seed = seed
    cfg.random_seed = seed

    problem = minimal_first_problem(train_set)
    problem = prepare_problem_for_direct_optimizer(problem)

    return cfg, problem


def flatten_cost_curve(cost_obj):
    """
    Convert the returned cost object to a 1-D list of floats.
    """
    if cost_obj is None:
        return []

    try:
        arr = np.asarray(cost_obj, dtype=np.float64).ravel()
    except Exception:
        return []

    arr = arr[np.isfinite(arr)]
    return [float(x) for x in arr]


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_fields = [
        "algorithm",
        "function_id",
        "run_id",
        "seed",
        "dimension",
        "maxFEs",
        "final_cost",
        "best_cost",
        "fes",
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

        for function_id in FUNCTION_IDS:
            for run_id in range(N_RUNS):
                seed = BASE_SEED + function_id * 1000 + run_id

                random.seed(seed)
                np.random.seed(seed)

                cfg, problem = make_config_and_problem(function_id, seed)
                agent = JDE21(cfg)

                # JDE21 uses self.rng internally, so we must initialize it.
                agent.seed(seed)

                print(
                    f"[JDE21] function={function_id:02d}, "
                    f"run={run_id + 1}/{N_RUNS}, seed={seed}"
                )

                res = agent.run_episode(problem)

                cost_curve = flatten_cost_curve(res.get("cost"))

                if cost_curve:
                    final_cost = float(cost_curve[-1])
                    best_cost = float(min(cost_curve))
                else:
                    final_cost = float("nan")
                    best_cost = float("nan")

                fes = res.get("fes", None)

                raw_writer.writerow(
                    {
                        "algorithm": "JDE21",
                        "function_id": function_id,
                        "run_id": run_id,
                        "seed": seed,
                        "dimension": 10,
                        "maxFEs": MAX_FES,
                        "final_cost": final_cost,
                        "best_cost": best_cost,
                        "fes": fes,
                    }
                )

                n_points = len(cost_curve)

                for idx, cost_value in enumerate(cost_curve):
                    # Estimated FEs position because JDE21 returns cost curve only.
                    if n_points > 0:
                        fes_estimated = int(round((idx + 1) * MAX_FES / n_points))
                    else:
                        fes_estimated = ""

                    curve_writer.writerow(
                        {
                            "algorithm": "JDE21",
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
    print(f"Raw results saved to: {RAW_CSV}")
    print(f"Curve data saved to: {CURVE_CSV}")


if __name__ == "__main__":
    main()