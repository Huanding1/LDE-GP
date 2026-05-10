#!/usr/bin/env python3
"""
Generate report tables and figures for BBOB-10D four-algorithm comparison.

Recommended location:
    examples/make_bbob10d_tables_figures.py

Run from repository root:
    .\\venv\\Scripts\\python.exe examples\\make_bbob10d_tables_figures.py

Main required input:
    results/four_algorithms_bbob10d_testset_compare.csv

Optional inputs:
    results/deddqn_bbob_split_benchmark_train_log.csv
    results/rldas_bbob_split_benchmark_train_log.csv
    results/shade_all24_curve_summary.csv
    results/jde21_all24_curve_summary.csv
    results/deddqn_bbob_split_benchmark_curves.csv
    results/rldas_bbob_split_benchmark_curves.csv

Outputs:
    results/report_tables/*.csv
    results/report_figures/*.png
    results/report_for_ppt.md
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALGORITHMS = ["SHADE", "JDE21", "DEDDQN", "RLDAS"]
DISPLAY_NAME = {
    "SHADE": "SHADE",
    "JDE21": "JDE21",
    "DEDDQN": "DEDDQN",
    "RLDAS": "RLDAS",
}


def find_repo_root() -> Path:
    """Find repository root whether this script is run from examples/ or repo root."""
    here = Path(__file__).resolve()
    candidates = []
    try:
        candidates.append(here.parents[1])  # examples/script.py -> repo root
    except IndexError:
        pass
    candidates.extend([here.parent, Path.cwd()])
    for candidate in candidates:
        if (candidate / "results").exists():
            return candidate
    return Path.cwd()


REPO_ROOT = find_repo_root()
RESULTS_DIR = REPO_ROOT / "results"
TABLE_DIR = RESULTS_DIR / "report_tables"
FIG_DIR = RESULTS_DIR / "report_figures"


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def sci(x: float) -> str:
    if x is None or not math.isfinite(float(x)):
        return "nan"
    return f"{float(x):.4E}"


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def read_compare_table() -> pd.DataFrame:
    path = RESULTS_DIR / "four_algorithms_bbob10d_testset_compare.csv"
    require_file(path)
    df = pd.read_csv(path)
    expected = ["function_id", "best_algorithm"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    for alg in ALGORITHMS:
        for suffix in ["mean_best_cost", "std_best_cost", "n_runs"]:
            col = f"{alg}_{suffix}"
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("function_id").reset_index(drop=True)


def make_experiment_settings_table(compare: pd.DataFrame) -> pd.DataFrame:
    fids = compare["function_id"].astype(int).tolist()
    n_runs = {}
    for alg in ALGORITHMS:
        col = f"{alg}_n_runs"
        if col in compare.columns:
            vals = sorted(compare[col].dropna().astype(int).unique().tolist())
            n_runs[alg] = vals[0] if len(vals) == 1 else vals
        else:
            n_runs[alg] = "unknown"

    def unique_setting(column: str) -> str:
        if column not in compare.columns:
            return ""
        vals = sorted({str(v) for v in compare[column].dropna().tolist() if str(v) != ""})
        return vals[0] if len(vals) == 1 else ";".join(vals)

    rows = [
        ("Benchmark", "BBOB-10D"),
        ("Dimension", "10"),
        ("maxFEs", "20000"),
        ("Traditional BBO baselines", "SHADE, JDE21"),
        ("MetaBBO / learning baselines", "DEDDQN, RLDAS"),
        ("Training functions for DEDDQN/RLDAS", "f1-f8"),
        ("Testing functions used for four-algorithm comparison", f"f{min(fids)}-f{max(fids)}"),
        ("Testing runs", ", ".join(f"{DISPLAY_NAME[a]}={n_runs[a]}" for a in ALGORITHMS)),
        ("Important note", "SHADE/JDE21 were run on all 24 functions; four-algorithm table uses only f9-f24 for fair comparison."),
    ]
    out = pd.DataFrame(rows, columns=["item", "value"])
    out.to_csv(TABLE_DIR / "table_1_experiment_settings.csv", index=False, encoding="utf-8-sig")
    return out


def make_four_algorithm_table(compare: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in compare.iterrows():
        row = {"function_id": int(r["function_id"])}
        for alg in ALGORITHMS:
            mean_col = f"{alg}_mean_best_cost"
            std_col = f"{alg}_std_best_cost"
            text_col = f"{alg}_mean_std_text"
            out_name = DISPLAY_NAME[alg]
            if text_col in compare.columns and pd.notna(r.get(text_col)):
                row[f"{out_name}_mean_std"] = r[text_col]
            elif mean_col in compare.columns and std_col in compare.columns:
                row[f"{out_name}_mean_std"] = f"{sci(r[mean_col])} 卤 {sci(r[std_col])}"
            if mean_col in compare.columns:
                row[f"{out_name}_mean_best_cost"] = r[mean_col]
        row["best_algorithm"] = DISPLAY_NAME.get(str(r["best_algorithm"]), str(r["best_algorithm"]))
        row["ranking_by_mean_best_cost"] = str(r.get("ranking_by_mean_best_cost", ""))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table_2_four_algorithm_mean_std.csv", index=False, encoding="utf-8-sig")
    return out


def make_best_algorithm_count_table(compare: pd.DataFrame) -> pd.DataFrame:
    counts = compare["best_algorithm"].replace(DISPLAY_NAME).value_counts().reset_index()
    counts.columns = ["algorithm", "n_best_functions"]
    counts["total_test_functions"] = len(compare)
    counts["ratio"] = counts["n_best_functions"] / len(compare)
    counts.to_csv(TABLE_DIR / "table_3_best_algorithm_counts.csv", index=False, encoding="utf-8-sig")
    return counts


def make_deddqn_vs_rldas_table(compare: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in compare.iterrows():
        deddqn = float(r["DEDDQN_mean_best_cost"])
        rldas = float(r["RLDAS_mean_best_cost"])
        winner = "DEDDQN" if deddqn < rldas else "RLDAS"
        rows.append(
            {
                "function_id": int(r["function_id"]),
                "DEDDQN_mean_best_cost": deddqn,
                "DEDDQN_std_best_cost": float(r["DEDDQN_std_best_cost"]),
                "RLDAS_mean_best_cost": rldas,
                "RLDAS_std_best_cost": float(r["RLDAS_std_best_cost"]),
                "winner": winner,
                "relative_gap_RLDAS_over_DEDDQN": (rldas - deddqn) / abs(deddqn) if deddqn != 0 else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table_4_deddqn_vs_rldas.csv", index=False, encoding="utf-8-sig")
    return out


def summarize_train_log(path: Path, algorithm_display: str) -> pd.DataFrame:
    if not path.exists():
        print(f"[SKIP] Missing train log: {path}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    needed = ["train_function_id", "local_step"]
    if any(c not in df.columns for c in needed):
        print(f"[SKIP] Train log does not have required columns: {path}")
        return pd.DataFrame()

    for col in ["loss", "gbest_mean", "local_step", "train_function_id"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    rows = []
    for fid, g in df.sort_values(["train_function_id", "local_step"]).groupby("train_function_id"):
        row = {
            "algorithm": algorithm_display,
            "train_function_id": int(fid),
            "n_steps": int(g["local_step"].count()),
        }
        if "loss" in g.columns:
            loss = g["loss"].dropna()
            row.update(
                {
                    "start_loss": float(loss.iloc[0]) if len(loss) else np.nan,
                    "end_loss": float(loss.iloc[-1]) if len(loss) else np.nan,
                    "min_loss": float(loss.min()) if len(loss) else np.nan,
                    "mean_loss": float(loss.mean()) if len(loss) else np.nan,
                }
            )
        if "gbest_mean" in g.columns:
            gb = g["gbest_mean"].dropna()
            row.update(
                {
                    "start_gbest_mean": float(gb.iloc[0]) if len(gb) else np.nan,
                    "end_gbest_mean": float(gb.iloc[-1]) if len(gb) else np.nan,
                    "min_gbest_mean": float(gb.min()) if len(gb) else np.nan,
                    "mean_gbest_mean": float(gb.mean()) if len(gb) else np.nan,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def make_training_summary_table() -> pd.DataFrame:
    frames = [
        summarize_train_log(RESULTS_DIR / "deddqn_bbob_split_benchmark_train_log.csv", "DEDDQN"),
        summarize_train_log(RESULTS_DIR / "rldas_bbob_split_benchmark_train_log.csv", "RLDAS"),
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(TABLE_DIR / "table_5_training_log_summary.csv", index=False, encoding="utf-8-sig")
    return out


def setup_axis(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.25)


def save_current_fig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved figure: {path}")


def fig_best_algorithm_counts(counts: pd.DataFrame) -> None:
    if counts.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(counts["algorithm"], counts["n_best_functions"])
    setup_axis(ax, "Best-algorithm counts on BBOB-10D test set", "Algorithm", "Number of best functions")
    for i, v in enumerate(counts["n_best_functions"].tolist()):
        ax.text(i, v, str(int(v)), ha="center", va="bottom")
    save_current_fig(FIG_DIR / "fig_1_best_algorithm_counts.png")


def fig_four_algorithms_by_function(compare: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = compare["function_id"].astype(int).to_numpy()
    for alg in ALGORITHMS:
        col = f"{alg}_mean_best_cost"
        if col in compare.columns:
            y = pd.to_numeric(compare[col], errors="coerce").to_numpy()
            ax.plot(x, y, marker="o", linewidth=1.8, label=DISPLAY_NAME[alg])
    ax.set_yscale("log")
    ax.set_xticks(x)
    setup_axis(ax, "Mean best cost by test function", "BBOB function id", "Mean best cost, log scale")
    ax.legend()
    save_current_fig(FIG_DIR / "fig_2_four_algorithms_mean_best_by_function.png")


def fig_deddqn_vs_rldas(compare: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = compare["function_id"].astype(int).to_numpy()
    for alg in ["DEDDQN", "RLDAS"]:
        col = f"{alg}_mean_best_cost"
        if col in compare.columns:
            ax.plot(x, pd.to_numeric(compare[col], errors="coerce"), marker="o", linewidth=1.8, label=DISPLAY_NAME[alg])
    ax.set_yscale("log")
    ax.set_xticks(x)
    setup_axis(ax, "DEDDQN vs RLDAS on BBOB-10D test set", "BBOB function id", "Mean best cost, log scale")
    ax.legend()
    save_current_fig(FIG_DIR / "fig_3_deddqn_vs_rldas_mean_best_by_function.png")


def fig_train_loss_curve() -> None:
    paths = [
        (RESULTS_DIR / "deddqn_bbob_split_benchmark_train_log.csv", "DEDDQN"),
        (RESULTS_DIR / "rldas_bbob_split_benchmark_train_log.csv", "RLDAS"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    drew = False
    for path, name in paths:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "step" not in df.columns or "loss" not in df.columns:
            continue
        df["step"] = pd.to_numeric(df["step"], errors="coerce")
        df["loss"] = pd.to_numeric(df["loss"], errors="coerce")
        d = df.dropna(subset=["step", "loss"]).sort_values("step")
        if d.empty:
            continue
        # Rolling mean reduces visual noise but preserves the trend.
        y = d["loss"].rolling(window=10, min_periods=1).mean()
        ax.plot(d["step"], y, linewidth=1.5, label=name)
        drew = True
    if not drew:
        plt.close(fig)
        print("[SKIP] No training loss curve generated because train logs are missing or incomplete.")
        return
    setup_axis(ax, "Meta-training loss diagnostic, rolling mean window=10", "Global training step", "Training loss")
    ax.legend()
    save_current_fig(FIG_DIR / "fig_4_training_loss_curve.png")


def choose_curve_value_column(df: pd.DataFrame) -> str | None:
    for col in ["mean_cost", "cost", "median_cost", "best_cost", "final_cost"]:
        if col in df.columns:
            return col
    return None


def read_curve_summary(path: Path, algorithm_display: str, function_ids: Iterable[int]) -> pd.DataFrame:
    if not path.exists():
        print(f"[SKIP] Missing curve file: {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        print(f"[SKIP] Empty curve file: {path}")
        return pd.DataFrame()
    if df.empty or "function_id" not in df.columns:
        print(f"[SKIP] Curve file has no usable rows: {path}")
        return pd.DataFrame()
    value_col = choose_curve_value_column(df)
    if value_col is None:
        print(f"[SKIP] Curve file has no cost column: {path}")
        return pd.DataFrame()
    if "fes_estimated" not in df.columns:
        if "fes" in df.columns:
            df["fes_estimated"] = df["fes"]
        else:
            print(f"[SKIP] Curve file has no FEs column: {path}")
            return pd.DataFrame()
    df["function_id"] = pd.to_numeric(df["function_id"], errors="coerce")
    df["fes_estimated"] = pd.to_numeric(df["fes_estimated"], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df[df["function_id"].isin(list(function_ids))]
    df = df.dropna(subset=["fes_estimated", value_col])
    if df.empty:
        print(f"[SKIP] Curve file has no rows on selected functions: {path}")
        return pd.DataFrame()
    out = df.groupby("fes_estimated", as_index=False)[value_col].mean()
    out = out.rename(columns={value_col: "mean_cost_over_test_functions"})
    out["algorithm"] = algorithm_display
    return out


def fig_convergence_mean_testset(compare: pd.DataFrame) -> None:
    function_ids = compare["function_id"].astype(int).tolist()
    out_path = FIG_DIR / "fig_5_average_convergence_f9_f24.png"
    curve_specs = [
        (RESULTS_DIR / "shade_all24_curve_summary.csv", "SHADE"),
        (RESULTS_DIR / "jde21_all24_curve_summary.csv", "JDE21"),
        (RESULTS_DIR / "deddqn_bbob_split_benchmark_curves.csv", "DEDDQN"),
        (RESULTS_DIR / "rldas_bbob_split_benchmark_curves.csv", "RLDAS"),
    ]
    frames = [read_curve_summary(path, name, function_ids) for path, name in curve_specs]
    frames = [f for f in frames if not f.empty]
    required = {"SHADE", "JDE21", "DEDDQN", "RLDAS"}
    present = set()
    for frame in frames:
        present.update(frame["algorithm"].dropna().astype(str).unique().tolist())
    missing = sorted(required - present)
    if missing:
        print(
            "[SKIP] No average convergence figure generated because these "
            f"curve data are unavailable: {', '.join(missing)}"
        )
        return
    df = pd.concat(frames, ignore_index=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, g in df.groupby("algorithm"):
        g = g.sort_values("fes_estimated")
        y = g["mean_cost_over_test_functions"].clip(lower=1e-300)
        ax.plot(g["fes_estimated"], y, linewidth=1.8, label=name)
    ax.set_yscale("log")
    setup_axis(ax, "Average best-so-far convergence on f9-f24", "Estimated FEs", "Mean best-so-far cost, log scale")
    ax.legend()
    save_current_fig(out_path)


def write_markdown_report(compare: pd.DataFrame, counts: pd.DataFrame, deddqn_cmp: pd.DataFrame) -> None:
    report_path = RESULTS_DIR / "report_for_ppt.md"
    count_map = dict(zip(counts["algorithm"], counts["n_best_functions"])) if not counts.empty else {}
    deddqn_winners = deddqn_cmp["winner"].value_counts().to_dict() if not deddqn_cmp.empty else {}
    convergence_path = FIG_DIR / "fig_5_average_convergence_f9_f24.png"
    convergence_available = convergence_path.exists()

    lines = []
    lines.append("# BBOB-10D 四算法结果摘要")
    lines.append("")
    lines.append("## 1. Final Benchmark Performance")
    lines.append("测试集为 f9-f24，指标为 51 runs 的 mean best cost。")
    for alg in ["SHADE", "JDE21", "DEDDQN", "RLDAS"]:
        lines.append(f"- {alg}: {int(count_map.get(alg, 0))} / {len(compare)} 个函数排名第一")
    lines.append("")
    lines.append("## 2. DEDDQN vs RLDAS")
    lines.append(f"- DEDDQN: {int(deddqn_winners.get('DEDDQN', 0))} / {len(compare)} 个函数优于 RLDAS")
    lines.append(f"- RLDAS: {int(deddqn_winners.get('RLDAS', 0))} / {len(compare)} 个函数优于 DEDDQN")
    lines.append("")
    lines.append("## 3. 可放入汇报的谨慎结论")
    lines.append(
        "在当前实现和当前 BBOB-10D benchmark 设置下，传统 BBO baseline 在最终 mean best cost "
        "上与 DEDDQN / RLDAS 的比较以 four_algorithms_bbob10d_testset_compare.csv 为准。"
        "DEDDQN 与 RLDAS 的内部比较以 deddqn_vs_rldas_split_benchmark_compare.csv 为准。"
    )
    lines.append("")
    lines.append("## 4. Training Loss Diagnostic")
    lines.append("- fig_4_training_loss_curve.png 是 Meta-training loss diagnostic，使用 rolling mean window=10。")
    lines.append("- 该图只反映 DEDDQN / RLDAS 内部训练日志，不是 BBOB 测试阶段收敛曲线，不能作为正式性能结论。")
    lines.append("")
    lines.append("## 5. Convergence Curve")
    if convergence_available:
        lines.append("- fig_5_average_convergence_f9_f24.png 使用 curves.csv 中的真实 best-so-far cost 数据。")
    else:
        lines.append("- fig_5_average_convergence_f9_f24.png 未生成，因为至少一个算法的 curves.csv 缺少可用曲线数据。")
        lines.append("- 需要先重新运行带曲线记录的 DEDDQN / RLDAS benchmark。")
    lines.append("")
    lines.append("## 6. 生成的表格")
    for path in sorted(TABLE_DIR.glob("*.csv")):
        lines.append(f"- {path.relative_to(RESULTS_DIR)}")
    lines.append("")
    lines.append("## 7. 生成的图片")
    for path in sorted(FIG_DIR.glob("*.png")):
        lines.append(f"- {path.relative_to(RESULTS_DIR)}")

    report_path.write_text("\n".join(lines), encoding="utf-8-sig")
    print(f"[OK] Saved markdown report: {report_path}")


def main() -> None:
    ensure_dirs()
    compare = read_compare_table()

    settings = make_experiment_settings_table(compare)
    four_table = make_four_algorithm_table(compare)
    counts = make_best_algorithm_count_table(compare)
    deddqn_cmp = make_deddqn_vs_rldas_table(compare)
    train_summary = make_training_summary_table()

    print(f"[OK] Saved table: {TABLE_DIR / 'table_1_experiment_settings.csv'}")
    print(f"[OK] Saved table: {TABLE_DIR / 'table_2_four_algorithm_mean_std.csv'}")
    print(f"[OK] Saved table: {TABLE_DIR / 'table_3_best_algorithm_counts.csv'}")
    print(f"[OK] Saved table: {TABLE_DIR / 'table_4_deddqn_vs_rldas.csv'}")
    if not train_summary.empty:
        print(f"[OK] Saved table: {TABLE_DIR / 'table_5_training_log_summary.csv'}")

    fig_best_algorithm_counts(counts)
    fig_four_algorithms_by_function(compare)
    fig_deddqn_vs_rldas(compare)
    fig_train_loss_curve()
    fig_convergence_mean_testset(compare)

    write_markdown_report(compare, counts, deddqn_cmp)

    print("\nDone.")
    print(f"Tables directory:  {TABLE_DIR}")
    print(f"Figures directory: {FIG_DIR}")
    print(f"PPT notes:         {RESULTS_DIR / 'report_for_ppt.md'}")


if __name__ == "__main__":
    main()
