# BBOB-10D 四算法结果摘要

## 1. Final Benchmark Performance
测试集为 f9-f24，指标为 51 runs 的 mean best cost。
- SHADE: 11 / 16 个函数排名第一
- JDE21: 1 / 16 个函数排名第一
- DEDDQN: 0 / 16 个函数排名第一
- RLDAS: 4 / 16 个函数排名第一

## 2. DEDDQN vs RLDAS
- DEDDQN: 4 / 16 个函数优于 RLDAS
- RLDAS: 12 / 16 个函数优于 DEDDQN

## 3. 可放入汇报的谨慎结论
在当前实现和当前 BBOB-10D benchmark 设置下，传统 BBO baseline 在最终 mean best cost 上与 DEDDQN / RLDAS 的比较以 four_algorithms_bbob10d_testset_compare.csv 为准。DEDDQN 与 RLDAS 的内部比较以 deddqn_vs_rldas_split_benchmark_compare.csv 为准。

## 4. Training Loss Diagnostic
- fig_4_training_loss_curve.png 是 Meta-training loss diagnostic，使用 rolling mean window=10。
- 该图只反映 DEDDQN / RLDAS 内部训练日志，不是 BBOB 测试阶段收敛曲线，不能作为正式性能结论。

## 5. Convergence Curve
- fig_5_average_convergence_f9_f24.png 使用 curves.csv 中的真实 best-so-far cost 数据。

## 6. 生成的表格
- report_tables\table_1_experiment_settings.csv
- report_tables\table_2_four_algorithm_mean_std.csv
- report_tables\table_3_best_algorithm_counts.csv
- report_tables\table_4_deddqn_vs_rldas.csv
- report_tables\table_4_lde_vs_lde_gp.csv
- report_tables\table_5_training_log_summary.csv

## 7. 生成的图片
- report_figures\fig_1_best_algorithm_counts.png
- report_figures\fig_2_four_algorithms_mean_best_by_function.png
- report_figures\fig_3_deddqn_vs_rldas_mean_best_by_function.png
- report_figures\fig_3_lde_vs_lde_gp_mean_best_by_function.png
- report_figures\fig_4_training_loss_curve.png
- report_figures\fig_5_average_convergence_f9_f24.png