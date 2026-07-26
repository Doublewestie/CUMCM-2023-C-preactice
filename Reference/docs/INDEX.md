# INDEX — 论文—代码—文档全映射

> CUMCM 2023 C题
> 更新：2026-07-26

## 论文公式 → 代码文件 → 函数

| 论文公式 | 变量名 | 代码文件 | 函数名 | 状态 |
|---------|--------|---------|--------|------|
| 互信息 I(X;Y) | `mutual_info_matrix` | `step1.2_mutual_info_network.py` | `mutual_info_analysis()` | ✅ |
| 格兰杰因果 F 检验 | `granger_pvalues` | `step1.3_granger_causality.py` | `granger_analysis()` | ✅ |
| Spearman 动态相关 | `spearman_monthly` | `step1.4_spearman_dynamic.py` | `dynamic_spearman()` | ✅ |
| LightGBM 分位数预测 | `lgb_q50/q10/q90` | `step2.1_lightgbm_forecast.py` | `train_and_predict_lgbm()` | ✅ |
| HBM 收缩估计 | `shrink_mean, lambda` | `step2.2_hbm_forecast.py` | `hbm_shrinkage()` | ✅ |
| RF 元学习器融合 | `rf_ensemble_pred` | `step2.3_rf_metalearner.py` | `run_full()` | ✅ |
| 冷启动混合策略 | `hybrid_coldstart` | `step2.0.5_hybrid_coldstart.py` | `hybrid_cold_start()` | ✅ |
| DML 弹性 | `eta_causal` | `step2.4_elasticity.py` | `estimate_elasticity()` | ✅ |
| 利润目标函数 | `profit_total` | `step2.5_optimization.py` | `run_optimization()` | ✅ |
| SA 选品 | `best_selection` | `step3.1_sa_search.py` | `sa_search()` | ✅ |
| 决策树规则提取 | `selection_rules` | `step3.2_rule_extraction.py` | `extract_rules()` | ✅ |
| Q4 数据建议 | `suggestions` | `step4.0_suggestions.py` | `quantitative_data_suggestions()` | ✅ |
| 消融实验 A-H | `ablation_results` | `step5_ablation_full.py` | `ablation_*()` | ✅ |
| SNN 门控 | — | 未实现 | — | 跳过 |
| TimesFM 预测 | — | 未实现（备用文件存在） | — | 跳过 |
| 数据 Shapley 值 | — | 未实现 | — | 跳过 |

## Phase → 文档路径

| Phase | 内容 | 文档路径 |
|-------|------|---------|
| Phase 1 | Q1 关联分析 | `Reference/docs/Phase1/` |
| Phase 2 | Q2 预测与定价 | `Reference/docs/Phase2/` |
| Phase 3 | Q3 选品优化 | `Reference/docs/Phase3/` |
| Phase 4 | Q4 数据建议 + 消融 + 论文 | `Reference/docs/Phase4/` |

## 代码文件 → 文档（全部已实现）

| 代码文件 | 对应 Phase | 状态 |
|---------|-----------|------|
| `step0_config.py` | Stage 0 | ✅ |
| `step0_preprocess.py` | Stage 0 | ✅ |
| `step2.0_feature_engineering.py` | Stage 0 | ✅ |
| `step1.0_abc_pareto.py` | Phase 1 (Q1) | ✅ |
| `step1.1_stl_decompose.py` | Phase 1 (Q1) | ✅ |
| `step1.2_mutual_info_network.py` | Phase 1 (Q1) | ✅ |
| `step1.3_granger_causality.py` | Phase 1 (Q1) | ✅ |
| `step1.4_spearman_dynamic.py` | Phase 1 (Q1) | ✅ |
| `step1.5_plot_q1_all.py` | Phase 1 (Q1) | ✅ |
| `step2.0.5_simple_coldstart.py` | Phase 2 (Q2 冷启动) | ✅ |
| `step2.0.5_hybrid_coldstart.py` | Phase 2 (Q2 冷启动) | ✅ |
| `step2.0.5_timesfm_coldstart.py` | Phase 2 (Q2 冷启动备用) | ✅ |
| `step2.0.6_lookalike_coldstart.py` | Phase 2 (Q2 冷启动) | ✅ |
| `step2.0.7_stl_trend_coldstart.py` | Phase 2 (Q2 冷启动) | ✅ |
| `step2.0.8_validation_dml.py` | Phase 2 (Q2 验证) | ✅ |
| `step2.0.9_baseline_proof.py` | Phase 2 (Q2 验证) | ✅ |
| `step2.1_lightgbm_forecast.py` | Phase 2 (Q2) | ✅ |
| `step2.2_hbm_forecast.py` | Phase 2 (Q2) | ✅ |
| `step2.3_rf_metalearner.py` | Phase 2 (Q2) | ✅ |
| `step2.3_rf_stacking.py` | Phase 2 (Q2 备用) | ✅ |
| `step2.3_4d_vs_14d.py` | Phase 2 (Q2 验证) | ✅ |
| `step2.3_final_comparison.py` | Phase 2 (Q2 验证) | ✅ |
| `step2.4_elasticity.py` | Phase 2 (Q2) | ✅ |
| `step2.5_optimization.py` | Phase 2 (Q2) | ✅ |
| `step3.0_penalty_matrix.py` | Phase 3 (Q3) | ✅ |
| `step3.1_sa_search.py` | Phase 3 (Q3) | ✅ |
| `step3.2_rule_extraction.py` | Phase 3 (Q3) | ✅ |
| `step4.0_suggestions.py` | Phase 4 (Q4) | ✅ |
| `step5_ablation_full.py` | Phase 4 (消融) | ✅ |
| `step5.0_ablation_coldstart.py` | Phase 4 (消融单步) | ✅ |
| `step5.1_ablation_models.py` | Phase 4 (消融单步) | ✅ |
| `gen_answers.py` | Phase 4 (交付) | ✅ |
| `gen_q3.py` | Phase 4 (交付) | ✅ |
| `paper_figures.py` | Phase 4 (论文) | ✅ |
| `plot_config.py` | Phase 4 (绘图) | ✅ |
| `run_all.py` | 全流程 | ✅ |
