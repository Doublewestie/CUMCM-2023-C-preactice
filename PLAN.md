## meta
- status: building
- current_step: Stage 5 (收尾验证)
- last_updated: 2026-07-26 20:40
- implementer: waanna (代码) + 26011 (文档/规范)

# CUMCM 2023 C题 — 分阶段实施计划 (含状态追踪)

## Stage 0: 代码框架与实验基础 (step0)

| # | 子任务 | 状态 | 备注 |
|---|--------|------|------|
| 0.0 | 项目文档体系初始化 | DONE | — |
| 0.1 | `step0_preprocess.py` | DONE | 输出 6 个 CSV 到 output/ |
| 0.2 | `step2.0_feature_engineering.py` | DONE | 29维特征 (简化版 L1-L5) |
| 0.3 | `step0_config.py` | DONE | 全局配置中心 244行 |
| 0.4 | `step0_snn_gate.py` | SKIPPED | RF元学习器替代，无需独立门控 |

**Stage 0 完成标志** ✅：数据预处理完毕，特征矩阵输出，配置统一。

---

## Stage 1: Q1 关联分析 (step1)

| # | 子任务 | 实际文件 | 状态 |
|---|--------|---------|------|
| 1.0 | ABC 帕累托分析 | `step1.0_abc_pareto.py` | DONE |
| 1.1 | STL 时序分解 | `step1.1_stl_decompose.py` | DONE |
| 1.2 | 互信息网络 + Louvain | `step1.2_mutual_info_network.py` | DONE |
| 1.3 | 格兰杰因果检验 | `step1.3_granger_causality.py` | DONE |
| 1.4 | 动态 Spearman 相关 | `step1.4_spearman_dynamic.py` | DONE |
| 1.5 | Q1 全部可视化汇总 | `step1.5_plot_q1_all.py` | DONE |
| — | SHAP 交互特征分析 | 未实现 | SKIPPED |

**Stage 1 完成标志** ✅：关联矩阵 M_ij 输出，社区划分完成，因果 DAG 就绪。

---

## Stage 2: Q2 预测与定价 (step2)

| # | 子任务 | 实际文件 | 状态 | 与规格差异 |
|---|--------|---------|------|-----------|
| 2.0.C | 冷启动策略 (5种) | `step2.0.5_*.py`, `step2.0.6_*.py`, `step2.0.7_*.py` | DONE | 替代 TimesFM |
| 2.0.F | 特征工程 | `step2.0_feature_engineering.py` | DONE | — |
| 2.1 | LightGBM 预测 | `step2.1_lightgbm_forecast.py` | DONE | — |
| 2.2 | HBM 收缩估计 | `step2.2_hbm_forecast.py` | DONE | 经验贝叶斯替代 MCMC |
| 2.3 | RF 元学习器融合 | `step2.3_rf_metalearner.py` | DONE | 替代 RF Stacking + SNN |
| 2.4 | 弹性估计 | `step2.4_elasticity.py` | DONE | RidgeCV+Huber 替代 DML |
| 2.5 | 利润优化 | `step2.5_optimization.py` | DONE | SLSQP 求解 |
| 2.V | 验证/DML 对比 | `step2.0.8_validation_dml.py` | DONE | — |
| 2.P | 基线可靠性证明 | `step2.0.9_baseline_proof.py` | DONE | — |
| 2.C | 融合方案最终对比 | `step2.3_final_comparison.py` | DONE | — |

**Stage 2 完成标志** ✅：7日总利润=8,712元，RF Meta MAE=2.046 (最优)。

---

## Stage 3: Q3 选品优化 (step3)

| # | 子任务 | 实际文件 | 状态 |
|---|--------|---------|------|
| 3.0 | 惩罚矩阵构建 | `step3.0_penalty_matrix.py` | DONE |
| 3.1 | 模拟退火搜索 | `step3.1_sa_search.py` | DONE |
| 3.2 | 决策树规则提取 | `step3.2_rule_extraction.py` | DONE |
| 3.4 | 灵敏度分析 | 未实现 | SKIPPED |

**Stage 3 完成标志** ✅：SA 选品 33品，利润 638元，CV=1.0% (高稳定性)。

---

## Stage 4: Q4 数据建议 + 消融 + 论文 (step4+5)

| # | 子任务 | 实际文件 | 状态 |
|---|--------|---------|------|
| 4.0 | Q4 量化数据建议 | `step4.0_suggestions.py` | DONE |
| 5.A-H | 消融实验 (8个) | `step5_ablation_full.py` | DONE |
| 5.F | 论文图表生成 (27张) | `paper_figures.py` | DONE |
| A | 最终答案生成 | `gen_answers.py` | DONE |
| — | 数据 Shapley 值 | 未实现 | SKIPPED |
| — | 天气验证 | 未实现 | SKIPPED |

**Stage 4 完成标志** ✅：所有代码可运行，论文图表就绪，消融实验完成。

---

## 规格书 vs 实际实现的重大差异

| 设计规格 | 实际实现 | 理由 |
|---------|---------|------|
| TimesFM 2.5 零样本预测 | 5种冷启动策略 (Simple/Lookalike/EWMA/STL/Hybrid) | 无需外部模型依赖 |
| MCMC 贝叶斯 HBM (PyMC) | 经验贝叶斯收缩估计 | 避免 MCMC 收敛问题 |
| SNN 自学习门控 | RF 元学习器自动学习权重 | 更稳定，MAE 更优 |
| DML 因果弹性 | RidgeCV + Huber 回归 | 计算复杂度大幅降低 |
| RF Stacking (13维) | RF Meta-Learner (33维) + 手写公式 | 融合更多特征 |

---

## 跳过的项目 (P2 增强项)

| 项目 | 原因 |
|------|------|
| SHAP 交互特征分析 | 特征重要性已有 LGBM 输出 |
| 灵敏度分析 (利润 vs 选品数) | SA CV=1.0% 已证明稳定性 |
| 数据 Shapley 值 | Q4 已有定量分析 |
| 天气数据验证 | 节假日数据已覆盖主要外部因素 |
| SNN 门控算法 | RF 元学习器效果更优 |

---

## 变更记录

| 时间 | 变更 |
|------|------|
| 2026-07-26 20:40 | 状态更新：全部代码实现完成，Pipeline 全流程验证通过 |
| 2026-07-20 19:09 | waanna 提交完整代码实现 (36文件, 6646行) |
| 2026-07-16 15:00 | 初始计划创建 |
