# Phase 1 — guidance

> Q1: 品类分布规律与关联关系
> 实现路径 + 接口约束 + 验收标准

## 实现路径

### 已完成

- [x] 文档体系初始化, spec 完整设计方案就绪

### 待迭代 (按顺序)

1. `step1.0_baseline.py` — ABC 帕累托分析 + Apriori 关联规则
2. `step1.1_mutual_info_network.py` — 互信息网络 + Louvain 社区检测
3. `step1.2_dynamic_correlation.py` — 36 月动态 Spearman 相关
4. `step1.3_granger_causality.py` — 格兰杰因果检验
5. `step1.4_shap_interaction.py` — SHAP 交互特征分析 (基于 LightGBM)
6. `step1.5_visualize_all.py` — Q1 全部可视化汇总

### 可并行

- step1.0 和 step1.1 可并行 (共用预处理后的日聚合数据)
- step1.2 依赖 step1.0 的 ABC 分群 (按 A/B/C 分层做动态相关)
- step1.3 在 step1.0 之后 (因果检验只对 ABC A 类品做, 降低计算量)
- step1.4 独立 (只需训练一个 LightGBM baseline)

## 接口约束

| 函数 | 输入类型 | 输出类型 | 约束 |
|------|---------|---------|------|
| `pareto_analysis(df)` | `pd.DataFrame` (日聚合销量) | `pd.DataFrame` (251品 + ABC标签) | 列名遵循 CONSTITUTION.md |
| `mutual_info_matrix(df_daily, n_bins=3)` | `pd.DataFrame` | `np.ndarray` (6×6) | 返回 NMI ∈ [0,1] |
| `louvain_community(NMI_matrix)` | `np.ndarray` | `list[set]` | 社区数 K ≥ 1 |
| `dynamic_correlation(df_daily, window='M')` | `pd.DataFrame` | `np.ndarray` (36×6×6) | window='M' 表示按月 |
| `granger_test(df_daily, maxlag='auto')` | `pd.DataFrame` | `pd.DataFrame` (6×6 p-value) | 前提: ADF 平稳性通过 |
| `shap_interaction(model, X)` | `lightgbm.Booster`, `pd.DataFrame` | `np.ndarray` (交互矩阵) | 模型需先 train |

## 验收标准

- [ ] ABC 分析: A 类品 (≤70%) 在 25-40 个之间 (常识: 少数核心品贡献大部分销量)
- [ ] 互信息网络: NMI > 0.3 的边不超过 5 条 (品类间不应过度关联)
- [ ] Louvain 社区: 社区数 K ∈ [3, 6] (6 品类最多分为 6 个社区)
- [ ] 格兰杰因果: p<0.05 的边不超过总对数 30% (不应大部分品类互有因果)
- [ ] SHAP 交互: 总 SHAP interaction variance 占比 > 10% (交互效应应占一定比例)
- [ ] 所有 .py 文件独立可运行, 输出到 `data/processed/`
- [ ] 所有图保存为 300 dpi PNG/PDF (论文用)
