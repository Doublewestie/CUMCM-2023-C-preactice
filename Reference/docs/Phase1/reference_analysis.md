# Phase 1 — reference_analysis

> Q1: 品类分布规律与关联关系
> 方法对比与偏差分析

## 方法对照

| 本文方法 | 标准方法 | 偏差 | 偏差等级 | 理由 |
|---------|---------|------|---------|------|
| 互信息 (MI) | Pearson 相关系数 | MI 捕捉非线性关联, 需离散化处理 | 可接受 | 蔬菜品类间关系非线性 (替代性有阈值效应), MI 更适合 |
| 3 分位数离散化 | k-means 离散化 | 分位数对偏态分布更稳健 | 可接受 | 销量数据右偏, 等频离散化保证每个 bin 有均衡样本 |
| Louvain 社区检测 | 谱聚类 / k-means | Louvain 不预设社区数, 更符合探索性目标 | 可接受 | 题目未指定关联模式, 无监督发现社区更合理 |
| 置换检验 (1000次) | Bootstrap 重抽样 | 置换检验不预设分布, 更保守 | 可接受 | 小样本 (6 品类) 下 bootstrap 可能过于乐观 |
| 格兰杰因果 (日级) | 向量自回归 VAR | 格兰杰是"预测因果"非"真实因果", 论文中需声明 | 需说明 | lag 选择可能影响结果, 使用 AIC/BIC 多重标准 |
| Spearman 相关 (月级) | Pearson 相关 | Spearman 稳健但丢失幅度信息 | 可接受 | 目标仅是趋势比较, 不要求精确弹性 |

## 开源代码适配度

| 库/包 | 用途 | 适配度 | 说明 |
|------|------|--------|------|
| `sklearn.preprocessing.KBinsDiscretizer` | 离散化 | 可直接复用 | strategy='quantile', n_bins=3 |
| `sklearn.metrics.mutual_info_score` | 互信息 | 可直接复用 | 默认以自然对数计算 |
| `networkx.community.louvain_communities` | Louvain 社区检测 | 可直接复用 | networkx ≥ 2.8 |
| `scipy.stats.spearmanr` | Spearman 相关 | 可直接复用 | |
| `statsmodels.tsa.stattools.grangercausalitytests` | 格兰杰因果 | 可直接复用 | maxlag 基于 AIC/BIC 自适应选择 |
| `shap.TreeExplainer` | SHAP 交互值 | 可直接复用 | 需先训练 LightGBM 模型 |
| `statsmodels.tsa.stattools.adfuller` | ADF 平稳性检验 | 可直接复用 | 格兰杰前置条件 |

## 源代码参考 (用户仓库 Chinese-Western-Pareto-Hyper)

| 参考文件 | 迁移要点 |
|---------|---------|
| step2.1_shap_interaction.py | SHAP Interaction Values 计算逻辑直接迁移, 将"体质特征 × 血指标"替换为"品类 × 时间" |
| step2.5_rf_main.py | 随机森林特征重要性排序 → 用于验证 SHAP 交互分析的一致性 |
