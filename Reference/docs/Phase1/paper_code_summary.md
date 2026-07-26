# Phase 1 — paper_code_summary

> Q1: 品类分布规律与关联关系
> 论文公式 → 代码位置映射

## 论文公式

| 公式编号 | 数学表达 | 物理意义 | 代码文件 | 函数名/行号 |
|---------|---------|---------|---------|-----------|
| (1-1) | $P_k = \sum_{j=1}^{k} s_j / \sum_{i=1}^{N} s_i$ | 帕累托累计销量占比 | step1.0 | `pareto_analysis()` |
| (1-2) | $I(X;Y) = \sum_{x,y} P(x,y) \log_2\frac{P(x,y)}{P(x)P(y)}$ | 品类间互信息 | step1.1 | `mutual_info_matrix()` |
| (1-3) | $\text{NMI} = 2I/(H_X+H_Y)$ | 归一化互信息 (对称不确定性) | step1.1 | `normalize_mutual_info()` |
| (1-4) | $Q = \frac{1}{2m}\sum_{ij}[A_{ij} - \frac{k_i k_j}{2m}]\delta(c_i,c_j)$ | Louvain 模块度 | step1.1 | `louvain_community()` / networkx |
| (1-5) | $R_{ij}^{(t)} = 1 - 6\sum d^2 / n(n^2-1)$ | 月级 Spearman 相关 | step1.2 | `dynamic_correlation()` |
| (1-6a) | $s_j^{(t)} = c_0 + \sum\alpha_k s_j^{(t-k)} + \sum\beta_k s_i^{(t-k)} + \varepsilon_t$ | VAR 无约束模型 | step1.3 | `granger_test()` / statsmodels |
| (1-6b) | $s_j^{(t)} = c_1 + \sum\alpha_k s_j^{(t-k)} + \varepsilon_t'$ | VAR 有约束模型 | step1.3 | `granger_test()` |
| (1-7) | $F = \frac{(RSS_R - RSS_U)/p}{RSS_U/(T-2p)}$ | 格兰杰 F 统计量 | step1.3 | `granger_test()` |
| — | $\Phi_{ij}$ | SHAP 交互值 | step1.4 | `shap_interaction_analysis()` / shap.TreeExplainer |

## 输出数据

| 文件 | 格式 | 内容 |
|------|------|------|
| `abc_classification.csv` | CSV | 251 品 ABC 等级 |
| `mutual_info_matrix.csv` | CSV | 6×6 NMI 矩阵 |
| `category_network.png` | PNG | 品类关联网络图 |
| `louvain_communities.json` | JSON | 社区划分结果 |
| `dynamic_correlation_36m.png` | PNG | 36 月动态热力图 |
| `granger_dag.png` | PNG | 因果方向有向图 |
| `shap_interaction_top10.png` | PNG | Top-10 交互特征对 |

## 关键依赖

- 输入: `data/processed/sales_daily.csv` (step0 预处理输出)
- 输出被 Q2 消费: `M_ij` (互信息矩阵) → step2.5 优化惩罚矩阵
- 输出被 Q2 消费: SHAP 交互 Top-10 → step0.2 特征工程优化
- 输出被 Q3 消费: `M_ij` → step3.1 SA 惩罚矩阵
- 输出被 Q3 消费: 社区划分 → step3.1 品类多样性约束
