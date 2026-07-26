# Phase 3 — paper_code_summary

> Q3: 有限空间选品与补货优化
> 论文公式 → 代码位置映射

## 论文公式

| 公式编号 | 数学表达 | 物理意义 | 代码文件 | 函数名/行号 |
|---------|---------|---------|---------|-----------|
| (3-1) | $\max J = \sum\Pi_i x_i - \lambda\sum M_{ij}x_i x_j + \gamma\text{Div}(x)$ | 带惩罚的选品目标函数 | step3.1 | `objective_function()` |
| (3-2) | $\text{Div}(x) = -\sum_k f_k \log f_k$ | 品类多样性 (香农熵) | step3.1 | `diversity_entropy()` |
| (3-3a-d) | $27 \le \sum x_i \le 33$, $q_i \ge 2.5x_i$, $x_i \in \{0,1\}$ | 选品硬约束 | step3.1 | `check_constraints()` |
| (3-4) | $E = -J$ | SA 能量函数 = 负利润 | step3.1 | `energy_function()` |
| (3-5) | $P_{\text{accept}} = \exp(-\Delta E/T)$ if $\Delta E > 0$ else $1$ | Metropolis 准则 | step3.1 | `simulated_annealing()` |
| (3-6) | $T_{k+1} = \alpha T_k$ | 指数退火 (冷却) | step3.1 | `cooling_schedule()` |

## 数据文件

| 文件 | 格式 | 内容 | 生产者 | 消费者 |
|------|------|------|--------|--------|
| `optimal_selection.csv` | CSV | 最优单品清单 (27-33品) + q + p + Π | step3.1 | step3.3, step5.1 |
| `selection_frequency.csv` | CSV | 251 品 × 50 次运行的入选频率 | step3.2 | step3.3, step5.1 |
| `selection_frequency_heatmap.png` | PNG | 选品频率热力图 | step3.2 | 论文用图 |
| `selection_rules.txt` | TXT | 决策树提取的 IF...THEN... 规则 | step3.3 | 论文用 |
| `sensitivity_profit_vs_nproducts.png` | PNG | 利润 vs 选品数 27→33 | step3.4 | 论文用图 |
| `sensitivity_profit_vs_min_qty.png` | PNG | 利润 vs 最小展示量 2.5→10 | step3.4 | 论文用图 |

## 关键依赖

- 输入: Q1 `M_ij` (互信息矩阵) → 惩罚矩阵 P_ij
- 输入: Q2 `Π_i(q,p)` (单品利润函数) → 目标函数
- 输出被 Q4 消费: 模型局限性 (选品对数据精度的敏感度) → Q4 数据建议
