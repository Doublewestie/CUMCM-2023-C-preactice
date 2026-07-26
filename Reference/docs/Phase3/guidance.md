# Phase 3 — guidance

> Q3: 有限空间选品与补货优化
> 实现路径 + 接口约束 + 验收标准

## 实现路径

### 已完成

- [x] 文档体系, spec 完整设计方案, SA 参数确定

### 待迭代 (全部依赖 Q2 完成)

1. `step3.0_baseline_minlp.py` — MINLP 基线 (scipy 全局求解, 作为 SA 对比)
2. `step3.1_sa_search.py` — SA + 禁忌搜索主程序
3. `step3.2_parallel_runs.py` — 50 次独立运行 + 选品频率统计
4. `step3.3_rule_extraction.py` — 决策树规则提取
5. `step3.4_verify.py` — 敏感度分析 + 稳健性验证

### 阶段内依赖

```
step3.0 ──┐
           ├──→ step3.1 ──→ step3.2 ──→ step3.3
           │                     │
           └─────────────────────┴──→ step3.4 (对比 + 验证)
```

## 接口约束

| 函数 | 输入类型 | 输出类型 | 约束 |
|------|---------|---------|------|
| `objective_function(x, q, p, profit_func, MI_matrix, lambda_, gamma)` | `np.ndarray` (binary), `np.ndarray` (q), `np.ndarray` (p) | `float` (J) | x∈{0,1}, q≥2.5x, p≥c·1.05 |
| `diversity_entropy(x, categories)` | `np.ndarray` (binary), `np.ndarray` (category IDs) | `float` (Div ∈ [0, log6]) | ε=1e-10 |
| `check_constraints(x, q)` | `np.ndarray` ×2 | `bool` | 27≤Σx≤33, q≥2.5x |
| `simulated_annealing(feasible_set, profit_func, MI_matrix, params)` | `list[int]`, `callable`, `np.ndarray`, `dict` | `tuple[list[int], list[float], float]` (x*, q*, p*, J*) | T_init=1000, α=0.95 |
| `cooling_schedule(T, alpha, adaptive=True)` | `float` ×2, `bool` | `float` (T_new) | 自适应回温触发: 50 steps no accept |
| `parallel_sa(n_chains=5, n_runs=50)` | `int` ×2 | `pd.DataFrame` (频率表) | 可独立并行 |
| `extract_rules(freq_df, features)` | `pd.DataFrame`, `np.ndarray` | `str` (文本规则) | max_depth=5 |

## 验收标准

- [ ] SA 收敛: 50 次独立运行最优利润方差 < 5% (解稳定)
- [ ] 选品数: 最优解满足 27 ≤ Σx ≤ 33
- [ ] 展示量: 每品 q_i ≥ 2.5 kg
- [ ] 多样性: Div(x) > 0 (至少来自 ≥2 个品类)
- [ ] 对比: SA 解 ≥ MINLP 基线解 (SCIPY), 否则 SA 实现有 bug
- [ ] 频率: Top-10 高频品 ≥ 70% (每次最优解中几乎都会出现)
- [ ] 规则: 决策树训练准确率 > 85% (预测"该品是否在最优解中")
- [ ] 敏感度: 利润 vs 选品数曲线呈现凹形 (先升后降或单调递减, 不奇异)
