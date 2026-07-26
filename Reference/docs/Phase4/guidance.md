# Phase 4 — guidance

> Q4: 数据采集建议 + 跨题消融分析 + 论文整合
> 实现路径 + 接口约束 + 验收标准

## 实现路径

### 已完成

- [x] 文档体系, spec 完整设计方案
- [x] SCM DAG 结构设计, 消融实验 7 项计划确定

### 待迭代 (部分依赖 Q1-Q3 完成)

1. `step4.0_scm_analysis.py` — SCM 因果 DAG 可视化 + 数据缺口清单
2. `step4.1_shapley_data.py` — 数据 Shapley 值计算 + 优先级矩阵
3. `step4.2_weather_validation.py` — 天气数据补充 + 前后 MAE 对比
4. `step5.0_cross_ablation.py` — 跨题消融综合分析 (依赖 Q1-Q3 全部完成)
5. `step5.1_paper_figures.py` — 论文用图批量生成 (依赖全部 step)

### 阶段内依赖

```
step4.0 ──→ step4.1 ──→ step4.2
  │
  └── (独立, 只需 Q2 DML 的因果图概念)

step5.0 ←── Q1-Q3 全部完成
step5.1 ←── Q1-Q4 + step5.0 全部完成
```

## 接口约束

| 函数 | 输入类型 | 输出类型 | 约束 |
|------|---------|---------|------|
| `build_causal_dag(nodes, edges, confounders)` | `list[str]`, `list[tuple]`, `list[str]` | `nx.DiGraph` | 验证 DAG (无环) |
| `data_shapley_value(candidate_data, model, M=2000)` | `dict`, `callable`, `int` | `pd.DataFrame` (φ per data) | MC 标准误 SE = σ/√M |
| `priority_ranking(phi_series, cost_series)` | `pd.Series` ×2 | `pd.DataFrame` (排序表) | Cost ∈ {1,2,3} |
| `weather_validation(model_with, model_without, test_data)` | `callable` ×2, `pd.DataFrame` | `dict` (MAE 对比) | 测试集不含训练集泄露 |
| `ablation_analysis(exp_list, models_dict, data)` | `list[str]`, `dict`, `pd.DataFrame` | `pd.DataFrame` (7-row result) | Bootstrap CI |
| `generate_paper_figures(all_results)` | `dict` | `list[str]` (文件路径列表) | 300dpi PDF/PNG |

## 验收标准

- [ ] SCM DAG: 包含 ≥8 个节点 (天气/供应/进价/售价/销量/折扣/客流/需求)
- [ ] Shapley 值: M=2000 后 SE < φ 值的 10%
- [ ] 天气验证: MAE_{有天气} ≤ MAE_{无天气} × 0.95 (即至少改善 5%)
- [ ] 消融: A1-A7 共 7 行结果, 预期方向正确 (移除组件→性能退化)
- [ ] 消融 Bootstrap CI: 至少 5/7 个实验 ΔMAE 的 95% CI 不含 0 (统计显著)
- [ ] 论文图: 所有图均为 300dpi PDF/PNG, 字号阶梯 (title=14, label=12, tick=10), 无边框, 颜色色盲友好
- [ ] 图个数: Q1 (4-5 张), Q2 (4-6 张), Q3 (3-4 张), Q4 (2-3 张), 消融 (1-2 张)
