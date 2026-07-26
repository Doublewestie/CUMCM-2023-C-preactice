# Phase 2 — guidance

> Q2: 七天补货与定价策略
> 实现路径 + 接口约束 + 验收标准

## 实现路径

### 已完成

- [x] 文档体系, spec 完整设计方案, 三模型架构确定

### 待迭代 (按顺序, 可部分并行)

**Stage 0 前置 (P0, 先完成)**:
1. `step0_config.py` — 全局参数与路径配置
2. `step0_preprocess.py` — 数据预处理 (退款→聚合→异常值→变换)
3. `step0_feature_engineering.py` — 特征工程 L1-L5
4. `step0_snn_gate.py` — SNN 自学习门控 (独立可验证)

**Phase 2 核心**:
5. `step2.0_timesfm_forecast.py` — TimesFM 预测 (与 step2.1, step2.2 可并行)
6. `step2.1_lightgbm_forecast.py` — LightGBM 预测 (与 step2.0, step2.2 可并行)
7. `step2.2_hbm_forecast.py` — HBM 预测 (与 step2.0, step2.1 可并行)
8. `step2.3_rf_stacking.py` — RF Stacking + SNN 门控 (依赖 2.0+2.1+2.2+0.4)
9. `step2.4_dml_elasticity.py` — DML 因果弹性 (依赖 2.3 集成预测)
10. `step2.5_optimization.py` — 利润最大化优化 (依赖 2.3+2.4)
11. `step2.6_ablation.py` — 消融实验 (依赖 2.0-2.5)

## 接口约束

| 函数 | 输入类型 | 输出类型 | 约束 |
|------|---------|---------|------|
| `timesfm_forecast(history, horizon=7)` | `np.ndarray` (1D, n_points) | `tuple[np.ndarray, np.ndarray]` (point, quantiles) | context ≥ 32 points |
| `lightgbm_forecast(X_train, y_train, X_pred)` | `pd.DataFrame` | `dict` (预测 + 元特征) | 特征列名与 CONSTITUTION 一致 |
| `hbm_forecast(df_daily, categories)` | `pd.DataFrame` | `dict` (后验均值 + 标准差 + shrinkage + Rhat) | pymc ADVI, 10000 iters |
| `rf_stacking(meta_matrix, y_train)` | `np.ndarray` (n×13) | `tuple[np.ndarray, np.ndarray]` (ŷ, importance) | meta_matrix 列顺序固定 |
| `snn_gate(history_errors, tau, beta, alpha)` | `np.ndarray` (1D) | `float` (S_t) | S_t ∈ [0,1] |
| `dml_elasticity(df, controls, iv_col)` | `pd.DataFrame` | `dict` (η, p_hausman) | 5-fold cross-fitting |
| `optimize(forecast, cost, loss_rate)` | `np.ndarray` ×3 | `pd.DataFrame` (q,p,Π) | SLSQP, 3514 维 |
| `profit(q, p, y_hat, c, delta)` | `float` ×5 | `float` | 标量函数, scipy 兼容 |

## 验收标准

- [ ] TimesFM: 预测值非负, q10 ≤ point ≤ q90 (分位数单调性)
- [ ] LightGBM: 5-fold CV MAE 在品类内 < 15% (高频品), < 30% (低频品)
- [ ] HBM: $\hat{R} < 1.1$ (所有品收敛), posterior_sd / posterior_mean ∈ [0.1, 0.5]
- [ ] RF Stacking: 集成 MAE ≤ min(TimesFM MAE, LGBM MAE, HBM MAE) + 1%
- [ ] SNN: 在节假日子集上集成 MAE < 在固定权重方案上的 MAE
- [ ] DML: 若 Hausman p < 0.05 → η_DML ≠ η_OLS (显著不同, DML 有意义)
- [ ] 优化: $q_{i,d} \ge 0$, $p_{i,d} \ge c_{i,d} \cdot 1.05$, 总利润为正且 > "按历史均值补货"基线
- [ ] 消融: A1-A7 每个实验验证预期影响方向正确
