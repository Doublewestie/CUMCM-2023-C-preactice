# Phase 2 — paper_code_summary

> Q2: 七天补货与定价策略
> 论文公式 → 代码位置映射

## 论文公式

| 公式编号 | 数学表达 | 物理意义 | 代码文件 | 函数名/行号 |
|---------|---------|---------|---------|-----------|
| (2-1) | $\hat{y}_T, Q = \text{TimesFM.forecast}(h=7, \text{inputs}=[h_i])$ | 零样本时序预测 | step2.0 | `timesfm_forecast()` |
| (2-2) | $\hat{y}_L = \text{LGBM}(X)$ | 树模型特征驱动预测 | step2.1 | `lightgbm_forecast()` |
| (2-3a-c) | $\log y_t \sim \mathcal{N}(\mu_p, \sigma_d^2)$ / $\mu_p \sim \mathcal{N}(\mu_c, \sigma_p^2)$ | 三层贝叶斯层次模型 | step2.2 | `hbm_forecast()` / pymc |
| (2-4) | $\hat{y} = \frac{1}{B}\sum \text{Tree}_b(X_{\text{meta}})$ | RF Stacking 集成 | step2.3 | `rf_stacking()` |
| (SNN-1~3) | $e_t, S_t, \tau$ 更新 | SNN 自学习门控 | step0.4 | `snn_gate_update()` |
| (2-5a,b) | $\tilde{Y} = Y - \hat{E}[Y|C]$, $\tilde{D} = D - \hat{E}[D|C]$ | DML 去偏 | step2.4 | `dml_debiasing()` |
| (2-5c) | $\hat{D}$ with IV | 工具变量构造 | step2.4 | `iv_debiasing()` |
| (2-5d) | $\eta = \arg\min\sum(\tilde{Y} - \eta\tilde{D})^2$ | 因果弹性估计 | step2.4 | `dml_causal_effect()` |
| (2-6) | $\hat{y}(p) = \hat{y}_0 \cdot (p/\bar{p})^{\eta}$ | 弹性需求函数 | step2.5 | `demand_function()` |
| (2-7) | $\Pi = p\cdot\min(q,\hat{y}) - c\cdot q - c\cdot q\cdot\delta$ | 日利润函数 | step2.5 | `profit_function()` |
| (2-9) | $\max \sum_i\sum_d \Pi_{i,d}$ | 总利润最大化 | step2.5 | `optimize()` / scipy.optimize |

## 数据文件 (中间输出)

| 文件 | 格式 | 内容 | 生产者 | 消费者 |
|------|------|------|--------|--------|
| `timesfm_forecast.csv` | CSV | 251品×7天 point + q10 + q90 | step2.0 | step2.3 |
| `lightgbm_forecast.csv` | CSV | 251品×7天 ŷ + tree_std + leaf_entropy | step2.1 | step2.3 |
| `hbm_forecast.csv` | CSV | 251品×7天 μ + σ + shrinkage | step2.2 | step2.3 |
| `rf_ensemble_forecast.csv` | CSV | 251品×7天 集成 ŷ + w_tfm + w_lgb + w_hbm | step2.3 | step2.4, step2.5 |
| `elasticity_eta.csv` | CSV | 251品 DML η + Hausman p-value | step2.4 | step2.5, step3.1 |
| `optimal_plan_q2.csv` | CSV | 251品×7天 q + p + Π | step2.5 | step3.1 (Q3 输入) |
| `ablation_results.csv` | CSV | 7 个消融实验 MAE/MAPE | step2.6 | step5.0 (论文图表) |
