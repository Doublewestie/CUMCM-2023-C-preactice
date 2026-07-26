# Phase 2 — reference_analysis

> Q2: 七天补货与定价策略
> 方法对比与偏差分析

## 方法对照

| 本文方法 | 标准方法 | 偏差 | 偏差等级 | 理由 |
|---------|---------|------|---------|------|
| 三模型集成 (TimesFM+LGBM+HBM) | 单一模型 (ARIMA/LSTM) | 复杂度高, 但提供多范式交叉验证 | 可接受 | 不同模型在不同数据场景下互补, 集成提升鲁棒性 |
| RF Stacking | 简单加权平均 | RF 需要额外训练数据 | 可接受 | 自适应权重优于固定权重, 且 RF 提供特征重要性可解释性 |
| SNN 自学习门控 | LSTM/Attention 门控 | 概念迁移, 非原生 SNN 库 | 需说明 | 论文中需明确"受 SNN 启发"而非"使用 SNN", 约 30 行 Python |
| DML 因果弹性 | OLS 回归 | DML 需工具变量且计算量大 | 可接受 | 若 Hausman 检验 p>0.05 则 OLS 也有效, DML 降级为对比 |
| 对数正态分布假设 | 泊松分布 / 负二项分布 | 对数正态对连续销量近似合理 | 可接受 | 经验分布验证: QQ 图对 log(sales) 正态性检验 |
| TimesFM 零样本 | 冷启动: 全局均值填充 | TimesFM 利用跨品类先验而非单点填充 | 可接受 | TimesFM 输出自带分位数区间, 提供不确定性度量 |
| PyMC HBM | Stan / jags | PyMC 的 ADVI 变分推断更快 (vs MCMC) | 可接受 | ADVI 牺牲部分后验精度换速度, 赛中可接受 |
| 弹性需求函数 (Cobb-Douglas 形式) | 线性需求函数 | 对数线性适合价格弹性分析 | 可接受 | 经济学标准做法: log 变换后弹性为常数参数 |

## 工具变量选择论证

**候选 IV 及选择理由**:

| 候选 IV | 相关性 (corr with price) | 外生性 (corr with ε) | 选择? |
|---------|------------------------|---------------------|-------|
| 同品类其他单品的日均价 | 正相关 (同品类供给同向变动) | 外生 (排除自身价格后, 同品类均价不受自身需求影响) | ✅ 主 IV |
| 前 7 天的批发价均值 | 正相关 (成本传导) | 可能有滞后内生性 | 备选 |
| 供应商编号 (supplier fixed effect) | 正相关 | 外生 (供给端) | 备选 (但附件 1 仅隐含有数字后缀) |

**Sargan 过度识别检验**: 若使用多个 IV → 检验 H0: "所有工具变量都是外生的"。

## 开源代码适配度

| 库/包 | 用途 | 适配度 | 说明 |
|------|------|--------|------|
| `timesfm` | 零样本时序预测 | 可直接复用 | 用户已本地部署, TimesFM 2.5 (200M) |
| `lightgbm` | 梯度提升树 | 可直接复用 | 分类特征原生支持, GPU 版本可选 |
| `pymc` | 贝叶斯层次模型 | 需实现 | ADVI 推断, 非 MCMC (速度优先) |
| `sklearn.ensemble.RandomForestRegressor` | RF Stacking | 可直接复用 | max_depth=4, n=100 |
| `scipy.optimize.minimize` | 利润优化 | 可直接复用 | SLSQP 方法处理边界约束 |
| `statsmodels.api.OLS` | DML Stage 2 回归 | 可直接复用 | |
| `econml.DML` | DML 端到端 (备选) | 需安装 | 微软 econml 包, 提供完整 DML 框架 |

## 源代码参考 (用户仓库 Chinese-Western-Pareto-Hyper)

| 参考文件 | 迁移要点 |
|---------|---------|
| step4.2_train_tabpfn.py | TabPFN 基础模型使用范式 → TimesFM 的 zeroshot + prediction interval 使用 |
| step2.5_rf_main.py | RF 主模型训练 → RF Stacking 的 meta-learner |
| step2.1_shap_interaction.py | SHAP 交互分析 → DML 与 SHAP 结合: SHAP 识别混杂因子, DML 移除 |
| step4.3+_post_analysis.py | 后处理分析 → Q2 利润优化结果的敏感性分析 |
