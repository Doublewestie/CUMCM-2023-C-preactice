# sum_1: CUMCM 2023 C题 完整题目分析与建模方案

> 2026-07-16 | 问题起点 → 方案与过程 → 关键发现 → 对比 → 下一步

## 问题起点

CUMCM 2023 C题要求基于某商场 3 年 (2020.07-2023.06) 的蔬菜销售流水数据（878,504条）、批发价格数据（55,983条）、商品信息（251款单品×6品类）和损耗率数据，完成以下四个子问题：

| 小问 | 直接目标 | 隐含目标 | 题型 |
|------|---------|---------|------|
| Q1 | 分析各品类及单品的销量分布规律与关联关系 | 为 Q2/Q3 提供品类关联先验, 识别替代品/互补品 | □评价类 + □机理分析类 |
| Q2 | 给出 7 月 1-7 日各单品的日补货量和定价策略 | 识别需求价格弹性, 建立利润最大化模型 | □预测类 + □优化类 |
| Q3 | 在 27-33 品 ≤2.5kg/品 约束下, 确定 7 月 1 日选品和补货方案 | 0-1 组合优化, 利用 Q1 关联避免同质化选品 | □优化类 (组合优化) |
| Q4 | 建议采集哪些新数据, 并说明理由 | 从建模局限性倒推数据缺口, 量化数据信息价值 | □其他 (策略建议) |

## 方案与过程

### 最终确定的创新融合方案

**核心架构**：三模型集成 + RF Stacking + SNN 自学习门控 + DML 因果弹性 + SA 选品优化

**与用户先前 MathorCup 研究的一脉相承**：

| 先前研究组件 | CUMCM C 题迁移 |
|-------------|---------------|
| SHAP 交互值分析 (step2.1_SHAP_interaction) | Q1 SHAP 交互 → 指导特征工程 |
| TabPFN 基础模型 (step4.2_train_tabpfn) | TimesFM 基础时序模型 (零样本冷启动) |
| 随机森林 (step2.5_rf_main) | RF Stacking Meta-Learner |
| WOE 评分卡 (step3.0_scorecard) | 单品可预测性评分 (0-100 分) |
| 帕累托优化 (step4.3_enumerate_pareto) | NSGA-II 多目标 (暂定, 可降为单目标 scipy) |
| 决策树规则提取 (step4.4_extract_rules) | SA 选品 → 决策树 → "IF...THEN..."规则 |
| MLP + 排列重要性 (step2.1+_SHAP) | LightGBM 特征重要性 + SHAP |

### 季节性多维多尺度设计

```
时间维度分解:
  年周期: sin/cos(12月) + 节气 one-hot + 疫情标记
  周周期: sin/cos(7天) + is_weekend + 周末衔接效应
  日周期: 节假日 + 节前/节后效应 + 调休日标记
  交叉: is_weekend × season, holiday × weekend, dow × category

  特殊日期: 25 个 (春节/国庆/劳动节/清明/端午/中秋/元旦 + 调休)
  疫情标记: 基于公开封控时间线的分段标记
```

### 数据预处理策略

| 问题 | 处理方案 |
|------|---------|
| 461 条退款 (标注"退款") | 按日-单品聚合为净销量 (正向-退货) |
| 批发价 0.01-141 元/kg | Winsorize [P1, P99] per category |
| 5 品无销售记录 (冷启动) | TimesFM 零样本预测 |
| 销量右偏分布 | Log1p 变换 |
| 批发价范围大 | Box-Cox 变换 per category |

### 特征工程金字塔 (L1-L5)

- L1 原始: date, product_code, sales, price, wholesale, loss_rate, is_discount
- L2 衍生: discount_depth, markup_rate, dayofweek, is_weekend
- L3 滞后: sales_t-1, sales_t-7, sales_t-14, price_t-1
- L4 聚合: category_daily_avg, product_rank_in_cat, rolling_7d_mean/std
- L5 交互: price×is_weekend, price×season, discount×loss_rate, lag1×price_change

### 三模型集成细节

| 模型 | 角色 | 元特征输出 | 冷启动 | 高频品 | 低频品 |
|------|------|-----------|--------|--------|--------|
| TimesFM 2.5 | 时序基础模型 | 5 维 | ⭐ 唯一方案 | ○ | ⭐ |
| LightGBM | 特征驱动 | 4 维 | ✗ | ⭐ | ○ |
| HBM (贝叶斯) | 层级知识迁移 | 4 维 | ✗ | ○ | ⭐ |

RF Stacking (max_depth=4, n_estimators=100) 将 13 维元特征 + SNN 门控得分 S_t 映射为集成预测 ŷ_i,d。

### SNN 自学习门控 (受脉冲神经网络阈值发放机制启发)

不依赖 snnTorch/bindsnet 等库, ~30 行 Python 实现:

```
偏差累积: e_t = max(0, |error| / ŷ - 0.2)  [α=0.2 容忍度]
膜电位:   S_t = 0.85·S_{t-1} + 0.15·e_t    [β=0.85 泄漏因子]
门控:     S_t 作为 RF Stacking 的元特征之一 (软门控, 无硬阈值)
学习:     τ ← τ - 0.01·∂MAE/∂τ             [有限差分, 验证集梯度下降]
```

论文表述: "受脉冲神经网络阈值发放机制启发的自适应门控算法"。

### Q3 选品优化: 模拟退火 (SA) + 禁忌搜索

目标函数包含三项:
1. 入选品总利润 (Q2 利润函数)
2. 替代品惩罚 (Q1 互信息 × 同时入选)
3. 品类多样性奖励 (香农熵正则化)

5 条 SA 链并行 × 50 次独立运行 → 选品频率统计 → 决策树规则提取

## 关键发现

1. **数据质量**: 无缺失值但有 461 条退款记录 (标注"退款"), 批发价存在极端值 (0.01 和 141 元/kg)
2. **模型对比决策**: 最终选择 RF Stacking (方案 B) 而非简单加权 (方案 A), 因为方案 B 自动学习模型贡献度, 可解释性更强
3. **SNN 门控位置**: 从硬阈值切换到软门控——S_t 作为 RF 的一维特征, 由 RF 自动学习使用策略
4. **TimesFM 必要性**: 强烈建议加入——5 个冷启动单品无法由任何训练模型预测, TimesFM 的零样本能力是唯一解
5. **交互特征借鉴**: 用户的 SHAP 交互分析经验 (step2.1) 和 WOE 评分卡 (step3.0) 直接迁移至本题

## 对比 (模型选择对比)

| 方案 | 预测模型 | 弹性 | 优化 | 选品 | 论文优势 |
|------|---------|------|------|------|---------|
| 原方案·基础 | LightGBM only | OLS | scipy 单目标 | MINLP 枚举 | 简单可解释 |
| 原方案·创新 | HBM + DML | DML | NSGA-II | SA | 方法论深度 |
| **最终方案** | TimesFM + LGBM + HBM + RF Stacking + SNN | DML | scipy 单目标 (降维) | SA + 规则提取 | 方法论三角 + 工程完备 |

## 待细化的数学推导

以下模块需要进一步将概念推导为可实现的公式:

1. **RF Stacking 元特征构造的 13 维 → 如何将三模型的不同输出维度统一到同一特征空间?**
   - 方案: 每品×每模型输出的特征是标量 (point forecast, std, etc.)，拼接后即 13 维/品/日, 无需维度对齐
   
2. **DML 工具变量的具体构造和 Hausman 检验的适用性论证**
   - IV: 同品类其他单品的日均价 (排除自身价格)
   - Hausman: H0: OLS 一致 → p<0.05 → 拒绝 → DML 必需
   
3. **SA 冷却策略的最优参数与收敛性证明**
   - T_init=1000, α=0.95, 自适应回温 (连续 50 步未改进→T=T·1.2)
   - 收敛: 马尔可夫链平稳分布理论 (Metropolis 准则 + 遍历性)
   
4. **SNN 阈值 τ 的梯度计算 (有限差分 vs 直接求导)**
   - 采用有限差分: ∂MAE/∂τ ≈ (MAE(τ+ε) - MAE(τ-ε)) / 2ε
   - 因为 τ 通过 indicator function S_t>τ 参与, 不可导

## 下一步

按 PLAN.md 的 Stage 0 → Stage 1 → Stage 2 → Stage 3 → Stage 4 顺序实施:

1. Stage 0: 代码框架 (step0_config → step0_preprocess → step0_feature_engineering → step0_snn_gate)
2. Stage 1: Q1 模型 (step1.0 ~ 1.5)
3. Stage 2: Q2 模型 (step2.0 ~ 2.6)
4. Stage 3: Q3 模型 (step3.0 ~ 3.4)
5. Stage 4: Q4 模型 + 消融 + 论文图表 (step4.0 ~ 5.1)

每个 Stage 闭环后更新 `Reference/docs/PhaseN/` 三文件和 `Reference/sums/` 方法论记录。
