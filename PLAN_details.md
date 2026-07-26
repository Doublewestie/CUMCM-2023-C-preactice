## meta
- document: PLAN_details.md
- status: approved
- version: 2.0
- last_updated: 2026-07-16 17:00
- project: CUMCM 2023 C题 蔬菜类商品自动定价与补货决策
- team: Python编程, MathorCup 国二保底
- target: 国家一等奖, 冲刺国家特等奖

# CUMCM 2023 C题 — 完整数学模型详细实施方案

---

## 目录

1. [项目概览](#1-项目概览)
2. [前置: SNN 启发的自学习门控机制](#2-前置-snn-启发的自学习门控机制)
3. [Stage 0: 代码框架与实验基础](#3-stage-0-代码框架与实验基础)
4. [Stage 1: Q1 品类分布规律与关联关系](#4-stage-1-q1-品类分布规律与关联关系)
5. [Stage 2: Q2 七天补货与定价策略](#5-stage-2-q2-七天补货与定价策略)
6. [Stage 3: Q3 有限空间选品与补货优化](#6-stage-3-q3-有限空间选品与补货优化)
7. [Stage 4: Q4 数据建议 + 消融 + 论文整合](#7-stage-4-q4-数据建议--消融--论文整合)
8. [附录 A: 全局参数表](#附录-a-全局参数表)
9. [附录 B: 特征工程金字塔](#附录-b-特征工程金字塔)
10. [附录 C: 文件命名规范](#附录-c-文件命名规范)
11. [附录 D: 全题依赖关系图](#附录-d-全题依赖关系图)

---

## 1. 项目概览

### 1.1 题目简述

某商场蔬菜品类 3 年 (2020.07 - 2023.06) 销售数据，目标构建自动定价与补货决策系统。

**数据规模**: 251 单品 × 6 品类, 878,504 条销售流水, 55,983 条批发价, 损耗率

### 1.2 小问速览

| 小问 | 核心目标 | 题型 | 输入 | 输出 |
|------|---------|------|------|------|
| Q1 | 分析品类分布规律与关联关系 | 描述性 + 机理分析 | 附件1+2 | 关联矩阵, 因果DAG, 社区划分 |
| Q2 | 7 天补货量与定价策略 | 预测 + 单目标优化 | 附件1-4 全量 | 251品×7天 (q, p, Π) |
| Q3 | 有限空间选品 (27-33品) | 组合优化 | Q1关联矩阵 + Q2利润函数 | 最优单品清单 + 选品规则 |
| Q4 | 数据采集建议 | 策略建议 | Q1-Q3 建模局限 | 优先级矩阵 P0-P3 |

### 1.3 核心架构 (三模型集成 + RF Stacking + SNN 门控 + DML 弹性 + SA 选品)

```mermaid
flowchart TD
    subgraph DATA["数据处理层"]
        RAW[附件1-4 原始数据] --> PRE["预处理: 退款聚合, Winsorize, Log/Box-Cox"]
        PRE --> FEAT["特征工程 L1-L5 (80+特征)"]
        FEAT --> GATE["SNN 自学习门控"]
    end
    subgraph Q1["Q1: 关联分析"]
        FEAT --> MI[互信息网络 + Louvain 社区检测]
        MI --> GRANGER[格兰杰因果 DAG]
    end
    subgraph Q2["Q2: 预测 + 定价"]
        FEAT --> TRIO["TimesFM | LightGBM | HBM"]
        GATE --> STACK["RF Stacking (13维元特征)"]
        TRIO --> STACK
        STACK --> DML["DML 因果弹性 η"]
        DML --> OPT["scipy 利润最大化"]
    end
    subgraph Q3["Q3: 选品"]
        MI --> PUNISH["替代品惩罚矩阵"]
        OPT --> PROFIT["单品利润函数"]
        PUNISH --> SA["模拟退火 + 禁忌搜索"]
        PROFIT --> SA
        SA --> FREQ["50次运行 → 选品频率 → 决策树规则"]
    end
    subgraph Q4["Q4: 数据建议"]
        DML --> SCM["SCM 因果 DAG"]
        STACK --> SHAPLEY["数据 Shapley 值"]
    end
```

### 1.4 分阶段实施计划

| Stage | 阶段 | 代码文件 | 是否可并行 |
|-------|------|---------|-----------|
| Stage 0 | 基础框架 | step0_config, preprocess, feature_eng, snn_gate | 按序 |
| Stage 1 | Q1 关联 | step1.0 ~ 1.5 | step1.0+1.1 可并行 |
| Stage 2 | Q2 预测定价 | step2.0 ~ 2.6 | step2.0,2.1,2.2 可并行 |
| Stage 3 | Q3 选品 | step3.0 ~ 3.4 | 全部依赖 Stage 2 |
| Stage 4 | Q4 + 论文 | step4.0 ~ 5.1 | 部分依赖 Q1-Q3 |

---

## 2. 前置: SNN 启发的自学习门控机制

> **不依赖 snnTorch/bindsnet 等库**, ~30 行 Python 实现。论文中表述为"受脉冲神经网络阈值发放机制启发设计的自适应门控算法"。

### 2.1 概念映射

| SNN 概念 | 本文设计的算法 | 实现方式 |
|----------|---------------|----------|
| 膜电位 V(t) | 异常累积得分 S(t) | $S_t = \beta \cdot S_{t-1} + (1-\beta) \cdot e_t$ |
| 发放阈值 θ | 可学习阈值 τ | $\tau \leftarrow \tau - \eta \cdot \partial MAE / \partial \tau$ (有限差分) |
| 脉冲发放 | 触发"特殊日/特殊品"标记 | $\text{flag} = 1$ if $S_t > \tau$ |
| 不应期 | 触发后冷却 | $S_t \leftarrow 0$ 重置 |
| STDP 学习 | 阈值自适应 | τ 随验证集 MAE 反馈自动调节 |

### 2.2 假设条件

| 编号 | 假设 | 合理性 |
|------|------|--------|
| SNN-1 | 连续大误差(>20%)的累积可表征"特殊日" | 正常日预测误差稳定在 <15%, 特殊日 (节假日/天气突变) 会导致系统性偏差 |
| SNN-2 | 阈值 τ 由验证集 MAE 反馈调优 | 有限差分 (ε=0.01) 近似梯度, 在低维参数空间 (τ 标量) 中有效 |
| SNN-3 | 泄漏因子 β=0.85 保证过去偏差缓慢衰减 | β 经网格搜索验证, 0.80~0.90 区间鲁棒 |

### 2.3 公式推导

**季节性自学习模块** (输入: 每日特征向量, 输出: 特殊日得分 S_t ∈ [0,1])

**Step 1: 偏差检测**

式 (SNN-1): $e_t = \max\left(0, \frac{|\hat{y}_{t-1} - y_{t-1}|}{\hat{y}_{t-1}} - \alpha\right)$

物理意义: 若前一日预测误差百分比未超过容忍度 α=20%, 则 e_t=0 (不累积)。这避免日常小幅随机波动触发误报。

**Step 2: 带泄漏的膜电位 (Leaky Integrator)**

式 (SNN-2): $S_t = \beta \cdot S_{t-1} + (1-\beta) \cdot e_t$

物理意义: 类似 SNN 的 LIF 神经元膜电位更新——历史累积以 β=0.85 衰减 (半衰期约 4.3 天), 新偏差以 (1-β)=0.15 权重加入。S_t 接近 1 表示近期持续出现大误差。

**Step 3: 软门控 (非硬阈值)**

S_t 作为 RF Stacking 元特征的第 13 维输入, 由 RF (max_depth=4, n_estimators=100) 自动学习 S_t 与基模型权重的映射关系。这避免了硬阈值 (S_t > τ ? 切换模型 : 不切换) 的脆弱性。

**Step 4: 阈值自学习 (有限差分)**

式 (SNN-3): $\tau \leftarrow \tau - \eta \cdot \frac{\text{MAE}(\tau+\varepsilon) - \text{MAE}(\tau-\varepsilon)}{2\varepsilon}$

其中 η=0.01 为学习率, ε=0.01 为差分步长。物理意义: 因 τ 通过阶跃函数 S_t>τ 间接影响预测, 不可求解析导数, 采用有限差分近似。

**特殊商品自学习模块** (输入: 每品特征向量, 输出: 特殊品得分 Z_i ∈ [0,1])

式 (SNN-4): $r_i = \text{mean}\left(|\text{sign}(\varepsilon_t) \neq \text{sign}(\varepsilon_{t-1})| \text{ for last 30 days}\right)$

高 r_i (残差频繁同向) = 模型系统性低估/高估 = 该品有特殊模式。

若 r_i > τ_product → 该品标记为"需独立建模"，从 HBM 的品类先验中脱离，使用该品自身的独立贝叶斯时序模型。

### 2.4 SNN 建模流程图

```mermaid
flowchart TD
    subgraph SEASONAL["季节性自学习 (特殊日检测)"]
        A1["输入: 每日特征 X_t"] --> A2["基准预测器: Quantile Regression (q90)"]
        A2 --> A3["偏差: e_t = max(0, |y_true - q90| / q90 - α)"]
        A3 --> A4["膜电位: S_t = β·S_{t-1} + (1-β)·e_t"]
        A4 --> A5["软门控: S_t → RF Stacking 第13维元特征"]
        A5 --> A6["RF 自动学习: S_t高 → 偏重TimesFM"]
        A5 --> A7["RF 自动学习: S_t低 → 偏重LightGBM"]
        A4 --> A8["阈值学习: τ ← τ - η·ΔMAE/Δτ (有限差分)"]
    end

    subgraph PRODUCT["特殊商品自学习 (特殊品检测)"]
        B1["输入: 每品特征 P_i"] --> B2["LGBM 30天滚动预测"]
        B2 --> B3["残差持续性: r_i = mean(resid同向 days)"]
        B3 --> B4{"r_i > τ_product?"}
        B4 -->|否| B5["正常品: HBM 品类先验生效"]
        B4 -->|是| B6["特殊品: 脱钩品类先验, 独立贝叶斯建模"]
    end
```

---

## 3. Stage 0: 代码框架与实验基础

### 3.1 数据预处理方案

#### 数据质量诊断

| 发现 | 数值 | 处理方案 |
|------|------|---------|
| 附件2 负销量 | 461条, 全部标注"退款" | 按日-单品聚合为净销量 (正向-退货) |
| 批发价极小值 | 最低 0.01 元/kg | 保留, 新增 `is_promotion_day` 标记 |
| 批发价极大值 | 最高 141 元/kg | Winsorize at P99 per category |
| 5 品无销售记录 | 冷启动 | TimesFM 零样本预测 |
| 附件2 无缺失值 | — | 无需插值, 但需按日-单品的笛卡尔积填0 |

#### 预处理流程图

```mermaid
flowchart TD
    subgraph RAW["原始数据"]
        A1[附件2: 878,503条] --> A2{销售类型=退款?}
        A2 -->|是 461条| A3[标记为退货, 负值]
        A2 -->|否 878,042条| A4[正向销售]
        A3 --> A5[按日-单品聚合:<br>净销量=Σ正向 - |Σ退货|]
        A4 --> A5
        A5 --> A6[笛卡尔积: 251品×1096天<br>无销售日填 0]
    end

    subgraph CLEAN["清洗"]
        A6 --> B1["批发价: Winsorize [P1, P99] per category"]
        B1 --> B2["销量: 检查零膨胀 (日级零销量占比)"]
        B2 --> B3["销售单价: 与批发价比对<br>计算 discount_depth = (售价-进价)/进价"]
    end

    subgraph TRANSFORM["变换"]
        B3 --> C1["销量: Log1p(x) (右偏→近正态)"]
        B1 --> C2["批发价: Box-Cox per category<br>(0.01~141 → 标准化)"]
        C1 --> C3["时间: Sin/Cos 循环编码<br>· day_of_week: sin/cos(2π·dow/7)<br>· month: sin/cos(2π·month/12)"]
        C2 --> C3
    end

    C3 --> OUT["输出: data/processed/<br>· sales_daily_clean.csv<br>· wholesale_clean.csv<br>· loss_rate_clean.csv"]
```

### 3.2 特征工程金字塔 (L1-L5)

#### 变量定义

| 层级 | 特征数 | 示例特征 | 构造方法 |
|------|--------|---------|---------|
| **L1 原始** | 8 | date, product_code, category, sales, price, wholesale, loss_rate, is_discount | 数据读取 |
| **L2 衍生** | 10 | discount_depth, markup_rate, dayofweek, is_weekend, is_holiday, days_to_holiday | 基本算术 + 日期解析 |
| **L3 滞后** | 12 | sales_t-1, sales_t-7, sales_t-14, price_t-1, price_t-7, price_change_1d, price_change_7d | shift(1,7,14) |
| **L4 聚合** | 15 | category_daily_avg, product_rank_in_cat, rolling_7d_mean/std, rolling_30d_mean, cv_30d | groupby + rolling |
| **L5 交互** | 10 | price×is_weekend, price×season_sin, discount×loss_rate, lag1×price_change, dow×category | 两列直接乘 / 标准化后乘 |

#### 关键交互特征

| 交互对 | 构造方式 | 含义 | 预期符号 |
|--------|---------|------|----------|
| `price × is_weekend` | `price * is_weekend` | 周末价格敏感度不同 | 负 |
| `price × season_sin` | `price * sin(2π·month/12)` | 季节性价格弹性差异 | 待学习 |
| `discount_depth × loss_rate` | 标准化后乘积 | 高损耗品打折力度应更大 | 正 |
| `lag1_sales × price_change` | `sales_t-1 * (price_t - price_t-1)` | 前日销量下的价格反应 | 负 |
| `rolling_volatility × markup_rate` | 标准化后乘积 | 波动性高时加成应保守 | 负 |

### 3.3 Stage 0 任务清单

| # | 子任务 | 文件 | 优先级 | 完成定义 |
|---|--------|------|--------|----------|
| 0.1 | 全局配置 | `step0_config.py` | P0 | 所有文件可 import 统一 config |
| 0.2 | 数据预处理 | `step0_preprocess.py` | P0 | 输出 data/processed/*.csv |
| 0.3 | 特征工程 | `step0_feature_engineering.py` | P0 | 输出 train/val/test 特征矩阵 |
| 0.4 | SNN 门控 | `step0_snn_gate.py` | P1 | 独立可运行, 输出 S_t 得分 |

---

## 4. Stage 1: Q1 品类分布规律与关联关系

### 4.1 假设条件

| 编号 | 假设 | 合理性 |
|------|------|--------|
| H1.1 | 同一扫描时间的交易属于同一顾客 (购物篮假设) | 附件2有毫秒级扫码时间戳, 30秒窗口内同品类交易可归为一次购物 |
| H1.2 | 品类间关联关系在 3 年内稳定 | 3 年覆盖完整经济周期+疫情全周期 |
| H1.3 | 互信息捕捉的非线性关联能表征真实替代/互补关系 | 蔬菜消费的非线性因素 (品质、折扣) 使线性相关不足以描述 |
| H1.4 | 格兰杰因果检验的滞后效应在日级有效 | 补货周期为日级, 品类间影响在 1-3 天内体现 |
| H1.5 | 损耗率差异不显著影响关联方向 | 损耗率影响补货量, 不影响品类间替代关系 |

### 4.2 变量定义

| 变量 | 类型 | 含义 | 取值/约束 | 单位 |
|------|------|------|-----------|------|
| **中间变量** | | | | |
| $S_k^{(ABC)}$ | 离散 | 单品 k 的 ABC 等级 | $\in\{\text{A}, \text{B}, \text{C}\}$ | — |
| $I(X;Y)$ | 连续 | 品类 X 与 Y 的互信息 | $I \ge 0$ | bit |
| $\text{NMI}(X;Y)$ | 连续 | 归一化互信息 (对称不确定性) | $\in[0, 1]$ | — |
| $Q$ | 连续 | Louvain 社区模块度 | $\in[-0.5, 1]$ | — |
| $R_{ij}^{(t)}$ | 连续 | 品类 i,j 在第 t 月 Spearman 相关 | $\in[-1, 1]$ | — |
| $F_{i \to j}$ | 连续 | 格兰杰 F 统计量 | $F \ge 0$ | — |
| $p_{i \to j}$ | 连续 | 格兰杰因果 p 值 | $\in[0, 1]$ | — |
| $\Phi_{ij}$ | 连续 | SHAP 交互值 | $\Phi_{ij} \in \mathbb{R}$ | — |
| **输出变量** | | | | |
| $G = (V, E, W)$ | 图结构 | 品类关联网络: V=6品类, E=NMI>阈值, W=NMI值 | — | — |
| $\text{DAG}$ | 有向图 | 格兰杰因果方向图: 边 (A→B) 表示 A 的过去影响 B 的当前 | — | — |

### 4.3 核心公式推导

**公式 1: 帕累托累计占比**

式 (1-1): $P_k = \frac{\sum_{j=1}^{k} s_j}{\sum_{i=1}^{N} s_i}$

判别规则: $P_k \le 0.70 \implies \text{A 类}$, $0.70 < P_k \le 0.95 \implies \text{B 类}$, $P_k > 0.95 \implies \text{C 类}$

物理意义: 识别贡献主要利润的少数核心单品, 为 Q2 预测资源分配和 Q3 选品提供优先级依据。

**公式 2: 互信息**

式 (1-2): $I(X; Y) = \sum_{x \in X} \sum_{y \in Y} P(x, y) \cdot \log_2\frac{P(x, y)}{P(x) \cdot P(y)}$

物理意义: $I(X;Y)$ 衡量知道 X 的销量分布后对 Y 不确定性减少的信息量 (单位: bit)。

**归一化**: $\text{NMI}(X;Y) = \frac{2 \cdot I(X;Y)}{H(X) + H(Y)}$，其中 $H(X) = -\sum_x P(x) \log_2 P(x)$

显著性: 置换检验 1000 次, 保留 p < 0.05 的边。

**公式 3: Louvain 模块度**

式 (1-3): $Q = \frac{1}{2m} \sum_{ij} \left[ A_{ij} - \frac{k_i \cdot k_j}{2m} \right] \cdot \delta(c_i, c_j)$

其中 $A_{ij} = \text{NMI}(i,j)$, $k_i = \sum_j A_{ij}$, $m = \frac{1}{2}\sum_{ij} A_{ij}$

**验证节点**: 若 Louvain 社区数 ≈ 6, 则品类结构合理; 若 ≠ 6, 则发现跨品类强关联 → 对 Q3 选品有指导。

**公式 4: 动态 Spearman 相关**

式 (1-4): $R_{ij}^{(t)} = 1 - \frac{6 \sum_{d} d_d^2}{n_t (n_t^2 - 1)}$

按月分段 (36 个月), 绘制 6×6×36 动态热力图。

**公式 5: 格兰杰因果 F 检验**

式 (1-5): $F = \frac{(RSS_R - RSS_U) / p}{RSS_U / (T - 2p)}$

前提: ADF 平稳性检验 (若不平稳则一阶差分)

物理意义: 若加入品类 i 的历史值显著改善对品类 j 的预测精度 (RSS 下降), 则 i 的过去影响了 j 的当前。

### 4.4 建模流程图

```mermaid
flowchart TD
    subgraph VARS["输入"]
        V1["附件1: 251品×6品类"]
        V2["附件2: 878,504条销售"]
    end

    subgraph STEP1
        S1["Step 1: ABC 帕累托"] -->|"P_k ≤ 0.70"| A类
        S1 -->|"0.70 < P_k ≤ 0.95"| B类
        S1 -->|"P_k > 0.95"| C类
    end

    subgraph STEP2
        S2["Step 2: 互信息网络"] --> S2A["离散化: 3分位数→{低,中,高}"]
        S2A --> S2B["I(X;Y) = ΣΣ P·log₂(P/Px·Py)"]
        S2B --> S2C["NMI = 2I/(Hx+Hy)"]
        S2C -->|"置换检验 p<0.05"| S2D["保留边 → G=(V,E,W)"]
    end

    subgraph STEP3
        S3["Step 3: Louvain 社区"] -->|"max Q"| S3A{"社区=6品类?"}
        S3A -->|"是"| S3B[品类结构合理]
        S3A -->|"否"| S3C[跨品类集群发现]
    end

    subgraph STEP4
        S4["Step 4: 动态相关 (36月)"] --> S4A[6×6×36 热力图]
    end

    subgraph STEP5
        S5["Step 5: 格兰杰因果"] --> S5A["ADF → VAR(p) → F 检验"]
        S5A --> S5B["p<0.05 → DAG 有向边"]
    end

    subgraph STEP6
        S6["Step 6: SHAP 交互"] --> S6A["Top-10 交互特征对"]
    end
```

### 4.5 Q1 任务清单

| # | 子任务 | 文件 | 依赖 |
|---|--------|------|------|
| 1.0 | ABC + Apriori 基线 | `step1.0_baseline.py` | Stage 0 |
| 1.1 | 互信息网络 + Louvain | `step1.1_mutual_info_network.py` | Stage 0 |
| 1.2 | 动态相关性 | `step1.2_dynamic_correlation.py` | 1.1 |
| 1.3 | 格兰杰因果 | `step1.3_granger_causality.py` | 1.0 |
| 1.4 | SHAP 交互分析 | `step1.4_shap_interaction.py` | Stage 0 |
| 1.5 | 可视化汇总 | `step1.5_visualize_all.py` | 1.0-1.4 |

---

## 5. Stage 2: Q2 七天补货与定价策略

### 5.1 假设条件

| 编号 | 假设 | 合理性 |
|------|------|--------|
| H2.1 | 成本加成定价: $p_i = c_i(1 + m_i)$ | 题目明确说明 |
| H2.2 | 日销量服从对数正态: $\log(y_t) \sim \mathcal{N}(\mu_t, \sigma^2)$ | 销量正值右偏, 经验分布验证 |
| H2.3 | 需求价格弹性在品类内近似恒定, 单品间可不同 | 短期 (7天) 内偏好结构不变 |
| H2.4 | 进货发生在凌晨 3:00-4:00, 批发价使用前一日数据 | 题目给出时间约束 |
| H2.5 | 损耗率 δ_i 在预测期内不变 | 附件4标注"近期损耗率" |
| H2.6 | 次日未售出商品以 0 残值报废 | 题目明确 |

### 5.2 变量定义

| 变量 | 类型 | 含义 | 取值/约束 | 单位 |
|------|------|------|-----------|------|
| **决策变量** | | | | |
| $q_{i,d}$ | 连续 | 单品 i 在第 d 日补货量 | $q_{i,d} \ge 0$ | 千克 |
| $p_{i,d}$ | 连续 | 单品 i 在第 d 日售价 | $p_{i,d} \in [c_{i,d} \cdot 1.05, c_{i,d} \cdot 2.0]$ | 元/千克 |
| $m_{i,d}$ | 连续 | 加成率 | $m_{i,d} \in [0.05, 1.0]$ | — |
| **中间变量** | | | | |
| $\hat{y}_{i,d}^{(T)}$ | 连续 | TimesFM 预测 | $\hat{y}^{(T)} \ge 0$ | 千克 |
| $\hat{y}_{i,d}^{(L)}$ | 连续 | LightGBM 预测 | $\hat{y}^{(L)} \ge 0$ | 千克 |
| $\hat{y}_{i,d}^{(H)}$ | 连续 | HBM 后验均值 | $\hat{y}^{(H)} \ge 0$ | 千克 |
| $\hat{y}_{i,d}$ | 连续 | RF Stacking 集成预测 | $\hat{y} \ge 0$ | 千克 |
| $S_d$ | 连续 | SNN 特殊日得分 | $S_d \in [0,1]$ | — |
| $\eta_i$ | 连续 | 需求价格弹性 (DML 估计) | $\eta_i \in (-\infty, 0)$ | — |
| $c_{i,d}$ | 连续 | 批发价 | $c_{i,d} > 0$ | 元/千克 |
| $\delta_i$ | 连续 | 损耗率 | $\delta_i \in [0, 0.3]$ | % |
| $\sigma_{i,d}^{(H)}$ | 连续 | HBM 后验标准差 | $\sigma^{(H)} \ge 0$ | 千克 |
| $w_{i}^{(m)}$ | 连续 | 模型 m 对单品 i 的 RF 贡献度 | $w^{(m)} \in [0,1]$ | — |
| **目标变量** | | | | |
| $\Pi_d$ | 连续 | 第 d 日总利润 | $\Pi_d$ 由目标函数定义 | 元 |
| $\Pi_{total}$ | 连续 | 7 日总利润 | $\Pi_{total} = \sum_{d=1}^{7} \sum_i \Pi_{i,d}$ | 元 |

### 5.3 核心公式推导

#### 5.3.1 三模型预测层

**TimesFM 2.5 (Google 时序基础模型, 200M 参数)**

式 (2-1): $[\hat{y}_T, Q] = \text{TimesFM.forecast}(\text{horizon}=7, \text{inputs}=[h_i])$

元特征提取 (4 维): $\hat{y}_T$, $q_{90} - q_{10}$ (区间宽度), $\text{sign}(\Delta)$ (趋势方向), $\sigma_{\text{res}}$ (历史残差 std)

物理意义: TimesFM 作为零样本预测器, 不需要单品级训练。q90-q10 宽度作为预测不确定性的度量。

**LightGBM (特征驱动, 80+ 特征)**

式 (2-2): $\hat{y}_L = \text{LGBM}(X_{i,d})$

元特征 (4 维): $\hat{y}_L$, $\sigma_{\text{trees}}$ (前 20 棵树预测标准差 = 置信度), $H_{\text{leaf}}$ (叶子多样性), $f_{\text{top}}$ (主特征集中度)

**贝叶斯层次模型 (HBM)**

三层结构:

式 (2-3a): $\log y_t \sim \mathcal{N}(\mu_{\text{product}}, \sigma_{\text{day}}^2)$ [观测层]

式 (2-3b): $\mu_{\text{product}} \sim \mathcal{N}(\mu_{\text{category}}, \sigma_{\text{product}}^2)$ [单品层 → 品类先验]

式 (2-3c): $\mu_{\text{category}} \sim \mathcal{N}(0, 10)$ [品类先验层] (弱信息先验)

元特征 (4 维): $\hat{\mu}_{\text{product}}$ (后验均值), $\hat{\sigma}_{\text{product}}$ (后验标准差), $1-\lambda$ (知识自主度), $\hat{R}$ (收敛诊断)

物理意义: 部分池化 (partial pooling)。冷门品 n 小 → $\lambda$ 大 → 更多借用品类先验 → 方差小偏倚大; 热门品 n 大 → $\lambda$ 小 → 更依赖自身数据。

#### 5.3.2 RF Stacking 元学习器

式 (2-4): $\hat{y}_{i,d} = \frac{1}{100} \sum_{b=1}^{100} \text{Tree}_b(X_{\text{meta}, i,d})$

元特征矩阵 (13 维):

```
X_meta = [ŷ_T, q90-q10, trend_T, σ_res_T,      ← TimesFM (4D)
          ŷ_L, σ_trees_L, H_leaf_L, f_top_L,   ← LightGBM (4D)
          μ̂_H, σ̂_H, 1-λ_H, R̂_H,                ← HBM (4D)
          S_d]                                   ← SNN (1D)
```

RF 超参: max_depth=4, n_estimators=100, min_samples_leaf=20

物理意义: RF 自动完成"软门控"——通过特征重要性学习每品每天应更信任哪个基模型。max_depth=4 保证可解释性。

#### 5.3.3 DML 因果需求弹性

**Step 1: 去偏 (Partialling Out, LightGBM × 5-fold cross-fitting)**

式 (2-5a): $\tilde{Y} = \log(\text{sales}) - \hat{E}[\log(\text{sales}) | \text{controls}]$

式 (2-5b): $\tilde{D} = \log(\text{price}) - \hat{E}[\log(\text{price}) | \text{controls}]$

controls: 星期编码, 月份编码, 品类编码, 节假日, 周末, 时间趋势 t

**工具变量 (IV)**: 同品类其他单品的日均价 $\bar{p}_{-i,d}$ (排除自身价格波动)

**Hausman 检验**: $H_0$: OLS 一致 → 若 p < 0.05 → 拒绝 → DML 必需 (OLS 有内生性偏倚)

**Step 2: 因果效应**

式 (2-5c): $\eta_i = \arg\min_{\eta} \sum_{d} (\tilde{Y}_{i,d} - \eta \cdot \tilde{D}_{i,d})^2$

物理意义: 在对数-对数下, η 直接等于需求价格弹性。$|\eta|>1$ = 弹性需求 (涨价→总收入↓); $0<|\eta|<1$ = 非弹性 (涨价→总收入↑)。

#### 5.3.4 利润最大化优化

**需求函数 (弹性扩展)**

式 (2-6): $\hat{y}_{i,d}(p) = \hat{y}_{0,i,d} \cdot \left(\frac{p_{i,d}}{\bar{p}_{i,d}}\right)^{\eta_i}$

物理意义: 涨价 10%, 销量下降约 $10 \cdot \eta_i$%。

**日利润**

式 (2-7): $\Pi_{i,d} = p_{i,d} \cdot \min(q_{i,d}, \hat{y}_{i,d}) - c_{i,d} \cdot q_{i,d} - c_{i,d} \cdot q_{i,d} \cdot \delta_i$

| 项 | 公式 | 物理意义 |
|----|------|---------|
| 销售收入 | $p \cdot \min(q, \hat{y})$ | 售价 × 实际售出量 |
| 进货成本 | $-c \cdot q$ | 所有进来的货都要付进价 |
| 损耗成本 | $-c \cdot q \cdot \delta$ | 进来的货中 δ 比例会烂掉 |

**约束**

式 (2-8): $q_{i,d} \ge 0$, $p_{i,d} \ge c_{i,d} \cdot 1.05$, $p_{i,d} \le c_{i,d} \cdot 2.0$

**7 日总目标**

式 (2-9): $\max \Pi_{total} = \sum_{i=1}^{251} \sum_{d=1}^{7} \Pi_{i,d}(q_{i,d}, p_{i,d})$

**求解器**: `scipy.optimize.minimize` (SLSQP), 决策变量 3514 维

### 5.4 建模流程图

```mermaid
flowchart TD
    subgraph LAYER1["Layer 1: 三模型并行预测"]
        M1["TimesFM 2.5<br>(零样本)"] -->|"4D"| META
        M2["LightGBM<br>(特征驱动)"] -->|"4D"| META
        M3["HBM 贝叶斯<br>(层级知识迁移)"] -->|"4D"| META
        GATE["SNN 门控 S_d"] -->|"1D"| META
    end

    subgraph LAYER2["Layer 2: RF Stacking"]
        META["元特征 X_meta (13D)"] --> RF["RF(100树, depth=4)"]
        RF --> YHAT["集成预测 ŷ_i,d"]
        RF --> IMP["特征重要性 → 模型贡献度 w^(m)_i"]
    end

    subgraph LAYER3["Layer 3: DML 因果弹性"]
        YHAT --> DML1["Stage1: LGBM 去偏<br>Ỹ, D̃"]
        DML1 -->|"IV: 同品类均价"| DML2["Stage2: OLS<br>η = argmin Σ(Ỹ-η·D̃)²"]
        DML2 --> ETA["η_i ∈ (-∞,0)"]
    end

    subgraph LAYER4["Layer 4: 优化求解"]
        ETA --> OPT["max Σ p·min(q,ŷ₀·(p/p̄)^η) - c·q(1+δ)"]
        YHAT --> OPT
        OPT --> SOLVE["scipy.optimize.minimize(SLSQP)"]
    end

    SOLVE --> OUT["Q2 输出:<br>251品×7天 (q, p, Π)<br>+ η 弹性表<br>+ w 贡献度"]
```

### 5.5 Q2 任务清单

| # | 子任务 | 文件 | 依赖 |
|---|--------|------|------|
| 2.0 | TimesFM 预测 | `step2.0_timesfm_forecast.py` | Stage 0 |
| 2.1 | LightGBM 预测 | `step2.1_lightgbm_forecast.py` | Stage 0 |
| 2.2 | HBM 预测 | `step2.2_hbm_forecast.py` | Stage 0 |
| 2.3 | RF Stacking + SNN | `step2.3_rf_stacking.py` | 2.0+2.1+2.2+0.4 |
| 2.4 | DML 弹性 | `step2.4_dml_elasticity.py` | 2.3 |
| 2.5 | 利润优化 | `step2.5_optimization.py` | 2.3+2.4 |
| 2.6 | 消融实验 | `step2.6_ablation.py` | 2.0-2.5 |

---

## 6. Stage 3: Q3 有限空间选品与补货优化

### 6.1 假设条件

| 编号 | 假设 | 合理性 |
|------|------|--------|
| H3.1 | 陈列面积以"品类数"和"≥2.5kg/品"等价约束 | 题目明确, 无需精确面积参数 |
| H3.2 | 6/24-30 可售品种在 7/1 仍然可供 | 题目要求基于此清单 |
| H3.3 | 高度替代品同时入选降低总利润 (惩罚假设) | Q1 互信息实证: 替代品共选 → 内部竞争 → 利润稀释 |
| H3.4 | 品类分布均匀有利于利润稳健性 | Q1 社区检测启示: 多样化降低单一品类价格波动风险 |
| H3.5 | 各品补货量精确到 0.1kg | 蔬菜批发最小交易单位 |

### 6.2 变量定义

| 变量 | 类型 | 含义 | 取值/约束 | 单位 |
|------|------|------|-----------|------|
| **决策变量** | | | | |
| $x_i$ | 二元 | 单品 i 是否入选 | $\in \{0, 1\}$ | — |
| $q_i$ | 连续 | 单品 i 补货量 (7 月 1 日) | $q_i \ge 2.5 \cdot x_i$ | 千克 |
| $p_i$ | 连续 | 单品 i 售价 (7 月 1 日) | $p_i \ge c_i \cdot 1.05$ | 元/千克 |
| **中间变量** | | | | |
| $\Pi_i(q_i, p_i)$ | 连续 | 单品 i 单日利润 (Q2 输出) | — | 元 |
| $M_{ij}$ | 连续 | 单品 i,j 归一化互信息 (Q1 输出) | $M_{ij} \in [0,1]$ | — |
| $P_{ij}$ | 连续 | 替代品惩罚矩阵 | $P_{ij} = \lambda \cdot M_{ij} \cdot \mathbf{1}[M_{ij} > \theta]$ | 元 |
| **目标变量** | | | | |
| $\Pi_{\text{selected}}$ | 连续 | 选定组合日总利润 | — | 元 |
| $\text{Div}(x)$ | 连续 | 品类多样性 (香农熵) | $\in [0, \log 6]$ | — |

### 6.3 核心公式推导

**Step 1: 目标函数**

式 (3-1): $\max_{x,q,p} J = \sum_i \Pi_i(q_i, p_i) \cdot x_i - \lambda \sum_{i \neq j} M_{ij} \cdot x_i \cdot x_j + \gamma \cdot \text{Div}(x)$

| 项 | 物理意义 |
|----|---------|
| $\sum \Pi_i \cdot x_i$ | 入选品的总利润 (直接复用 Q2 利润函数) |
| $-\lambda \sum M_{ij} \cdot x_i x_j$ | 替代品惩罚——强互信息两品共选 → 扣减 λ·M_ij |
| $+\gamma \cdot \text{Div}(x)$ | 品类多样性奖励——分布越均匀, 奖励越大 |

**Step 2: 多样性指数**

式 (3-2): $\text{Div}(x) = -\sum_{k=1}^{6} f_k \cdot \log(f_k + \varepsilon)$, $f_k = \frac{\sum_{i \in k} x_i}{\sum_j x_j}$

物理意义: 香农熵。Div 最大 (≈ 1.79) = 6 品类各入选相等数量; Div 最小 (≈ 0) = 全来自同一品类。

**Step 3: 约束**

式 (3-3): $27 \le \sum_i x_i \le 33$, $q_i \ge 2.5 \cdot x_i$, $x_i \in \{0,1\}$

**Step 4: 模拟退火**

(a) 初始化: 随机选 30 品

(b) 邻域操作: `swap_1` (替换 1 品), `swap_2` (替换 2 品), `nudge` (微调 q ± 0.5)

(c) 能量函数: $E = -J$ (利润越高能量越低)

(d) Metropolis 准则:

式 (3-4): $P_{\text{accept}} = \begin{cases} 1 & \Delta E \le 0 \\ \exp(-\Delta E / T) & \Delta E > 0 \end{cases}$

物理意义: $\Delta E \le 0$ (新解更好) → 直接接受; $\Delta E > 0$ → 以概率 $\exp(-\Delta E/T)$ 接受差解。T 高时易接受差解 (全局探索); T 低时几乎只接受好解 (局部精细搜索)。

(e) 冷却: $T_{k+1} = 0.95 \cdot T_k$, $T_0 = 1000$

(f) 自适应回温: 连续 50 步未改进 → $T \leftarrow 1.2 \cdot T$

(g) 收敛: $T < 0.01$ 或 5000 步

**Step 5: 决策树规则提取** (借鉴用户仓库 step4.4)

从 50 次独立 SA 运行收集: 特征 (品类/损耗/弹性/日均销量/ABC) → 标签 (是否高频入选) → 决策树 (max_depth=5) → IF...THEN... 规则

### 6.4 建模流程图

```mermaid
flowchart TD
    subgraph INPUT["输入"]
        I1["Q1: M_ij (互信息)"] --> PUN["P_ij = λ·M_ij·𝟙(M_ij>θ)"]
        I2["Q2: Π_i (利润函数)"] --> PROF
        I3["约束: 27-33品 | ≥2.5kg"] --> CONS
        I4["6/24-30 可售清单"] --> FEAS
    end

    subgraph SA["模拟退火"]
        OBJ["max J = ΣΠ_i·x_i - ΣP_ij·x_i·x_j + γ·Div(x)"] --> INIT["T=1000, 随机30品"]
        INIT --> NB["邻域: swap1/swap2/nudge_q"]
        NB --> E["ΔE = E_new - E_old"]
        E --> MET{"exp(-ΔE/T) > U(0,1)?"}
        MET -->|接受| ACC[更新解]
        MET -->|拒绝| REJ[保留]
        ACC --> COOL["T = 0.95·T"]
        REJ --> COOL
        COOL -->|"50步未改进→回温"| INIT
        COOL -->|"T<0.01?"| DONE[收敛]
    end

    DONE --> P5["5链×10次=50次运行"]
    P5 --> FREQ["选品频率统计"]
    FREQ --> DT["决策树: IF 品类=花叶 AND 损耗<10% THEN 入选"]
```

### 6.5 Q3 任务清单

| # | 子任务 | 文件 | 依赖 |
|---|--------|------|------|
| 3.0 | MINLP 基线 | `step3.0_baseline_minlp.py` | Q1+Q2 |
| 3.1 | SA + 禁忌搜索 | `step3.1_sa_search.py` | 3.0 |
| 3.2 | 50 次运行 + 频率 | `step3.2_parallel_runs.py` | 3.1 |
| 3.3 | 决策树规则 | `step3.3_rule_extraction.py` | 3.2 |
| 3.4 | 敏感度分析 | `step3.4_verify.py` | 3.1 |

---

## 7. Stage 4: Q4 数据建议 + 消融 + 论文整合

### 7.1 Q4 假设条件

| 编号 | 假设 | 合理性 |
|------|------|--------|
| H4.1 | 商场有能力采集建议的数据类型 | 超市信息化系统 + IoT + 摄像头 |
| H4.2 | 数据采集成本与预期增益正相关 | 高成本数据需充分增益论证 |
| H4.3 | Shapley 值 MC 近似收敛 | M=2000 次随机抽样, Ghorbani & Zou (ICML 2019) 理论保证 |
| H4.4 | SCM 因果 DAG 结构基于领域知识 | 超市运营/供应链/消费者行为理论支持 |

### 7.2 Q4 变量定义

| 变量 | 类型 | 含义 | 取值 |
|------|------|------|------|
| $\phi_f$ | 连续 | 特征 f 的 Shapley 值 (边际信息价值) | $\phi_f \ge 0$ |
| $\text{Cost}_f$ | 离散 | 采集成本等级 | $\in\{1,2,3\}$ |
| $\text{Priority}_f$ | 连续 | 综合优先级 = $\phi_f / \text{Cost}_f$ | 越大越优先 |

### 7.3 Q4 公式推导

**数据 Shapley 值 (MC 近似)**

式 (4-1): $\phi_d \approx \frac{1}{M} \sum_{m=1}^{M} [\text{MAE}(S_m \cup \{d\}) - \text{MAE}(S_m)]$

物理意义: 度量了"在任意已有数据的子集基础上, 加入数据 d 能额外减少多少预测误差"。

### 7.4 消融分析计划

| 实验 | 移除组件 | 替代方案 | 预期影响 | 指标 |
|------|---------|---------|---------|------|
| A1 | TimesFM | 仅 LGBM+HBM | 冷启动品 MAE ↑ | MAE per tier |
| A2 | HBM | 仅 TimesFM+LGBM | 小品类方差 ↑ | MAE per category |
| A3 | LightGBM | 仅 TimesFM+HBM | 高频品退化 | MAE top-20 |
| A4 | SNN 门控 | 固定权重 1:1:1 | 节假日 MAPE ↑ | MAPE holidays |
| A5 | DML → OLS | OLS 弹性 | η 偏倚 (若 Hausman p<0.05) | η_OLS vs η_DML |
| A6 | 交互特征 | 仅 L1-L3 | LGBM MAE ↑ | MAE |
| A7 | 互信息惩罚 | γ=0 (仅利润) | 选品同质化 | Div(x) |

### 7.5 Stage 4 任务清单

| # | 子任务 | 文件 | 依赖 |
|---|--------|------|------|
| 4.0 | SCM 因果 DAG | `step4.0_scm_analysis.py` | Q2 DML |
| 4.1 | 数据 Shapley | `step4.1_shapley_data.py` | Q2 预测模型 |
| 4.2 | 天气验证 | `step4.2_weather_validation.py` | 4.1 |
| 5.0 | 跨题消融 | `step5.0_cross_ablation.py` | Q1-Q3 全部 |
| 5.1 | 论文图表 | `step5.1_paper_figures.py` | 全部 |

---

## 附录 A: 全局参数表

| 参数 | 值 | 说明 | 可调? |
|------|-----|------|-------|
| TimesFM context | 1024 | 历史上下文窗口 | 否 |
| TimesFM horizon | 7 | 预测周期 | 否 |
| RF max_depth | 4 | 防过拟合, 保可解释 | 是 |
| RF n_estimators | 100 | 集成树数 | 否 |
| RF min_samples_leaf | 20 | 最小叶节点样本 | 是 |
| SNN β (leak) | 0.85 | 膜电位衰减 | 是 (0.80~0.90 鲁棒) |
| SNN α (tolerance) | 0.20 | 误差容忍度 | 是 |
| SNN η (lr) | 0.01 | 阈值学习率 | 是 |
| SNN ε | 0.01 | 有限差分步长 | 否 |
| DML K-fold | 5 | Cross-fitting | 否 |
| DML α | 0.05 | 显著性水平 | 否 |
| SA T_0 | 1000 | 初始温度 | 否 |
| SA α | 0.95 | 冷却速率 | 是 |
| SA adaptive | 50 | 未改进 → 回温步数 | 是 |
| SA chains | 5 | 并行链 | 否 |
| SA runs | 50 | 独立运行次数 | 否 |
| λ (penalty) | 0.1 | 替代品惩罚权重 | 是 |
| θ (MI threshold) | 0.7 | 强替代判定 | 是 |
| γ (diversity) | 0.05 | 多样性权重 | 是 |
| M (Shapley MC) | 2000 | 蒙特卡洛样本 | 否 |
| random_seed | 42 | numpy, torch, sklearn | 否 |

## 附录 B: 特征工程金字塔

### 完整特征清单 (L1-L5)

| 层级 | 特征名 | 类型 | 构造方法 |
|------|--------|------|---------| 
| L1 | date | datetime | pd.to_datetime |
| L1 | product_code | int | 附件1 |
| L1 | category_code | int | 附件1 分类编码 |
| L1 | category_name | string | 附件1 分类名称 |
| L1 | sales_qty_kg | float | 附件2 (日聚合后) |
| L1 | unit_price | float | 附件2 |
| L1 | wholesale_price | float | 附件3 (前向填充) |
| L1 | loss_rate | float | 附件4 |
| L1 | is_discount | bool | 附件2 是否打折 |
| L2 | discount_depth | float | (售价-进价)/进价 (打折深度) |
| L2 | markup_rate | float | 售价/进价 - 1 (加成率) |
| L2 | day_of_week | int | dt.dayofweek (0=Mon) |
| L2 | is_weekend | bool | dayofweek >= 5 |
| L2 | is_holiday | bool | chinese_calendar 判定 |
| L2 | days_to_holiday | int | 距下一节假日的天数 |
| L2 | is_pre_holiday | bool | days_to_holiday ∈ {0,1,2} |
| L2 | is_lockdown | bool | 疫情封控标记 |
| L2 | season | int | 1,2,3,4 季度 |
| L3 | sales_lag_1 | float | shift(1) |
| L3 | sales_lag_7 | float | shift(7) |
| L3 | sales_lag_14 | float | shift(14) |
| L3 | price_lag_1 | float | shift(1) |
| L3 | price_lag_7 | float | shift(7) |
| L3 | price_change_1d | float | price - price_lag_1 |
| L3 | price_change_7d | float | price - price_lag_7 |
| L4 | rolling_7d_mean | float | rolling(7).mean() |
| L4 | rolling_7d_std | float | rolling(7).std() |
| L4 | rolling_30d_mean | float | rolling(30).mean() |
| L4 | cv_30d | float | rolling_30d_std / rolling_30d_mean |
| L4 | category_daily_avg | float | 同品类当日均价 |
| L4 | category_daily_total | float | 同品类当日总销量 |
| L4 | product_rank_in_cat | int | 在品类内的销量排名 |
| L4 | product_share_in_cat | float | 单品占品类销量% |
| L4 | week_over_week_change | float | (这周-上周)/上周 |
| L5 | price × is_weekend | float | 直接乘 |
| L5 | price × season_sin | float | price × sin(2π·month/12) |
| L5 | discount_depth × loss_rate | float | 标准化后乘积 |
| L5 | lag1_sales × price_change | float | sales_t-1 × (p_t - p_{t-1}) |
| L5 | rolling_volatility × markup_rate | float | cv_7d × markup_rate |
| L5 | is_weekend × holiday | bool | AND 操作 |
| L5 | dow × category_code | int | day_of_week × 100 + category |

### 标准化/归一化

| 操作 | 适用 | 方法 |
|------|------|------|
| Log1p | 日销量 (右偏) | `np.log1p(x)` |
| Box-Cox | 批发价 (0.01~141) | Per category, λ by MLE |
| Sin/Cos | dow, month | `sin/cos(2π·x/P)` |
| StandardScaler | LGBM 线性部分 (可选) | `(x-μ)/σ` |
| RobustScaler | 有极端值的批发价 | `(x-median)/IQR` |
| L2 正则化 | DML Stage 1 | λ=0.01 |

## 附录 C: 文件命名规范

遵循 math_name 规范:

```
step{N}.{M}{suffix}_{description}.py

N = 题号 (0=共享, 1-4 对应 Q1-Q4, 5=跨题)
M = 子模块 (0=基线, 1-N=子模块, 5=汇总)
suffix = 迭代 (+=增强, ++=二次增强)
```

完整文件清单:

```
Code/
├── step0_config.py                  # 全局参数与路径
├── step0_preprocess.py              # 数据预处理
├── step0_feature_engineering.py     # 特征工程 L1-L5
├── step0_snn_gate.py                # SNN 自学习门控
├── step1.0_baseline.py              # Q1: ABC + Apriori
├── step1.1_mutual_info_network.py   # Q1: 互信息 + Louvain
├── step1.2_dynamic_correlation.py   # Q1: 动态相关
├── step1.3_granger_causality.py     # Q1: 格兰杰因果
├── step1.4_shap_interaction.py      # Q1: SHAP 交互
├── step1.5_visualize_all.py         # Q1: 可视化汇总
├── step2.0_timesfm_forecast.py      # Q2: TimesFM
├── step2.1_lightgbm_forecast.py     # Q2: LightGBM
├── step2.2_hbm_forecast.py          # Q2: HBM
├── step2.3_rf_stacking.py           # Q2: RF Stacking
├── step2.4_dml_elasticity.py        # Q2: DML 弹性
├── step2.5_optimization.py          # Q2: 利润优化
├── step2.6_ablation.py              # Q2: 消融实验
├── step3.0_baseline_minlp.py        # Q3: MINLP 基线
├── step3.1_sa_search.py             # Q3: SA 搜索
├── step3.2_parallel_runs.py         # Q3: 并行 + 频率
├── step3.3_rule_extraction.py       # Q3: 规则提取
├── step3.4_verify.py                # Q3: 敏感度
├── step4.0_scm_analysis.py          # Q4: SCM DAG
├── step4.1_shapley_data.py          # Q4: Shapley
├── step4.2_weather_validation.py    # Q4: 天气验证
├── step5.0_cross_ablation.py        # 跨题消融
└── step5.1_paper_figures.py         # 论文图表
```

## 附录 D: 全题依赖关系图

```mermaid
flowchart TD
    S0C["step0_config"] --> S0P["step0_preprocess"]
    S0P --> S0F["step0_feature_engineering"]
    S0P --> S0G["step0_snn_gate"]

    S0F --> S1.0["step1.0 ABC+Apriori"]
    S0F --> S1.1["step1.1 MI+Louvain"]
    S1.0 --> S1.3["step1.3 Granger"]
    S1.1 --> S1.2["step1.2 Dynamic"]
    S0F --> S1.4["step1.4 SHAP"]
    S1.0 --> S1.5["step1.5 Viz"]
    S1.1 --> S1.5
    S1.2 --> S1.5
    S1.3 --> S1.5
    S1.4 --> S1.5

    S0F --> S2.0["step2.0 TimesFM"]
    S0F --> S2.1["step2.1 LGBM"]
    S0F --> S2.2["step2.2 HBM"]
    S2.0 --> S2.3["step2.3 RF Stacking"]
    S2.1 --> S2.3
    S2.2 --> S2.3
    S0G --> S2.3
    S2.3 --> S2.4["step2.4 DML"]
    S2.3 --> S2.5["step2.5 Opt"]
    S2.4 --> S2.5
    S2.0 --> S2.6["step2.6 Ablation"]
    S2.1 --> S2.6
    S2.2 --> S2.6
    S2.3 --> S2.6
    S2.4 --> S2.6

    S1.1 --> S3.0["step3.0 MINLP"]
    S2.5 --> S3.0
    S3.0 --> S3.1["step3.1 SA"]
    S3.1 --> S3.2["step3.2 Parallel"]
    S3.2 --> S3.3["step3.3 Rules"]
    S3.0 --> S3.4["step3.4 Verify"]
    S3.1 --> S3.4

    S2.4 --> S4.0["step4.0 SCM"]
    S2.3 --> S4.1["step4.1 Shapley"]
    S4.1 --> S4.2["step4.2 Weather"]

    S1.5 --> S5.0["step5.0 Cross Ablation"]
    S2.6 --> S5.0
    S3.4 --> S5.0
    S5.0 --> S5.1["step5.1 Figures"]
    S1.5 --> S5.1
    S2.5 --> S5.1
    S3.3 --> S5.1
    S4.2 --> S5.1
```

---

## 变更记录

| 时间 | 变更 | 作者 |
|------|------|------|
| 2026-07-16 15:00 | 初始创建 PLAN.md | agent |
| 2026-07-16 16:00 | 创建完整 spec + Phase 文档 | agent |
| 2026-07-16 17:00 | 创建 PLAN_details.md (本文档): 整合建模方案 + 计划 + 规范 | agent |
