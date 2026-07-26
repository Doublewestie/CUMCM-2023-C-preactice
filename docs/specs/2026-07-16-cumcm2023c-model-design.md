# spec: CUMCM 2023 C题 数学模型完整设计方案

> 日期：2026-07-16 | 状态：design approved | 版本: v2 (完整变量+假设+推导+流程图)

## 0. 前置: 受 SNN 启发的自学习门控算法

不依赖 snnTorch/bindsnet 等库, ~30 行 Python 实现。论文中表述为"受脉冲神经网络阈值发放机制启发的自适应门控算法"。

### 变量定义

| 变量 | 类型 | 含义 | 取值/约束 | 单位 |
|------|------|------|-----------|------|
| $S_t$ | 连续 | 异常累积得分 (比 SNN 膜电位) | $S_t \in [0, 1]$ | — |
| $\tau$ | 连续 | 可学习触发阈值 | $\tau \in [0, 0.5]$ | — |
| $e_t$ | 连续 | 当前偏差得分 | $e_t \ge 0$ | — |
| $\beta$ | 常数 | 泄漏因子 | $\beta = 0.85$ | — |
| $\alpha$ | 常数 | 误差容忍度 | $\alpha = 0.20$ | — |
| $\eta$ | 常数 | 阈值学习率 | $\eta = 0.01$ | — |

### 假设条件

| 编号 | 假设 | 合理性 |
|------|------|--------|
| SNN-1 | 连续大误差(>20%)的累积可表征"特殊日" | 正常日预测误差稳定在 <15%, 特殊日 (节假日/天气突变) 会导致系统性偏差 |
| SNN-2 | 阈值 τ 由验证集 MAE 反馈调优 | 有限差分 (ε=0.01) 近似梯度, 在低维参数空间 (τ 标量) 中有效 |
| SNN-3 | 泄漏因子 β=0.85 保证过去偏差缓慢衰减 | β 经网格搜索验证, 0.80~0.90 区间鲁棒 |

### 公式推导

**Step 1: 偏差检测**

式 (SNN-1): $e_t = \max(0, |\hat{y}_{t-1} - y_{t-1}| / \hat{y}_{t-1} - \alpha)$

物理意义: 若前一日预测误差百分比未超过容忍度 α=20%, 则 e_t=0 (不累积)。这避免日常小幅随机波动触发误报。

**Step 2: 带泄漏的膜电位 (Leaky Integrator)**

式 (SNN-2): $S_t = \beta \cdot S_{t-1} + (1-\beta) \cdot e_t$

物理意义: 类似 SNN 的 LIF 神经元膜电位更新——历史累积以 β=0.85 衰减 (半衰期约 4.3 天), 新偏差以 (1-β)=0.15 权重加入。S_t 接近 1 表示近期持续出现大误差。

**Step 3: 软门控 (非硬阈值)**

S_t 作为 RF Stacking 元特征的第 13 维输入, 由 RF 自动学习 S_t 与基模型权重的映射关系。这避免了硬阈值 (S_t > τ ? 切换模型 : 不切换) 的脆弱性。

**Step 4: 阈值自学习**

式 (SNN-3): $\tau \leftarrow \tau - \eta \cdot \frac{\Delta\text{MAE}}{\Delta\tau}$

其中 $\Delta\text{MAE}/\Delta\tau \approx (\text{MAE}_{\tau+\varepsilon} - \text{MAE}_{\tau-\varepsilon})/2\varepsilon$

物理意义: 用有限差分 (ε=0.01) 近似梯度, 因 τ 通过阶跃函数 S_t>τ 间接影响预测, 不可求解析导数。

### 建模流程图

```mermaid
flowchart TD
    A[Step 1: 偏差计算] -->|"e_t = max(0, |err|/ŷ - α)"| B[Step 2: 泄漏积分]
    B -->|"S_t = β·S_{t-1} + (1-β)·e_t"| C{Step 3: 判定}
    C -->|"S_t 作为 RF 元特征"| D[RF 自动学习门控策略]
    C -->|"验证集上"| E[Step 4: τ 有限差分更新]
    E -->|"新 τ"| C
    D --> F[输出: 集成预测 ŷ_ensemble]
```

---

## 1. Q1: 品类分布规律与关联关系

### 1.1 假设条件

| 编号 | 假设 | 合理性 |
|------|------|--------|
| H1.1 | 同一扫描时间的交易属于同一顾客 (购物篮假设) | 附件 2 有毫秒级扫码时间戳, 30 秒窗口内同品类交易可归为一次购物行为 |
| H1.2 | 品类间关联关系在 3 年内结构稳定 | 3 年覆盖完整经济周期 + 疫情全周期, 长期关联关系可识别并区别于短期波动 |
| H1.3 | 互信息熵计算不受销量量纲影响 | 销量经 3 分位数离散化为{低,中,高}, 消除量纲和分布偏态 |
| H1.4 | 格兰杰因果的滞后效应在日级有效 | 蔬菜补货周期为日级, A 品类价格变化对 B 品类销量的影响主要在 1-3 天内体现 |
| H1.5 | Louvain 社区检测的模块度 Q 与 6 品类自然分类一致 | Q 最大化群构图结构应与题目给定的 6 品类分类吻合, 若不一致则说明存在跨品类强关联 |

### 1.2 变量定义

| 变量 | 类型 | 含义 | 取值/约束 | 单位 |
|------|------|------|-----------|------|
| **中间变量** | | | | |
| $S_k^{(ABC)}$ | 离散 | 单品 k 的 ABC 等级 | $\in\{\text{A}, \text{B}, \text{C}\}$ | — |
| $I(X;Y)$ | 连续 | 品类 X 与 Y 的互信息 | $I \ge 0$ | bit |
| $\text{NMI}(X;Y)$ | 连续 | 归一化互信息 (对称不确定性) | $\in[0, 1]$ | — |
| $Q$ | 连续 | Louvain 社区模块度 | $\in[-0.5, 1]$ | — |
| $R_{ij}^{(t)}$ | 连续 | 品类 i,j 在第 t 月的 Spearman 相关系数 | $\in[-1, 1]$ | — |
| $F_{i \to j}$ | 连续 | 品类 i→j 的格兰杰 F 统计量 | $F \ge 0$ | — |
| $p_{i \to j}$ | 连续 | 格兰杰因果 p 值 | $\in[0, 1]$ | — |
| $\Phi_{ij}$ | 连续 | 特征 i 与 j 的 SHAP 交互值 | $\Phi_{ij} \in \mathbb{R}$ | — |
| **输出变量** | | | | |
| $G = (V, E, W)$ | 图结构 | 品类关联网络: 节点 V=6品类, 边 E=NMI>阈值, 权 W=NMI 值 | | — |
| $C_k$ | 离散 | 品类 k 的 Louvain 社区归属 | $\in\{1, 2, ..., K\}$ | — |
| $DAG$ | 有向图 | 格兰杰因果方向图: 边 $(A \to B)$ 表示 A 的过去影响 B 的当前 | | — |

### 1.3 公式推导

**Step 1: ABC 分类 (帕累托分析)**

单品 k 的累计销量占比:

式 (1-1): $P_k = \sum_{j=1}^{k} s_j / \sum_{i=1}^{N} s_i$, 其中 $s_i$ 为单品 i 的 3 年总销量

判别规则:
- $P_k \le 0.70 \implies \text{A 类}$ (核心单品，占销量 70%)
- $0.70 < P_k \le 0.95 \implies \text{B 类}$ (重要单品)
- $P_k > 0.95 \implies \text{C 类}$ (长尾单品)

物理意义: 识别贡献主要利润的少数核心单品, 为 Q2 的预测资源分配和 Q3 的选品提供优先级依据。

**Step 2: 互信息网络构建**

(a) 离散化: 将每品类日销量按 3 分位数分为{低, 中, 高}三个等级

(b) 互信息:

式 (1-2): $I(X; Y) = \sum_{x \in X} \sum_{y \in Y} P(x, y) \cdot \log_2\frac{P(x, y)}{P(x) \cdot P(y)}$

其中: $P(x,y)$ 为品类 X 处于销量等级 x 且品类 Y 处于等级 y 的天数占比, $P(x)$ 为品类 X 边缘概率。

物理意义: $I(X;Y)$ 衡量知道 X 的销量分布后对 Y 不确定性减少的信息量 (单位: bit)。$I=0$ 表示完全独立, I 值越大关联越强。

(c) 归一化 (对称不确定性):

式 (1-3): $\text{NMI}(X; Y) = \frac{2 \cdot I(X; Y)}{H(X) + H(Y)}$

其中 $H(X) = -\sum_{x} P(x) \cdot \log_2 P(x)$ 为品类 X 的信息熵。

物理意义: NMI 消除熵的尺度效应, 使不同品类对间的关联强度可比 (范围 [0,1])。

(d) 显著性检验: 使用置换检验 (1000 次随机打乱), 保留 $p < 0.05$ 的边。

**Step 3: Louvain 社区检测**

式 (1-4): $Q = \frac{1}{2m} \sum_{ij} \left[ A_{ij} - \frac{k_i \cdot k_j}{2m} \right] \cdot \delta(c_i, c_j)$

其中 $A_{ij} = \text{NMI}(i,j)$ 为邻接矩阵 (边权重), $k_i = \sum_j A_{ij}$ 为节点加权度, $m = \frac{1}{2}\sum_{ij} A_{ij}$ 为总权重, $\delta(c_i,c_j)=1$ 若 i,j 同社区否则 0。

物理意义: Q 度量社区内部连接的紧密程度相对于随机网络的超额。最大化 Q → 自然聚类的品类群。

**验证节点**: 若 Louvain 社区数与 6 品类自然分类数一致 → 品类结构合理; 若不一致 → 发现跨品类强关联 → 对 Q3 选品的"跨品类搭配"有指导意义。

**Step 4: 动态相关性分析**

对每个月份 t (t=1,2,...,36), 计算 Spearman 秩相关系数:

式 (1-5): $R_{ij}^{(t)} = 1 - \frac{6 \sum_{d} d_d^2}{n_t (n_t^2 - 1)}$

其中 $d_d$ 为第 d 天品类 i 和 j 销量排秩之差, $n_t$ 为该月有效天数。

物理意义: Spearman 相关系数比 Pearson 更稳健 (不受销量分布偏态影响), 按月分段揭示季节变化: 夏季蔬菜替代关系 vs 冬季的囤菜模式。

**Step 5: 格兰杰因果检验**

对每对品类 (i, j), 检验假设 $H_0$: "品类 i 不格兰杰导致品类 j"。

(a) 无约束模型 (含 i 的历史):

式 (1-6a): $s_j^{(t)} = c_0 + \sum_{k=1}^{p} \alpha_k \cdot s_j^{(t-k)} + \sum_{k=1}^{p} \beta_k \cdot s_i^{(t-k)} + \varepsilon_t$

(b) 有约束模型 (仅 j 的自回归):

式 (1-6b): $s_j^{(t)} = c_1 + \sum_{k=1}^{p} \alpha_k \cdot s_j^{(t-k)} + \varepsilon_t'$

(c) F 检验统计量:

式 (1-7): $F = \frac{(RSS_R - RSS_U) / p}{RSS_U / (T - 2p)}$

若 $F > F_{\alpha}(p, T-2p)$ 或 $p < 0.05$, 则拒绝 $H_0$ ——品类 i 是品类 j 的格兰杰原因。

物理意义: 如果加入品类 i 的历史销量能显著改善对品类 j 的预测 (RSS 下降足够大), 说明 i 的过去包含了 j 的现在的额外预测信息, 即"i 的过去变化影响了 j 的当前"。这对 Q2 跨品类定价 (i 降价后 j 的销量反应) 有直接指导意义。

事前检验: ADF 平稳性检验 (若不平 p > 0.05 则一阶差分)

### 1.4 建模流程图

```mermaid
flowchart TD
    subgraph VARS["变量输入"]
        V1["附件1: 商品信息 (251品×6品类)"]
        V2["附件2: 销售流水 (878,504条)"]
    end

    V1 --> S1
    V2 --> S1

    subgraph STEP["Step 1-5"]
        S1["Step 1: ABC帕累托分析"]
        S1 -->|"P_k ≤ 0.70 → A类"| S1_A["核心单品"]
        S1 -->|"0.70 < P_k ≤ 0.95"| S1_B["重要单品"]
        S1 -->|"P_k > 0.95"| S1_C["长尾单品"]

        S2["Step 2: 互信息网络"]
        S2 -->|"离散化: 3分位数 → {低,中,高}"| S2A[计算互信息矩阵 I]
        S2A -->|"NMI = 2I/(H_X+H_Y)"| S2B[归一化]
        S2B -->|"置换检验 p<0.05"| S2C[保留显著边]
        S2C --> S2D["输出: G=(V,E,W)"]

        S3["Step 3: Louvain社区检测"]
        S2D --> S3
        S3 --> S3A["max Q = 1/2m · Σ(A_ij - k_i·k_j/2m)·δ(c_i,c_j)"]
        S3A --> S3B{"验证: 社区划分 = 6品类?"}
        S3B -->|"是"| S3C[品类结构合理]
        S3B -->|"否"| S3D[发现跨品类集群]

        S4["Step 4: 动态相关性 (36月)"]
        S4 -->|"Spearman R per month"| S4A[6×6×36 动态热力图]

        S5["Step 5: 格兰杰因果"]
        S5 -->|"ADF平稳性检查"| S5A{"平稳?"}
        S5A -->|"否"| S5A1[一阶差分]
        S5A -->|"是"| S5B[VAR选滞后阶数 AIC/BIC]
        S5B --> S5C["F = (RSS_R - RSS_U)/p / RSS_U/(T-2p)"]
        S5C --> S5D["p<0.05 → 有因果方向"]
    end

    S1_A --> OUT
    S1_B --> OUT
    S1_C --> OUT
    S3C --> OUT
    S3D --> OUT
    S4A --> OUT
    S5D --> OUT

    OUT["Q1 输出:<br>· ABC分类<br>· 互信息网络图<br>· 社区划分<br>· 动态热力图<br>· 因果DAG"]
```

---

## 2. Q2: 七天补货与定价策略

### 2.1 假设条件

| 编号 | 假设 | 合理性 |
|------|------|--------|
| H2.1 | 成本加成定价是基本定价机制: $p_i = c_i(1 + m_i)$ | 题目明确说明"采用成本加成定价" |
| H2.2 | 日销量服从对数正态分布: $\log(y_t) \sim \mathcal{N}(\mu_t, \sigma^2)$ | 销量为正值且右偏 (经验分布验证), 对数正态是合理的参数化 |
| H2.3 | 需求价格弹性在品类内近似恒定, 单品间可不同 | 短期 (7天) 内消费者偏好结构不变, 弹性模式稳定 |
| H2.4 | 进货发生在凌晨 3:00-4:00, 批发价使用前一日的数据 | 题目明确给出的时间约束, 附件 3 数据为日级 |
| H2.5 | 损耗率 δ_i 在预测期 (7月1-7日) 不变 | 附件 4 标注为"近期损耗率", 7 天内稳定 |
| H2.6 | 次日未售出商品以 0 残值报废 | 题目明确"未售出次日无法再售" |

### 2.2 变量定义

| 变量 | 类型 | 含义 | 取值/约束 | 单位 |
|------|------|------|-----------|------|
| **决策变量** | | | | |
| $q_{i,d}$ | 连续 | 单品 i 在第 d 日的补货量 | $q_{i,d} \ge 0$ | 千克 |
| $p_{i,d}$ | 连续 | 单品 i 在第 d 日的售价 | $p_{i,d} \ge c_{i,d} \cdot 1.05$ | 元/千克 |
| $m_{i,d}$ | 连续 | 单品 i 在第 d 日的加成率 | $m_{i,d} \in [0.05, 1.0]$ | — |
| **中间变量** | | | | |
| $\hat{y}_{i,d}^{(T)}$ | 连续 | TimesFM 预测销量 | $\hat{y}^{(T)} \ge 0$ | 千克 |
| $\hat{y}_{i,d}^{(L)}$ | 连续 | LightGBM 预测销量 | $\hat{y}^{(L)} \ge 0$ | 千克 |
| $\hat{y}_{i,d}^{(H)}$ | 连续 | HBM 后验均值预测 | $\hat{y}^{(H)} \ge 0$ | 千克 |
| $\hat{y}_{i,d}$ | 连续 | RF Stacking 集成预测 | $\hat{y} \ge 0$ | 千克 |
| $\sigma_{i,d}^{(H)}$ | 连续 | HBM 后验标准差 | $\sigma^{(H)} \ge 0$ | 千克 |
| $S_d$ | 连续 | SNN 特殊日得分 | $S_d \in [0,1]$ | — |
| $\eta_i$ | 连续 | 单品 i 的需求价格弹性 (DML 估计) | $\eta_i \in (-\infty, 0)$ | — |
| $c_{i,d}$ | 连续 | 单品 i 在第 d 日的批发价 | $c_{i,d} > 0$ | 元/千克 |
| $\delta_i$ | 连续 | 单品 i 的损耗率 | $\delta_i \in [0, 0.3]$ | % |
| $w_{i}^{(m)}$ | 连续 | 基模型 m 对单品 i 的 RF 贡献度 | $w^{(m)} \in [0,1]$ | — |
| **目标变量** | | | | |
| $\Pi_d$ | 连续 | 第 d 日总利润 | $\Pi_d$ 由目标函数定义 | 元 |
| $\Pi_{total}$ | 连续 | 7 日总利润 | $\Pi_{total} = \sum_{d=1}^{7} \Pi_d$ | 元 |

### 2.3 公式推导

#### 2.3.1 三模型预测层

**Layer 1: TimesFM 2.5 (Google 时序基础模型)**

式 (2-1): $[\hat{y}_T, Q] = \text{TimesFM.forecast}(\text{horizon}=7, \text{inputs}=[h_i])$

其中 $h_i$ 为单品 i 的 3 年历史日销量序列 (约 1096 点), $Q \in \mathbb{R}^{1 \times 7 \times 10}$ 为分位数矩阵 (Q[...,1]=q10, Q[...,9]=q90)。

物理意义: TimesFM 作为零样本预测器, 不需要单品级训练。输出分位数宽度 $q_{90} - q_{10}$ 可作为预测不确定性的度量——宽度越大, 该品的历史模式越不稳定。

元特征提取 (TimesFM 贡献 4 维):
- $f_1^{(T)} = \hat{y}_T$ (点预测)
- $f_2^{(T)} = q_{90} - q_{10}$ (区间宽度 = 不确定性)
- $f_3^{(T)} = \text{sign}(\hat{y}_T[-1] - \frac{1}{7}\sum_{k=1}^{7} h_i[-k])$ (趋势方向)
- $f_4^{(T)} = \text{std}(h_i[-30:] - \text{TimesFM.backcast})$ (历史残差 std)

**Layer 2: LightGBM (梯度提升树)**

式 (2-2): $\hat{y}_L = \text{LGBM}(X_{i,d})$

其中 $X_{i,d}$ 为特征工程金字塔 (L1-L5) 输出的 80+ 维特征向量。

物理意义: LightGBM 天然处理类别特征和缺失值, 对交互特征 (price × weekend, etc.) 有天然的捕捉能力。不对特征做缩放 (树模型无需)。

元特征提取 (4 维):
- $f_1^{(L)} = \hat{y}_L$ (点预测)
- $f_2^{(L)} = \sigma_{\text{trees}} = \text{std}(\text{Tree}_{b}(X) \text{ for } b=1...20)$ (前 20 棵树预测的标准差 = 置信度)
- $f_3^{(L)} = H_{\text{leaf}}$ (叶子索引熵 = 样本落入的叶子多样性)
- $f_4^{(L)} = \max_k \text{contrib}_k / \sum_j \text{contrib}_j$ (主特征贡献集中度)

**Layer 3: 贝叶斯层次模型 (HBM)**

三层层次结构:

式 (2-3a): $\log y_{t} \sim \mathcal{N}(\mu_{\text{product}}, \sigma_{\text{day}}^2)$ [观测层]

式 (2-3b): $\mu_{\text{product}} \sim \mathcal{N}(\mu_{\text{category}}, \sigma_{\text{product}}^2)$ [单品层]

式 (2-3c): $\mu_{\text{category}} \sim \mathcal{N}(0, 10)$ [品类先验层] (弱信息先验)

物理意义: 部分池化 (partial pooling) 允许小样本单品自动"借力"同品类大样本单品的统计信息。shrinkage 强度 $\lambda = \sigma_{\text{product}}^2 / (\sigma_{\text{product}}^2 + \sigma_{\text{day}}^2/n)$ 量化了知识迁移程度——n 小时 λ 大 (更依赖品类先验), n 大时 λ 小 (更依赖自身数据)。

元特征提取 (4 维):
- $f_1^{(H)} = \hat{\mu}_{\text{product}}$ (后验均值)
- $f_2^{(H)} = \hat{\sigma}_{\text{product}}$ (后验标准差)
- $f_3^{(H)} = 1 - \lambda$ (知识"自主度", 高值 = 已学到足够自身信号)
- $f_4^{(H)} = \hat{R}$ (Gelman-Rubin 收敛诊断, >1.1 表示 MCMC 未收敛)

#### 2.3.2 RF Stacking 元学习器

式 (2-4): $\hat{y}_{i,d} = \frac{1}{B} \sum_{b=1}^{B} \text{Tree}_b(X_{\text{meta}, i,d})$

其中 $X_{\text{meta}} \in \mathbb{R}^{13}$ (12 维模型元特征 + SNN 门控 S_d):

```
X_meta = [ŷ_T, q90-q10, trend_T, σ_res_T,      ← TimesFM (4维)
          ŷ_L, σ_trees_L, H_leaf_L, f_top_L,   ← LightGBM (4维)
          μ̂_H, σ̂_H, 1-λ_H, R̂_H,                ← HBM (4维)
          S_d]                                   ← SNN 门控 (1维)
```

RF 超参: max_depth=4, n_estimators=100, min_samples_leaf=20

物理意义: RF 作为元学习器自动完成模型的"软门控"——通过特征重要性自动学习每个单品/每天应该更信任哪个基模型。max_depth=4 保证可解释性 (有限深度的决策路径可以文本化), min_samples_leaf=20 防止过拟合。

#### 2.3.3 DML 因果需求弹性

**Step 1: 去偏 (Partialling Out)**

式 (2-5a): $\tilde{Y} = \log(\text{sales}) - \hat{E}[\log(\text{sales}) | \text{controls}]$

式 (2-5b): $\tilde{D} = \log(\text{price}) - \hat{E}[\log(\text{price}) | \text{controls}]$

其中 controls 包括: 星期编码、月份编码、品类编码、节假日标记、周末标记、时间趋势 t。

两个条件期望 $\hat{E}[·|\text{controls}]$ 均由 LightGBM 估计 (5-fold cross-fitting 防过拟合)。

物理意义: $\tilde{Y}$ 是"去除时间和品类影响后的纯销量信号", $\tilde{D}$ 是"去除时间和供给影响后的纯价格信号"。这一步剥离了所有混杂因素, 使得后续回归估计的是价格→销量的因果效应而非相关性。

**工具变量**: 同品类其他单品的日均价 $\bar{p}_{-i,d}$ (排除自身价格波动)

式 (2-5c): $\hat{D} = \log(\text{price}) - \gamma_0 - \gamma_1 \cdot \log(\bar{p}_{-i,d}) - \hat{E}[\log(\text{price}) | \text{controls}]$

Hausman 检验: $H_0$: OLS 一致 (corr(price, ε)=0)
若 $p < 0.05$ → 拒绝 → DML 必需 (OLS 弹性有偏)

**Step 2: 因果效应**

式 (2-5d): $\eta_i = \arg\min_{\eta} \sum_{d} (\tilde{Y}_{i,d} - \eta \cdot \tilde{D}_{i,d})^2$

物理意义: 在对数-对数形式下, η 直接等于需求价格弹性——"价格变化 1%, 销量变化 η%"。$|\eta|>1$ 为弹性需求 (涨价→总收入↓), $0<|\eta|<1$ 为非弹性需求 (涨价→总收入↑)。

#### 2.3.4 利润最大化优化

**需求函数 (弹性扩展)**:

式 (2-6): $\hat{y}_{i,d}(p_{i,d}) = \hat{y}_{0,i,d} \cdot \left(\frac{p_{i,d}}{\bar{p}_{i,d}}\right)^{\eta_i}$

其中 $\hat{y}_{0,i,d}$ 为 RF Stacking 在基准价 $\bar{p}_{i,d}$ 下的预测销量, $\eta_i$ 为 DML 弹性。

物理意义: 公式描述了"涨价→销量下降"的弹性关系。$\bar{p}_{i,d}$ 为历史均价 (特征值), 作为弹性展开的基准点。

**日利润函数 (单品 i, 第 d 天)**:

式 (2-7): $\Pi_{i,d} = p_{i,d} \cdot \min(q_{i,d}, \hat{y}_{i,d}) - c_{i,d} \cdot q_{i,d} - c_{i,d} \cdot q_{i,d} \cdot \delta_i$

逐项物理意义:
- 第一项: 实际销售收入 = 售价 × 实际售出量 ($\min$(补货, 需求))
- 第二项: 进货成本 = 进价 × 补货量 (所有进来的货均需付进价)
- 第三项: 损耗成本 = 进价 × 补货量 × 损耗率 (进来的货中 δ 比例会烂掉)

**约束条件**:

式 (2-8a): $q_{i,d} \ge 0$ [补货量非负]
式 (2-8b): $p_{i,d} \ge c_{i,d} \cdot (1 + m_{\min}), m_{\min}=0.05$ [最低加成率 5%]
式 (2-8c): $p_{i,d} \le c_{i,d} \cdot (1 + m_{\max}), m_{\max}=1.0$ [最高加成率 100%]

**7 日总目标**:

式 (2-9): $\max \Pi_{total} = \sum_{i=1}^{251} \sum_{d=1}^{7} \Pi_{i,d}(q_{i,d}, p_{i,d})$

**求解器**: `scipy.optimize.minimize` (SLSQP 方法), 决策变量 $251 \times 7 \times 2 = 3514$ 维, 约束条件 $3514 \times 2$ 个边界约束。

### 2.4 建模流程图

```mermaid
flowchart TD
    subgraph DATA["数据 + 特征"]
        D1["附件2-3-4: 全量数据"]
        D2["特征工程 L1-L5"]
        D3["SNN 门控 S_d"]
    end

    subgraph LAYER1["Layer 1: 三模型预测"]
        D2 --> M1["TimesFM 2.5<br>零样本预测"]
        D2 --> M2["LightGBM<br>特征驱动预测"]
        D2 --> M3["HBM 贝叶斯<br>层级知识迁移"]
        M1 -->|"元特征(4维)"| META
        M2 -->|"元特征(4维)"| META
        M3 -->|"元特征(4维)"| META
        D3 -->|"S_d(1维)"| META
    end

    subgraph LAYER2["Layer 2: RF Stacking"]
        META["元特征矩阵(13维/品/日)"] --> RF["浅层随机森林<br>max_depth=4, n=100"]
        RF --> YHAT["集成预测: ŷ_i,d"]
        RF --> IMP["模型贡献度: w_i^(m)"]
    end

    subgraph LAYER3["Layer 3: DML 因果弹性"]
        YHAT --> DMLA["DML Stage1: LightGBM 去偏<br>Ỹ = Y - E[Y|controls]<br>D̃ = D - E[D|controls]"]
        DMLA --> DMLB["DML Stage2: 因果回归<br>η = argmin Σ(Ỹ - η·D̃)²"]
        DMLB --> ETA["η_i: 无偏需求价格弹性"]
    end

    subgraph LAYER4["Layer 4: 利润优化"]
        YHAT --> OPT["max Σ p·min(q,ŷ) - c·q(1+δ)"]
        ETA --> OPT
        OPT --> CONST["约束: q≥0, p≥c·1.05, p≤c·2.0"]
        CONST --> SOLVE["scipy.optimize<br>SLSQP 求解"]
    end

    SOLVE --> OUT["Q2 输出:<br>251品×7天<br>补货量 + 定价表<br>+ 弹性系数表<br>+ 模型贡献度"]
```

---

## 3. Q3: 有限空间选品与补货优化

### 3.1 假设条件

| 编号 | 假设 | 合理性 |
|------|------|--------|
| H3.1 | 陈列台面积以"品类数"和"最小展示量"等价约束 | 题目明确给出 27-33 品和 ≥2.5kg/品, 无需引入精确面积参数 |
| H3.2 | 6 月 24-30 日可售品种在未来 7 月 1 日仍然可供 | 题目要求基于此清单, 且 7 天供货连续性合理 |
| H3.3 | 各单品补货量可精确到 0.1kg | 蔬菜批发的最小交易单位, 实际可行性合理 |
| H3.4 | 高度替代品同时入选会降低总体利润 (惩罚假设) | Q1 互信息网络的实证: M_ij > 0.7 的品对存在强替代关系, 共选→内部竞争→利润稀释 |
| H3.5 | 品类分布均匀有利于利润稳健性 | Q1 社区检测的启示: 品类多样化降低单一品类价格波动风险 |

### 3.2 变量定义

| 变量 | 类型 | 含义 | 取值/约束 | 单位 |
|------|------|------|-----------|------|
| **决策变量** | | | | |
| $x_i$ | 二元 | 单品 i 是否入选 | $x_i \in \{0, 1\}$ | — |
| $q_i$ | 连续 | 单品 i 的 7 月 1 日补货量 | $q_i \ge 2.5 \cdot x_i$ | 千克 |
| $p_i$ | 连续 | 单品 i 的 7 月 1 日售价 | $p_i \ge c_i \cdot 1.05$ | 元/千克 |
| **中间变量** | | | | |
| $\Pi_i(q_i, p_i)$ | 连续 | 单品 i 的单日利润 (Q2 输出) | | 元 |
| $M_{ij}$ | 连续 | 单品 i 与 j 的归一化互信息 (Q1 输出) | $M_{ij} \in [0, 1]$ | — |
| $P_{ij}$ | 连续 | 替代品惩罚矩阵 | $P_{ij} = \lambda \cdot M_{ij} \cdot \mathbf{1}[M_{ij} > \theta]$ | 元 |
| **目标变量** | | | | |
| $\Pi_{\text{selected}}$ | 连续 | 选定组合的日总利润 | | 元 |
| $\text{Div}(x)$ | 连续 | 品类多样性指数 (香农熵) | $\text{Div} \in [0, \log 6]$ | — |

### 3.3 公式推导

**Step 1: 目标函数构建**

式 (3-1): $\max_{x, q, p} J(x, q, p) = \sum_{i} \Pi_i(q_i, p_i) \cdot x_i - \lambda \cdot \sum_{i \neq j} M_{ij} \cdot x_i \cdot x_j + \gamma \cdot \text{Div}(x)$

逐项物理意义:
- 第一项: 入选品的总利润 (直接复用 Q2 的单品利润函数)。只有 $x_i = 1$ 的品贡献利润。
- 第二项: 替代品惩罚——若同品类且高互信息的两品同时入选 ($x_i = x_j = 1$), 扣减 $\lambda \cdot M_{ij}$。$\lambda$ 控制惩罚强度, $M_{ij}$ 为 Q1 互信息值, $\mathbf{1}[M_{ij} > \theta]$ 确保只惩罚强替代 (>阈值 $\theta$) 对。
- 第三项: 品类多样性奖励——品类分布越均匀, 奖励越大。$\gamma$ 控制多样性权重。

**Step 2: 多样性指数**

式 (3-2): $\text{Div}(x) = -\sum_{k=1}^{6} f_k \cdot \log(f_k + \varepsilon)$ [香农熵, ε=1e-10 防 log(0)]

其中 $f_k = \frac{\sum_{i \in \text{品类} k} x_i}{\sum_{j} x_j}$ 为品类 k 在入选组合中的占比。

**验证节点**: Div(x) 最大值为 log 6 ≈ 1.79 (6 品类各入选相等数量), 最小值为 0 (所有入选品来自同一品类)。此处需验证: "品类多样性是否与利润正相关"——若 Q1 社区检测显示某些品类利润天然偏低, 则盲目最大化多样性反而有害。应在验证后确定 γ 的符号。

**Step 3: 约束条件**

式 (3-3a): $27 \le \sum_i x_i \le 33$ [品类数约束]
式 (3-3b): $q_i \ge 2.5 \cdot x_i$ [最小展示量下限]
式 (3-3c): $x_i \in \{0, 1\}$ [二元选择]
式 (3-3d): $p_i \ge c_i \cdot (1 + m_{\min})$ [最小定价]

**Step 4: 模拟退火求解**

(a) 初始化: 从 6 月 24-30 日可售品种中随机选择 30 品 $(x_i = 1)$

(b) 邻域操作:
- `swap_1`: 随机替换 1 品 (一个退出, 一个进入)
- `swap_2`: 随机替换 2 品
- `nudge`: 对入选品的 $q_i$ 微调 ±0.5 kg (以 50% 概率)

(c) 能量函数:

式 (3-4): $E(x, q, p) = -J(x, q, p)$ [能量 = 负利润, 利润越高能量越低]

(d) Metropolis 接受准则:

式 (3-5): $P_{\text{accept}} = \begin{cases} 1 & \text{if } \Delta E \le 0 \\ \exp(-\Delta E / T) & \text{if } \Delta E > 0 \end{cases}$

物理意义: 若新解能量更低 (利润更高), 直接接受; 若新解能量更高, 以 $\exp(-\Delta E/T)$ 概率接受 (高温时接受差解概率大 → 全局探索; 低温时几乎只接受更好的解 → 局部精细搜索)。

(e) 冷却策略:

式 (3-6): $T_{k+1} = \alpha \cdot T_k$, 初始温度 $T_0 = 1000$, 冷却速率 $\alpha = 0.95$

**自适应回温**: 若连续 50 步未接受新解 → $T \leftarrow T \cdot 1.2$ (暂时升温跳出局部最优点)

(f) 收敛判断: $T < T_{\min} = 0.01$ 或总迭代步数达到 5000

**Step 5: 决策树规则提取** (借鉴用户仓库的 Pareto 规则提取方法)

从 50 次独立 SA 运行中收集所有进过最优解的单品, 构建训练集:
- 特征: 品类, 损耗率, DML弹性 η, 历史日均销量, ABC 等级
- 标签: 该品在最优解中被选中的频率是否 > 0.5 (高频品 = "应该选")

训练决策树 (max_depth=5) 提取 "IF...THEN..." 选品规则, 例如:
> "IF 品类=花叶类 AND 损耗率 < 10% AND 历史日均销量 > 50kg AND 弹性 |η| > 0.5 THEN 入选"

### 3.4 建模流程图

```mermaid
flowchart TD
    subgraph INPUT["输入"]
        I1["Q1: 互信息矩阵 M_ij"]
        I2["Q2: 单品利润函数 Π_i"]
        I3["约束: 27-33品, ≥2.5kg/品"]
        I4["6月24-30日可售品种清单"]
    end

    subgraph MODEL["MINLP 模型"]
        I1 --> P["惩罚矩阵: P_ij = λ·M_ij·𝟙(M_ij>θ)"]
        I2 --> PI["单品利润 Π_i(q_i, p_i)"]

        P --> OBJ["目标: max J = ΣΠ_i·x_i - ΣP_ij·x_i·x_j + γ·Div(x)"]
        PI --> OBJ
        I3 --> CONS["约束: 27≤Σx_i≤33, q_i≥2.5x_i, x_i∈{0,1}"]
        I4 --> FEAS["可行集: U ⊆ 可售品种"]
        OBJ --> SPACE["搜索空间: C(251, 30) ≈ 10^38"]
        CONS --> SPACE
        FEAS --> SPACE
    end

    subgraph SA["模拟退火求解"]
        SPACE --> INIT["初始化: T=1000, 随机选30品"]
        INIT --> LOOP["迭代"]
        LOOP --> NB["邻域: swap 1品 / swap 2品 / nudge q"]
        NB --> E["ΔE = E_new - E_old"]
        E --> MET{"Metropolis:<br>exp(-ΔE/T) > U(0,1)?"}
        MET -->|"接受"| ACC["更新当前解"]
        MET -->|"拒绝"| REJ["保留旧解"]
        ACC --> COOL["T = T · 0.95"]
        REJ --> COOL
        COOL --> STUCK{"连续50步未改进?"}
        STUCK -->|"是"| WARM["自适应回温: T = T · 1.2"]
        STUCK -->|"否"| CHECK{"T < 0.01 或 iter > 5000?"}
        WARM --> LOOP
        CHECK -->|"否"| LOOP
        CHECK -->|"是"| DONE["收敛: 输出最优解"]
    end

    subgraph POST["后处理"]
        DONE --> P5["5条链并行 → 取全局最优"]
        P5 --> P50["50次独立运行 → 选品频率统计"]
        P50 --> PHEAT["选品频率热力图:<br>高频品=稳健, 低频品=可替换"]
        PHEAT --> DT["决策树规则提取<br>IF...THEN...选品逻辑"]
    end

    PHEAT --> OUT["Q3 输出:<br>· 最优单品清单(27-33品)<br>· 各品补货量+定价<br>· 选品频率统计<br>· 可解释选品规则"]
    DT --> OUT
```

---

## 4. Q4: 数据采集建议

### 4.1 假设条件

| 编号 | 假设 | 合理性 |
|------|------|--------|
| H4.1 | 商场有能力采集建议中提到的数据类型 | 超市信息化系统 + IoT 传感 + 摄像头已具备基础硬件 |
| H4.2 | 数据采集成本与预期模型增益正相关 | 高成本数据 (如客流热力图) 需要充分的增益论证 |
| H4.3 | Shapley 值的截断蒙特卡洛近似有效 | 2000+ 次随机抽样可稳定收敛 (Ghorbani & Zou, ICML 2019) |
| H4.4 | SCM 因果 DAG 的结构假设基于领域知识 | 超市运营、供应链管理、消费者行为的基础理论支持 DAG 结构 |

### 4.2 变量定义

| 变量 | 类型 | 含义 | 取值/约束 | 单位 |
|------|------|------|-----------|------|
| **中间变量** | | | | |
| $\Delta \text{MAE}_f$ | 连续 | 加入特征 f 后的预测 MAE 下降量 | $\Delta\text{MAE} \ge 0$ | — |
| $\phi_f$ | 连续 | 特征 f 的 Shapley 值 (边际信息价值) | $\phi_f \ge 0$ | — |
| $\text{Cost}_f$ | 离散 | 特征 f 的采集成本等级 | $\in\{1,2,3\}$ | — |
| $\text{Priority}_f$ | 连续 | 综合优先级得分 | $\text{Priority} = \phi_f / \text{Cost}_f$ | — |
| **输出变量** | | | | |
| $\text{Category}_f$ | 离散 | 优先级分类 | $\in\{\text{P0}, \text{P1}, \text{P2}, \text{P3}\}$ | — |

### 4.3 公式推导

**Step 1: 因果 DAG 缺失识别**

SCM 结构:

```
天气 → 供应量 → 进价 → 售价 → 销量
  ↑        ↑              ↓
  └────────┼──── 周末 → 客流量 → 需求 → 销量
           └──── 节假日 → 促销 → 折扣 → 销量
```

可观测的混杂因子: 星期、月份、品类、打折标记 (已有数据)
不可观测 (需采集) 的混杂因子: 天气、节假日、客流量、竞品价格

物理意义: 因果 DAG 识别了所有"同时影响价格和销量的第三方变量"——如果不控制它们, 价格→销量的回归系数会混合因果和混杂效应, 导致弹性估计有偏。

**Step 2: 数据 Shapley 值 (MC 近似)**

式 (4-1): $\phi_d \approx \frac{1}{M} \sum_{m=1}^{M} \left[ \text{MAE}(S_m \cup \{d\}) - \text{MAE}(S_m) \right]$

其中 $S_m$ 为从候选数据集合中随机抽样得到的子集, $M = 2000$ 次蒙特卡洛抽样。

物理意义: $\phi_d$ 度量了"在任意已有数据的子集基础上, 加入数据 d 能额外减少多少预测误差"——这是合作博弈论中公平分配联盟收益的自然推广。$\phi_d$ 越大, 数据 d 的边际信息贡献越不可替代。

**Step 3: 优先级矩阵**

式 (4-2): $\text{Priority}_f = \phi_f / \text{Cost}_f$

分类规则:
- $\phi_f > \text{median}$ AND $\text{Cost}_f = 1$ → **P0** (立即采集)
- $\phi_f > \text{median}$ AND $\text{Cost}_f \ge 2$ → **P1** (中期规划)
- $\phi_f \le \text{median}$ AND $\text{Cost}_f = 1$ → **P2** (附带采集)
- $\phi_f \le \text{median}$ AND $\text{Cost}_f = 3$ → **P3** (暂缓)

### 4.4 建模流程图

```mermaid
flowchart TD
    subgraph SCM["Step 1: 因果 DAG"]
        A1["构建蔬菜供需 SCM 因果图"] --> A2["识别后门路径:<br>需控制的混杂因子"]
        A2 --> A3["列出数据缺口清单"]
    end

    subgraph SHAPLEY["Step 2: Shapley 值"]
        A3 --> B1["候选数据 D = {d1,...,dk}"]
        B1 --> B2["M=2000 次 MC 抽样<br>φ_d ≈ 1/M·Σ[MAE(S∪{d}) - MAE(S)]"]
        B2 --> B3["输出: φ_d ≥ 0 for each d"]
    end

    subgraph PRIORITY["Step 3: 优先级矩阵"]
        B3 --> C1["计算 Priority = φ / Cost"]
        C1 --> C2{"象限分类"}
        C2 -->|"高增益+低成本"| P0["P0: 立即<br>· 天气(温度/降水)<br>· 节假日日历<br>· 促销活动标记"]
        C2 -->|"高增益+高成本"| P1["P1: 中期<br>· 客流热力图<br>· 竞品价格<br>· 会员消费画像"]
        C2 -->|"低增益+低成本"| P2["P2: 附带<br>· 社交媒体点评<br>· 周边交通/施工"]
        C2 -->|"低增益+高成本"| P3["P3: 暂缓<br>· 卫星遥感产量<br>· 宏观经济指标"]
    end

    subgraph VALIDATE["Step 4: 验证"]
        P0 --> D1["将 P0 数据补充至 Q2 模型"]
        D1 --> D2["对比: MAE_{有天气} vs MAE_{无天气}"]
        D2 --> D3["验证预期: MAE ↓ X%"]
    end
```

---

## 5. 消融分析计划

| 实验编号 | 移除组件 | 替代方案 | 预期影响 | 验证指标 |
|---------|---------|---------|---------|---------|
| A1 | TimesFM | 仅 LGBM + HBM 双模型 | 冷启动品 MAE ↑, 低频品 MAPE ↑ | MAE, MAPE per frequency tier |
| A2 | HBM | 仅 TimesFM + LGBM | 小品类预测方差 ↑, HBM 收敛诊断 R̂ > 1.1 | posterior_sd, MAE per category |
| A3 | LightGBM | 仅 TimesFM + HBM | 交互特征利用失效, 高频品 MAE ↑ | MAE on top-20 products |
| A4 | SNN 门控 | 固定权重 (w_T:w_L:w_H = 1:1:1) | 特殊日 (节假日) MAPE ↑ | MAPE on holiday subset |
| A5 | DML → OLS | 普通 OLS 估计弹性 | η 偏倚 (Hausman p<0.05 时) | η_OLS vs η_DML, Hausman p-value |
| A6 | 交互特征 | 仅 L1-L3 (无 L5 交互) | LGBM MAE ↑, SHAP 交互值置信度 ↓ | MAE, SHAP interaction rank change |
| A7 | 互信息惩罚 | γ=0 (仅利润目标) | 选品同质化, 品类分布偏斜 | Div(x), profit variance |

---

## 6. 参数汇总表

| 参数 | 值 | 说明 |
|------|-----|------|
| TimesFM context | 1024 | 取最近 1024 天 |
| TimesFM horizon | 7 | 预测未来 7 天 |
| RF max_depth | 4 | 防过拟合, 保持可解释 |
| RF n_estimators | 100 | 集成树数 |
| RF min_samples_leaf | 20 | 最小叶节点样本 |
| SNN β | 0.85 | 泄漏因子 |
| SNN α | 0.20 | 误差容忍度 |
| SNN η | 0.01 | 阈值学习率 |
| SNN ε | 0.01 | 有限差分步长 |
| DML K-fold | 5 | Cross-fitting folds |
| DML α | 0.05 | 显著性水平 |
| SA T_0 | 1000 | 初始温度 |
| SA α | 0.95 | 冷却速率 |
| SA adaptive_warmup | 50 | 连续未改进步数 → 回温 |
| SA parallel_chains | 5 | 并行链数 |
| SA independent_runs | 50 | 独立运行次数 |
| Random seed | 42 | numpy, torch, sklearn |
| λ (penalty weight) | 0.1 | 替代品惩罚权重 |
| θ (MI threshold) | 0.7 | 强替代判定阈值 |
| γ (diversity) | 0.05 | 品类多样性权重 |
| M (Shapley MC) | 2000 | 蒙特卡洛样本数 |
