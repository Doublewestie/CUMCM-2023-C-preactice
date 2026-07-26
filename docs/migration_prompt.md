## meta
- status: building
- last_updated: 2026-07-26 21:10
- project: CUMCM 2023 C题 蔬菜类商品自动定价与补货决策

## Step 1: 加载 project-reference skill

加载 `.opencode/skills/` 下的 skills: `agent-memory`, `math_name`,
加载全局 skills: `data-cleaning`, `feature-engineering`, `exploratory-data-analysis`, `model-evaluation`, `scikit-learn`, `commit-conventions`

---

## Step 2: 阅读全部关键文档

### 必读（项目状态）
- `PLAN.md` — 分阶段实施计划（含完成状态追踪）
- `PLAN_details.md` — 完整数学模型详细实施方案
- `docs/specs/2026-07-16-cumcm2023c-model-design.md` — 完整数学模型设计规格书

### 必读（人类面向总结）
- `docs/sums/sum_1_题目分析与建模方案.md` — 原始建模方案分析
- `docs/sums/sum_2_代码手模型实现方案与最终结果.md` — 代码手完整实现与结果
- `docs/sums/sum_3_项目代码整理与文档恢复.md` — 整理工作记录

### 必读（决策历史）
- `Reference/docs/CONSTITUTION.md` — 项目硬约束速查
- `Reference/docs/INDEX.md` — 论文—代码—文档全映射
- `Reference/docs/Phase1/paper_code_summary.md`
- `Reference/docs/Phase2/paper_code_summary.md`
- `Reference/docs/Phase3/paper_code_summary.md`
- `Reference/docs/Phase4/paper_code_summary.md`

### 速读（了解近期动态）
- `docs/logs/latest_*.log` 最新 2 篇

### 必读（代码现状）
- `step0_config.py` — 全局配置中心（244行）
- `run_all.py` — 全流程入口（30步，一键运行）
- 所有 .py 文件位于 git root，`python run_all.py` 可端到端运行

---

## Step 3: 恢复当前任务上下文

### 已完成（按 Stage 分阶段）

- **Stage 0**: step0_preprocess ✅ | step0_config ✅ | step2.0_feature_engineering ✅ | SNN门控 → 已由 RF元学习器替代
- **Stage 1 (Q1)**: ABC帕累托 ✅ | STL分解 ✅ | 互信息网络+Louvain ✅ | 格兰杰因果 ✅ | Spearman动态相关 ✅ | Q1全图汇总 ✅ | SHAP交互 → 跳过
- **Stage 2 (Q2)**: 冷启动策略(5种) ✅ | LightGBM分位数回归 ✅ | HBM经验贝叶斯收缩 ✅ | RF元学习器融合 ✅ | 弹性估计(RidgeCV+Huber) ✅ | 利润优化 ✅ | 消融实验(8项A-H) ✅
- **Stage 3 (Q3)**: 惩罚矩阵 ✅ | SA搜索 ✅ | 决策树规则提取 ✅ | 灵敏度分析 → 跳过
- **Stage 4 (Q4)**: 量化数据建议 ✅ | 消融综合分析 ✅ | 论文图表(38张) ✅ | 最终答案生成 ✅

### 全文全码状态：30/30 步骤可运行，3分9秒端到端

### 待完成
- 无代码层面遗留项。文档持续维护。

---

## Step 4: 硬约束速查（直接遵守）

- 数据: 退款按日聚合, 批发价 cap[P1,P99], 时间范围 2020.07-2023.07
- 模型: LightGBM + HBM收缩估计 + 冷启动混合策略 + RF元学习器 + RidgeCV弹性 + SA优化
- 代码: math_name 命名规范, 随机种子 42, 每个 .py 独立可运行, 所有文件位于 git root
- 论文: CUMCM 论文格式, 图表 PNG 高DPI, GB/T 7714 引用
- 详见 `Reference/docs/CONSTITUTION.md` 全部约束

---

## Step 5: 回退策略

1. 先读 `Reference/docs/PhaseN/` 三文件 (paper_code_summary + reference_analysis + guidance)
2. 再看 `docs/sums/` 对应总结记录
3. 仍不确定 → 直接提问
