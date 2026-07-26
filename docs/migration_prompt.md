## meta
- status: active
- last_updated: 2026-07-16 15:00
- project: CUMCM 2023 C题 蔬菜类商品自动定价与补货决策

## Step 1: 加载 project-reference skill

加载 `.opencode/skills/` 下的 skills: `agent-memory`, `math_name`, 
加载全局 skills: `data-cleaning`, `feature-engineering`, `exploratory-data-analysis`, `model-evaluation`, `scikit-learn`, `timesfm-forecasting`，`commit-conventions`

---

## Step 2: 阅读全部关键文档

### 必读（项目状态）
- `Code/docs/specs/2026-07-16-cumcm2023c-model-design.md`
- `Code/PLAN.md`

### 必读（决策历史）
- `Reference/docs/CONSTITUTION.md`
- `Reference/docs/INDEX.md`
- `Reference/sums/` (按时间序全部)
- `Reference/docs/Phase1/paper_code_summary.md`
- `Reference/docs/Phase2/paper_code_summary.md`
- `Reference/docs/Phase3/paper_code_summary.md`
- `Reference/docs/Phase4/paper_code_summary.md`

### 速读（了解近期动态）
- `Code/docs/logs/latest_*.log` 最新 3 篇

### 必读（代码现状）
- 运行 `python -m pytest` 获取测试数（如有）
- 检查 `Code/step0_config.py` 获取全局配置

---

## Step 3: 恢复当前任务上下文

### 已完成（按 Phase 分阶段）

- Stage 0: 文档体系初始化完成，PLAN.md 已建立

### 待完成

- Stage 0.1: `step0_preprocess.py` — 数据预处理流水线
- Stage 0.2: `step0_feature_engineering.py` — 特征工程 L1-L5
- Stage 0.3: `step0_config.py` — 全局参数与路径配置
- Stage 0.4: `step0_snn_gate.py` — SNN 自学习门控算法
- Stage 1: Q1 关联分析模型 (step1.0 ~ step1.5)
- Stage 2: Q2 预测与定价模型 (step2.0 ~ step2.6)
- Stage 3: Q3 选品优化模型 (step3.0 ~ step3.4)
- Stage 4: Q4 数据建议 + 消融 + 论文 (step4.0 ~ step5.1)

---

## Step 4: 硬约束速查（直接遵守）

- 数据: 退款按日聚合, 批发价 cap[P1,P99], 时间范围 2020.07-2023.07
- 模型: 三模型集成 + RF Stacking + DML 因果弹性 + NSGA-II/SA 优化
- 代码: math_name 命名规范, 随机种子 42, 每个 .py 独立可运行
- 论文: CUMCM 论文格式, 图表 300dpi PDF, GB/T 7714 引用
- 详见 `Reference/docs/CONSTITUTION.md` 全部约束

---

## Step 5: 回退策略

1. 先读 `Reference/docs/PhaseN/` 三文件 (paper_code_summary + reference_analysis + guidance)
2. 再看 `Reference/sums/` 对应学习记录
3. 仍不确定 → 直接提问
