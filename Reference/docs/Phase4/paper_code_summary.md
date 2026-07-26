# Phase 4 — paper_code_summary

> Q4: 数据采集建议 + 跨题消融分析 + 论文整合
> 论文公式 → 代码位置映射

## 论文公式

| 公式编号 | 数学表达 | 物理意义 | 代码文件 | 函数名/行号 |
|---------|---------|---------|---------|-----------|
| — | SCM 因果 DAG | 识别数据缺口 | step4.0 | `build_causal_dag()` / graphviz |
| (4-1) | $\phi_d \approx \frac{1}{M}\sum[\text{MAE}(S_m\cup\{d\}) - \text{MAE}(S_m)]$ | 数据 Shapley 值 | step4.1 | `data_shapley_value()` |
| (4-2) | $\text{Priority} = \phi / \text{Cost}$ | 优先级排序 | step4.1 | `priority_ranking()` |
| — | 消融对比 MAE/MAPE | 各组件贡献度 | step5.0 | `ablation_analysis()` |

## 数据文件

| 文件 | 格式 | 内容 | 生产者 | 消费者 |
|------|------|------|--------|--------|
| `causal_dag.png` | PNG | SCM 因果有向无环图 | step4.0 | 论文用图 |
| `data_shapley_ranking.csv` | CSV | 候选数据 φ + Cost + Priority | step4.1 | 论文表格 |
| `priority_matrix.png` | PNG | 优先级 2×2 矩阵图 | step4.1 | 论文用图 |
| `weather_validation_comparison.png` | PNG | MAE 对比 (有/无天气) | step4.2 | 论文用图 |
| `ablation_full_report.csv` | CSV | 7 个消融实验完整结果 | step5.0 | step5.1, 论文表格 |
| `paper_figures/*.pdf` | PDF | 论文用全部图表 (300dpi) | step5.1 | 论文 |

## 外部数据采集计划

| 数据类型 | 获取途径 | 成本 | 预期增益 |
|---------|---------|------|---------|
| 天气 (温度/降水/日照) | Visual Crossing API (免费层 1000 次/天) | 低 (1) | 中-高 |
| 节假日日历 + 调休 | Python `chinese_calendar` 包 | 低 (1) | 高 |
| 本地菜价指数 | 商务部"全国农产品商务信息公共服务平台" | 低 (1) | 中 |
| 疫情封控时间线 | 公开新闻 + Wikipedia | 低 (1) | 高 (2020-2023) |
| 客流热力图 | IoT 传感器部署 (成本高) | 高 (3) | 中-高 |
| 竞品价格 | 人工采集 / 爬虫 | 中 (2) | 高 |
| 会员消费画像 | 现有的会员系统 | 低 (1) (已有) | 中 |
| 社交媒体点评 | 公开 API (如大众点评) | 低 (1) | 低 |
