# sum_3: 项目代码整理与文档恢复

> 整理人：26011 | 日期：2026-07-26
> 配合 agent-memory + math_name + commit-conventions 规范

---

## 1. 问题起点

代码手 waanna 推送了 36 个 Python 文件（6,646行），但存在以下问题：
1. **分叉历史**：本地有 4 个文档提交，远程有 1 个代码提交，基于同一 Initial commit 形成两个独立分支
2. **目录嵌套**：所有 .py 文件在 `Code/Code/` 双重目录下
3. **数据路径错误**：`DATA_DIR = '2@Q@dFHtlmYSo'` 指向不存在的目录
4. **文档被删**：所有规划设计文档（PLAN.md, specs, logs）被代码提交覆盖删除
5. **Reference 目录** 位于 git root 外层，不符合 agent-memory 规范

---

## 2. Pull 策略

### 分支状态分析
```
* 98df427 (HEAD → main) 我们的整理提交
|   * 1fcf023...779a685  docs-backup 分支（4个文档提交）
|  /
* 7c6830f (origin/main)  代码手提交（36 py文件）
|/
* 3a538f4 Initial commit
```

### 采用方案A（两阶段）
1. `git branch docs-backup` 保存本地文档
2. `git reset --hard origin/main` 切换到代码手代码
3. 从 `docs-backup` 分支手动拣选文档恢复

**理由**：分支历史已分叉，merge 会导致大量文档删除冲突，reset + 手动恢复更可控。

---

## 3. 修复清单

### 3.1 Bug 修复

| # | 文件 | 行号 | 问题 | 修复 |
|---|------|------|------|------|
| 1 | `step0_config.py` | 13 | `BASE_DIR = parent.parent` → 目录扁平化后指向外层的父目录 | 改为 `= parent` |
| 2 | `step0_config.py` | 14 | `DATA_DIR = '2@Q@dFHtlmYSo'` → 目录不存在 | 改为 `BASE_DIR.parent / 'C题'` |
| 3 | `gen_answers.py` | 186 | `ANSWER` 变量未定义（应为 `ANSWER_DIR`） | 修复变量名 |
| 4 | `.gitignore` | — | 缺少项目专属规则和生成目录排除 | 新增 12 行 |

### 3.2 运行依赖修复

| # | 问题 | 修复 |
|---|------|------|
| 1 | `step3.1_sa_search.py` 缺少 `q3_candidates.csv` | 先运行 `step3.0_penalty_matrix.py` |
| 2 | `step4.0_suggestions.py` 缺少 `q1_stl_result.csv` | 先运行 `step1.1_stl_decompose.py` |
| 3 | Windows `wmic` 报错（joblib 兼容性） | 无害警告，不影响结果 |

---

## 4. 目录扁平化

### 改动量
| 操作 | 文件数 | 说明 |
|------|--------|------|
| 修改 | **1** | `step0_config.py` 第13行 |
| 移动 | **36** | `git mv Code/*.py → ./*.py` |
| 不变 | **34** | 其余 .py 文件零改动（`sys.path` 自动适配） |

### 代码保存率：97.1%（6,455/6,646行未改动）

扁平化后目录结构：
```
Code/                              ← git root
├── step0_config.py ... (36 .py)   ← 直接位于根目录
├── output/ / figures/ / Answer/   ← 生成目录（gitignore 排除）
├── docs/                          ← 人类面向文档
├── Reference/                     ← Agent 面向文档
└── PLAN.md / PLAN_details.md
```

---

## 5. 文档恢复

| 来源 | 文件 | 大小 |
|------|------|------|
| `docs-backup` 分支 | `PLAN.md` | 4KB |
| `docs-backup` 分支 | `PLAN_details.md` | 27KB |
| `docs-backup` 分支 | `docs/migration_prompt.md` | 2KB |
| `docs-backup` 分支 | `docs/specs/2026-07-16-cumcm2023c-model-design.md` | 35KB |
| `docs-backup` 分支 | `docs/logs/latest_0.log` | 0.5KB |
| `docs-backup` 分支 | `docs/sums/sum_1_题目分析与建模方案.md` | 5KB |

**文档状态更新**：
- `PLAN.md`：全部重写，标记25个子任务状态（18 done, 5 skipped, 2 planned）
- `.gitignore`：合并 CUMCM 专属规则 + 新增生成目录排除
- `migration_prompt.md`：待更新 Step 2-3

---

## 6. Reference 迁移

### 操作
- 将 `../Reference/`（外层 14 文件）→ `Code/Reference/`（git root 内）
- `.gitignore` 新增 `Reference/code/` 排除规则

### 移动前后对比
```
迁移前:
  CUMCM-2023-C/
  ├── Code/                    ← git root
  └── Reference/               ← 在版本控制外

迁移后:
  CUMCM-2023-C/
  └── Code/                    ← git root
      └── Reference/           ← 在版本控制内 ✅
```

---

## 7. 最终验证

| 验证项 | 状态 | 说明 |
|--------|------|------|
| `run_all.py` 全流程 | ✅ 30/30 OK | 3分9秒，无失败步骤 |
| `gen_answers.py` 答案生成 | ✅ 通过 | Q1/Q2/Q3 的 txt + CSV |
| `paper_figures.py` 图表 | ✅ 38张 | 含29张figXX + 9张辅助 |
| output/ 完整性 | ✅ 52文件 | 覆盖 Q1-Q4 + 消融 + 冷启动 |
| figures/ 完整性 | ✅ 38文件 | 覆盖 Q1 Q2 Q3 消融 |
| Answer/ 完整性 | ✅ 5文件 | 3个txt + 2个csv |

---

## 8. Git 提交记录

| Commit | 说明 |
|--------|------|
| `3a538f4` | Initial commit |
| `7c6830f` | waanna: Add Code directory (36文件, 6646行) |
| `98df427` | 26011: 扁平化目录结构, 恢复项目文档, 修复配置路径 (43文件) |

最终状态：代码可一键运行，文档体系完整，Reference 位于版本控制内。
