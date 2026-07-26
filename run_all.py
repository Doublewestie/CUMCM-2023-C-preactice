# -*- coding: utf-8 -*-
# ============================================================
# run_all.py — 全流程一键运行 v2.0
#   路径从 step0_config 导入 (消除硬编码)
#   执行顺序: step0 → step1(Q1) → step2(Q2) → step3(Q3) → step4(Q4) → step5(消融)
# ============================================================
import sys, os, time, warnings, traceback, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path

warnings.filterwarnings('ignore')

from step0_config import *

SUMMARY = []

def load_module(path):
    """从相对路径加载模块, 支持带.的文件名"""
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def run_step(name, func, *args, **kwargs):
    print(f"\n{'='*70}\n  RUNNING: {name}\n{'='*70}")
    t0 = time.time()
    try:
        result = func(*args, **kwargs)
        elapsed = time.time() - t0
        print(f"  OK ({elapsed:.1f}s)")
        SUMMARY.append(f"  [OK] {name} ({elapsed:.1f}s)")
        return result
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  FAILED ({elapsed:.1f}s): {e}")
        traceback.print_exc()
        SUMMARY.append(f"  [FAIL] {name}: {e}")
        return None

BASE = os.path.dirname(os.path.abspath(__file__))

# ================================================================
# Step 0: 预处理
# ================================================================
m0 = load_module(os.path.join(BASE, 'step0_preprocess.py'))
run_step("step0_preprocess", m0.load_and_clean)

# ================================================================
# Step 1: Q1 分布规律与关联关系
# ================================================================
m1_0 = load_module(os.path.join(BASE, 'step1.0_abc_pareto.py'))
run_step("step1.0 ABC Pareto", m1_0.abc_analysis)

m1_1 = load_module(os.path.join(BASE, 'step1.1_stl_decompose.py'))
run_step("step1.1 STL decompose", m1_1.stl_decompose)
run_step("step1.1 Monthly trend", m1_1.monthly_trend)

m1_2 = load_module(os.path.join(BASE, 'step1.2_mutual_info_network.py'))
run_step("step1.2 Mutual info network", m1_2.mutual_info_analysis)

m1_3 = load_module(os.path.join(BASE, 'step1.3_granger_causality.py'))
run_step("step1.3 Granger causality", m1_3.granger_analysis)

m1_4 = load_module(os.path.join(BASE, 'step1.4_spearman_dynamic.py'))
run_step("step1.4 Dynamic Spearman", m1_4.dynamic_spearman)

# ================================================================
# Step 2: Q2 七天补货与定价
# ================================================================
m2_0 = load_module(os.path.join(BASE, 'step2.0_feature_engineering.py'))
run_step("step2.0 Feature engineering", m2_0.build_all_features)

m2_00 = load_module(os.path.join(BASE, 'step2.0.5_hybrid_coldstart.py'))
run_step("step2.0.5 Hybrid cold-start (Simple+Lookalike+EWMA)", m2_00.hybrid_cold_start)

m2_1 = load_module(os.path.join(BASE, 'step2.1_lightgbm_forecast.py'))
run_step("step2.1 LightGBM", m2_1.train_and_predict_lgbm)

m2_2 = load_module(os.path.join(BASE, 'step2.2_hbm_forecast.py'))
run_step("step2.2 HBM shrinkage", m2_2.hbm_shrinkage)

m2_3 = load_module(os.path.join(BASE, 'step2.3_rf_metalearner.py'))
run_step("step2.3 RF Meta-Learner (14D Layer2)", m2_3.run_full)

m2_4 = load_module(os.path.join(BASE, 'step2.4_elasticity.py'))
run_step("step2.4 Elasticity (RidgeCV)", m2_4.estimate_elasticity)

m2_5 = load_module(os.path.join(BASE, 'step2.5_optimization.py'))
run_step("step2.5 Optimization", m2_5.run_optimization)

# ================================================================
# Step 3: Q3 有限空间选品
# ================================================================
m3_0 = load_module(os.path.join(BASE, 'step3.0_penalty_matrix.py'))
run_step("step3.0 Penalty matrix", m3_0.build_penalty_matrix)

m3_1 = load_module(os.path.join(BASE, 'step3.1_sa_search.py'))
run_step("step3.1 SA search", m3_1.sa_search, 10)

m3_2 = load_module(os.path.join(BASE, 'step3.2_rule_extraction.py'))
run_step("step3.2 Rule extraction", m3_2.extract_rules)

# ================================================================
# Step 4: Q4 数据建议
# ================================================================
m4 = load_module(os.path.join(BASE, 'step4.0_suggestions.py'))
run_step("step4.0 Data suggestions", m4.quantitative_data_suggestions)

# ================================================================
# Step 5: 消融实验 (增强版 v2.0)
# ================================================================
m5_full = load_module(os.path.join(BASE, 'step5_ablation_full.py'))

# 保守系数敏感度: 跑多个变体
run_step("step2.0.5S cf=0.3", lambda: load_module(os.path.join(BASE, 'step2.0.5_simple_coldstart.py')).simple_cold_start(0.3))
run_step("step2.0.5S cf=0.5", lambda: load_module(os.path.join(BASE, 'step2.0.5_simple_coldstart.py')).simple_cold_start(0.5))
run_step("step2.0.5S cf=0.7", lambda: load_module(os.path.join(BASE, 'step2.0.5_simple_coldstart.py')).simple_cold_start(0.7))
run_step("step2.0.5S cf=1.0", lambda: load_module(os.path.join(BASE, 'step2.0.5_simple_coldstart.py')).simple_cold_start(1.0))

run_step("step5.0 Ablation A (cold-start)", m5_full.ablation_coldstart)
run_step("step5.1 Ablation B (models)", m5_full.ablation_models)
run_step("step5.2 Ablation C (weights)", m5_full.ablation_weights)
run_step("step5.3 Ablation D (calibration)", m5_full.ablation_calibration)
run_step("step5.4 Ablation E (features)", m5_full.ablation_features)
run_step("step5.5 Ablation F (elasticity)", m5_full.ablation_elasticity)
run_step("step5.6 Ablation G (SA converge)", m5_full.ablation_sa)
run_step("step5.7 Ablation H (TimesFM vs baseline)", m5_full.ablation_timesfm_vs_baseline)

# ================================================================
# Paper Figures: 生成论文插图 (27张独立PNG)
# ================================================================
m_fig = load_module(os.path.join(BASE, 'paper_figures.py'))
run_step("PAPER FIGURES (27 individual figures)", m_fig.gen_all)

# ================================================================
# Final Summary
# ================================================================
print(f"\n{'='*70}")
print(f"  PIPELINE COMPLETE (v2.0)")
print(f"{'='*70}")
for s in SUMMARY:
    print(s)

print(f"\n--- output/ files ({len(list(OUT_DIR.glob('*')))} files) ---")
for f in sorted(OUT_DIR.glob('*')):
    size_kb = f.stat().st_size / 1024
    print(f"  {f.name:45s} {size_kb:>8.1f} KB")

print(f"\n--- figures/ files ({len(list(FIG_DIR.glob('*')))} files) ---")
for f in sorted(FIG_DIR.glob('*')):
    size_kb = f.stat().st_size / 1024
    print(f"  {f.name:45s} {size_kb:>8.1f} KB")
