# -*- coding: utf-8 -*-
"""控制变量实验: 4维 vs 14维 Layer2 输入对RF性能的影响"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt

# 加载已构建好的数据集
df = pd.read_csv(OUT_DIR / 'q2_rf_train_dataset.csv')
print(f"数据: {len(df)}条, {df['product_code'].nunique()}品")

# 4维输入 (模拟旧方案给RF的输入)
FEAT_4D = ['lgbm_q50', 'hbm_mean', 'lgbm_interval', 'hbm_lambda']

# 14维输入 (新方案: 三模型倒数第二层)
FEAT_14D = ['lgbm_q50','lgbm_q10','lgbm_q90','lgbm_interval',
            'hbm_mean','hbm_lambda','hbm_post_std','hbm_conf','hbm_n_days','hbm_cat_mean',
            'dow_norm','month_norm','dow_sin','dow_cos']

# 8维: LGBM(4) + HBM(4)
FEAT_8D = ['lgbm_q50','lgbm_q10','lgbm_q90','lgbm_interval',
           'hbm_mean','hbm_lambda','hbm_post_std','hbm_n_days']

# 12维: 8维 + time(4)
FEAT_12D = FEAT_8D + ['hbm_conf','hbm_cat_mean','dow_norm','month_norm']

def run_experiment(name, feature_cols):
    X = df[feature_cols].values
    y = df['y_true'].values
    
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    mae_list = []
    
    for tr_idx, va_idx in kf.split(X):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        
        rf = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=10,
                                   random_state=SEED, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        preds = rf.predict(X_va)
        mae_list.append(mean_absolute_error(y_va, preds))
    
    mae_avg = float(np.mean(mae_list))
    mae_std = float(np.std(mae_list))
    return mae_avg, mae_std, mae_list

# 运行实验
experiments = {
    '4D (旧方案equiv)': FEAT_4D,
    '8D (LGBM+HBM)': FEAT_8D,
    '12D (8D+time)': FEAT_12D,
    '14D (Layer2全量)': FEAT_14D,
}

print(f"\n{'='*70}")
print(f"  控制变量实验: 输入维度对RF元学习器性能的影响")
print(f"  相同: RF(n=200, depth=6, leaf=10), 5-fold, SEED=42")
print(f"  唯一变量: 输入特征维度")
print(f"{'='*70}")

results = {}
for name, cols in experiments.items():
    mae_avg, mae_std, mae_list = run_experiment(name, cols)
    results[name] = (mae_avg, mae_std, mae_list)
    print(f"  {name:25s}: MAE = {mae_avg:.4f} ± {mae_std:.4f} kg  (feature cols={cols})")

# 相对于4D的改进
base_mae = results['4D (旧方案equiv)'][0]
print(f"\n{'='*70}")
print(f"  相对于4维基线的改善")
print(f"{'='*70}")
for name, (mae, _, _) in results.items():
    delta = base_mae - mae
    pct = delta / base_mae * 100
    arrow = " <<<" if name == min(results, key=lambda x: results[x][0]) else ""
    print(f"  {name:25s}: ΔMAE = {delta:+.4f} kg ({pct:+.1f}%){arrow}")

# 消融: 每个特征组的边际贡献
print(f"\n{'='*70}")
print(f"  消融分解: 每个特征组的边际贡献")
print(f"{'='*70}")

prev_mae = results['4D (旧方案equiv)'][0]
marginal = []

# LGBM扩展: 4D(简单) → 8D(完整LGBM+HBM)
mae_8d = results['8D (LGBM+HBM)'][0]
marginal.append(('LGBM分位数扩展\n(q10/q90)', prev_mae - mae_8d))

# HBM扩展: 8D → 12D  
mae_12d = results['12D (8D+time)'][0]
marginal.append(('HBM元统计扩展\n(conf/cat_mean)', mae_8d - mae_12d))

# Time维度: 12D → 14D
marginal.append(('时间上下文\n(dow/month sin/cos)', mae_12d - results['14D (Layer2全量)'][0]))

# 公式增益: 手写公式(不是RF) vs RF 14D
marginal.append(('RF学习非线性\n(相对于手写公式)', 3.096 - results['14D (Layer2全量)'][0]))

total_gain = sum(m[1] for m in marginal)
for label, gain in marginal:
    pct = gain / total_gain * 100 if total_gain > 0 else 0
    print(f"  {label:30s}: {gain:+.4f} kg  ({gain/base_mae*100:+.1f}% vs 4D)")

# 图表
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Panel 1: MAE bars
ax = axes[0]
names_short = ['4D', '8D', '12D', '14D(Layer2)']
maes_vals = [results[k][0] for k in experiments.keys()]
stds_vals = [results[k][1] for k in experiments.keys()]
colors_bar = [COLORS['muted'], COLORS['highlight'], COLORS['tertiary'], COLORS['quaternary']]
bars = ax.bar(names_short, maes_vals, yerr=stds_vals, color=colors_bar, capsize=5)
for bar, v in zip(bars, maes_vals):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
            f'{v:.4f}', ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('MAE (kg/day)')
ax.set_title('RF MAE vs Input Dimensionality')

# Panel 2: Improvement over 4D
ax2 = axes[1]
improvements = [(results[k][0] - base_mae) / base_mae * 100 for k in experiments.keys()]
colors_imp = ['#95A5A6', '#F39C12', '#3498DB', '#27AE60']
bars2 = ax2.bar(names_short, improvements, color=colors_imp)
for bar, v in zip(bars2, improvements):
    y_pos = bar.get_height() + 0.3 if v >= 0 else bar.get_height() - 2
    ax2.text(bar.get_x() + bar.get_width()/2., y_pos, f'{v:+.1f}%',
            ha='center', fontsize=9)
ax2.axhline(y=0, color='black', linewidth=1)
ax2.set_ylabel('MAE Reduction vs 4D (%)')
ax2.set_title('Improvement over 4-Dimensional Input')

# Panel 3: Marginal contribution breakdown
ax3 = axes[2]
labels_marginal = [m[0] for m in marginal]
gains_marginal = [m[1] for m in marginal]
colors_marginal = ['#E74C3C', '#F39C12', '#3498DB', '#27AE60']
ax3.pie([max(g, 0.001) for g in gains_marginal], labels=labels_marginal,
        autopct='%1.1f%%', colors=colors_marginal, startangle=90,
        textprops={'fontsize': 8})
ax3.set_title('Marginal Gain Decomposition')

fig.tight_layout(pad=1.5, h_pad=2.0, w_pad=2.0)
save_fig(fig, 'ablation_K_4d_vs_14d_comparison.png')
print(f"\n图表: {FIG_DIR / 'ablation_K_4d_vs_14d_comparison.png'}")

# 输出最终对比
print(f"\n{'='*70}")
print(f"  最终结论")
print(f"{'='*70}")
print(f"  4维 → 14维 Layer2: MAE从 {results['4D (旧方案equiv)'][0]:.4f} 降至 {results['14D (Layer2全量)'][0]:.4f}")
print(f"  净改善: {(results['4D (旧方案equiv)'][0] - results['14D (Layer2全量)'][0]):.4f} kg ({(results['4D (旧方案equiv)'][0] - results['14D (Layer2全量)'][0])/results['4D (旧方案equiv)'][0]*100:.1f}%)")

# 写入消融
with open(OUT_DIR / 'ablation_summary.txt', 'a', encoding='utf-8') as f:
    f.write(f'\n=== 消融K: 4维 vs 14维 Layer2 输入对比 ===\n')
    for name, (mae, std, _) in results.items():
        f.write(f'  {name}: MAE={mae:.4f}+/-{std:.4f} kg\n')
    f.write(f'  4D→14D改善: {(results["4D (旧方案equiv)"][0] - results["14D (Layer2全量)"][0]):.4f} kg ({(results["4D (旧方案equiv)"][0] - results["14D (Layer2全量)"][0])/results["4D (旧方案equiv)"][0]*100:.1f}%)\n')
    f.write(f'  边际贡献: LGBM分位数扩展+{marginal[0][1]:.4f}kg, HBM元统计+{marginal[1][1]:.4f}kg, 时间上下文+{marginal[2][1]:.4f}kg\n')
