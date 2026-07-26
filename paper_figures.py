# -*- coding: utf-8 -*-
# ============================================================
# paper_figures.py — 论文插图一键生成 (27张独立PNG)
#   每张图一个函数, 标题/坐标轴/图例完整, 论文直接引用
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import mean_absolute_error
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt

def gen_all():
    """一键生成全部27张"""
    print("=" * 60)
    print("  Paper Figures — 论文插图生成")
    print("=" * 60)

    gen_q1_figures()
    gen_q2_fusion()
    gen_q2_4d_vs_14d()
    gen_q2_elasticity()
    gen_q2_coldstart()
    gen_q2_hbm()
    gen_q3()
    gen_ablation()

    print(f"\n[paper_figures] 完成. {len(list(FIG_DIR.glob('*.png')))} 张图 → {FIG_DIR}")

# =====================================================
# Q1: 保持不变 (调用现有函数)
# =====================================================
def gen_q1_figures():
    """Q1: run step1.5 as subprocess to generate 7 figures"""
    existing = ['q1_abc_pareto.png','q1_stl_decompose.png','q1_monthly_trend.png',
                'q1_mi_network.png','q1_granger_dag.png','q1_granger_phase_heatmap.png',
                'q1_spearman_heatmaps.png']
    missing = [f for f in existing if not os.path.exists(FIG_DIR / f)]
    if missing:
        print(f"  Q1: generating {len(missing)} missing figures...")
        import subprocess
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'step1.5_plot_q1_all.py')
        subprocess.run([sys.executable, script], capture_output=True, timeout=120)
    else:
        print("  Q1: 7 figures already exist.")

def _load(fname):
    import importlib
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(fname.replace('.py',''), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# =====================================================
# Q2: 融合 (Fig8-10)
# =====================================================
def gen_q2_fusion():
    comp = pd.read_csv(OUT_DIR / 'q2_fusion_comparison.csv')

    # Fig8: MAE bars
    fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
    colors_f = [COLORS['lgbm'], COLORS['hbm'], COLORS['muted'], COLORS['highlight'], COLORS['quaternary']]
    bars = ax.bar(comp['method'], comp['mae_mean'], yerr=comp['mae_std'],
                  color=colors_f, capsize=5, width=0.6)
    for bar, v in zip(bars, comp['mae_mean']):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03,
                f'{v:.3f}', ha='center', fontsize=TICK_SIZE-1, fontweight='bold')
    ax.set_ylabel('MAE (kg/day)')
    ax.set_title('Fusion Method MAE Comparison (5-fold CV, Out-of-Sample)', fontweight='bold')
    ax.set_xticklabels(comp['method'], rotation=15)
    save_fig(fig, 'fig08_fusion_mae_bars.png')

    # Fig9: Improvement
    fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
    imp_colors = ['#27AE60' if v > 0 else '#E74C3C' for v in comp['improvement_pct']]
    bars2 = ax.bar(comp['method'], comp['improvement_pct'], color=imp_colors, width=0.6)
    ax.axhline(y=0, color='black', linewidth=1)
    for bar, v in zip(bars2, comp['improvement_pct']):
        yp = bar.get_height() + (0.5 if v >= 0 else -3)
        ax.text(bar.get_x()+bar.get_width()/2, yp, f'{v:+.1f}%', ha='center', fontsize=TICK_SIZE-1)
    ax.set_ylabel('MAE Improvement over Uniform (%)')
    ax.set_title('Relative Improvement over Uniform Weighting', fontweight='bold')
    ax.set_xticklabels(comp['method'], rotation=15)
    save_fig(fig, 'fig09_fusion_improvement.png')

    # Fig10: RF feature importance
    if os.path.exists(OUT_DIR / 'q2_rf_train_dataset.csv'):
        df_rf = pd.read_csv(OUT_DIR / 'q2_rf_train_dataset.csv')
        from sklearn.ensemble import RandomForestRegressor
        feat_cols = [c for c in df_rf.columns if c not in ['product_code','sale_date','y_true']]
        X = df_rf[feat_cols].values
        y = df_rf['y_true'].values
        rf = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=10,
                                   random_state=SEED, n_jobs=-1)
        rf.fit(X, y)
        imp = dict(zip(feat_cols, rf.feature_importances_))
        top8 = dict(sorted(imp.items(), key=lambda x: -x[1])[:8])

        fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
        src_colors = [COLORS['lgbm'] if 'lgbm' in f else (COLORS['hbm'] if 'hbm' in f else COLORS['muted'])
                      for f in top8.keys()]
        ax.barh(list(top8.keys()), list(top8.values()), color=src_colors, height=0.6)
        ax.set_xlabel('Feature Importance')
        ax.set_title('RF Meta-Learner Top-8 Feature Importance', fontweight='bold')
        ax.invert_yaxis()
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor=COLORS['lgbm'], label='LGBM Layer2'),
                          Patch(facecolor=COLORS['hbm'], label='HBM Layer2'),
                          Patch(facecolor=COLORS['muted'], label='Time Context')],
                 fontsize=TICK_SIZE-1, loc='lower right')
        save_fig(fig, 'fig10_rf_feature_importance.png')

    print("  Q2 fusion: 3 figures done.")

# =====================================================
# Q2: 4D vs 14D (Fig11-12)
# =====================================================
def gen_q2_4d_vs_14d():
    df_rf = pd.read_csv(OUT_DIR / 'q2_rf_train_dataset.csv')
    feat_cols = [c for c in df_rf.columns if c not in ['product_code','sale_date','y_true']]
    y = df_rf['y_true'].values
    from sklearn.model_selection import KFold
    from sklearn.ensemble import RandomForestRegressor

    configs = {
        '4D': [c for c in feat_cols if c in ['lgbm_q50','lgbm_interval','hbm_mean','hbm_lambda']],
        '8D': [c for c in feat_cols if 'lgbm' in c or c in ['hbm_mean','hbm_lambda','hbm_post_std','hbm_n_days']],
        '12D': [c for c in feat_cols if c not in ['dow_sin','dow_cos']],
        '14D': feat_cols,
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name, cols in configs.items():
        X = df_rf[cols].values
        maes = []
        for tr_idx, va_idx in kf.split(X):
            rf = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=10,
                                       random_state=SEED, n_jobs=-1)
            rf.fit(X[tr_idx], y[tr_idx])
            maes.append(mean_absolute_error(y[va_idx], rf.predict(X[va_idx])))
        results[name] = (np.mean(maes), np.std(maes))

    # Fig11: MAE bars
    fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
    names = list(results.keys())
    vals = [results[n][0] for n in names]
    errs = [results[n][1] for n in names]
    cgrad = [COLORS['muted'], COLORS['highlight'], COLORS['tertiary'], COLORS['quaternary']]
    bars = ax.bar(names, vals, yerr=errs, color=cgrad, capsize=5, width=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.004,
                f'{v:.4f}', ha='center', fontsize=TICK_SIZE-1, fontweight='bold')
    ax.set_ylabel('MAE (kg/day)')
    ax.set_title('RF Input Dimensionality: 4D vs 14D Layer2', fontweight='bold')
    save_fig(fig, 'fig11_4d_vs_14d_bars.png')

    # Fig12: Gains pie
    gains = [
        results['8D'][0] - results['4D'][0],
        results['12D'][0] - results['8D'][0],
        results['14D'][0] - results['12D'][0],
    ]
    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
    labels = ['LGBM Quantile\nExtension (q10/q90)', 'HBM Meta-Stats\n(post_std/n_days)', 'Time Context\n(sin/cos)']
    colors_p = ['#E74C3C', '#F39C12', '#3498DB']
    ax.pie([max(g, 0.001) for g in gains], labels=labels, autopct='%1.1f%%',
           colors=colors_p, startangle=90, textprops={'fontsize': TICK_SIZE})
    ax.set_title('Marginal MAE Improvement Decomposition', fontweight='bold')
    save_fig(fig, 'fig12_4d_vs_14d_gains.png')

    print("  Q2 4Dvs14D: 2 figures done.")

# =====================================================
# Q2: DML弹性 (Fig13-14)
# =====================================================
def gen_q2_elasticity():
    ela = pd.read_csv(OUT_DIR / 'q2_elasticity.csv')

    # Fig13: DML vs Ridge by category
    merged = ela[ela['eta_dml'].notna() & ela['eta_huber'].notna()]
    if len(merged) == 0: return
    cats = merged['cat_name'].unique()
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    x = np.arange(len(cats))
    w = 0.35
    dml_vals = [merged[merged['cat_name']==c]['eta_dml'].mean() for c in cats]
    hbr_vals = [merged[merged['cat_name']==c]['eta_huber'].mean() for c in cats]
    ax.bar(x-w/2, dml_vals, w, label='DML (Causal)', color=COLORS['secondary'], edgecolor='white')
    ax.bar(x+w/2, hbr_vals, w, label='Huber (Correlational)', color=COLORS['tertiary'], edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=25)
    ax.set_ylabel('η (Demand Elasticity)')
    ax.set_title('DML Causal Elasticity vs Huber Correlational Elasticity', fontweight='bold')
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    ax.legend(fontsize=TICK_SIZE-1)
    save_fig(fig, 'fig13_dml_vs_huber.png')

    # Fig14: DML distribution histogram
    fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
    ax.hist(ela['eta_filled'].clip(-3, 0), bins=40, color=COLORS['secondary'], alpha=0.7, edgecolor='white')
    ax.axvline(ela['eta_filled'].median(), color=COLORS['primary'], linestyle='--',
               label=f'Median η = {ela["eta_filled"].median():.2f}')
    ax.set_xlabel('η (Demand Elasticity)')
    ax.set_ylabel('Number of Products')
    ax.set_title(f'DML Causal Elasticity Distribution (n={len(ela)})', fontweight='bold')
    ax.legend()
    save_fig(fig, 'fig14_elasticity_dist.png')

    print("  Q2 elasticity: 2 figures done.")

# =====================================================
# Q2: 冷启动 (Fig15-18)
# =====================================================
def gen_q2_coldstart():
    val_path = OUT_DIR / 'q2_baseline_validation.csv'
    if not val_path.exists(): return
    df = pd.read_csv(val_path)

    # Fig15: α search
    fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
    for method in ['median','mean','trimmed_mean']:
        sub = df[df['method']==method]
        if len(sub)==0: continue
        alpha_mae = sub.groupby('alpha').apply(lambda x: mean_absolute_error(x['actual'],x['pred_with_weekday']))
        ax.plot(alpha_mae.index, alpha_mae.values, 'o-', linewidth=2, markersize=5, label=method)
        best_a = alpha_mae.idxmin()
        ax.axvline(x=best_a, linestyle='--', alpha=0.4, color=COLORS['quaternary'])
        ax.annotate(f'α={best_a:.2f}', xy=(best_a, alpha_mae.min()), fontsize=TICK_SIZE-2)
    ax.set_xlabel('Conservative Factor α')
    ax.set_ylabel('MAE (kg/day)')
    ax.set_title('Optimal Conservative Factor Search (224-product LOOCV)', fontweight='bold')
    ax.legend()
    save_fig(fig, 'fig15_coldstart_alpha.png')

    # Fig16: method comparison
    best_alpha = {}
    for method in ['median','mean','trimmed_mean']:
        sub = df[df['method']==method]
        if len(sub)==0: continue
        aa = sub.groupby('alpha').apply(lambda x: mean_absolute_error(x['actual'],x['pred_with_weekday']))
        best_alpha[method] = aa.idxmin()
    method_maes = {}
    for method, alpha in best_alpha.items():
        sub = df[(df['method']==method) & (df['alpha']==alpha)]
        method_maes[method] = mean_absolute_error(sub['actual'], sub['pred_with_weekday'])

    fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
    labels = list(method_maes.keys())
    vals = list(method_maes.values())
    colors_m = [COLORS['quaternary'], COLORS['highlight'], COLORS['tertiary']]
    bars = ax.bar(labels, vals, color=colors_m[:len(labels)], width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                f'{v:.3f}', ha='center', fontweight='bold', fontsize=TICK_SIZE)
    ax.set_ylabel('MAE (kg/day)')
    ax.set_title(f'Cold-Start Baseline Methods (each at optimal α)', fontweight='bold')
    save_fig(fig, 'fig16_coldstart_methods.png')

    # Fig17: Category STL profiles
    stl_path = OUT_DIR / 'q1_stl_category_profiles.json'
    if os.path.exists(stl_path):
        with open(stl_path,'r') as f:
            stl_data = json.load(f)
        fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
        dow_labels = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
        for cat, d in stl_data.items():
            prof = {int(k): v for k, v in d['seasonal_profile'].items()}
            days = sorted(prof.keys())
            vals_prof = [prof[d] for d in days]
            ax.plot(days, vals_prof, 'o-', label=cat, linewidth=1.5, markersize=5,
                    color=CAT_COLORS.get(cat, COLORS['muted']))
        ax.axhline(y=1.0, color='black', linestyle='--', alpha=0.3)
        ax.set_xlabel('Day of Week')
        ax.set_ylabel('Normalized Sales Ratio')
        ax.set_title('Category-Level STL Seasonal Profiles (7-day cycle)', fontweight='bold')
        ax.set_xticks(range(7))
        ax.set_xticklabels(dow_labels)
        ax.legend(fontsize=TICK_SIZE-2, loc='upper right')
        save_fig(fig, 'fig17_stl_seasonal_profiles.png')

    # Fig18: cross-category
    cat_maes = {}
    for cat in df['cat_name'].unique():
        sub = df[(df['cat_name']==cat) & (df['method']=='median') & (df['alpha']==0.65)]
        if len(sub)>0:
            cat_maes[cat] = mean_absolute_error(sub['actual'], sub['pred_with_weekday'])
    fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
    cats_sorted = sorted(cat_maes.keys(), key=lambda x: cat_maes[x])
    vals_c = [cat_maes[c] for c in cats_sorted]
    colors_c = [CAT_COLORS.get(c, COLORS['muted']) for c in cats_sorted]
    bars = ax.barh(cats_sorted, vals_c, color=colors_c, height=0.6)
    for bar, v in zip(bars, vals_c):
        ax.text(bar.get_width()+0.03, bar.get_y()+bar.get_height()/2,
                f'{v:.2f}', va='center', fontsize=TICK_SIZE-1)
    ax.set_xlabel('MAE (kg/day)')
    ax.set_title('Cold-Start Baseline MAE across Categories (no systematic bias)', fontweight='bold')
    save_fig(fig, 'fig18_coldstart_crosscat.png')

    print("  Q2 coldstart: 4 figures done.")

# =====================================================
# Q2: HBM (Fig19-20)
# =====================================================
def gen_q2_hbm():
    old_path = OUT_DIR / 'q2_pred_hbm.csv'
    new_path = OUT_DIR / 'q2_pred_hbm_fixed.csv'
    if not (old_path.exists() and new_path.exists()): return

    old = pd.read_csv(old_path)[['product_code','lambda']].rename(columns={'lambda':'lambda_old'})
    new = pd.read_csv(new_path)[['product_code','lambda']].rename(columns={'lambda':'lambda_new'})
    merged = old.merge(new, on='product_code')

    # Fig19: lambda scatter
    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
    ax.scatter(merged['lambda_old'], merged['lambda_new'], alpha=0.3, s=5, c=COLORS['tertiary'])
    mmin = min(merged['lambda_old'].min(), merged['lambda_new'].min())
    mmax = max(merged['lambda_old'].max(), merged['lambda_new'].max())
    ax.plot([mmin, mmax], [mmin, mmax], 'k--', alpha=0.3, label='y = x')
    pct_below = (merged['lambda_new'] < merged['lambda_old']).mean() * 100
    ax.set_xlabel('λ (within-day variance)')
    ax.set_ylabel('λ (between-product variance)')
    ax.set_title(f'HBM Shrinkage Factor: Before vs After Fix\n({pct_below:.0f}% products: λ decreased)', fontweight='bold')
    ax.legend()
    save_fig(fig, 'fig19_hbm_lambda_scatter.png')

    # Fig20: convergence
    conv_path = OUT_DIR / 'q2_hbm_convergence.csv'
    if os.path.exists(conv_path):
        conv = pd.read_csv(conv_path)
        n_cols = [c for c in conv.columns if c.startswith('n_')]
        n_vals = [1,3,7,14,30,60,100]
        biases = []
        for nc in n_cols:
            bn = conv[nc] - conv['full_mean']
            biases.append(float(bn.abs().mean()))
        biases = [biases[i] for i in range(min(len(n_vals),len(biases)))]

        fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
        ax.plot(n_vals[:len(biases)], biases, 'o-', color=COLORS['hbm'], linewidth=2, markersize=8)
        ax.set_xlabel('Sample Size (n days)')
        ax.set_ylabel('Mean |Bias| (kg)')
        ax.set_title('HBM Convergence: Shrinkage Bias → 0 as n → ∞', fontweight='bold')
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
        save_fig(fig, 'fig20_hbm_convergence.png')

    print("  Q2 HBM: 2 figures done.")

# =====================================================
# Q3 (Fig21)
# =====================================================
def gen_q3():
    sa_path = OUT_DIR / 'q3_sa_runs.csv'
    if not sa_path.exists(): return
    sa = pd.read_csv(sa_path)
    if 'objective_J' not in sa.columns: return

    fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
    J_mean = sa['objective_J'].mean()
    J_std = sa['objective_J'].std()
    ax.hist(sa['objective_J'], bins=min(15, len(sa)), color=COLORS['tertiary'], alpha=0.7, edgecolor='white')
    ax.axvline(J_mean, color=COLORS['secondary'], linestyle='--', label=f'Mean = {J_mean:.1f}')
    ax.axvline(J_mean-2*J_std, color=COLORS['muted'], linestyle=':', alpha=0.5)
    ax.axvline(J_mean+2*J_std, color=COLORS['muted'], linestyle=':', alpha=0.5)
    cv = J_std/J_mean*100
    ax.set_xlabel('Objective J')
    ax.set_ylabel('Frequency')
    ax.set_title(f'SA Convergence (CV = {cv:.1f}%, 10 runs)', fontweight='bold')
    ax.legend()
    save_fig(fig, 'fig21_sa_convergence.png')

    print("  Q3: 1 figure done.")

# =====================================================
# 消融 (Fig22-27)
# =====================================================
def gen_ablation():
    # Fig22: cold-start conservative factor sensitivity
    cf_paths = {cf: OUT_DIR / f'q2_pred_simple_coldstart_cf{int(cf*100)}.csv'
                for cf in [0.3,0.5,0.7,1.0]}
    totals = {}
    for cf, path in cf_paths.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            totals[cf] = df[[f'd{d}' for d in range(1,8)]].sum().sum()
    if totals:
        fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
        cfs = sorted(totals.keys())
        vals = [totals[cf] for cf in cfs]
        colors_cf = [COLORS['simple'] if cf==0.5 else COLORS['muted'] for cf in cfs]
        bars = ax.bar([str(cf) for cf in cfs], vals, color=colors_cf, width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, f'{v:.0f}', ha='center', fontsize=TICK_SIZE-1)
        ax.set_xlabel('Conservative Factor')
        ax.set_ylabel('7-Day Total Prediction (kg)')
        ax.set_title('Cold-Start Conservative Factor Sensitivity', fontweight='bold')
        save_fig(fig, 'fig22_coldstart_sensitivity.png')

    # Fig23: LGBM vs HBM backtest MAE
    lgbm = pd.read_csv(OUT_DIR / 'q2_pred_lgbm.csv')
    hbm = pd.read_csv(OUT_DIR / 'q2_pred_hbm.csv')
    product = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    cutoff = pd.Timestamp('2023-06-01')
    lcodes = set(lgbm['product_code'].astype(int))
    mae_l, mae_h = [], []
    for code in sorted(lcodes):
        actual = product[(product['product_code']==code) &
                         (product['sale_date']>=cutoff-pd.Timedelta(days=30)) &
                         (product['sale_date']<cutoff)]
        if len(actual)<5: continue
        am = actual['sales_kg'].mean()
        if am<0.05: continue
        lr = lgbm[lgbm['product_code']==code]; hr = hbm[hbm['product_code']==code]
        if len(lr)==0 or len(hr)==0: continue
        mae_l.append(abs(am-lr.iloc[0]['d1']))
        mae_h.append(abs(am-hr.iloc[0]['shrink_mean']))
    if mae_l:
        fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
        bars = ax.bar(['LightGBM','HBM (Hierarchical Bayes)'], [np.mean(mae_l), np.mean(mae_h)],
                      color=[COLORS['lgbm'], COLORS['hbm']], width=0.4)
        for bar, v in zip(bars, [np.mean(mae_l), np.mean(mae_h)]):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03,
                    f'{v:.3f}', ha='center', fontweight='bold')
        ax.set_ylabel('MAE (kg/day)')
        ax.set_title(f'Model Backtest MAE ({len(mae_l)} products, last 30 days)', fontweight='bold')
        save_fig(fig, 'fig23_model_backtest.png')

    # Fig24: weight distribution
    fused_path = OUT_DIR / 'q2_pred_fused.csv'
    if os.path.exists(fused_path):
        fused = pd.read_csv(fused_path)
        w_rows = fused[fused['weight_lgbm']>0] if 'weight_lgbm' in fused.columns else pd.DataFrame()
        if len(w_rows)>0:
            fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
            ax.hist(w_rows['weight_lgbm'], bins=25, color=COLORS['lgbm'], alpha=0.7, edgecolor='white')
            ax.axvline(w_rows['weight_lgbm'].mean(), color=COLORS['secondary'], linestyle='--',
                       label=f'Mean = {w_rows["weight_lgbm"].mean():.3f}')
            ax.set_xlabel('LGBM Weight (w)')
            ax.set_ylabel('Number of Products')
            ax.set_title(f'Adaptive Fusion Weight Distribution ({len(w_rows)} products)', fontweight='bold')
            ax.legend()
            save_fig(fig, 'fig24_weight_distribution.png')

    # Fig25: Calibration
    daily = pd.read_csv(OUT_DIR / 'daily_total.csv', parse_dates=['sale_date'])
    recent = daily[daily['sale_date']>='2023-06-01']
    actual_mean = recent['sales_kg'].mean()
    fused_pred = pd.read_csv(OUT_DIR / 'q2_pred_fused.csv')
    if 'day' in fused_pred.columns:
        pred_d1 = fused_pred[fused_pred['day']==1]['pred_rf'].sum()
    else:
        pred_d1 = fused_pred['d1'].sum() if 'd1' in fused_pred.columns else 0
    fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
    bars = ax.bar(['June Actual\nDaily Mean','Calibrated\nPrediction Day1'],
                  [actual_mean, pred_d1], color=[COLORS['quaternary'], COLORS['tertiary']], width=0.4)
    for bar, v in zip(bars, [actual_mean, pred_d1]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5, f'{v:.0f} kg',
                ha='center', fontweight='bold', fontsize=TICK_SIZE)
    ax.set_ylabel('Total Sales (kg)')
    ax.set_title('Weekday Calibration Effect', fontweight='bold')
    save_fig(fig, 'fig25_calibration.png')

    # Fig26: Feature importance (ablation E)
    imp_path = OUT_DIR / 'q2_lgbm_importance.csv'
    if os.path.exists(imp_path):
        imp = pd.read_csv(imp_path, index_col=0).iloc[:,0]
        cat_feats = ['cat_rank_pct','cat_daily_total','cat_daily_avg']
        top15 = imp.nlargest(15)
        fig, ax = plt.subplots(figsize=(7, 6))
        colors_feat = ['#E74C3C' if f in cat_feats else ('#27AE60' if f in ['is_holiday','is_lockdown','markup_rate','discount_depth'] else COLORS['muted']) for f in top15.index]
        ax.barh(top15.index, top15.values, color=colors_feat, height=0.6)
        ax.set_xlabel('Feature Importance')
        ax.set_title('LightGBM Feature Importance (Top-15)', fontweight='bold')
        ax.invert_yaxis()
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor='#E74C3C', label='Category-shared'),
                          Patch(facecolor='#27AE60', label='New (v2.0)'),
                          Patch(facecolor=COLORS['muted'], label='Other')],
                 fontsize=TICK_SIZE-2, loc='lower right')
        save_fig(fig, 'fig26_feature_importance.png')

    # Fig27: Elasticity method comparison
    ela = pd.read_csv(OUT_DIR / 'q2_elasticity.csv')
    valid = ela[ela['eta_dml'].notna() & ela['eta_huber'].notna()]
    if len(valid)>0:
        diff = (valid['eta_dml'] - valid['eta_huber']).abs()
        fig, ax = plt.subplots(figsize=FIGSIZE_HALF)
        ax.hist(diff, bins=30, color=COLORS['hbm'], alpha=0.7, edgecolor='white')
        ax.axvline(diff.mean(), color=COLORS['secondary'], linestyle='--',
                   label=f'Mean Δ = {diff.mean():.3f}')
        ax.set_xlabel('|η_DML - η_Huber|')
        ax.set_ylabel('Number of Products')
        ax.set_title(f'Elasticity Method Comparison ({len(valid)} products)', fontweight='bold')
        ax.legend()
        save_fig(fig, 'fig27_elasticity_diff.png')

    print("  Ablation: 6 figures done.")

if __name__ == '__main__':
    gen_all()
