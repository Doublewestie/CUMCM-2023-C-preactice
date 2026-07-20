# -*- coding: utf-8 -*-
# ============================================================
# step2.3_final_comparison.py — 完整对比: RF vs 手写公式 vs 基准
#   用真正的留出验证 (train < 2023-05-01, val: 2023-05-01~06-30)
#   对比5种融合方法 + 冷启动3种路线 + 跨方法一致性
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt

def _build_holdout_meta():
    """
    正确构建留出验证: 
    LGBM用<2023-06-01数据训练, 预测2023-06-01~06-30 (30天)
    → 收集这些预测作为RF元特征
    → RF在这30天数据上训练
    → 最终LGBM用全量数据预测7月
    """
    import lightgbm as lgb
    
    df_features = pd.read_csv(OUT_DIR / 'q2_features.csv', parse_dates=['sale_date'])
    df_hbm = pd.read_csv(OUT_DIR / 'q2_pred_hbm.csv')
    
    available_features = [c for c in FEATURE_COLS if c in df_features.columns]
    
    # HBM字典
    hbm_dict = {}
    for _, r in df_hbm.iterrows():
        hbm_dict[int(r['product_code'])] = {
            'shrink_mean': r['shrink_mean'], 'lambda': r['lambda'],
            'posterior_std': r['posterior_std'], 'confidence': r['confidence'],
            'n_days': int(r['n_days']),
        }
    
    meta_rows = []
    n_products_done = 0
    
    for code, group in df_features.groupby('product_code'):
        if len(group) < MIN_DAYS_LGBM: continue
        h = hbm_dict.get(int(code), {'shrink_mean': group['sales_kg'].mean(), 'lambda': 0.5,
                                      'posterior_std': 5, 'confidence': 0.5, 'n_days': len(group)})
        
        # 训练集: < 2023-06-01
        train_mask = group['sale_date'] < '2023-06-01'
        val_mask = (group['sale_date'] >= '2023-06-01') & (group['sale_date'] < '2023-07-01')
        
        train = group[train_mask]
        val = group[val_mask]
        
        if len(train) < MIN_DAYS_TRAIN or len(val) < 5:
            continue
        
        X_train = train[available_features].values
        y_train = train['sales_kg'].values
        
        # 训练LGBM
        try:
            model_q50 = lgb.LGBMRegressor(**LGBM_Q50_PARAMS)
            model_q50.fit(X_train, y_train)
            model_q10 = lgb.LGBMRegressor(**LGBM_QUANTILE_PARAMS, objective='quantile', alpha=0.1)
            model_q10.fit(X_train, y_train)
            model_q90 = lgb.LGBMRegressor(**LGBM_QUANTILE_PARAMS, objective='quantile', alpha=0.9)
            model_q90.fit(X_train, y_train)
        except:
            continue
        
        # 在验证集上预测 (这是真正的out-of-sample)
        X_val = val[available_features].values
        y_val = val['sales_kg'].values
        
        q50_preds = model_q50.predict(X_val)
        q10_preds = model_q10.predict(X_val)
        q90_preds = model_q90.predict(X_val)
        
        for i in range(len(val)):
            meta_rows.append({
                'product_code': int(code),
                'sale_date': str(val.iloc[i]['sale_date'])[:10],
                'y_true': float(y_val[i]),
                'q50': float(q50_preds[i]),
                'q10': float(q10_preds[i]),
                'q90': float(q90_preds[i]),
                'interval': float(q90_preds[i] - q10_preds[i]),
                'hbm_mean': h['shrink_mean'],
                'hbm_lambda': h['lambda'],
                'hbm_post_std': h['posterior_std'],
                'hbm_conf': h['confidence'],
                'hbm_n_days': h['n_days'],
                'dow': pd.Timestamp(val.iloc[i]['sale_date']).dayofweek,
                'month': pd.Timestamp(val.iloc[i]['sale_date']).month,
            })
        n_products_done += 1
    
    df_meta = pd.DataFrame(meta_rows)
    print(f"[final_cmp] 留出验证: {len(df_meta)}条, {n_products_done}品 (out-of-sample)")
    return df_meta

def run_full_comparison():
    """运行完整对比"""
    # Step 1: 构建真正的留出验证元特征
    df_meta = _build_holdout_meta()
    if len(df_meta) < 100:
        print("[final_cmp] ERROR: 元特征不足, 回退到现有元特征")
        df_meta = pd.read_csv(OUT_DIR / 'q2_pred_lgbm_meta.csv')
    
    df_meta.to_csv(OUT_DIR / 'q2_holdout_meta.csv', index=False)
    
    # Step 2: 构建RF训练集
    feature_names = ['q50','q10','q90','interval','hbm_mean','hbm_lambda',
                     'hbm_post_std','hbm_conf','hbm_n_days','dow','month']
    X = []
    for _, row in df_meta.iterrows():
        X.append([row.get(f, 0) for f in feature_names])
    X = np.array(X)
    y = df_meta['y_true'].values
    
    # Step 3: 5-fold CV评估所有方法
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    
    results_fold = {'lgbm': [], 'hbm': [], 'uniform': [], 'handwritten': [], 'rf': []}
    
    for train_idx, val_idx in kf.split(X):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        
        # LGBM only
        results_fold['lgbm'].append(mean_absolute_error(y_va, X_va[:, 0]))
        # HBM only
        results_fold['hbm'].append(mean_absolute_error(y_va, X_va[:, 4]))
        # Uniform average
        results_fold['uniform'].append(mean_absolute_error(y_va, (X_va[:, 0] + X_va[:, 4]) / 2))
        # Handwritten formula
        hw_preds = []
        for i in range(len(val_idx)):
            idx = val_idx[i]
            q50_v = X[idx, 0]
            hbm_v = X[idx, 4]
            interval_v = X[idx, 3]
            hbm_l = X[idx, 5]
            n_days = X[idx, 8]
            unc = min(interval_v/(abs(q50_v)+1e-6), 1.0)
            suf = min(np.log(max(n_days, 7)/7)/4, 1.0)
            w = 0.5*(1-unc) + 0.3*suf + 0.2*hbm_l
            w = max(0.3, min(0.85, w))
            hw_preds.append(w * q50_v + (1-w) * hbm_v)
        results_fold['handwritten'].append(mean_absolute_error(y_va, hw_preds))
        
        # RF
        rf = RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=10, random_state=SEED)
        rf.fit(X_tr, y_tr)
        rf_preds = rf.predict(X_va)
        results_fold['rf'].append(mean_absolute_error(y_va, rf_preds))
    
    # 平均
    maes = {k: np.mean(v) for k, v in results_fold.items()}
    maes_std = {k: np.std(v) for k, v in results_fold.items()}
    
    print(f"\n{'='*70}")
    print(f"  最终对比结果 (5-fold CV, Out-of-Sample)")
    print(f"{'='*70}")
    for k in ['lgbm','hbm','uniform','handwritten','rf']:
        flag = ' <<< BEST' if maes[k] == min(maes.values()) else ''
        print(f"  {k:15s}: MAE={maes[k]:.3f} ± {maes_std[k]:.3f} kg{flag}")
    
    # Step 4: 冷启动三路线对比
    cold_compare = _compare_coldstart_routes()
    
    # Step 5: 图表
    _plot_final_comparison(maes, maes_std, cold_compare)
    
    # Step 6: 保存
    summary = {
        'fusion_maes': maes, 'fusion_maes_std': maes_std,
        'coldstart': cold_compare,
        'n_samples': len(df_meta),
    }
    import json
    with open(OUT_DIR / 'final_comparison_summary.json', 'w', encoding='utf-8') as f:
        json.dump({k: (v if isinstance(v, dict) else float(v)) for k, v in summary.items()}, f, ensure_ascii=False, indent=2)
    
    # 追加消融总结
    with open(OUT_DIR / 'ablation_summary.txt', 'a', encoding='utf-8') as f:
        f.write(f'\n=== 消融J: RF元学习器 vs 手写公式 (5-fold CV OOS) ===\n')
        for k in ['lgbm','hbm','uniform','handwritten','rf']:
            f.write(f'  {k}: MAE={maes[k]:.3f}±{maes_std[k]:.3f} kg\n')
        best = min(maes, key=maes.get)
        f.write(f'  最优: {best} (MAE={maes[best]:.3f})\n')
        f.write(f'  RF vs 手写公式: ΔMAE={maes["handwritten"]-maes["rf"]:.3f}kg ({(maes["handwritten"]-maes["rf"])/max(maes["handwritten"],1e-6)*100:.1f}%)\n')
        if cold_compare:
            f.write(f'\n=== 消融I: 冷启动三路线对比 (跨方法一致性) ===\n')
            for line in cold_compare.get('text_summary', []):
                f.write(f'  {line}\n')
    
    return maes, cold_compare

def _compare_coldstart_routes():
    """对比三种冷启动路线 + 跨方法一致性评估"""
    routes = {}
    for fname, label in [('q2_pred_lookalike_pca.csv', 'PCA Look-alike'),
                          ('q2_pred_lookalike_rf.csv', 'RF Look-alike'),
                          ('q2_pred_hbm_stl.csv', 'HBM+STL Trend'),
                          ('q2_pred_simple_coldstart.csv', 'Baseline(CatMean)')]:
        path = OUT_DIR / fname
        if os.path.exists(path):
            df = pd.read_csv(path)
            routes[label] = df
    
    if len(routes) < 2:
        return {'text_summary': ['冷启动路线数据不完整']}
    
    # 计算跨方法一致性
    all_codes = set()
    for df in routes.values():
        all_codes |= set(df['product_code'])
    
    consistency_results = []
    for code in sorted(all_codes):
        preds = {}
        for label, df in routes.items():
            row = df[df['product_code'] == code]
            if len(row) > 0:
                avg_pred = np.mean([row.iloc[0][f'd{d}'] for d in range(1, 8)])
                preds[label] = avg_pred
        
        if len(preds) >= 2:
            vals = list(preds.values())
            cv = np.std(vals) / (np.mean(vals) + 1e-6)
            consistency_results.append({
                'product_code': int(code),
                'mean_pred': np.mean(vals),
                'std_pred': np.std(vals),
                'cv': cv,
                'confidence': 'HIGH' if cv < 0.2 else ('MED' if cv < 0.5 else 'LOW'),
            })
    
    df_consist = pd.DataFrame(consistency_results)
    df_consist.to_csv(OUT_DIR / 'q2_coldstart_consistency.csv', index=False)
    
    text_lines = [
        f'跨方法一致性评估 ({len(consistency_results)}品):',
    ]
    for _, r in df_consist.iterrows():
        text_lines.append(f'  品{int(r["product_code"])}: mean={r["mean_pred"]:.2f}kg, CV={r["cv"]:.2f}, 置信度={r["confidence"]}')
    
    return {
        'text_summary': text_lines,
        'consistency': consistency_results,
    }

def _plot_final_comparison(maes, maes_std, cold_compare):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Panel 1: 5 methods MAE with error bars
    ax = axes[0][0]
    methods = ['lgbm','hbm','uniform','handwritten','rf']
    labels = ['LGBM', 'HBM', 'Uniform', 'Handwritten', 'RF Meta']
    vals = [maes[m] for m in methods]
    stds = [maes_std[m] for m in methods]
    colors_bar = [COLORS['lgbm'], COLORS['hbm'], COLORS['muted'], COLORS['highlight'], COLORS['quaternary']]
    bars = ax.bar(labels, vals, yerr=stds, color=colors_bar, capsize=5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{v:.3f}', ha='center', va='bottom', fontsize=TICK_SIZE-1, fontweight='bold')
    ax.set_ylabel('MAE (kg/day)')
    ax.set_title('Fusion Methods: 5-Fold CV OOS MAE')

    # Panel 2: Improvement %
    ax2 = axes[0][1]
    baseline = maes['uniform']
    improvements = {m: (baseline - maes[m])/max(baseline,1e-6)*100 for m in methods}
    imp_vals = [improvements[m] for m in methods]
    colors_imp = ['green' if v > 0 else 'red' for v in imp_vals]
    bars2 = ax2.bar(labels, imp_vals, color=colors_imp)
    ax2.axhline(y=0, color='black', linewidth=1)
    for bar, v in zip(bars2, imp_vals):
        y_pos = bar.get_height() + (0.5 if v >= 0 else -2)
        ax2.text(bar.get_x() + bar.get_width()/2., y_pos,
                f'{v:+.1f}%', ha='center', fontsize=TICK_SIZE-1)
    ax2.set_ylabel('MAE Improvement vs Uniform (%)')
    ax2.set_title('Relative Improvement over Uniform Weighting')

    # Panel 3: Cold-start route comparison (if data available)
    ax3 = axes[1][0]
    routes_dir = OUT_DIR
    cold_files = {
        'PCA\nLook-alike': 'q2_pred_lookalike_pca.csv',
        'RF\nLook-alike': 'q2_pred_lookalike_rf.csv',
        'HBM\n+STL': 'q2_pred_hbm_stl.csv',
        'CatMean\nBaseline': 'q2_pred_simple_coldstart.csv',
    }
    cold_totals = {}
    for label, fname in cold_files.items():
        path = routes_dir / fname
        if os.path.exists(path):
            df = pd.read_csv(path)
            total = df[[f'd{d}' for d in range(1,8)]].sum().sum()
            cold_totals[label] = total
    
    if cold_totals:
        colors_cold = [COLORS['tertiary'], COLORS['quaternary'], COLORS['hbm'], COLORS['simple']]
        bars3 = ax3.bar(list(cold_totals.keys()), list(cold_totals.values()),
                        color=colors_cold[:len(cold_totals)])
        add_value_labels(ax3, bars3, fmt='{:.0f}')
        ax3.set_ylabel('7-Day Total Predicted (kg)')
        ax3.set_title('Cold-Start: Route Comparison (5 products)')

    # Panel 4: HBM convergence curve
    ax4 = axes[1][1]
    conv_path = OUT_DIR / 'q2_hbm_convergence.csv'
    if os.path.exists(conv_path):
        conv = pd.read_csv(conv_path)
        n_cols = [c for c in conv.columns if c.startswith('n_')]
        n_labels = []
        biases = []
        for c in n_cols:
            n_str = c.replace('n_', '')
            try:
                bias = (conv[c] - conv['full_mean']).abs().mean()
                n_labels.append(n_str)
                biases.append(bias)
            except:
                pass
        if biases:
            ax4.plot(n_labels, biases, 'o-', color=COLORS['hbm'], linewidth=2, markersize=8)
            ax4.set_xlabel('Sample Size (n)')
            ax4.set_ylabel('Mean |Bias| (kg)')
            ax4.set_title('HBM Convergence: Shrinkage Bias vs Sample Size')
            ax4.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    
    fig.tight_layout(pad=1.5, h_pad=2.0, w_pad=2.0)
    save_fig(fig, 'final_comparison_dashboard.png')

if __name__ == '__main__':
    run_full_comparison()
