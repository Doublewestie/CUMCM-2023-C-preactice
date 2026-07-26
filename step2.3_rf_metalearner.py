# -*- coding: utf-8 -*-
# ============================================================
# step2.3_rf_metalearner.py — RF元学习器融合 (三模型倒数第二层)
# 
#   接口标准化:
#     LGBM Layer2  → q2_lgbm_layer2.csv  (每品每天: q10/q50/q90/interval)
#     HBM  Layer2  → q2_hbm_layer2.csv   (每品: shrink_mean/lambda/post_std/...)
#     Cold Layer2  → q2_cold_layer2.csv   (每品: scale_pca/scale_rf/scale_hbm/...)
#
#   RF训练:
#     X = [LGBM_7days_24dims] ++ [HBM_6dims] ++ [time_3dims] = 33维
#     y = 实际销量
#     → 训练RF → 7天预测
#
#   对比:
#     手写公式(0.5/0.3/0.2) vs 均匀权重 vs RF元学习器 → MAE + 图表
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt

# =============================================
# Part 0: 生成标准化Layer2文件
# =============================================

def build_hbm_layer2():
    """HBM倒数第二层: 每品的元统计量 → q2_hbm_layer2.csv"""
    hbm = pd.read_csv(OUT_DIR / 'q2_pred_hbm.csv')
    cold_ctx_path = OUT_DIR / 'cold_start_context.csv'
    
    # 补充冷启动品
    if os.path.exists(cold_ctx_path):
        cold_ctx = pd.read_csv(cold_ctx_path)
        cat_means = hbm.groupby('cat_name')['shrink_mean'].median()
        global_mean = hbm['shrink_mean'].median()
        for _, cold in cold_ctx.iterrows():
            cat = cold['cat_name']
            cat_mean = cat_means.get(cat, cold['cat_avg_sales'])
            new_row = {
                'product_code': int(cold['product_code']), 'cat_name': cat,
                'raw_mean': 0.0, 'shrink_mean': round(0.9*cat_mean + 0.1*global_mean, 2),
                'lambda': HBM_COLD_LAMBDA, 'n_days': 0,
                'posterior_std': round(cold['cat_std_sales'], 2), 'confidence': 0.1,
                'cat_mean': cat_mean, 'cat_std': cold['cat_std_sales'],
            }
            hbm = pd.concat([hbm, pd.DataFrame([new_row])], ignore_index=True)
    
    # 扩展为layer2格式 (每品一行)
    layer2 = hbm[['product_code','cat_name','shrink_mean','lambda','posterior_std',
                   'confidence','n_days','raw_mean']].copy()
    layer2['n_days_norm'] = layer2['n_days'] / 365.0
    layer2['cat_mean'] = hbm.groupby('cat_name')['shrink_mean'].transform('median')
    layer2['cat_std'] = hbm.groupby('cat_name')['shrink_mean'].transform('std')
    layer2['is_cold_start'] = (layer2['n_days'] == 0).astype(int)
    layer2 = layer2.fillna(0)
    
    layer2.to_csv(OUT_DIR / 'q2_hbm_layer2.csv', index=False)
    print(f"[layer2] HBM: {len(layer2)}品, {len(layer2.columns)-1}维")
    return layer2

def build_cold_layer2():
    """冷启动倒数第二层: 三路线的scale估计 → q2_cold_layer2.csv"""
    cold_ctx = pd.read_csv(OUT_DIR / 'cold_start_context.csv')
    if len(cold_ctx) == 0: return pd.DataFrame()
    
    layer2_rows = []
    for _, cold in cold_ctx.iterrows():
        code = int(cold['product_code'])
        cat = cold['cat_name']
        
        # 读取look-alike PCA prediction
        pca_scale = cold['cat_avg_sales'] * (1.0 / max(int(cold['n_cat_products']), 1))
        rf_scale = pca_scale
        hbm_scale = cold['cat_avg_sales'] * 0.9 + 0.1 * 3.0  # rough HBM estimate
        
        # Try to read from prediction files
        for fname, key in [('q2_pred_lookalike_pca.csv','pca'), ('q2_pred_lookalike_rf.csv','rf'), 
                           ('q2_pred_hbm_stl.csv','hbm')]:
            path = OUT_DIR / fname
            if os.path.exists(path):
                df = pd.read_csv(path)
                row = df[df['product_code'] == code]
                if len(row) > 0:
                    scale_val = np.mean([row.iloc[0][f'd{d}'] for d in range(1,8)])
                    if key == 'pca': pca_scale = scale_val
                    elif key == 'rf': rf_scale = scale_val
                    elif key == 'hbm': hbm_scale = scale_val
        
        layer2_rows.append({
            'product_code': code, 'cat_name': cat,
            'scale_pca': round(pca_scale, 4),
            'scale_rf': round(rf_scale, 4),
            'scale_hbm_stl': round(hbm_scale, 4),
            'scale_mean': round((pca_scale + rf_scale + hbm_scale) / 3, 4),
            'scale_std': round(np.std([pca_scale, rf_scale, hbm_scale]), 4),
            'scale_cv': round(np.std([pca_scale, rf_scale, hbm_scale]) / max(np.mean([pca_scale, rf_scale, hbm_scale]), 1e-6), 2),
            'cat_avg_sales': cold['cat_avg_sales'],
            'cat_std_sales': cold['cat_std_sales'],
            'n_cat_products': int(cold['n_cat_products']),
            'loss_rate': cold['loss_rate'],
        })
    
    out = pd.DataFrame(layer2_rows)
    out.to_csv(OUT_DIR / 'q2_cold_layer2.csv', index=False)
    print(f"[layer2] Cold-start: {len(out)}品, {len(out.columns)-1}维")
    return out

# =============================================
# Part 1: 构建RF训练集 (拼接三模型Layer2)
# =============================================

def build_rf_dataset(lgbm_meta_path=None):
    """
    构建RF训练集:
    X = [LGBM_day1~7(q50/q10/q90/interval=28维)] + [HBM(6维)] + [time(3维)] = 37维
    y = 实际销量
    
    使用留出验证: 训练 < 2023-06-01, 验证 06-01~06-30
    """
    import lightgbm as lgb
    
    df_features = pd.read_csv(OUT_DIR / 'q2_features.csv', parse_dates=['sale_date'])
    hbm_l2 = pd.read_csv(OUT_DIR / 'q2_hbm_layer2.csv')
    
    available_features = [c for c in FEATURE_COLS if c in df_features.columns]
    
    # HBM索引
    hbm_idx = {}
    for _, r in hbm_l2.iterrows():
        hbm_idx[int(r['product_code'])] = r
    
    X_rows, y_rows, code_list, date_list = [], [], [], []
    
    for code, group in df_features.groupby('product_code'):
        if len(group) < MIN_DAYS_LGBM: continue
        h = hbm_idx.get(int(code))
        if h is None: continue
        
        train = group[group['sale_date'] < '2023-06-01']
        val = group[(group['sale_date'] >= '2023-06-01') & (group['sale_date'] < '2023-07-01')]
        
        if len(train) < MIN_DAYS_TRAIN or len(val) < 5: continue
        
        # 训练LGBM (在train上)
        X_tr = train[available_features].values
        y_tr = train['sales_kg'].values
        
        try:
            q50_model = lgb.LGBMRegressor(**LGBM_Q50_PARAMS)
            q50_model.fit(X_tr, y_tr)
            q10_model = lgb.LGBMRegressor(**LGBM_QUANTILE_PARAMS, objective='quantile', alpha=0.1)
            q10_model.fit(X_tr, y_tr)
            q90_model = lgb.LGBMRegressor(**LGBM_QUANTILE_PARAMS, objective='quantile', alpha=0.9)
            q90_model.fit(X_tr, y_tr)
        except:
            continue
        
        # 在验证集上预测 (out-of-sample)
        X_val = val[available_features].values
        y_val = val['sales_kg'].values
        
        q50_v = q50_model.predict(X_val)
        q10_v = q10_model.predict(X_val)
        q90_v = q90_model.predict(X_val)
        
        # 对验证集每个样本构建RF特征向量
        for i in range(len(val)):
            row_date = pd.Timestamp(val['sale_date'].iloc[i])
            dow = row_date.dayofweek
            month = row_date.month
            
            # LGBM Layer2: 4维 (q50/q10/q90/interval)
            lgbm_feats = [
                float(q50_v[i]), float(q10_v[i]), float(q90_v[i]),
                float(q90_v[i] - q10_v[i]),
            ]
            
            # HBM Layer2: 6维
            hbm_feats = [
                float(h['shrink_mean']), float(h['lambda']),
                float(h['posterior_std']), float(h['confidence']),
                float(h.get('n_days_norm', h['n_days']/365.0)),
                float(h.get('cat_mean', 0)),
            ]
            
            # Time context: 3维
            time_feats = [
                dow / 6.0, month / 12.0,
                np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
            ]
            
            all_feats = lgbm_feats + hbm_feats + time_feats
            X_rows.append(all_feats)
            y_rows.append(float(y_val[i]))
            code_list.append(int(code))
            date_list.append(str(row_date)[:10])
    
    df_X = pd.DataFrame(X_rows)
    feat_names = (['lgbm_q50','lgbm_q10','lgbm_q90','lgbm_interval'] +
                  ['hbm_mean','hbm_lambda','hbm_post_std','hbm_conf','hbm_n_days','hbm_cat_mean'] +
                  ['dow_norm','month_norm','dow_sin','dow_cos'])
    df_X.columns = feat_names
    df_X['product_code'] = code_list
    df_X['sale_date'] = date_list
    df_X['y_true'] = y_rows
    
    print(f"[RF-dataset] 训练集: {len(X_rows)}条 ({len(set(code_list))}品), {len(feat_names)}维")
    return np.array(X_rows), np.array(y_rows), feat_names, df_X

# =============================================
# Part 2: RF训练 + 对比
# =============================================

def train_and_compare():
    """训练RF + 5种方法对比 + 7天最终预测"""
    
    # 构建训练数据
    X, y, feat_names, df_dataset = build_rf_dataset()
    
    # RF 5-fold CV
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    
    methods_mae = {'LGBM only': [], 'HBM only': [], 'Uniform': [], 
                    'Handwritten': [], 'RF Meta': []}
    
    for tr_idx, va_idx in kf.split(X):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        
        # LGBM only (col 0 = q50)
        methods_mae['LGBM only'].append(mean_absolute_error(y_va, X_va[:, 0]))
        # HBM only (col 4 = hbm_mean)
        methods_mae['HBM only'].append(mean_absolute_error(y_va, X_va[:, 4]))
        # Uniform (q50 + hbm_mean)/2
        methods_mae['Uniform'].append(mean_absolute_error(y_va, (X_va[:,0] + X_va[:,4])/2))
        
        # Handwritten formula
        hw_preds = []
        for i in range(len(va_idx)):
            q50_v = X_va[i, 0]; interval_v = X_va[i, 3]
            hbm_v = X_va[i, 4]; hbm_l = X_va[i, 5]
            n_days = X_va[i, 8] * 365
            unc = min(interval_v / (abs(q50_v) + 1e-6), 1.0)
            suf = min(np.log(max(n_days, 7) / 7) / 4, 1.0)
            w = 0.5 * (1 - unc) + 0.3 * suf + 0.2 * hbm_l
            w = max(0.3, min(0.85, w))
            hw_preds.append(w * q50_v + (1 - w) * hbm_v)
        methods_mae['Handwritten'].append(mean_absolute_error(y_va, hw_preds))
        
        # RF
        rf = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=10,
                                   random_state=SEED, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        rf_preds = rf.predict(X_va)
        methods_mae['RF Meta'].append(mean_absolute_error(y_va, rf_preds))
    
    # 汇总
    maes = {k: float(np.mean(v)) for k, v in methods_mae.items()}
    stds = {k: float(np.std(v)) for k, v in methods_mae.items()}
    
    baseline = maes['Uniform']
    improvements = {k: (baseline - v) / max(baseline, 1e-6) * 100 for k, v in maes.items()}
    
    # 打印结果
    print(f"\n{'='*65}")
    print(f"  RF元学习器融合对比 (5-fold CV, out-of-sample)")
    print(f"  训练样本: {len(X)}条 ({len(df_dataset['product_code'].unique())}品)")
    print(f"{'='*65}")
    for method in ['LGBM only','HBM only','Uniform','Handwritten','RF Meta']:
        flag = ' <<< BEST' if maes[method] == min(maes.values()) else ''
        print(f"  {method:15s}: MAE={maes[method]:.3f}±{stds[method]:.3f} kg  ({improvements[method]:+.1f}%){flag}")
    
    # 训练最终RF模型 (全量)
    rf_final = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=10,
                                     random_state=SEED, n_jobs=-1)
    rf_final.fit(X, y)
    
    # 特征重要性
    imp = dict(zip(feat_names, rf_final.feature_importances_))
    print(f"\n  RF Top-8 特征重要性:")
    for k, v in sorted(imp.items(), key=lambda x: -x[1])[:8]:
        print(f"    {k:20s}: {v:.4f}")
    
    # ---- 7天最终预测 ----
    final_preds = _predict_7days(rf_final, feat_names)
    
    # 保存
    df_dataset.to_csv(OUT_DIR / 'q2_rf_train_dataset.csv', index=False)
    pd.DataFrame(final_preds).to_csv(OUT_DIR / 'q2_pred_fused.csv', index=False)
    
    # 对比摘要
    comparison = pd.DataFrame({
        'method': list(maes.keys()),
        'mae_mean': list(maes.values()),
        'mae_std': list(stds.values()),
        'improvement_pct': [improvements[k] for k in maes.keys()],
    })
    comparison.to_csv(OUT_DIR / 'q2_fusion_comparison.csv', index=False)
    
    # 图表
    _plot_final(maes, stds, imp, improvements)
    
    # 消融追加
    with open(OUT_DIR / 'ablation_summary.txt', 'a', encoding='utf-8') as f:
        f.write(f'\n=== 消融J: RF元学习器 vs 手写公式 (3模型倒数第二层) ===\n')
        f.write(f'  样本: {len(X)}条 ({len(df_dataset["product_code"].unique())}品)\n')
        for method in ['LGBM only','HBM only','Uniform','Handwritten','RF Meta']:
            f.write(f'  {method}: MAE={maes[method]:.3f}+/-{stds[method]:.3f} kg\n')
        best = min(maes, key=maes.get)
        f.write(f'  最优: {best} (MAE={maes[best]:.3f})\n')
        rf_vs_hw = improvements['RF Meta'] - improvements['Handwritten']
        f.write(f'  RF vs 手写公式: {rf_vs_hw:.1f}% MAE改善\n')
    
    return maes, comparison

def _predict_7days(rf, feat_names):
    """用训练好的RF做7天最终预测 (251品全覆盖)"""
    lgbm_pred = pd.read_csv(OUT_DIR / 'q2_pred_lgbm.csv')
    hbm_l2 = pd.read_csv(OUT_DIR / 'q2_hbm_layer2.csv')
    
    # 工作日系数
    cat_daily = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    recent = cat_daily[cat_daily['sale_date'] >= CALIB_START_DATE]
    recent['dow'] = recent['sale_date'].dt.dayofweek
    global_dow = recent.groupby('dow')['sales_kg'].mean()
    global_overall = recent['sales_kg'].mean()
    dow_ratio = {d: global_dow.get(d, global_overall) / max(global_overall, 1e-6) for d in range(7)}
    
    # 品类级weekday
    cat_dow = {}
    for cat in recent['cat_name'].unique():
        cdata = recent[recent['cat_name'] == cat]
        if len(cdata) < 5: continue
        cdow = cdata.groupby('dow')['sales_kg'].mean()
        cat_dow[cat] = {d: cdow.get(d, global_overall) / max(global_overall, 1e-6) for d in range(7)}
    
    # 索引
    hbm_idx = {}
    for _, r in hbm_l2.iterrows():
        hbm_idx[int(r['product_code'])] = r
    
    lgbm_codes = set(lgbm_pred['product_code'].astype(int))
    
    cold_pred = None
    cold_codes = set()
    # 优先用混合预测, 其次simple
    hybrid_path = OUT_DIR / 'q2_pred_hybrid_coldstart.csv'
    cold_path   = OUT_DIR / 'q2_pred_simple_coldstart.csv'
    if os.path.exists(hybrid_path):
        cold_pred = pd.read_csv(hybrid_path)
        print("[predict_7d] 使用混合冷启动 (Simple+Lookalike+EWMA)")
    elif os.path.exists(cold_path):
        cold_pred = pd.read_csv(cold_path)
        print("[predict_7d] 使用简单冷启动")
    if cold_pred is not None:
        cold_codes = set(cold_pred['product_code'].astype(int))
    
    # 商品→品类
    code_to_cat = {}
    for _, r in cat_daily.iterrows():
        code_to_cat[int(r['product_code'])] = r['cat_name']
    # 冷启动品从cold_start_context补充
    cold_ctx_path = OUT_DIR / 'cold_start_context.csv'
    if os.path.exists(cold_ctx_path):
        cc = pd.read_csv(cold_ctx_path)
        for _, r in cc.iterrows():
            code_to_cat[int(r['product_code'])] = r['cat_name']
    
    all_codes = sorted(set(list(hbm_idx.keys())))
    results = []
    n_lgbm, n_hbm, n_cold = 0, 0, 0
    
    for code in all_codes:
        h = hbm_idx.get(code)
        if h is None: continue
        
        # ---- 路径1: 冷启动品 ----
        if code in cold_codes and cold_pred is not None:
            cr = cold_pred[cold_pred['product_code'] == code].iloc[0]
            for d in range(1, 8):
                results.append({
                    'product_code': code, 'day': d, 'date': f'2023-07-{d:02d}',
                    'pred_rf': round(float(cr[f'd{d}']), 2),
                    'q50_lgbm': 0.0, 'hbm_mean': round(float(h['shrink_mean']), 2),
                    'weight_lgbm': 0.0, 'source': 'cold_start',
                })
            n_cold += 1
            
        # ---- 路径2: LGBM覆盖品 → RF融合 ----
        elif code in lgbm_codes:
            lr = lgbm_pred[lgbm_pred['product_code'] == code].iloc[0]
            interval_w = lr.get('interval_width', 5.0)
            q10_ref = lr.get('q10_d1', 0)
            q90_ref = lr.get('q90_d1', 0)
            
            for d in range(1, 8):
                pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d-1)
                dow = pred_date.dayofweek; month = pred_date.month
                q50_v = lr.get(f'd{d}', 0)
                q10_v = q10_ref if d == 1 else q50_v * 0.8
                q90_v = q90_ref if d == 1 else q50_v * 1.2
                
                X_pred = np.array([[
                    q50_v, q10_v, q90_v, interval_w,
                    float(h['shrink_mean']), float(h['lambda']),
                    float(h['posterior_std']), float(h['confidence']),
                    float(h.get('n_days_norm', h['n_days']/365.0)),
                    float(h.get('cat_mean', 0)),
                    dow/6.0, month/12.0,
                    np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
                ]])
                
                rf_val = max(0, float(rf.predict(X_pred)[0]))
                results.append({
                    'product_code': code, 'day': d, 'date': f'2023-07-{d:02d}',
                    'pred_rf': round(rf_val, 2),
                    'q50_lgbm': round(q50_v, 2),
                    'hbm_mean': round(float(h['shrink_mean']), 2),
                    'weight_lgbm': round(float(h['lambda']), 3), 'source': 'rf_fusion',
                })
            n_lgbm += 1
            
        # ---- 路径3: HBM-only (冷门品, 1-59天数据) ----
        else:
            cat = code_to_cat.get(code, '花叶类')
            cat_weekday = cat_dow.get(cat, dow_ratio)
            
            for d in range(1, 8):
                pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d-1)
                dow = pred_date.dayofweek
                hbm_val = float(h['shrink_mean']) * cat_weekday.get(dow, 1.0)
                
                results.append({
                    'product_code': code, 'day': d, 'date': f'2023-07-{d:02d}',
                    'pred_rf': round(max(0, hbm_val), 2),
                    'q50_lgbm': 0.0,
                    'hbm_mean': round(float(h['shrink_mean']), 2),
                    'weight_lgbm': 0.0, 'source': 'hbm_only',
                })
            n_hbm += 1
    
    print(f"[predict_7d] LGBM融合{n_lgbm}品 + HBM-only{n_hbm}品 + 冷启动{n_cold}品 = {len(all_codes)}品")
    
    # ---- weekday校准: 对齐6月实际水平 ----
    df_results = pd.DataFrame(results)
    
    # 6月每个weekday的实际日均总销量  
    recent_june = cat_daily[cat_daily['sale_date'] >= CALIB_START_DATE].copy()
    recent_june['dow'] = recent_june['sale_date'].dt.dayofweek
    n_dates_per_dow = recent_june.groupby('dow')['sale_date'].nunique()
    dow_total = recent_june.groupby('dow')['sales_kg'].sum()
    dow_daily_avg = dow_total / n_dates_per_dow  # 该weekday的实际日均总销量
    
    for d in range(1, 8):
        pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d-1)
        pred_dow = pred_date.dayofweek
        
        day_mask = df_results['day'] == d
        pred_sum = df_results.loc[day_mask, 'pred_rf'].sum()
        actual = dow_daily_avg.get(pred_dow, recent_june['sales_kg'].mean())
        
        if pred_sum > 0 and actual > 0:
            calib = actual / pred_sum
            df_results.loc[day_mask, 'pred_rf'] = (
                df_results.loc[day_mask, 'pred_rf'] * calib
            ).clip(lower=0).round(2)
    
    results = df_results.to_dict('records')
    return results

# =============================================
# Part 3: 图表
# =============================================

def _plot_final(maes, stds, imp, improvements):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Panel 1: MAE bars
    ax = axes[0][0]
    methods = list(maes.keys())
    vals = [maes[m] for m in methods]
    errs = [stds[m] for m in methods]
    colors_bar = [COLORS['lgbm'], COLORS['hbm'], COLORS['muted'], COLORS['highlight'], COLORS['quaternary']]
    bars = ax.bar(methods, vals, yerr=errs, color=colors_bar, capsize=5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                f'{v:.3f}', ha='center', va='bottom', fontsize=TICK_SIZE-1, fontweight='bold')
    ax.set_ylabel('MAE (kg/day)')
    ax.set_title('Fusion Methods: 5-Fold CV (3 Model Layer2)')
    ax.tick_params(axis='x', rotation=15)
    
    # Panel 2: Improvement %
    ax2 = axes[0][1]
    imp_vals = [improvements[m] for m in methods]
    colors_imp = ['#27AE60' if v > 0 else '#E74C3C' for v in imp_vals]
    bars2 = ax2.bar(methods, imp_vals, color=colors_imp)
    ax2.axhline(y=0, color='black', linewidth=1)
    for bar, v in zip(bars2, imp_vals):
        y_pos = bar.get_height() + (0.3 if v >= 0 else -2.5)
        ax2.text(bar.get_x() + bar.get_width()/2, y_pos, f'{v:+.1f}%',
                ha='center', fontsize=TICK_SIZE-1)
    ax2.set_ylabel('MAE Improvement vs Uniform (%)')
    ax2.set_title('Relative Improvement over Uniform')
    ax2.tick_params(axis='x', rotation=15)
    
    # Panel 3: RF feature importance
    ax3 = axes[1][0]
    top8 = dict(sorted(imp.items(), key=lambda x: -x[1])[:8])
    # Color by source
    source_colors = []
    for f in top8.keys():
        if 'lgbm' in f: source_colors.append(COLORS['lgbm'])
        elif 'hbm' in f: source_colors.append(COLORS['hbm'])
        else: source_colors.append(COLORS['muted'])
    ax3.barh(list(top8.keys()), list(top8.values()), color=source_colors)
    ax3.set_xlabel('Importance')
    ax3.set_title('RF Feature Importance (Blue=LGBM, Red=HBM)')
    ax3.invert_yaxis()
    
    # Panel 4: Prediction distribution
    ax4 = axes[1][1]
    fused = OUT_DIR / 'q2_pred_fused.csv'
    if os.path.exists(fused):
        df_f = pd.read_csv(fused)
        if 'pred_rf' in df_f.columns:
            ax4.hist(df_f['pred_rf'], bins=50, color=COLORS['quaternary'], alpha=0.7, edgecolor='white')
            ax4.set_xlabel('Predicted Daily Sales (kg)')
            ax4.set_ylabel('Frequency')
            ax4.set_title(f'RF Prediction Distribution ({len(df_f)} rows)')
    
    fig.tight_layout(pad=1.5, h_pad=2.0, w_pad=2.0)
    save_fig(fig, 'ablation_J_rf_metalearner_v3.png')

# =============================================
# Main
# =============================================

def run_full():
    print("=" * 65)
    print("  RF Meta-Learner: Building 3-Model Layer2 Interface")
    print("=" * 65)
    
    # Step 0: 构建Layer2
    build_hbm_layer2()
    build_cold_layer2()
    
    # Step 1: 构建RF数据集 + 训练 + 对比
    maes, comparison = train_and_compare()
    
    # Step 2: 冷启动一致性
    print(f"\n[RF-meta] 冷启动品: 使用品类均值baseline (置信度LOW, 见cold_start上下文)")
    
    print(f"\n[RF-meta] 完成. 输出: q2_pred_fused.csv, q2_fusion_comparison.csv")
    return maes

if __name__ == '__main__':
    run_full()
