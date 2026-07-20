# -*- coding: utf-8 -*-
# ============================================================
# step2.0.7_stl_trend_coldstart.py - 路线2: HBM+STL 冷启动预测
#   方法: HBM λ→0.1收缩 + 品类STL季节分量 + EWMA趋势因子
#   组件验证B: 模拟n→0的HBM收敛曲线
#   组件验证C: STL季节分量对单品预测的增量价值
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from statsmodels.tsa.seasonal import STL
from step0_config import *

def _stl_category_decompose(cat_name):
    """对单品类做STL分解, 提取季节分量和趋势因子"""
    cat_pivot = pd.read_csv(OUT_DIR / 'cat_daily_pivot.csv', parse_dates=['sale_date'], index_col='sale_date')
    if cat_name not in cat_pivot.columns:
        return None, None, None

    series = cat_pivot[cat_name].values.astype(float)
    if len(series) < 7 * 4:
        return None, None, None

    stl = STL(series, period=7, seasonal=7, trend=31).fit()

    # 季节分量: 按weekday聚合
    dates = cat_pivot.index
    seasonal = stl.seasonal
    seasonal_profile = {}
    for dow in range(7):
        mask = np.array([pd.Timestamp(d).dayofweek == dow for d in dates])
        if mask.sum() > 0:
            seasonal_profile[dow] = seasonal[mask].mean()
        else:
            seasonal_profile[dow] = 1.0

    s_mean = np.mean(list(seasonal_profile.values()))
    if abs(s_mean) > 1e-6:
        seasonal_profile = {k: v / s_mean for k, v in seasonal_profile.items()}

    # EWMA趋势因子 (α=0.9)
    trend = stl.trend
    trend_valid = trend[~np.isnan(trend)]
    if len(trend_valid) < 60:
        trend_factor = 1.0
    else:
        recent = trend_valid[-90:]
        ewma = recent[0]
        for t in recent[1:]:
            ewma = 0.9 * t + 0.1 * ewma
        trend_factor = ewma / trend_valid.mean()

    return seasonal_profile, trend_factor, stl

def _hbm_category_shrink_mean():
    """提取HBM的品类收缩均值 (复用已运行的step2.2或直接计算)"""
    hbm_path = OUT_DIR / 'q2_pred_hbm.csv'
    product_daily = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])

    if os.path.exists(hbm_path):
        hbm = pd.read_csv(hbm_path)
        cat_means = hbm.groupby('cat_name')['shrink_mean'].median().to_dict()
        global_mean = hbm['shrink_mean'].median()
    else:
        # 直接计算
        cat_means = product_daily.groupby('cat_name')['sales_kg'].mean().to_dict()
        global_mean = product_daily['sales_kg'].mean()

    return cat_means, global_mean

def _validate_stl_seasonal_value():
    """组件验证C: STL季节分量对单品预测的增量价值"""
    product_daily = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    product_daily['dow'] = product_daily['sale_date'].dt.dayofweek

    cat_pivot = pd.read_csv(OUT_DIR / 'cat_daily_pivot.csv', parse_dates=['sale_date'], index_col='sale_date')

    results = []
    for cat in CATEGORY_NAMES:
        if cat not in cat_pivot.columns: continue
        seasonal_profile, _, _ = _stl_category_decompose(cat)
        if seasonal_profile is None: continue

        cat_data = product_daily[product_daily['cat_name'] == cat]
        cat_global_mean = cat_data['sales_kg'].mean()

        for code, group in cat_data.groupby('product_code'):
            if len(group) < 30: continue
            train = group[group['sale_date'] < '2023-06-01']
            test = group[group['sale_date'] >= '2023-06-01']
            if len(test) < 5: continue

            # 方案A: 品类均值(不看季节)
            pred_a = train['sales_kg'].mean()
            mae_a = abs(test['sales_kg'].values - pred_a).mean()

            # 方案B: 品类均值 × 季节系数
            mae_b_vals = []
            for _, r in test.iterrows():
                dow = r['dow']
                dow_ratio = seasonal_profile.get(dow, 1.0)
                pred_b = pred_a * dow_ratio
                mae_b_vals.append(abs(r['sales_kg'] - pred_b))
            mae_b = np.mean(mae_b_vals)

            if mae_a > 0 and mae_b > 0:
                results.append({
                    'product_code': int(code), 'cat_name': cat,
                    'mae_no_season': mae_a, 'mae_with_season': mae_b,
                    'delta_pct': (mae_a - mae_b) / (mae_a + 1e-6) * 100,
                })

    out = pd.DataFrame(results)
    if len(out) > 0:
        mean_imp = out['delta_pct'].mean()
        n_positive = (out['delta_pct'] > 0).sum()
        print(f"[step2.0.7] STL验证C: 季节分量平均MAE改善{mean_imp:.1f}%, {n_positive}/{len(out)}品为正向改善")
    out.to_csv(OUT_DIR / 'q2_stl_seasonal_validation.csv', index=False)
    return out

def _validate_hbm_convergence():
    """组件验证B: HBM在n→0时的收敛行为"""
    product_daily = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])

    cat_stats = product_daily.groupby('cat_name').agg(
        cat_mean=('sales_kg', 'mean'), cat_var=('sales_kg', 'var')).to_dict('index')

    n_trials = [1, 3, 7, 14, 30, 60, 100, -1]
    results = []

    for code, group in product_daily.groupby('product_code'):
        cat = group['cat_name'].iloc[0]
        full_mean = group['sales_kg'].mean()
        prod_var = group['sales_kg'].var()
        cs = cat_stats.get(cat, {})
        cat_mean_v = cs.get('cat_mean', full_mean)
        cat_var_v = cs.get('cat_var', prod_var)
        if prod_var <= 0 or cat_var_v <= 0: continue

        row = {'product_code': int(code), 'cat_name': cat, 'full_mean': full_mean}
        for n in n_trials:
            if n == -1:
                lamb = len(group) / (len(group) + prod_var / cat_var_v)
                shrink = lamb * full_mean + (1 - lamb) * cat_mean_v
            else:
                lamb = n / (n + prod_var / cat_var_v) if n > 0 else 0.1
                sample = group['sales_kg'].sample(min(n, len(group)), random_state=SEED).mean()
                shrink = lamb * sample + (1 - lamb) * cat_mean_v
            row[f'n_{n if n >= 0 else "full"}'] = round(shrink, 3)
        results.append(row)

    out = pd.DataFrame(results)
    if len(out) > 0:
        for n in [1, 3, 7, 30, -1]:
            col = f'n_{n if n >= 0 else "full"}'
            if col in out.columns:
                avg_bias = (out[col] - out['full_mean']).abs().mean()
                print(f"[step2.0.7] HBM收敛B: n={n if n>=0 else 'full'}时平均|bias|={avg_bias:.3f}kg")
    out.to_csv(OUT_DIR / 'q2_hbm_convergence.csv', index=False)
    return out

def predict_coldstart_hbm_stl(alpha=0.5):
    """HBM+STL冷启动预测: ŷ(d) = scale_hbm × seasonal(dow) × trend_factor × α"""
    cold_ctx = pd.read_csv(OUT_DIR / 'cold_start_context.csv')
    cat_means, global_mean = _hbm_category_shrink_mean()

    results = []
    for _, cold in cold_ctx.iterrows():
        code = int(cold['product_code'])
        cat = cold['cat_name']

        # HBM scale (λ=0.1, 当作n=0)
        cat_mean_v = cat_means.get(cat, cold['cat_avg_sales'])
        scale_hbm = 0.9 * cat_mean_v + 0.1 * global_mean

        # STL季节分量 + 趋势因子
        seasonal_profile, trend_factor, _ = _stl_category_decompose(cat)
        if seasonal_profile is None:
            seasonal_profile = cold.get('cat_weekday_pattern', None)
            if isinstance(seasonal_profile, str):
                seasonal_profile = eval(seasonal_profile)

        if seasonal_profile is None:
            dow_ratios = {d: 1.0 for d in range(7)}
        else:
            dow_ratios = {int(k): float(v) for k, v in seasonal_profile.items()}

        final_scale = scale_hbm * max(0.5, min(1.5, trend_factor or 1.0)) * alpha

        preds = []
        for d in range(7):
            pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d)
            dow = pred_date.dayofweek
            dow_ratio = dow_ratios.get(dow, 1.0)
            preds.append(round(max(0, final_scale * dow_ratio), 2))

        record = {
            'product_code': code, 'method': f'hbm_stl_a{alpha}',
            'scale_hbm': round(scale_hbm, 2), 'trend_factor': round(trend_factor or 1.0, 3),
            'final_scale': round(final_scale, 2),
        }
        for d, v in enumerate(preds):
            record[f'd{d+1}'] = v
        results.append(record)

    out = pd.DataFrame(results)
    suffix = f'_a{int(alpha*100)}' if alpha != 0.5 else ''
    out.to_csv(OUT_DIR / f'q2_pred_hbm_stl{suffix}.csv', index=False)
    print(f"[step2.0.7] HBM+STL(α={alpha}): {len(out)}品, scale range=[{out['final_scale'].min():.1f},{out['final_scale'].max():.1f}]")
    return out

if __name__ == '__main__':
    _validate_hbm_convergence()
    _validate_stl_seasonal_value()
    predict_coldstart_hbm_stl(0.5)
