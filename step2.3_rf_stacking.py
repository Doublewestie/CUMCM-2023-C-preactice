# -*- coding: utf-8 -*-
# ============================================================
# step2.3_rf_stacking.py - Q2 模型融合 v2.0
#   修复:
#     [P0] HBM贡献增加weekday动态 (消除融合路径常数问题)
#     [P1] 品类级校准替代全局校准
#     [P1] 权重参数从config导入 (有消融对照)
#     [P1] data_sufficiency公式改进
#   三条路径:
#     1. LGBM+HBM品: fused = LGBM×w + HBM×weekday×(1-w)
#     2. HBM-only品: HBM均值 × 品类weekday系数
#     3. 冷启动品: 简单冷启动预测
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from step0_config import *

def _compute_data_sufficiency(n_days):
    """数据充足度映射: n_days → [0,1] (对数映射)"""
    if n_days <= DATA_SUFFICIENCY_REF:
        return 0.0
    return min(np.log(n_days / DATA_SUFFICIENCY_REF) / DATA_SUFFICIENCY_SCALE, 1.0)

def _derive_category_weekday():
    """从6月数据推导各品类weekday系数 (用于校准+动态)"""
    daily = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    recent = daily[daily['sale_date'] >= CALIB_START_DATE]
    if len(recent) == 0:
        recent = daily[daily['sale_date'] >= '2023-05-01']

    recent['dow'] = recent['sale_date'].dt.dayofweek

    # 全局weekday
    global_dow = recent.groupby('dow')['sales_kg'].mean()
    global_overall = recent['sales_kg'].mean()

    # 品类weekday (用于校准和HBM动态)
    cat_dow_avg = {}
    cat_dow_total = {}
    for cat in CATEGORY_NAMES:
        cat_data = recent[recent['cat_name'] == cat]
        if len(cat_data) < 10: continue
        dow_avg = cat_data.groupby('dow')['sales_kg'].mean()
        cat_dow_avg[cat] = {d: dow_avg.get(d, global_overall) for d in range(7)}
        cat_dow_total[cat] = cat_data.groupby('dow')['sales_kg'].sum()

    return global_dow.to_dict(), global_overall, cat_dow_avg, cat_dow_total

def rf_stacking_fusion(alpha=None, beta=None, gamma=None):
    """自适应权重融合 (支持参数覆写用于消融C)"""
    if alpha is None: alpha = FUSION_ALPHA
    if beta  is None: beta  = FUSION_BETA
    if gamma is None: gamma = FUSION_GAMMA

    df_lgbm = pd.read_csv(OUT_DIR / 'q2_pred_lgbm.csv')
    df_hbm  = pd.read_csv(OUT_DIR / 'q2_pred_hbm.csv')

    global_dow, global_overall, cat_dow_avg, cat_dow_total = _derive_category_weekday()

    # ---- 简单冷启动 ----
    tfm_codes = set()
    tfm_dict = {}
    tfm_path = OUT_DIR / 'q2_pred_simple_coldstart.csv'
    if os.path.exists(tfm_path):
        df_tfm = pd.read_csv(tfm_path)
        tfm_codes = set(df_tfm['product_code'])
        for _, r in df_tfm.iterrows():
            tfm_dict[int(r['product_code'])] = [r[f'd{d}'] for d in range(1, 8)]

    # ---- 索引字典 ----
    lgbm_codes = set(df_lgbm['product_code'].astype(int))
    lgbm_dict = {}
    for _, r in df_lgbm.iterrows():
        lgbm_dict[int(r['product_code'])] = {
            'vals': [r[f'd{d}'] for d in range(1, 8)],
            'interval': r.get('interval_width', 5.0),
        }

    hbm_dict = {}
    for _, r in df_hbm.iterrows():
        hbm_dict[int(r['product_code'])] = {
            'mean': r['shrink_mean'], 'lamb': r['lambda'],
            'confidence': r.get('confidence', 0.5), 'n_days': int(r['n_days']),
            'raw_mean': r.get('raw_mean', r['shrink_mean']),
        }

    # ---- 商品→品类映射 ----
    product_info = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    code_to_cat = product_info.groupby('product_code')['cat_name'].first().to_dict()

    all_codes = sorted(set(list(hbm_dict.keys()) + list(tfm_dict.keys())))
    fused_predictions = []
    n_lgbm = 0; n_hbm = 0; n_tfm = 0

    for code in all_codes:
        cat = code_to_cat.get(code, '花叶类')
        cat_dow = cat_dow_avg.get(cat, global_dow)

        # ---- 路径1: 冷启动品 ----
        if code in tfm_codes:
            vals = tfm_dict[code]
            w_lgbm = 0.0
            n_tfm += 1

        elif code in lgbm_codes:
            # ---- 路径2: LGBM+HBM自适应权重融合 ----
            hi = hbm_dict.get(code, {})
            li = lgbm_dict[code]
            hbm_mean = hi.get('mean', 0)
            hbm_lambda = hi.get('lamb', 0.5)
            n_days = hi.get('n_days', 30)

            lgbm_uncertainty = min(li['interval'] / (li['vals'][0] + 1e-6), 1.0)
            data_sufficiency = _compute_data_sufficiency(n_days)
            hbm_self_trust = hbm_lambda

            w_lgbm = (alpha * (1 - lgbm_uncertainty) +
                      beta  * data_sufficiency +
                      gamma * hbm_self_trust)
            w_lgbm = max(FUSION_W_MIN, min(FUSION_W_MAX, w_lgbm))

            # [P0修复] HBM贡献也乘以weekday系数
            vals = []
            for d in range(7):
                pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d)
                dow = pred_date.dayofweek
                dow_ratio = cat_dow.get(dow, 1.0) / max(global_overall, 1e-6)
                hbm_dynamic = hbm_mean * dow_ratio * global_overall / max(hbm_mean + global_overall/2, 1e-6)
                # 简化: hbm_dynamic = hbm_mean * (品类dow/品类均值)
                cat_overall = np.mean(list(cat_dow.values())) if cat_dow else global_overall
                hbm_dynamic_simple = hbm_mean * cat_dow.get(dow, global_overall) / max(cat_overall, 1e-6)
                vals.append(w_lgbm * li['vals'][d] + (1 - w_lgbm) * hbm_dynamic_simple)

            n_lgbm += 1

        else:
            # ---- 路径3: HBM-only (冷门品, 用品类weekday) ----
            hi = hbm_dict.get(code, {})
            hbm_mean = hi.get('mean', 0)
            w_lgbm = 0.0
            cat_overall = np.mean(list(cat_dow.values())) if cat_dow else global_overall
            vals = []
            for d in range(7):
                pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d)
                dow = pred_date.dayofweek
                vals.append(hbm_mean * cat_dow.get(dow, global_overall) / max(cat_overall, 1e-6))
            n_hbm += 1

        record = {'product_code': int(code), 'weight_lgbm': round(w_lgbm, 3)}
        for d, v in enumerate(vals):
            record[f'd{d+1}'] = round(max(0, v), 2)
        fused_predictions.append(record)

    out = pd.DataFrame(fused_predictions)

    # ---- [P1修复] 品类级weekday校准 ----
    for d in range(1, 8):
        pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d-1)
        pred_dow = pred_date.dayofweek

        for cat in CATEGORY_NAMES:
            mask_cat = out['product_code'].isin(
                product_info[product_info['cat_name'] == cat]['product_code'].unique()
            )
            if mask_cat.sum() == 0: continue

            pred_cat_sum = out.loc[mask_cat, f'd{d}'].sum()
            if pred_cat_sum <= 0: continue

            actual_cat_dow = cat_dow_total.get(cat, {}).get(pred_dow, 0)
            if actual_cat_dow > 0:
                calib_cat = actual_cat_dow / pred_cat_sum
                out.loc[mask_cat, f'd{d}'] = (out.loc[mask_cat, f'd{d}'] * calib_cat).round(2)

    # ---- 最终: 如果品类校准导致总量偏离过多, 全局兜底校准 ----
    for d in range(1, 8):
        pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d-1)
        pred_dow = pred_date.dayofweek
        actual_dow = global_dow.get(pred_dow, global_overall)
        pred_sum = out[f'd{d}'].sum()
        if pred_sum > 0 and actual_dow > 0:
            ratio = actual_dow / pred_sum
            if ratio < 0.5 or ratio > 2.0:  # 品类校准偏差过大时才用全局
                out[f'd{d}'] = (out[f'd{d}'] * ratio).round(2)

    w_avg = out[out['weight_lgbm'] > 0]['weight_lgbm'].mean() if n_lgbm > 0 else 0
    print(f"[step2.3] LGBM融合({n_lgbm}品,w_avg={w_avg:.2f}) + "
          f"HBM({n_hbm}品) + 冷启动({n_tfm}品) = {len(out)}品")
    print(f"[step2.3] 校准: 品类级weekday校准 (品类不足时全局兜底)")
    out.to_csv(OUT_DIR / 'q2_pred_fused.csv', index=False)
    return out

if __name__ == '__main__':
    rf_stacking_fusion()
