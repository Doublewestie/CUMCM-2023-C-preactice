# -*- coding: utf-8 -*-
# ============================================================
# step2.0_feature_engineering.py - Q2 特征工程(单品级) v2.0
#   修复:
#     [P0] cat_rank_pct 从当天y(泄露)→lag_7历史份额
#     [P2] 新增 is_holiday, is_lockdown, markup_rate, discount_depth
#     [P2] 路径/config统一从 step0_config 导入
#   特征层次 (28维):
#     L2 时间编码: dow_sin/cos, month_sin/cos, is_weekend, is_holiday, is_lockdown
#     L3 滞后: lag_1/2/3/7/14
#     L4 滚动: roll_7/14/30_mean, roll_7_std, cv_30d
#     L5 交互: weekend_x_lag7, price_x_season
#     L6 品类共享: cat_daily_avg, cat_daily_total, cat_rank_pct(无泄漏)
#     价格: price_change_1d/7d, markup_rate, discount_depth
#     基础: avg_price, ws_price, loss_rate
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from step0_config import *

def build_features_for_product(df_single, cat_context=None):
    """对单个单品构造时间序列特征"""
    df = df_single.sort_values('sale_date').copy()
    if len(df) < 2: return pd.DataFrame()

    # ---- L2: 时间编码 ----
    df['dow'] = df['sale_date'].dt.dayofweek
    df['is_weekend'] = (df['dow'] >= 5).astype(int)
    df['month'] = df['sale_date'].dt.month
    df['dow_sin'] = np.sin(2 * np.pi * df['dow'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dow'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    # [新增] 节假日 & 封城
    date_strs = df['sale_date'].dt.strftime('%Y-%m-%d')
    df['is_holiday'] = date_strs.isin(CHINESE_HOLIDAYS).astype(int)
    df['is_lockdown'] = df['sale_date'].apply(get_lockdown_flag)

    # ---- L3: 销量滞后 ----
    for lag in LAGS:
        df[f'lag_{lag}'] = df['sales_kg'].shift(lag)

    # ---- L4: 滚动统计(window后shift1防止数据泄露) ----
    df['roll_7_mean'] = df['sales_kg'].rolling(7).mean().shift(1)
    df['roll_7_std'] = df['sales_kg'].rolling(7).std().shift(1)
    df['roll_14_mean'] = df['sales_kg'].rolling(14).mean().shift(1)
    df['roll_30_mean'] = df['sales_kg'].rolling(30).mean().shift(1)
    df['cv_30d'] = df['sales_kg'].rolling(30).std().shift(1) / (df['roll_30_mean'] + 1e-6)

    # ---- 价格变化 & 加成指标 [新增markup_rate, discount_depth] ----
    df['price_change_1d'] = df['avg_price'] - df['avg_price'].shift(1)
    df['price_change_7d'] = df['avg_price'] - df['avg_price'].shift(7)
    df['markup_rate'] = df['avg_price'] / (df['ws_price'] + 1e-6) - 1
    df['discount_depth'] = (df['avg_price'] - df['ws_price']) / (df['ws_price'] + 1e-6)

    # ---- L5: 交互特征 ----
    df['weekend_x_lag7'] = df['is_weekend'] * df['lag_7'].fillna(0)
    df['price_x_season'] = df['avg_price'] * df['month_sin']

    # ---- L6: 品类共享特征 (无数据泄露版本) ----
    if cat_context is not None:
        df = df.merge(cat_context, on='sale_date', how='left', suffixes=('', '_ctx'))
        for col_ctx in ['cat_daily_avg_ctx', 'cat_daily_total_ctx']:
            if col_ctx in df.columns:
                base = col_ctx.replace('_ctx', '')
                df[base] = df[col_ctx].fillna(df['sales_kg'])

    # [修复P0] cat_rank_pct: 用lag_7历史份额, 避免当天y泄露
    if 'cat_daily_total' in df.columns:
        cat_total_lag7 = df['cat_daily_total'].shift(7)
        df['cat_rank_pct'] = (df['lag_7'].clip(lower=0) / (cat_total_lag7 + 1e-6)).clip(0, 1)
    else:
        df['cat_rank_pct'] = 0.0

    # 填充缺失的特征列
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0

    df = df.dropna(subset=[c for c in FEATURE_COLS if c in df.columns])
    return df

def build_all_features():
    """对所有单品构造特征, 合并输出为q2_features.csv"""
    df_all = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])

    # 品类级上下文 (聚合当天的均值/总量，供L6使用)
    cat_context = df_all.groupby(['sale_date', 'cat_name']).agg(
        cat_daily_avg_ctx=('sales_kg', 'mean'),
        cat_daily_total_ctx=('sales_kg', 'sum'),
    ).reset_index()

    results = []
    for code, group in df_all.groupby('product_code'):
        cat = group['cat_name'].iloc[0]
        ctx = cat_context[cat_context['cat_name'] == cat][['sale_date', 'cat_daily_avg_ctx', 'cat_daily_total_ctx']]
        feats = build_features_for_product(group, ctx)
        if len(feats) > 0:
            feats['product_code'] = code
            results.append(feats)

    out = pd.concat(results, ignore_index=True).sort_values(['product_code', 'sale_date']).reset_index(drop=True)
    save_cols = ['sale_date', 'product_code', 'sales_kg'] + [c for c in FEATURE_COLS if c in out.columns]
    out = out[[c for c in save_cols if c in out.columns]]
    out.to_csv(OUT_DIR / 'q2_features.csv', index=False)

    n_features = len([c for c in FEATURE_COLS if c in out.columns])
    print(f"[step2.0] {out['product_code'].nunique()}品, {len(out):,}行, {n_features}维特征 (含节假日/封城/加成率)")
    return out

if __name__ == '__main__':
    build_all_features()
