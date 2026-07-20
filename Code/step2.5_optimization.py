# -*- coding: utf-8 -*-
# ============================================================
# step2.5_optimization.py - Q2 利润最大化优化 v2.0
#   修复:
#     [P1] 批发价fallback从数据推导 (0.62替代魔法0.55)
#     [P1] markup过滤器上界从数据P99 (3.0替代魔法5.0)
#     [P2] 冷启动品加成上限=品类P25 (保守替代fallback 100%)
#     [P1] 路径从config导入
#   利润公式: Π = p×Q - c×q, q=Q/(1-δ)覆盖损耗
#   需求函数: Q(p) = Q0 × (p/p_mean)^η (constant elasticity)
#   非弹性(η>-1): 最优加成=历史P85上限
#   弹性(η<-1): 二分搜索最优加成率
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from scipy.optimize import minimize_scalar
from step0_config import *

def profit_for_markup(m, Q0, eta, c_cost, p_mean, delta):
    """给定加成率m, 计算单日利润"""
    p = c_cost * (1 + m)
    Q = Q0 * (p / max(p_mean, 1e-6)) ** eta
    q = Q / max(1 - delta, 0.5)
    return p * Q - c_cost * q

def optimize_single_product(Q0, eta, c_cost, p_mean, delta, upper_m):
    """单日单品优化: 非弹性→上限, 弹性→二分搜索"""
    if eta > -1:
        opt_m = upper_m
    else:
        res = minimize_scalar(
            lambda m: -profit_for_markup(m, Q0, eta, c_cost, p_mean, delta),
            bounds=(MARKUP_LOWER, upper_m), method='bounded'
        )
        opt_m = res.x
    p_opt = c_cost * (1 + opt_m)
    Q_opt = Q0 * (p_opt / max(p_mean, 1e-6)) ** eta
    q_opt = Q_opt / max(1 - delta, 0.5)
    profit = profit_for_markup(opt_m, Q0, eta, c_cost, p_mean, delta)
    return {
        'markup_rate': round(opt_m, 4),
        'price': round(p_opt, 2),
        'replenish_qty_kg': round(max(q_opt, 0), 2),
        'expected_sales_kg': round(max(Q_opt, 0), 2),
        'profit_yuan': round(max(profit, 0), 2),
    }

def compute_product_markup_bounds():
    """从历史数据计算单品加成率上限 (P85作为竞争约束)"""
    df = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    df = df.dropna(subset=['avg_price', 'ws_price'])
    df['markup'] = df['avg_price'] / df['ws_price'] - 1

    # [修复] 动态上界: P99替代魔法5.0
    markup_p99 = df['markup'].quantile(0.99)
    df = df[(df['markup'] > MARKUP_FILTER_MIN) & (df['markup'] < markup_p99)]

    # 每品P85
    product_bounds = df.groupby('product_code').agg(
        cat_name=('cat_name', 'first'),
        markup_p85=('markup', lambda x: x.quantile(0.85)),
        markup_p25=('markup', lambda x: x.quantile(0.25)),
        markup_median=('markup', 'median'),
        n_days=('markup', 'count'),
    ).reset_index()

    cat_bounds = product_bounds.groupby('cat_name')['markup_p85'].median()
    cat_p25 = product_bounds.groupby('cat_name')['markup_p25'].median()
    global_p85 = product_bounds['markup_p85'].median()
    global_p25 = product_bounds['markup_p25'].median()

    # 冷门品(n<30): 用品类P85
    product_bounds['upper_m'] = product_bounds['markup_p85']
    mask_low = product_bounds['n_days'] < MARKUP_MIN_DAYS
    product_bounds.loc[mask_low, 'upper_m'] = (
        product_bounds.loc[mask_low, 'cat_name'].map(cat_bounds)
    )
    product_bounds['upper_m'] = product_bounds['upper_m'].fillna(global_p85)
    product_bounds['upper_m'] = product_bounds['upper_m'].clip(MARKUP_LOWER, MARKUP_FILTER_MAX)

    # [新增] 冷启动品: 用品类P25 (保守)
    product_bounds['upper_m_cold'] = (
        product_bounds['cat_name'].map(cat_p25).fillna(global_p25)
    ).clip(MARKUP_LOWER, MARKUP_FILTER_MAX)

    # [修复] 批发价/售价比率统计
    df['ws_ratio'] = df['ws_price'] / df['avg_price']
    median_ws_ratio = df['ws_ratio'].median()
    print(f"[step2.5] 批发价/售价中位数={median_ws_ratio:.3f} (fallback ratio)")

    n_products = len(product_bounds)
    print(f"[step2.5] 单品加成上限: {n_products}品, P85中位数={global_p85*100:.0f}%, "
          f"P99动态上界={markup_p99*100:.0f}%")

    return (product_bounds.set_index('product_code')['upper_m'].to_dict(),
            product_bounds.set_index('product_code')['upper_m_cold'].to_dict(),
            product_bounds, median_ws_ratio)

def run_optimization():
    """主函数: 对251品×7天逐品逐日优化"""
    pred_raw = pd.read_csv(OUT_DIR / 'q2_pred_fused.csv')
    
    # 如果pred是长格式(有day/pred_rf列) → 转换为宽格式(d1~d7)
    if 'day' in pred_raw.columns and 'pred_rf' in pred_raw.columns:
        pred = pred_raw.pivot(index='product_code', columns='day', values='pred_rf').reset_index()
        pred.columns = ['product_code'] + [f'd{int(c)}' for c in pred.columns if c != 'product_code']
    else:
        pred = pred_raw
    # 更新: DML弹性 → 读eta_filled (保持兼容)
    eta_df = pd.read_csv(OUT_DIR / 'q2_elasticity.csv')
    if 'eta_filled' not in eta_df.columns:
        eta_df['eta_filled'] = eta_df.get('eta_dml', eta_df.get('eta', -0.35))
    markup_bounds, markup_cold_bounds, bound_stats, median_ws_ratio = compute_product_markup_bounds()

    # 单品元信息
    product_info = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    product_meta = product_info.groupby('product_code').agg(
        cat_name=('cat_name', 'first'),
        loss_rate=('loss_rate', 'mean'),
        hist_avg_price=('avg_price', 'mean'),
        recent_ws_price=('ws_price', lambda x: x.iloc[-7:].mean() if len(x) >= 7 else x.mean()),
    ).reset_index()

    # 冷启动品上下文
    cold_ctx_path = OUT_DIR / 'cold_start_context.csv'
    cold_ctx = {}
    if os.path.exists(cold_ctx_path):
        cc = pd.read_csv(cold_ctx_path)
        for _, r in cc.iterrows():
            cold_ctx[int(r['product_code'])] = {
                'cat_name': r['cat_name'],
                'cat_avg_ws': r['cat_avg_ws'],
                'cat_avg_price': r['cat_avg_price'],
                'loss_rate': r['loss_rate'],
            }

    results = []
    for _, row in pred.iterrows():
        code = int(row['product_code'])
        meta = product_meta[product_meta['product_code'] == code]

        # 冷启动品特殊处理
        is_cold_start = len(meta) == 0
        if is_cold_start and code in cold_ctx:
            ctx = cold_ctx[code]
            c_cost = ctx['cat_avg_ws']
            p_mean = ctx['cat_avg_price']
            delta = ctx['loss_rate']
            upper_m = markup_cold_bounds.get(code, MARKUP_COLD_FALLBACK_PERCENTILE)
        elif len(meta) == 0:
            continue
        else:
            c_cost = meta['recent_ws_price'].values[0]
            p_mean = meta['hist_avg_price'].values[0]
            delta = meta['loss_rate'].values[0]
            upper_m = markup_bounds.get(code, GLOBAL_UPPER_FALLBACK)

        eta_row = eta_df[eta_df['product_code'] == code]
        if len(eta_row) == 0:
            continue
        eta = eta_row['eta_filled'].values[0]

        # [修复] 批发价fallback从数据推导
        if pd.isna(c_cost) or c_cost <= 0:
            c_cost = p_mean * median_ws_ratio

        for d in range(1, 8):
            Q0 = row[f'd{d}']
            if Q0 <= 0: continue
            opt = optimize_single_product(Q0, eta, c_cost, p_mean, delta, upper_m)

            cat_name = ''
            if is_cold_start and code in cold_ctx:
                cat_name = cold_ctx[code]['cat_name']
            elif len(meta) > 0:
                cat_name = meta['cat_name'].values[0]

            results.append({
                'product_code': code,
                'cat_name': cat_name,
                'day': d,
                'date': f'2023-07-{d:02d}',
                'is_cold_start': int(is_cold_start),
                'predicted_demand_kg': round(Q0, 2),
                'eta': round(eta, 4),
                'wholesale_price': round(c_cost, 2),
                'markup_upper': round(upper_m, 4),
                'optimal_markup': opt['markup_rate'],
                'optimal_price': opt['price'],
                'replenish_qty_kg': opt['replenish_qty_kg'],
                'expected_sales_kg': opt['expected_sales_kg'],
                'daily_profit_yuan': opt['profit_yuan'],
            })

    out = pd.DataFrame(results)
    out.to_csv(OUT_DIR / 'q2_final_plan.csv', index=False)

    # 品类汇总
    cat_summary = out.groupby('cat_name').agg(
        n_products=('product_code', 'nunique'),
        n_cold_start=('is_cold_start', 'sum'),
        total_profit=('daily_profit_yuan', 'sum'),
        avg_markup=('optimal_markup', 'mean'),
        avg_upper=('markup_upper', 'mean'),
        avg_replenish=('replenish_qty_kg', 'mean'),
    ).round(2)
    cat_summary['avg_markup_pct'] = (cat_summary['avg_markup'] * 100).round(0)
    cat_summary.to_csv(OUT_DIR / 'q2_profit_summary.csv')

    total = out['daily_profit_yuan'].sum()
    n_products = out['product_code'].nunique()
    n_markup_types = out['optimal_markup'].nunique()
    print(f"[step2.5] 7天总利润: {total:,.0f}元 ({n_products}品, {n_markup_types}种加成率)")
    return out

if __name__ == '__main__':
    run_optimization()
