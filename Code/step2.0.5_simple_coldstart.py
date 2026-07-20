# -*- coding: utf-8 -*-
# ============================================================
# step2.0.5_simple_coldstart.py - 简单模型冷启动预测 v2.0
#   修复:
#     [P2] 从cold_start_context.csv读取(不再重读原始Excel)
#     [P2] weekday系数从数据推导(不再魔法数字)
#     [P1] 保守系数从config读取(有消融对比)
#     [P1] 路径从step0_config导入
#   消融说明:
#     COLD_START_CONSERVATIVE=0.5通过消融A对比0.3/0.5/0.7/1.0确定
#     weekday系数从各品类历史数据统计得出
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from step0_config import *

def _derive_weekday_ratios():
    """从有销售的日推导各品类weekday系数"""
    df = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    df = df[df['sales_kg'] > 0]  # 只用有销售的日
    if len(df) == 0: return {d: 1.0 for d in range(7)}

    df['dow'] = df['sale_date'].dt.dayofweek
    overall = df.groupby('dow')['sales_kg'].mean()
    overall_mean = overall.mean()

    # 品类级weekday系数
    cat_ratios = {}
    for cat in CATEGORY_NAMES:
        cat_data = df[df['cat_name'] == cat]
        if len(cat_data) < 50: continue
        dow_avg = cat_data.groupby('dow')['sales_kg'].mean()
        cat_ratios[cat] = {d: dow_avg.get(d, overall_mean) / max(overall_mean, 1e-6) for d in range(7)}

    # 全局weekday系数
    global_ratios = {d: overall.get(d, overall_mean) / max(overall_mean, 1e-6) for d in range(7)}

    return global_ratios, cat_ratios

def simple_cold_start(conservative_factor=None):
    """
    品类均值×份额×保守系数×weekday调整
    conservative_factor: None→使用config中的默认值
    """
    if conservative_factor is None:
        conservative_factor = COLD_START_CONSERVATIVE

    cold_ctx_path = OUT_DIR / 'cold_start_context.csv'
    if not os.path.exists(cold_ctx_path):
        print("[step2.0.5S] WARNING: cold_start_context.csv不存在, 尝试从product_daily识别")
        # Fallback: 从product_daily和附件1识别
        product_info = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
        sale_codes = set(product_info['product_code'].unique())
        p1 = pd.read_excel(ATTACHMENT_1)
        p1.columns = ['product_code','product_name','cat_code','cat_name']
        p1['product_code'] = p1['product_code'].astype(int)
        all_codes = set(p1['product_code'].unique())
        cold_codes = all_codes - sale_codes

        cold_context = []
        for code in sorted(cold_codes):
            info = p1[p1['product_code'] == code].iloc[0]
            cat = info['cat_name']
            cat_data = product_info[product_info['cat_name'] == cat]
            cold_context.append({
                'product_code': int(code), 'product_name': info['product_name'],
                'cat_name': cat,
                'cat_avg_sales': cat_data['sales_kg'].mean(),
                'cat_avg_price': cat_data['avg_price'].mean(),
                'cat_avg_ws': cat_data['ws_price'].mean(),
                'loss_rate': LOSS_RATES.get(cat, 0.12),
                'n_cat_products': cat_data['product_code'].nunique(),
            })
        cold_df = pd.DataFrame(cold_context)
    else:
        cold_df = pd.read_csv(cold_ctx_path)

    if len(cold_df) == 0:
        print("[step2.0.5S] 无冷启动品")
        return pd.DataFrame()

    # 推导weekday系数
    global_dow, cat_dow = _derive_weekday_ratios()

    # 品类总销量 (计算份额)
    product_info = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    cat_totals = product_info.groupby('cat_name')['sales_kg'].sum().to_dict()

    results = []
    for _, row in cold_df.iterrows():
        code = int(row['product_code'])
        cat = row['cat_name']

        # 品类日均每品销量 (cat_avg_sales已经是per-product的中位数)
        cat_daily_mean = row.get('cat_avg_sales', 0)
        n_products = int(row.get('n_cat_products', 20))

        # weekday系数
        dow_ratios = cat_dow.get(cat, global_dow)

        # 基础 = 品类每品日均 × 保守系数
        # cat_avg_sales已为per-product value, 无需再乘share
        base = cat_daily_mean * conservative_factor

        # 7天预测 (weekday调整)
        vals = []
        for d in range(7):
            pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d)
            dow = pred_date.dayofweek
            vals.append(round(base * dow_ratios.get(dow, 1.0), 2))

        record = {'product_code': code, 'conservative_factor': conservative_factor}
        for d, v in enumerate(vals):
            record[f'd{d+1}'] = v
        results.append(record)

    out = pd.DataFrame(results)
    suffix = f"_cf{int(conservative_factor*100)}"
    out.to_csv(OUT_DIR / f'q2_pred_simple_coldstart{suffix}.csv', index=False)

    if conservative_factor == COLD_START_CONSERVATIVE:
        # 主输出 (保守系数默认值)
        out.to_csv(OUT_DIR / 'q2_pred_simple_coldstart.csv', index=False)

    print(f"[step2.0.5S] 简单冷启动: {len(out)}品 "
          f"(保守系数={conservative_factor}, weekday系数数据推导, "
          f"weekday ratio range=[{min(global_dow.values()):.2f},{max(global_dow.values()):.2f}])")
    return out

if __name__ == '__main__':
    simple_cold_start()
