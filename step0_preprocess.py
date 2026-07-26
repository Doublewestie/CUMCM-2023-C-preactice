# -*- coding: utf-8 -*-
# ============================================================
# step0_preprocess.py - 数据预处理 (v2.0)
#   修复项:
#     [P0] 批发价三级兜底填充 (消除静默丢数据)
#     [P0] 冷启动品独立输出 (不污染训练数据)
#     [P1] 路径全部从config导入 (消除硬编码)
#     [P2] 批发价Winsorize per category
#     [P2] 未知sale_type警告+兜底策略
#     [P2] 活跃期零销量日填充 + 标记列
#     [P3] avg_price改为销售额加权平均
#     [P3] 数据验证assertions
#   输出:
#     product_daily.csv      — 仅含真实销售数据(无冷启动假行)
#     cold_start_context.csv — 冷启动品上下文(供独立预测)
#     daily_total.csv        — 日总销量
#     cat_daily_pivot.csv    — 品类×日pivot
#     product_stats.csv      — 单品汇总统计
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from step0_config import *

def _validate_data(p1, p2, p3, p4):
    """数据完整性验证"""
    # 断言1: 附件1 应含251品6品类
    assert len(p1) >= 251, f"附件1单品数异常: {len(p1)}"
    assert p1['cat_name'].nunique() == 6, f"品类数异常: {p1['cat_name'].nunique()}"

    # 断言2: 附件2有销售和退货两种类型
    sale_types = set(p2['sale_type'].unique())
    assert SALE_TYPE_SALE in sale_types, f"附件2缺少'{SALE_TYPE_SALE}'类型"
    unknown = sale_types - VALID_SALE_TYPES
    if SALE_TYPE_RETURN in sale_types:
        pass  # 正常
    if unknown:
        print(f"[step0] WARNING: 未知sale_type={unknown}, 将按销售处理")

    # 断言3: 附件4应含6品类
    assert len(p4) == 6, f"附件4品类数异常: {len(p4)}"
    print(f"[step0] 数据验证通过: {len(p1)}品, {len(p2):,}笔交易, {len(p3):,}条批发价, {len(p4)}品类损耗")

def load_and_clean():
    """主函数: 读取→清洗→聚合→输出"""

    # ========== 1. 读取4个附件 ==========
    p1 = pd.read_excel(ATTACHMENT_1)
    p1.columns = ['product_code', 'product_name', 'cat_code', 'cat_name']
    p1['product_code'] = p1['product_code'].astype(int)

    p2 = pd.read_excel(ATTACHMENT_2)
    p2.columns = ['sale_date', 'scan_time', 'product_code', 'sales_kg', 'unit_price', 'sale_type', 'is_discount']
    p2['sale_date'] = pd.to_datetime(p2['sale_date'])
    p2['product_code'] = p2['product_code'].astype(int)

    p3 = pd.read_excel(ATTACHMENT_3)
    p3.columns = ['ws_date', 'product_code', 'ws_price']
    p3['ws_date'] = pd.to_datetime(p3['ws_date'])
    p3['product_code'] = p3['product_code'].astype(int)

    p4 = pd.read_excel(ATTACHMENT_4)
    p4.columns = ['cat_code', 'cat_name', 'loss_rate_pct']
    p4['loss_rate'] = p4['loss_rate_pct'] / 100.0

    _validate_data(p1, p2, p3, p4)

    # ========== 2. 退款处理 (三种sale_type完备处理) ==========
    sales   = p2[p2['sale_type'] == SALE_TYPE_SALE].copy()
    returns = p2[p2['sale_type'] == SALE_TYPE_RETURN].copy()
    returns['sales_kg'] = -returns['sales_kg'].abs()
    returns['is_return'] = True

    # 未知类型: 警告+按销售兜底
    other = p2[~p2['sale_type'].isin(VALID_SALE_TYPES)].copy()
    if len(other) > 0:
        print(f"[step0] WARNING: {len(other)}笔未知sale_type={other['sale_type'].unique().tolist()}, 按销售处理")
        other['is_return'] = False

    sales['is_return'] = False
    all_sales = pd.concat([sales, returns, other], ignore_index=True)

    assert len(returns) <= 500, f"退货记录异常多: {len(returns)}"
    print(f"[step0] 销售{len(sales):,}笔 + 退货{len(returns)}笔 + 未知{len(other)}笔 = {len(all_sales):,}笔")

    # ========== 3. 日-单品聚合 (销售额加权平均价) ==========
    all_sales['revenue'] = all_sales['sales_kg'] * all_sales['unit_price']

    daily_product = all_sales.groupby(['sale_date', 'product_code']).agg(
        sales_kg=('sales_kg', 'sum'),
        total_revenue=('revenue', 'sum'),
        is_return_day=('is_return', 'any'),
        is_discount_pct=('is_discount', lambda x: (x == '是').mean()),
    ).reset_index()

    # 销售额加权均价 = 总营收 / 总销量 (避免简单均值误差)
    daily_product['avg_price'] = (daily_product['total_revenue'] / daily_product['sales_kg'].abs().clip(lower=1e-6)).round(4)
    daily_product.drop(columns=['total_revenue'], inplace=True)

    # 标记净退货日(退货>销售, 销量为负或零)
    daily_product['is_net_return_day'] = (daily_product['sales_kg'] <= 0).astype(int)
    neg_days = daily_product['is_net_return_day'].sum()
    if neg_days > 0:
        print(f"[step0] WARNING: {neg_days}个净退货/零销量日 (退货>=销售)")

    # ========== 4. 关联品类/损耗/批发价 ==========
    daily_product = daily_product.merge(p1[['product_code', 'cat_code', 'cat_name']], on='product_code', how='left')
    daily_product = daily_product.merge(p4[['cat_name', 'loss_rate']], on='cat_name', how='left')
    daily_product = daily_product.merge(p3, left_on=['sale_date', 'product_code'], right_on=['ws_date', 'product_code'], how='left')
    daily_product.drop(columns=['ws_date'], inplace=True, errors='ignore')

    # ========== 5. 批发价三级兜底填充 (消除静默丢数据) ==========
    n_before = daily_product['ws_price'].isna().sum()
    print(f"[step0] ws_price NaN before fill: {n_before}")

    daily_product = daily_product.sort_values(['product_code', 'sale_date'])

    # L1: 按单品向前填充 (同一产品找最近已知批发价)
    daily_product['ws_price'] = daily_product.groupby('product_code')['ws_price'].ffill()
    n_after_l1 = daily_product['ws_price'].isna().sum()

    # L2: 按(日期,品类)均值填充
    daily_product['ws_price'] = daily_product.groupby(['sale_date', 'cat_name'])['ws_price'].transform(
        lambda x: x.fillna(x.mean())
    )
    n_after_l2 = daily_product['ws_price'].isna().sum()

    # L3: 全局均值兜底
    global_ws_mean = daily_product['ws_price'].mean()
    daily_product['ws_price'] = daily_product['ws_price'].fillna(global_ws_mean)
    n_after_l3 = daily_product['ws_price'].isna().sum()

    print(f"[step0] ws_price fill: {n_before}→L1(fill)→{n_after_l1}→L2(fill)→{n_after_l2}→L3(fill)→{n_after_l3}")
    assert n_after_l3 == 0, f"FATAL: ws_price仍有{n_after_l3}个NaN!"

    # ========== 6. 批发价Winsorize (按品类P1/P99) ==========
    n_outliers = 0
    for cat in CATEGORY_NAMES:
        mask = daily_product['cat_name'] == cat
        if mask.sum() == 0: continue
        p1_val, p99 = daily_product.loc[mask, 'ws_price'].quantile([0.01, 0.99])
        before = daily_product.loc[mask, 'ws_price']
        daily_product.loc[mask, 'ws_price'] = before.clip(p1_val, p99)
        n_outliers += ((before < p1_val) | (before > p99)).sum()
    print(f"[step0] ws_price Winsorize: {n_outliers}个极端值已clip到品类P1~P99")

    # ========== 7. 活跃期零销量日填充 ==========
    daily_product = daily_product.sort_values(['product_code', 'sale_date']).reset_index(drop=True)

    filled_rows = []
    for code, group in daily_product.groupby('product_code'):
        group = group.sort_values('sale_date')
        if len(group) < 1: continue
        first_date = group['sale_date'].min()
        last_date = group['sale_date'].max()
        all_dates = pd.date_range(first_date, last_date, freq='D')
        existing_dates = set(group['sale_date'])
        missing_dates = [d for d in all_dates if d not in existing_dates]

        for md in missing_dates:
            ref_row = group.iloc[0].copy()
            ref_row['sale_date'] = md
            ref_row['sales_kg'] = 0.0
            ref_row['avg_price'] = ref_row['avg_price'] if pd.notna(ref_row['avg_price']) else group['avg_price'].mean()
            ref_row['is_discount_pct'] = 0.0
            ref_row['is_return_day'] = False
            ref_row['is_net_return_day'] = 0
            filled_rows.append(ref_row)

    if filled_rows:
        daily_product = pd.concat([daily_product, pd.DataFrame(filled_rows)], ignore_index=True)
        daily_product = daily_product.sort_values(['product_code', 'sale_date']).reset_index(drop=True)
    daily_product['is_zero_sales_day'] = (daily_product['sales_kg'] == 0).astype(int)
    print(f"[step0] 零销量日填充: {len(filled_rows)}行 (活跃期内缺失日, sales_kg=0)")

    # ========== 8. 冷启动品: 独立上下文文件 (不污染product_daily) ==========
    sale_codes = set(daily_product[daily_product['sales_kg'] > 0]['product_code'].unique())
    all_codes = set(p1['product_code'].unique())
    cold_start_codes = all_codes - sale_codes

    assert len(cold_start_codes) == 5, f"冷启动品数异常: 预期5, 实际{len(cold_start_codes)}: {cold_start_codes}"

    if cold_start_codes:
        cat_weekday = {}
        # 用有销售日计算品类统计 (排除零填充)
        daily_sales_only = daily_product[daily_product['sales_kg'] > 0]
        for cat in CATEGORY_NAMES:
            mask_cat = daily_sales_only['cat_name'] == cat
            if mask_cat.sum() == 0: continue
            cat_data = daily_sales_only[mask_cat].copy()
            cat_data['dow'] = cat_data['sale_date'].dt.dayofweek
            dow_avg = cat_data.groupby('dow')['sales_kg'].mean()
            overall = cat_data['sales_kg'].mean()
            cat_weekday[cat] = {d: dow_avg.get(d, overall) / max(overall, 1e-6) for d in range(7)}

        # 每品日均销量: 按品取均值再取median (代表"典型品"的销量水平)
        product_means = daily_sales_only.groupby(['product_code', 'cat_name'])['sales_kg'].mean().reset_index()
        cat_median = product_means.groupby('cat_name')['sales_kg'].median()
        cat_std   = product_means.groupby('cat_name')['sales_kg'].std()
        cat_n     = daily_sales_only.groupby('cat_name')['product_code'].nunique()
        cat_price_mean = daily_sales_only.groupby('cat_name')['avg_price'].mean()
        cat_ws_mean    = daily_sales_only.groupby('cat_name')['ws_price'].mean()

        cold_context_rows = []
        for code in sorted(cold_start_codes):
            info = p1[p1['product_code'] == code].iloc[0]
            cat = info['cat_name']
            cats_mean_val = cat_median.get(cat, daily_sales_only['sales_kg'].median())
            cats_std_val  = cat_std.get(cat, daily_sales_only['sales_kg'].std())
            cats_n_val    = int(cat_n.get(cat, 10))
            cat_price_mean_val = cat_price_mean.get(cat, daily_sales_only['avg_price'].mean())
            cat_ws_mean_val    = cat_ws_mean.get(cat, daily_sales_only['ws_price'].mean())

            cold_context_rows.append({
                'product_code': int(code),
                'product_name': info['product_name'],
                'cat_name': cat,
                'cat_avg_sales': round(cats_mean_val, 4),
                'cat_std_sales': round(cats_std_val, 4),
                'cat_n_records': cats_n_val,
                'cat_avg_price': round(cat_price_mean_val, 4),
                'cat_avg_ws': round(cat_ws_mean_val, 4),
                'loss_rate': LOSS_RATES.get(cat, 0.12),
                'n_cat_products': int(cat_n.get(cat, 10)),
                'cat_weekday_pattern': cat_weekday.get(cat, {}),
            })

        cold_df = pd.DataFrame(cold_context_rows)
        cold_df.to_csv(OUT_DIR / 'cold_start_context.csv', index=False)
        print(f"[step0] cold_start_context: {len(cold_df)}品 ({cold_start_codes})")

    # ========== 9. 输出 (仅真实数据, 无冷启动假行) ==========
    # 冷启动品不加入product_daily (仅保留真实销售记录)
    out_cols = [c for c in PRODUCT_DAILY_COLS if c in daily_product.columns]
    daily_product = daily_product[daily_product['product_code'].isin(sale_codes)]  # 排除冷启动
    daily_product[out_cols].to_csv(OUT_DIR / 'product_daily.csv', index=False)

    # 日总销量
    daily_total = daily_product.groupby('sale_date')['sales_kg'].sum().reset_index().sort_values('sale_date')
    daily_total.to_csv(OUT_DIR / 'daily_total.csv', index=False)

    # 品类日pivot
    cat_daily = daily_product.groupby(['sale_date', 'cat_name'])['sales_kg'].sum().reset_index()
    cat_daily_pivot = cat_daily.pivot(index='sale_date', columns='cat_name', values='sales_kg').fillna(0).sort_index()
    cat_daily_pivot.to_csv(OUT_DIR / 'cat_daily_pivot.csv')

    # 单品汇总
    product_stats = daily_product.groupby('product_code').agg(
        cat_name=('cat_name', 'first'),
        total_sales=('sales_kg', 'sum'),
        avg_daily=('sales_kg', 'mean'),
        std_daily=('sales_kg', 'std'),
        n_days=('sale_date', 'nunique'),
        n_zero_days=('is_zero_sales_day', 'sum'),
        n_return_days=('is_net_return_day', 'sum'),
        avg_price=('avg_price', 'mean'),
        avg_ws_price=('ws_price', 'mean'),
        avg_loss_rate=('loss_rate', 'mean'),
        discount_pct=('is_discount_pct', 'mean'),
    ).reset_index()
    product_stats['cv_daily'] = product_stats['std_daily'] / (product_stats['avg_daily'] + 1e-6)
    product_stats.to_csv(OUT_DIR / 'product_stats.csv', index=False)

    # ========== 10. 最终质量报告 ==========
    quality = {
        '总单品数': len(all_codes),
        '有销售记录品': len(sale_codes),
        '冷启动品(0销售)': len(cold_start_codes),
        '总交易天数': daily_product['sale_date'].nunique(),
        '退货笔数': len(returns),
        '净退货日数': int(neg_days),
        '零销量填充日数': len(filled_rows),
        '打折天数比例': float(round(daily_product['is_discount_pct'].mean() * 100, 1)),
        'product_daily行数': len(daily_product),
        '批发价NaN剩余': int(daily_product['ws_price'].isna().sum()),
    }
    print(f"\n[step0] ========== 数据质量报告 ==========")
    for k, v in quality.items():
        print(f"  {k}: {v}")
    print(f"[step0] =====================================")

    return {
        'product_daily': str(OUT_DIR / 'product_daily.csv'),
        'cold_start_context': str(OUT_DIR / 'cold_start_context.csv'),
        'daily_total': str(OUT_DIR / 'daily_total.csv'),
        'cat_daily_pivot': str(OUT_DIR / 'cat_daily_pivot.csv'),
        'product_stats': str(OUT_DIR / 'product_stats.csv'),
    }

if __name__ == '__main__':
    load_and_clean()
