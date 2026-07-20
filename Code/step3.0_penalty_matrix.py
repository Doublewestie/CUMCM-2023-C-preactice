# -*- coding: utf-8 -*-
# ============================================================
# step3.0_penalty_matrix.py - Q3 替代品惩罚矩阵构建
#   双层惩罚:
#     层1: 品类级NMI > 0.3 → 视为替代品(互信息捕捉非线性替代关系)
#     层2: A类品之间单品级MI > 0.3 → 额外惩罚(核心品内部竞争)
#   同时筛选候选品: 6/24-30有销售 + Q2有预测的
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from sklearn.metrics import mutual_info_score
from step0_config import *
from plot_config import *

PENALTY_THRESHOLD = 0.3  # NMI/MI阈值

def discretize(series, n_bins=3):
    """连续值→离散标签, 用于MI计算"""
    s = series.dropna()
    if len(s) < 5 or len(s.unique()) < n_bins:
        return pd.Series(['M'] * len(series), index=series.index)
    try: return pd.qcut(s, n_bins, labels=['L','M','H'], duplicates='drop')
    except ValueError: return pd.Series(['M'] * len(series), index=series.index)

def build_penalty_matrix():
    # ---- 层1: 品类级NMI(来自Q1) ----
    nmi_cat = pd.read_csv(OUT_DIR / 'q1_nmi_matrix.csv', index_col=0)

    # ---- 层2: A类品单品级MI ----
    abc = pd.read_csv(OUT_DIR / 'q1_abc_result.csv')
    a_codes = set(abc[abc['abc_class'] == 'A']['product_code'].astype(int))
    product_info = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    product_cat = product_info.groupby('product_code')['cat_name'].first().to_dict()

    a_data = product_info[product_info['product_code'].isin(a_codes)]
    if len(a_data) > 0:
        a_pivot = a_data.pivot(index='sale_date', columns='product_code', values='sales_kg').fillna(0)
        a_cats_present = sorted(a_pivot.columns)
        mi_aa = pd.DataFrame(index=a_cats_present, columns=a_cats_present, dtype=float)
        for i in a_cats_present:
            for j in a_cats_present:
                if i >= j: continue
                mi_aa.loc[i, j] = mutual_info_score(discretize(a_pivot[i]), discretize(a_pivot[j]))
        max_mi = mi_aa.max().max() if mi_aa.max().max() > 0 else 1
        mi_aa_norm = mi_aa / max_mi
    else:
        mi_aa_norm = pd.DataFrame()

    # ---- 候选品: 6/24-30有销售 + Q2利润 + 关联单品名称 ----
    plan = pd.read_csv(OUT_DIR / 'q2_final_plan.csv')
    d1_profit = plan[plan['day'] == 1][['product_code', 'daily_profit_yuan', 'cat_name', 'eta', 'replenish_qty_kg']].copy()
    june_sales = product_info[(product_info['sale_date'] >= '2023-06-24') & (product_info['sale_date'] <= '2023-06-30')]
    available_codes = set(june_sales['product_code'].unique())
    d1_profit = d1_profit[d1_profit['product_code'].isin(available_codes)]

    p1 = pd.read_excel(ATTACHMENT_1)
    p1.columns = ['product_code', 'product_name', 'cat_code', 'cat_name']
    p1['product_code'] = p1['product_code'].astype(int)
    name_map = dict(zip(p1['product_code'], p1['product_name']))
    d1_profit['product_name'] = d1_profit['product_code'].map(name_map)

    candidates = d1_profit.rename(columns={'daily_profit_yuan': 'profit', 'replenish_qty_kg': 'qty_kg'})
    candidates.to_csv(OUT_DIR / 'q3_candidates.csv', index=False)

    # ---- 构建惩罚矩阵: 品类NMI + A类品MI ----
    codes = candidates['product_code'].tolist(); n = len(codes)
    penalty = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            cat_i = product_cat.get(codes[i], ''); cat_j = product_cat.get(codes[j], '')
            if cat_i in nmi_cat.index and cat_j in nmi_cat.columns:
                nmi_val = nmi_cat.loc[cat_i, cat_j]
                if nmi_val > PENALTY_THRESHOLD:
                    penalty[i, j] = penalty[j, i] = round(nmi_val, 4)
            # 单品级MI额外惩罚
            if codes[i] in mi_aa_norm.index and codes[j] in mi_aa_norm.columns:
                mi_val = mi_aa_norm.loc[codes[i], codes[j]]
                if not np.isnan(mi_val) and mi_val > PENALTY_THRESHOLD:
                    penalty[i, j] = min(1.0, penalty[i, j] + mi_val * 0.5)
                    penalty[j, i] = penalty[i, j]

    pd.DataFrame(penalty, index=codes, columns=codes).to_csv(OUT_DIR / 'q3_penalty_matrix.csv')
    print(f"[step3.0] 候选{len(codes)}品, 品类NMI+A类MI双层惩罚矩阵")
    return candidates, penalty

if __name__ == '__main__':
    build_penalty_matrix()
