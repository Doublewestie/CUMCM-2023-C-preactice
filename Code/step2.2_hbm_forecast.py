# -*- coding: utf-8 -*-
# ============================================================
# step2.2_hbm_forecast.py - Q2 辅助模型: 层次贝叶斯收缩估计(HBM)
#   核心公式: shrink_mean = λ·μ_product + (1-λ)·μ_category
#             λ = n / (n + σ²_product/σ²_category)
#   热门品(n大→λ≈1): 靠自己        冷门品(n小→λ≈0): 借品类信息
#   输出后验标准差+置信度, 供step2.3自适应权重使用
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from step0_config import *

def hbm_shrinkage():
    """经验贝叶斯收缩: 251品全覆盖, 冷启动品λ强制=0.1"""
    df = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])

    # ---- 品类层: between-product方差 (修复) ----
    # 品类先验方差 = 各品均值的方差 (不是日观测的方差)
    prod_stats = df.groupby('product_code').agg(
        cat_name=('cat_name','first'),
        prod_mean=('sales_kg','mean'),
        prod_var=('sales_kg','var'),
        prod_n=('sales_kg','count'),
    ).reset_index()
    
    # 品类级统计
    cat_stats = prod_stats.groupby('cat_name').agg(
        cat_var_between=('prod_mean','var'),      # 品均值间的方差 (between-product)
        prod_var_avg=('prod_var','mean'),          # 品内日波动均值 (within-day avg)
        cat_mean_val=('prod_mean','median'),       # 品类中位数
    ).reset_index()
    
    global_mean = prod_stats['prod_mean'].median()
    
    results = []
    for _, row in prod_stats.iterrows():
        code = int(row['product_code'])
        cat = row['cat_name']
        cat_row = cat_stats[cat_stats['cat_name'] == cat]
        
        prod_mean = row['prod_mean']
        prod_var = row['prod_var']
        prod_n = row['prod_n']
        
        if len(cat_row) > 0:
            cat_var_b = max(cat_row['cat_var_between'].values[0], 1e-6)
            cat_mean_v = cat_row['cat_mean_val'].values[0]
        else:
            cat_var_b = 100
            cat_mean_v = prod_mean
        
        # 收缩因子 (between-product方差)
        if cat_var_b > 0 and prod_var > 0:
            lamb = prod_n / (prod_n + prod_var / cat_var_b)
        elif prod_n <= 7:
            lamb = HBM_COLD_LAMBDA
        else:
            lamb = HBM_FALLBACK_LAMBDA
        
        shrink_mean = lamb * prod_mean + (1 - lamb) * cat_mean_v
        posterior_std = np.sqrt(prod_var / (prod_n + prod_var / cat_var_b + 1e-6))
        confidence = lamb * (1.0 - min(posterior_std / (shrink_mean + 1e-6), 1.0))

        results.append({
            'product_code': int(code), 'cat_name': cat,
            'raw_mean': round(prod_mean, 2), 'shrink_mean': round(shrink_mean, 2),
            'lambda': round(lamb, 4), 'n_days': prod_n,
            'posterior_std': round(posterior_std, 2), 'confidence': round(confidence, 4),
        })

    out = pd.DataFrame(results)
    out.to_csv(OUT_DIR / 'q2_pred_hbm.csv', index=False)
    n_hot, n_cold = len(out[out['lambda'] > 0.9]), len(out[out['lambda'] < 0.3])
    print(f"[step2.2] HBM: {len(out)}品 (热门{n_hot}品 λ>0.9, 冷门{n_cold}品 λ<0.3)")
    return out

if __name__ == '__main__':
    hbm_shrinkage()
