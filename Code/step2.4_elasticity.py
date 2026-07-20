# -*- coding: utf-8 -*-
# ============================================================
# step2.4_elasticity.py - Q2 因果需求弹性 (DML Double ML) v3.0
#   DML: Partialling Out → 剔除混杂 → 因果η
#   对照: Huber稳健回归 (抗异常值)
#   缺失: 用品类中位数填充
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import r2_score
from step0_config import *

CONTROLS = ['dow_sin', 'dow_cos', 'month_sin', 'month_cos', 'is_weekend']

def estimate_elasticity():
    """DML因果弹性 + Huber对照"""
    df = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date']).dropna(subset=['avg_price'])
    
    # 只用有销售的日
    df = df[df['sales_kg'] > 0].copy()
    
    df['log_sales'] = np.log(df['sales_kg'])
    df['log_price'] = np.log(df['avg_price'] + 0.01)
    df['dow'] = df['sale_date'].dt.dayofweek
    df['is_weekend'] = (df['dow'] >= 5).astype(int)
    df['dow_sin'] = np.sin(2 * np.pi * df['dow'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dow'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['sale_date'].dt.month / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['sale_date'].dt.month / 12)

    results = []
    for code, group in df.groupby('product_code'):
        cat = group['cat_name'].iloc[0]
        n = len(group)
        if n < ELASTICITY_MIN_SAMPLES:
            results.append({'product_code': int(code), 'cat_name': cat,
                           'eta_dml': np.nan, 'eta_huber': np.nan,
                           'r2': np.nan, 'n_samples': n})
            continue
        
        X = group[CONTROLS].values
        y = group['log_sales'].values
        d = group['log_price'].values
        
        try:
            # === DML Partialling Out ===
            gb_y = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=SEED)
            gb_y.fit(X, y)
            y_tilde = y - gb_y.predict(X)
            
            gb_d = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=SEED)
            gb_d.fit(X, d)
            d_tilde = d - gb_d.predict(X)
            
            eta_dml = np.dot(y_tilde, d_tilde) / max(np.dot(d_tilde, d_tilde), 1e-6)
            r2_val = 1 - np.sum((y_tilde - eta_dml * d_tilde)**2) / max(np.sum(y_tilde**2), 1e-6)
        except:
            eta_dml = np.nan; r2_val = np.nan
        
        # === Huber (对照) ===
        try:
            X_huber = np.column_stack([d, X])
            hr = HuberRegressor(epsilon=1.35, max_iter=200)
            hr.fit(X_huber, y)
            eta_huber = hr.coef_[0]
        except:
            eta_huber = np.nan
        
        results.append({'product_code': int(code), 'cat_name': cat,
                       'eta_dml': round(eta_dml, 4) if not (isinstance(eta_dml, float) and np.isnan(eta_dml)) else np.nan,
                       'eta_huber': round(eta_huber, 4) if not (isinstance(eta_huber, float) and np.isnan(eta_huber)) else np.nan,
                       'r2': round(r2_val, 4) if not (isinstance(r2_val, float) and np.isnan(r2_val)) else np.nan,
                       'n_samples': n})

    eta_df = pd.DataFrame(results)
    
    # 缺失填补: 品类中位数 → 全局fallback
    cat_eta = eta_df.groupby('cat_name')['eta_dml'].median()
    eta_df['eta_filled'] = eta_df['eta_dml'].fillna(
        eta_df['cat_name'].map(cat_eta)
    ).fillna(ELASTICITY_FALLBACK_ETA)
    # η ∈ [-3, 0.3]
    eta_df['eta_filled'] = eta_df['eta_filled'].clip(-3.0, -0.01)

    cat_summary = eta_df.groupby('cat_name').agg(
        n_products=('product_code', 'count'),
        mean_eta=('eta_filled', 'mean'),
        std_eta=('eta_filled', 'std'),
        mean_r2=('r2', 'mean'),
    ).round(4)

    print("[step2.4] DML因果弹性 + Huber对照:")
    for cat, row in cat_summary.iterrows():
        print(f"  {cat}: eta={row['mean_eta']:.3f}±{row['std_eta']:.3f} R2={row['mean_r2']:.3f}")

    eta_df[['product_code', 'cat_name', 'eta_dml', 'eta_huber', 'eta_filled', 'r2', 'n_samples']].to_csv(
        OUT_DIR / 'q2_elasticity.csv', index=False)
    cat_summary.to_csv(OUT_DIR / 'q2_elasticity_cat_summary.csv')
    return eta_df, cat_summary

if __name__ == '__main__':
    estimate_elasticity()
