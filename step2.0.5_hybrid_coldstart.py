# -*- coding: utf-8 -*-
# ============================================================
# step2.0.5_hybrid_coldstart.py - 混合冷启动预测 v3.0
#   融合: Simple(品类基线) + Look-alike(产品区分) + EWMA趋势
#   
#   公式:
#     scalesimple = cat_median × α  
#     scalepca    = Σ(wi × yi)      (look-alike K近邻加权)
#     scale       = w_s × scalesimple + (1-w_s) × scalepca
#     trend       = EWMA_recent / EWMA_global  (近期趋势修正)
#     y(d)        = scale × weekday_ratio[dow] × trend
#
#   权重w_s: 自适应 → 邻近距离CV大时更信任simple
#   EWMA: 品类日总销量的指数平滑 (β=0.9)
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from step0_config import *

FEATURES_LOOKALIKE = [
    'log_ws_price',        # 进价 (附件3, 直接反映采购成本)
    'log_avg_price',       # 售价  
    'markup_ratio',        # 加成率 (定价策略)
    'ws_price_rank_pct',   # 进价品类内分位 (成本结构)
    'avg_price_rank_pct',  # 售价品类内分位 (市场定位)
    'cost_ratio',          # ws/price (成本占比, 反向加成)
]

def _build_features():
    """构造品类内相似度特征矩阵 (以进价为核心)"""
    ps = pd.read_csv(OUT_DIR / 'product_stats.csv')
    df = ps.copy()
    
    # 基础价格特征
    df['log_ws_price']    = np.log(df['avg_ws_price'] + 0.01)
    df['log_avg_price']   = np.log(df['avg_price'] + 0.01)
    df['markup_ratio']    = df['avg_price'] / (df['avg_ws_price'] + 1e-6) - 1
    df['cost_ratio']      = df['avg_ws_price'] / (df['avg_price'] + 1e-6)
    
    # 品类内分位 (进价和售价的位置 → 产品定位)
    for cat in df['cat_name'].unique():
        mask = df['cat_name'] == cat
        df.loc[mask, 'ws_price_rank_pct']  = df.loc[mask, 'avg_ws_price'].rank(pct=True)
        df.loc[mask, 'avg_price_rank_pct'] = df.loc[mask, 'avg_price'].rank(pct=True)
    df['ws_price_rank_pct']  = df['ws_price_rank_pct'].fillna(0.5)
    df['avg_price_rank_pct'] = df['avg_price_rank_pct'].fillna(0.5)
    
    return df

def _dynamic_K(N_cat):
    return int(max(2, min(5, np.floor(np.sqrt(max(N_cat, 1))))))

def _lookalike_pca_scale(cold_feat, pool):
    """PCA→欧氏距离→K近邻加权scale + 邻接可靠性"""
    K = _dynamic_K(len(pool))
    if len(pool) < K:
        return pool['avg_daily'].mean(), 0.0, K

    scaler = StandardScaler()
    X_pool = scaler.fit_transform(pool[FEATURES_LOOKALIKE].values)
    x_cold = scaler.transform(cold_feat[FEATURES_LOOKALIKE].values.reshape(1, -1))
    
    pca = PCA(n_components=min(3, len(FEATURES_LOOKALIKE)))
    X_pca = pca.fit_transform(X_pool)
    x_cold_pca = pca.transform(x_cold)
    
    dists = np.sqrt(((X_pca - x_cold_pca) ** 2).sum(axis=1))
    neighbors = np.argsort(dists)[:K]
    weights = 1.0 / (dists[neighbors] + 1e-6)
    weights /= weights.sum()
    
    scale = np.dot(weights, pool.iloc[neighbors]['avg_daily'].values)
    
    # 邻接可靠性: 距离的CV越小→越可靠
    neighbor_sales = pool.iloc[neighbors]['avg_daily'].values
    neighbor_cv = float(np.std(neighbor_sales) / max(np.mean(neighbor_sales), 1e-6))
    reliability = 1.0 / (1.0 + neighbor_cv)
    
    return scale, reliability, K

def _ewma_trend(cat_name, beta=0.9):
    """品类日总销量的EWMA趋势因子"""
    cat_pivot = pd.read_csv(OUT_DIR / 'cat_daily_pivot.csv', parse_dates=['sale_date'], index_col='sale_date')
    if cat_name not in cat_pivot.columns:
        return 1.0
    
    series = cat_pivot[cat_name].values.astype(float)
    if len(series) < 30:
        return 1.0
    
    # 全局EWMA
    ewma_all = series[0]
    for v in series[1:]:
        ewma_all = beta * v + (1 - beta) * ewma_all
    
    # 近期EWMA (最后90天)
    recent = series[-90:]
    ewma_recent = recent[0]
    for v in recent[1:]:
        ewma_recent = beta * v + (1 - beta) * ewma_recent
    
    trend = ewma_recent / max(ewma_all, 1e-6)
    return float(np.clip(trend, 0.7, 1.3))

def _derive_weekday():
    """从有销售日推导weekday系数"""
    df = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    df = df[df['sales_kg'] > 0]
    df['dow'] = df['sale_date'].dt.dayofweek
    
    overall = df.groupby('dow')['sales_kg'].mean()
    overall_mean = overall.mean()
    global_ratios = {d: overall.get(d, overall_mean) / max(overall_mean, 1e-6) for d in range(7)}
    
    cat_ratios = {}
    for cat in CATEGORY_NAMES:
        cat_data = df[df['cat_name'] == cat]
        if len(cat_data) < 50: continue
        dow_avg = cat_data.groupby('dow')['sales_kg'].mean()
        cat_ratios[cat] = {d: dow_avg.get(d, overall_mean) / max(overall_mean, 1e-6) for d in range(7)}
    
    return global_ratios, cat_ratios

def hybrid_cold_start(conservative_factor=0.5, w_simple_base=0.6):
    """
    Simple + Look-alike PCA + EWMA趋势 混合预测
    w_simple_base: simple模型的base权重 [0, 1], 实际w根据邻接可靠性自适应
    """
    cold_ctx = pd.read_csv(OUT_DIR / 'cold_start_context.csv')
    if len(cold_ctx) == 0:
        return pd.DataFrame()
    
    # 数据准备
    product_stats = _build_features()
    cat_pools = {cat: product_stats[product_stats['cat_name'] == cat].copy() 
                 for cat in product_stats['cat_name'].unique()}
    global_dow, cat_dow = _derive_weekday()
    
    results = []
    for _, cold in cold_ctx.iterrows():
        code = int(cold['product_code'])
        cat = cold['cat_name']
        
        # === 1. Simple baseline ===
        cat_median = cold['cat_avg_sales']  # 品类每品日均中位数 (来自positive-only)
        scale_simple = cat_median * conservative_factor
        
        # === 2. Look-alike (PCA) ===
        pool = cat_pools.get(cat)
        scale_pca = scale_simple  # fallback
        reliability = 0.0
        K_used = 1
        
        if pool is not None and len(pool) >= 3:
            # 冷启动品的价格特征基于品类均价和进价
            cold_ws  = cold['cat_avg_ws']
            cold_price = cold['cat_avg_price']
            ws_rank = (pool['avg_ws_price'] <= cold_ws).mean()  # 进价品类分位
            price_rank = (pool['avg_price'] <= cold_price).mean()  # 售价品类分位
            
            cold_feat = pd.DataFrame([{
                'log_ws_price':       np.log(cold_ws + 0.01),
                'log_avg_price':      np.log(cold_price + 0.01),
                'markup_ratio':       cold_price / max(cold_ws, 1e-6) - 1,
                'ws_price_rank_pct':  ws_rank,
                'avg_price_rank_pct': price_rank,
                'cost_ratio':         cold_ws / max(cold_price, 1e-6),
            }], columns=FEATURES_LOOKALIKE)
            
            scale_pca, reliability, K_used = _lookalike_pca_scale(cold_feat.iloc[0], pool)
            scale_pca *= conservative_factor  # 同样乘保守系数
        
        # === 3. 自适应权重 ===
        # reliability高(邻居一致) → 更多信look-alike
        # reliability低(邻居分散) → 更多信simple
        w_simple = w_simple_base + (1.0 - reliability) * (1.0 - w_simple_base)
        w_simple = max(0.3, min(0.85, w_simple))
        
        scale_hybrid = w_simple * scale_simple + (1.0 - w_simple) * scale_pca
        
        # === 4. EWMA趋势修正 ===
        trend_factor = _ewma_trend(cat, beta=0.9)
        
        # === 5. Weekday调整 ===
        dow_ratios = cat_dow.get(cat, global_dow)
        
        preds = []
        for d in range(7):
            pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d)
            dow = pred_date.dayofweek
            preds.append(round(max(0, scale_hybrid * dow_ratios.get(dow, 1.0) * trend_factor), 2))
        
        record = {
            'product_code': code, 'cat_name': cat,
            'scale_simple': round(scale_simple, 2),
            'scale_pca': round(scale_pca, 2),
            'scale_hybrid': round(scale_hybrid, 2),
            'w_simple': round(w_simple, 3),
            'reliability': round(reliability, 3),
            'trend_factor': round(trend_factor, 3),
            'K': K_used, 'conservative_factor': conservative_factor,
        }
        for d, v in enumerate(preds):
            record[f'd{d+1}'] = v
        results.append(record)
    
    out = pd.DataFrame(results)
    out.to_csv(OUT_DIR / 'q2_pred_hybrid_coldstart.csv', index=False)
    
    print(f"[hybrid] Simple+Lookalike+EWMA: {len(out)}品")
    for _, r in out.iterrows():
        print(f"  品{int(r['product_code'])}: "
              f"simple={r['scale_simple']:.2f}, pca={r['scale_pca']:.2f}, "
              f"hybrid={r['scale_hybrid']:.2f}, w_s={r['w_simple']:.2f}, "
              f"trend={r['trend_factor']:.2f}, K={int(r['K'])}")
    
    return out

if __name__ == '__main__':
    hybrid_cold_start(0.5, 0.6)
