# -*- coding: utf-8 -*-
# ============================================================
# step2.0.6_lookalike_coldstart.py - 路线1: Look-alike 冷启动预测
#   方法: 在品类内找K个最相似品, PDA/RF两种降维→加权外推
#   动态K = max(2, min(5, int(sqrt(N_category))))
#   组件验证: 留一法排序一致性 (Spearman ρ)
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from step0_config import *

FEATURES_LOOKALIKE = ['log_price', 'log_ws', 'markup_ratio', 'discount_pct', 'cv_daily']

def _build_similarity_features(product_stats):
    """构造品类内相似度特征矩阵"""
    df = product_stats.copy()
    df['log_price'] = np.log(df['avg_price'] + 0.01)
    df['log_ws'] = np.log(df['avg_ws_price'] + 0.01)
    df['markup_ratio'] = df['avg_price'] / (df['avg_ws_price'] + 1e-6) - 1
    df['discount_pct'] = df['discount_pct'].fillna(0)
    df['cv_daily'] = df['cv_daily'].fillna(0)
    return df

def dynamic_K(N_cat):
    """动态K: max(2, min(5, floor(sqrt(N))))"""
    return int(max(2, min(5, np.floor(np.sqrt(max(N_cat, 1))))))

def lookalike_pca_scale(cold_features, cat_products):
    """PCA降维→欧氏距离→K近邻加权"""
    K = dynamic_K(len(cat_products))
    if len(cat_products) <= K:
        return cat_products['avg_daily'].mean(), list(cat_products.index), K

    scaler = StandardScaler()
    X_cat = scaler.fit_transform(cat_products[FEATURES_LOOKALIKE].values)
    x_cold = scaler.transform(cold_features[FEATURES_LOOKALIKE].values.reshape(1, -1))

    n_components = min(3, len(FEATURES_LOOKALIKE))
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_cat)
    x_cold_pca = pca.transform(x_cold)

    dists = np.sqrt(((X_pca - x_cold_pca) ** 2).sum(axis=1))
    neighbors = np.argsort(dists)[:K]
    weights = 1.0 / (dists[neighbors] + 1e-6)
    weights /= weights.sum()

    scale = np.dot(weights, cat_products.iloc[neighbors]['avg_daily'].values)
    return scale, list(cat_products.index[neighbors]), K

def lookalike_rf_scale(cold_features, cat_products):
    """RF邻近度→K近邻加权"""
    K = dynamic_K(len(cat_products))
    if len(cat_products) <= K:
        return cat_products['avg_daily'].mean(), list(cat_products.index), K

    scaler = StandardScaler()
    X_cat = scaler.fit_transform(cat_products[FEATURES_LOOKALIKE].values)
    x_cold = scaler.transform(cold_features[FEATURES_LOOKALIKE].values.reshape(1, -1))
    y_cat = cat_products['avg_daily'].values

    rf = RandomForestRegressor(n_estimators=100, max_depth=4, random_state=SEED)
    rf.fit(X_cat, y_cat)
    leaves_cat = rf.apply(X_cat)
    leaves_cold = rf.apply(x_cold)
    proximity = (leaves_cat == leaves_cold).mean(axis=1)

    top_k_idx = np.argsort(proximity)[-K:][::-1]
    weights = proximity[top_k_idx]
    weights /= (weights.sum() + 1e-6)

    scale = np.dot(weights, cat_products.iloc[top_k_idx]['avg_daily'].values)
    return scale, list(cat_products.index[top_k_idx]), K

def leave_one_out_validation(product_stats):
    """组件验证A: 留一法排序一致性"""
    df = _build_similarity_features(product_stats)
    cats = df['cat_name'].unique()
    results = []

    for cat in cats:
        cat_df = df[df['cat_name'] == cat].copy()
        if len(cat_df) < 4: continue

        for idx, row in cat_df.iterrows():
            train = cat_df.drop(idx)
            cold_feat = row[FEATURES_LOOKALIKE].copy()
            cold_feat_df = pd.DataFrame([cold_feat], columns=FEATURES_LOOKALIKE)
            cold_feat_df.index = [0]

            try:
                pca_scale, _, _ = lookalike_pca_scale(cold_feat_df.iloc[0], train)
                rf_scale, _, _ = lookalike_rf_scale(cold_feat_df.iloc[0], train)
            except:
                continue

            results.append({
                'product_code': int(row['product_code']),
                'cat_name': cat,
                'actual_avg_daily': row['avg_daily'],
                'pred_pca': pca_scale,
                'pred_rf': rf_scale,
            })

    out = pd.DataFrame(results)
    if len(out) < 5: return out

    # Spearman rank correlation
    from scipy.stats import spearmanr
    rho_pca, p_pca = spearmanr(out['actual_avg_daily'], out['pred_pca'])
    rho_rf, p_rf = spearmanr(out['actual_avg_daily'], out['pred_rf'])

    print(f"[step2.0.6] LOOV: PCA Spearman ρ={rho_pca:.3f} (p={p_pca:.4f}), RF ρ={rho_rf:.3f} (p={p_rf:.4f})")
    out.to_csv(OUT_DIR / 'q2_lookalike_loov.csv', index=False)
    return out

def predict_coldstart_lookalike(method='pca', alpha=0.5):
    """对5个真冷启动品做预测"""
    cold_ctx = pd.read_csv(OUT_DIR / 'cold_start_context.csv')
    product_stats = pd.read_csv(OUT_DIR / 'product_stats.csv')

    # 先做留一法验证
    loov_results = leave_one_out_validation(product_stats)

    # 构造品类特征池
    df = _build_similarity_features(product_stats)
    cat_pools = {cat: df[df['cat_name'] == cat].copy() for cat in df['cat_name'].unique()}

    results = []
    for _, cold in cold_ctx.iterrows():
        cat = cold['cat_name']
        pool = cat_pools.get(cat)
        if pool is None or len(pool) < 2:
            scale = cold['cat_avg_sales'] * (1.0 / max(int(cold['n_cat_products']), 1))
            K_used = 1
            neighbors_idx = []
        else:
            feat = pd.DataFrame([{
                'log_price': np.log(cold['cat_avg_price'] + 0.01),
                'log_ws': np.log(cold['cat_avg_ws'] + 0.01),
                'markup_ratio': cold['cat_avg_price'] / max(cold['cat_avg_ws'], 1e-6) - 1,
                'discount_pct': 0.0,
                'cv_daily': cold['cat_std_sales'] / max(cold['cat_avg_sales'], 1e-6),
            }], columns=FEATURES_LOOKALIKE)

            if method == 'pca':
                scale, neighbors_idx, K_used = lookalike_pca_scale(feat.iloc[0], pool)
            else:
                scale, neighbors_idx, K_used = lookalike_rf_scale(feat.iloc[0], pool)

        scale *= alpha

        # 7天预测 = scale × STL seasonality (从品类上下文获取)
        weekday_pattern = eval(str(cold['cat_weekday_pattern'])) if isinstance(cold['cat_weekday_pattern'], str) else cold['cat_weekday_pattern']
        preds = []
        for d in range(7):
            pred_date = pd.Timestamp(PRED_START_DATE) + pd.Timedelta(days=d)
            dow = pred_date.dayofweek
            dow_ratio = float(weekday_pattern.get(str(dow), weekday_pattern.get(dow, 1.0)))
            preds.append(round(max(0, scale * dow_ratio), 2))

        record = {'product_code': int(cold['product_code']), 'method': f'{method}_a{alpha}', 'scale': round(scale, 2), 'K': K_used}
        for d, v in enumerate(preds):
            record[f'd{d+1}'] = v
        results.append(record)

    out = pd.DataFrame(results)
    suffix = f'_{method}_a{int(alpha*100)}' if alpha != 0.5 else f'_{method}'
    out.to_csv(OUT_DIR / f'q2_pred_lookalike{suffix}.csv', index=False)
    print(f"[step2.0.6] Look-alike({method},α={alpha}): {len(out)}品, scale range=[{out['scale'].min():.1f},{out['scale'].max():.1f}], K range=[{out['K'].min()},{out['K'].max()}]")
    return out, loov_results

if __name__ == '__main__':
    predict_coldstart_lookalike('pca', 0.5)
    predict_coldstart_lookalike('rf', 0.5)
