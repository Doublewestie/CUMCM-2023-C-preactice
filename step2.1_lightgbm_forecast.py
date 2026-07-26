# -*- coding: utf-8 -*-
# ============================================================
# step2.1_lightgbm_forecast.py - Q2 主预测模型: LightGBM 分位数回归
#   - 每品独立训练3个分位数模型(q10/q50/q90)
#   - q50: 中位数预测(点估计)
#   - q10~q90: 预测区间(量化不确定性, 供step2.3自适应权重使用)
#   - 仅对数据>=60天的单品训练(冷门品由HBM覆盖)
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
import lightgbm as lgb
from step0_config import *

def train_and_predict_lgbm():
    """逐品训练3个分位数模型, 7天预测(用静态lag+动态weekday)"""
    df_all = pd.read_csv(OUT_DIR / 'q2_features.csv', parse_dates=['sale_date'])
    available_features = [c for c in FEATURE_COLS if c in df_all.columns]
    predictions, importances_all, meta_all = [], [], []
    product_codes = sorted(df_all['product_code'].unique())

    for code in product_codes:
        df = df_all[df_all['product_code'] == code].copy()
        if len(df) < MIN_DAYS_LGBM: continue
        train = df[df['sale_date'] < TRAIN_CUTOFF_DATE]
        if len(train) < MIN_DAYS_TRAIN: continue

        X_train = train[available_features].values
        y_train = train['sales_kg'].values

        model_q50 = lgb.LGBMRegressor(**LGBM_Q50_PARAMS)
        model_q50.fit(X_train, y_train)
        model_q10 = lgb.LGBMRegressor(**LGBM_QUANTILE_PARAMS, objective='quantile', alpha=0.1)
        model_q10.fit(X_train, y_train)
        model_q90 = lgb.LGBMRegressor(**LGBM_QUANTILE_PARAMS, objective='quantile', alpha=0.9)
        model_q90.fit(X_train, y_train)

        imp = dict(zip(available_features, model_q50.feature_importances_.tolist()))
        imp['product_code'] = int(code); importances_all.append(imp)

        # ---- 倒数第二层元特征: 对训练集最后30天做predict, 收集tree_pred_std ----
        recent_train = train.tail(30)
        if len(recent_train) >= 10:
            X_meta = recent_train[available_features].values
            y_meta = recent_train['sales_kg'].values
            q10_preds_meta = model_q10.predict(X_meta)
            q90_preds_meta = model_q90.predict(X_meta)
            q50_preds_meta = model_q50.predict(X_meta)

            for i in range(len(recent_train)):
                row_pred = recent_train.iloc[i]
                meta_all.append({
                    'product_code': int(code),
                    'sale_date': str(row_pred['sale_date'])[:10],
                    'y_true': float(y_meta[i]),
                    'q50': round(float(q50_preds_meta[i]), 2),
                    'q10': round(float(q10_preds_meta[i]), 2),
                    'q90': round(float(q90_preds_meta[i]), 2),
                    'interval': round(float(q90_preds_meta[i] - q10_preds_meta[i]), 2),
                    'dow': pd.Timestamp(row_pred['sale_date']).dayofweek,
                    'month': pd.Timestamp(row_pred['sale_date']).month,
                })

        # ---- 7天预测 ----
        last_row = df.iloc[-1].copy()
        base_lags = [last_row.get(f'lag_{k}', 0) for k in [1,2,3,7,14]]
        last_date = pd.Timestamp(last_row['sale_date'])

        preds_q50, preds_q10, preds_q90 = [], [], []
        for day in range(7):
            pred_date = last_date + pd.Timedelta(days=day+1)
            dow_val = pred_date.dayofweek
            is_we = 1 if dow_val >= 5 else 0
            dsin = np.sin(2*np.pi*dow_val/7); dcos = np.cos(2*np.pi*dow_val/7)

            feat_dict = {
                'lag_1': base_lags[0], 'lag_2': base_lags[1], 'lag_3': base_lags[2],
                'lag_7': base_lags[3], 'lag_14': base_lags[4],
                'roll_7_mean': last_row.get('roll_7_mean',0), 'roll_7_std': last_row.get('roll_7_std',0),
                'roll_14_mean': last_row.get('roll_14_mean',0), 'roll_30_mean': last_row.get('roll_30_mean',0),
                'cv_30d': last_row.get('cv_30d',0),
                'price_change_1d': last_row.get('price_change_1d',0), 'price_change_7d': last_row.get('price_change_7d',0),
                'dow_sin': dsin, 'dow_cos': dcos,
                'month_sin': last_row.get('month_sin',0), 'month_cos': last_row.get('month_cos',0),
                'is_weekend': is_we, 'weekend_x_lag7': is_we*base_lags[3],
                'price_x_season': last_row.get('price_x_season',0),
                'cat_daily_avg': last_row.get('cat_daily_avg',0), 'cat_daily_total': last_row.get('cat_daily_total',0),
                'cat_rank_pct': last_row.get('cat_rank_pct',0),
                'avg_price': last_row.get('avg_price',0), 'ws_price': last_row.get('ws_price',0),
                'loss_rate': last_row.get('loss_rate',0),
            }
            feats = np.array([[feat_dict.get(c, 0) for c in available_features]])
            preds_q50.append(max(0, model_q50.predict(feats)[0]))
            preds_q10.append(max(0, model_q10.predict(feats)[0]))
            preds_q90.append(max(0, model_q90.predict(feats)[0]))

        predictions.append({
            'product_code': int(code),
            'd1': preds_q50[0], 'd2': preds_q50[1], 'd3': preds_q50[2],
            'd4': preds_q50[3], 'd5': preds_q50[4], 'd6': preds_q50[5], 'd7': preds_q50[6],
            'q10_d1': preds_q10[0], 'q90_d1': preds_q90[0],
            'interval_width': round(np.mean([preds_q90[i]-preds_q10[i] for i in range(7)]), 2),  # 平均区间宽度=不确定性
        })

    pd.DataFrame(predictions).to_csv(OUT_DIR / 'q2_pred_lgbm.csv', index=False)
    pd.DataFrame(meta_all).to_csv(OUT_DIR / 'q2_pred_lgbm_meta.csv', index=False)
    # 平均特征重要性
    imp_df = pd.DataFrame(importances_all)
    if 'product_code' in imp_df.columns:
        imp_df.drop(columns='product_code').mean().sort_values(ascending=False).to_csv(OUT_DIR / 'q2_lgbm_importance.csv')
    n_meta = len(meta_all)
    print(f"[step2.1] LGBM分位数回归: {len(predictions)}品预测 + {n_meta}条元特征")
    return pd.DataFrame(predictions), pd.DataFrame(meta_all)

if __name__ == '__main__':
    train_and_predict_lgbm()
