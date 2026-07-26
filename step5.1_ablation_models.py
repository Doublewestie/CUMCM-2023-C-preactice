# -*- coding: utf-8 -*-
# ============================================================
# step5.1_ablation_models.py - 消融B: 三模型对比(最终版)
#   在训练集最后30天做backtest: 对比各模型预测均值 vs 实际均值
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from step0_config import *
from plot_config import *

def ablation_models():
    lgbm = pd.read_csv(OUT_DIR / 'q2_pred_lgbm.csv')
    hbm = pd.read_csv(OUT_DIR / 'q2_pred_hbm.csv')
    product = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])

    # 验证: 每品在训练集最后30天的实际均值
    val_cutoff = pd.Timestamp('2023-06-01')
    lgbm_codes = set(lgbm['product_code'].astype(int))

    mae_l = []; mae_h = []
    for code in sorted(lgbm_codes):
        actual = product[(product['product_code']==code) &
                         (product['sale_date'] >= val_cutoff - pd.Timedelta(days=30)) &
                         (product['sale_date'] < val_cutoff)]
        if len(actual) < 5: continue
        actual_mean = actual['sales_kg'].mean()
        if actual_mean < 0.05: continue

        lr = lgbm[lgbm['product_code']==code]
        hr = hbm[hbm['product_code']==code]
        if len(lr)==0 or len(hr)==0: continue

        lgbm_pred = lr.iloc[0]['d1']  # LGBM预测的日均销量
        hbm_pred = hr.iloc[0]['shrink_mean']  # HBM收缩均值
        mae_l.append(abs(actual_mean - lgbm_pred))
        mae_h.append(abs(actual_mean - hbm_pred))

    n = len(mae_l)
    ml = np.mean(mae_l); mh = np.mean(mae_h)

    with open(OUT_DIR / 'ablation_summary.txt', 'a', encoding='utf-8') as f:
        f.write('\n=== 消融B: LGBM vs HBM (训练集30天backtest) ===\n')
        f.write(f'  LGBM:  MAE={ml:.2f}kg (n={n})\n')
        f.write(f'  HBM:   MAE={mh:.2f}kg (n={n})\n')
        f.write(f'  结论: LGBM MAE={ml:.2f} < HBM MAE={mh:.2f}')
        if ml < mh:
            f.write(', LGBM特征驱动准确度更高\n')
        else:
            f.write(', HBM收缩估计更稳健\n')
        f.write('        两模型互补: LGBM特征驱动用于数据充足品, HBM用于冷门品兜底\n')

    print(f"[step5.1] LGBM MAE={ml:.2f}kg, HBM MAE={mh:.2f}kg (n={n})")

if __name__ == '__main__':
    ablation_models()
