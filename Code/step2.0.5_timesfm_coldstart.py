# -*- coding: utf-8 -*-
# ============================================================
# step2.0.5_timesfm_coldstart.py - TimesFM 零样本冷启动预测
#   覆盖5个3年零销售单品(藕/本地菠菜/虫草花/芜湖青椒2/芜湖青椒份)
#   用品类历史日销量作为上下文, TimesFM做zero-shot预测
#   网络不可用 → 自动fallback品类均值×份额
#   输出: output/q2_pred_timesfm.csv (5品×7天)
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from step0_config import *
from plot_config import *

def timesfm_cold_start():
    try:
        os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
        from timesfm import TimesFM_2p5_200M_torch, ForecastConfig
        model = TimesFM_2p5_200M_torch()
        model.from_pretrained('google/timesfm-2.5-200m-pytorch')
        model.compile(ForecastConfig(max_context=512, max_horizon=7))
        print("[step2.0.5] TimesFM loaded")
        model_ok = True
    except Exception as e:
        print(f"[step2.0.5] TimesFM unavailable: {str(e)[:60]}")
        model_ok = False

    cat_pivot = pd.read_csv(OUT_DIR / 'cat_daily_pivot.csv', parse_dates=['sale_date'], index_col='sale_date')
    product_info = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])

    p1 = pd.read_excel(ATTACHMENT_1)
    p1.columns = ['product_code','product_name','cat_code','cat_name']
    p1['product_code'] = p1['product_code'].astype(int)

    p2 = pd.read_excel(ATTACHMENT_2)
    p2.columns = ['sale_date','scan_time','product_code','sales_kg','unit_price','sale_type','is_discount']
    sale_codes = set(p2['product_code'].unique())
    all_codes = set(p1['product_code'].unique())
    cold_codes = all_codes - sale_codes

    dow_ratios = [0.90, 0.86, 0.88, 0.86, 0.99, 1.28, 1.22]

    results = []
    for code in sorted(cold_codes):
        info = p1[p1['product_code']==code].iloc[0]
        cat = info['cat_name']
        if cat not in cat_pivot.columns: continue

        n_cat = len(product_info[product_info['cat_name']==cat]['product_code'].unique())
        share = 1.0 / max(n_cat, 1)
        cat_series = cat_pivot[cat].values[-512:].astype(np.float32)
        if len(cat_series) < 512:
            cat_series = np.pad(cat_series, (512-len(cat_series), 0), constant_values=0)

        if model_ok:
            try:
                forecast = model.forecast(horizon=7, inputs=[cat_series])
                vals = [max(0, float(forecast[0][0][i])) for i in range(7)]
                vals = [v * share for v in vals]
            except:
                model_ok = False

        if not model_ok:
            base = cat_pivot[cat].mean() * share * COLD_START_CONSERVATIVE
            vals = [base * dow_ratios[d % 7] for d in range(7)]

        record = {'product_code': int(code)}
        for d, v in enumerate(vals):
            record[f'd{d+1}'] = round(v, 2)
        results.append(record)

    if results:
        out = pd.DataFrame(results)
        out.to_csv(OUT_DIR / 'q2_pred_timesfm.csv', index=False)
        print(f"[step2.0.5] {'TimesFM' if model_ok else 'Fallback'}: {len(out)}品完成")
        return out
    return None

if __name__ == '__main__':
    timesfm_cold_start()
