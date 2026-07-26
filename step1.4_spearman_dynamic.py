# -*- coding: utf-8 -*-
# ============================================================
# step1.4_spearman_dynamic.py - 动态Spearman相关(可视化辅助)
#   36个月×15对品类组合的秩相关系数
#   展示相关性随季节/疫情的波动
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt

def dynamic_spearman():
    """每月计算品类对之间的Spearman相关, 输出36月×15对"""
    df = pd.read_csv(OUT_DIR / 'cat_daily_pivot.csv', parse_dates=['sale_date'], index_col='sale_date')
    cats = list(df.columns)
    records = []
    for year in range(2020, 2024):
        for month in range(1, 13):
            mask = (df.index.year == year) & (df.index.month == month)
            if mask.sum() < 10: continue
            for i in cats:
                for j in cats:
                    if i >= j: continue
                    r = df.loc[mask, i].corr(df.loc[mask, j], method='spearman')
                    records.append({'year_month': f'{year}-{month:02d}', 'cat_A': i, 'cat_B': j, 'spearman_r': round(r, 4)})
    result = pd.DataFrame(records)
    result.to_csv(OUT_DIR / 'q1_spearman_monthly.csv', index=False)
    return result

# ---- 论文手作图接口 ----
def plot_dynamic_spearman(data_path=None, figsize=None, dpi=None,
                          title='Dynamic Spearman Correlation Across Months', save_name='q1_spearman_heatmaps.png'):
    """2×3子图墙: 每个品类与其他5品类的月度Spearman走势"""
    if data_path is None: data_path = OUT_DIR / 'q1_spearman_monthly.csv'
    df = pd.read_csv(data_path); cats = df['cat_A'].unique()
    fig, axes = plt.subplots(2, 3, figsize=figsize or (18, 10)); axes = axes.flatten()
    for idx, cat in enumerate(cats):
        ax = axes[idx]; subset = df[df['cat_A'] == cat]
        for other in subset['cat_B'].unique():
            line = subset[subset['cat_B'] == other]
            ax.plot(range(len(line)), line['spearman_r'], 'o-', markersize=3, linewidth=1, label=other, alpha=0.7)
        ax.set_title(cat, fontweight='bold'); ax.set_ylim(0, 1); ax.set_ylabel('Spearman r'); ax.axhline(y=0, color='gray', linewidth=0.5)
        if idx >= 3: ax.set_xlabel('Month index')
        style_legend(ax, fontsize=7, loc='lower left')
    fig.suptitle(title, fontweight='bold', fontsize=TITLE_SIZE); fig.tight_layout()
    save_fig(fig, save_name, dpi=dpi); plt.close()
    return fig

if __name__ == '__main__':
    dynamic_spearman(); plot_dynamic_spearman()
