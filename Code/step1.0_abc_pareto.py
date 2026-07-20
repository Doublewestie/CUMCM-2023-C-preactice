# -*- coding: utf-8 -*-
# ============================================================
# step1.0_abc_pareto.py - Q1① 横截面-销量分布: ABC帕累托分类
#   按累计销量占比分A(0-70%)/B(70-95%)/C(95%+)
#   输出: q1_abc_result.csv + 帕累托图
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt

def abc_analysis():
    """读product_stats, 按总销量排序, 计算累计占比, 输出ABC分类"""
    df = pd.read_csv(OUT_DIR / 'product_stats.csv')
    df = df.sort_values('total_sales', ascending=False).reset_index(drop=True)

    # 累计占比
    df['cum_pct'] = df['total_sales'].cumsum() / df['total_sales'].sum()
    # 分类: A(0-70%) / B(70-95%) / C(95-100%)
    df['abc_class'] = df['cum_pct'].apply(lambda p: 'A' if p <= 0.70 else ('B' if p <= 0.95 else 'C'))
    df['rank'] = range(1, len(df) + 1)

    result_cols = ['product_code', 'cat_name', 'total_sales', 'avg_daily', 'cum_pct', 'abc_class', 'rank', 'cv_daily', 'avg_price']
    df[result_cols].to_csv(OUT_DIR / 'q1_abc_result.csv', index=False)
    print(f"[step1.0] ABC: A={len(df[df['abc_class']=='A'])}品, B={len(df[df['abc_class']=='B'])}品, C={len(df[df['abc_class']=='C'])}品")
    return df[result_cols]

# ---- 论文手作图接口 ----
def plot_abc_pareto(data_path=None, top_n=30, colors=None, figsize=None, dpi=None,
                    title='Pareto Analysis of Vegetable Sales (ABC Classification)',
                    save_name='q1_abc_pareto.png'):
    """帕累托图: 柱状图(销量) + 折线(累计占比), ABC三色标注"""
    if data_path is None: data_path = OUT_DIR / 'q1_abc_result.csv'
    if colors is None: colors = {'A': COLORS['abc_A'], 'B': COLORS['abc_B'], 'C': COLORS['abc_C']}
    df = pd.read_csv(data_path).head(top_n)
    fig, ax1 = plt.subplots(figsize=figsize or FIGSIZE_WIDE)
    x = range(len(df))
    bar_colors = [colors.get(c, COLORS['muted']) for c in df['abc_class']]
    ax1.bar(x, df['total_sales'], color=bar_colors, alpha=0.85, width=0.7)
    ax1.set_ylabel('Total Sales (kg)', color=COLORS['primary'])
    ax1.set_ylim(0, df['total_sales'].max() * 1.2)
    ax2 = ax1.twinx()
    ax2.plot(x, df['cum_pct'] * 100, 'o-', color=COLORS['secondary'], linewidth=2, markersize=4, zorder=5)
    ax2.axhline(y=70, color=COLORS['muted'], linestyle='--', linewidth=1, alpha=0.7)
    ax2.axhline(y=95, color=COLORS['muted'], linestyle='--', linewidth=1, alpha=0.7)
    ax2.set_ylabel('Cumulative %', color=COLORS['secondary']); ax2.set_ylim(0, 105)
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels(df['product_code'].iloc[::2], rotation=60, ha='right', fontsize=7)
    ax1.set_xlabel('Product Code (Top {})'.format(top_n))
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(facecolor=colors['A'], label='A-class'), Patch(facecolor=colors['B'], label='B-class'), Patch(facecolor=colors['C'], label='C-class')], loc='upper left', fontsize=TICK_SIZE)
    ax1.set_title(title, fontweight='bold'); fig.tight_layout(); save_fig(fig, save_name, dpi=dpi); plt.close()
    return fig

if __name__ == '__main__':
    abc_analysis(); plot_abc_pareto()
