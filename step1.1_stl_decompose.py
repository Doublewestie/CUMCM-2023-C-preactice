# -*- coding: utf-8 -*-
# ============================================================
# step1.1_stl_decompose.py - Q1② 纵截面-销量分布: STL时间序列分解+月度趋势
#   将日总销量拆为 趋势(trend)+季节(seasonal,7天周规律)+残差(residual)
#   输出月度趋势表 + 品类月度均值
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from statsmodels.tsa.seasonal import STL
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt

def stl_decompose(period=7):
    """STL分解: period=7天(周规律), robust=True抗异常值"""
    df = pd.read_csv(OUT_DIR / 'daily_total.csv', parse_dates=['sale_date']).set_index('sale_date').sort_index()
    stl = STL(df['sales_kg'], period=period, robust=True)
    result = stl.fit()
    out = pd.DataFrame({'date': df.index, 'observed': df['sales_kg'].values, 'trend': result.trend.values, 'seasonal': result.seasonal.values, 'residual': result.resid.values})
    out.to_csv(OUT_DIR / 'q1_stl_result.csv', index=False)
    return out

def monthly_trend():
    """月度聚合: 每月总销量/日均/品类均值, 并标注疫情阶段"""
    df = pd.read_csv(OUT_DIR / 'daily_total.csv', parse_dates=['sale_date'])
    cat_pivot = pd.read_csv(OUT_DIR / 'cat_daily_pivot.csv', parse_dates=['sale_date'], index_col='sale_date')
    df['year_month'] = df['sale_date'].dt.to_period('M')
    monthly = df.groupby('year_month').agg(total_kg=('sales_kg', 'sum'), mean_daily=('sales_kg', 'mean'), std_daily=('sales_kg', 'std'), n_days=('sale_date', 'count')).reset_index()
    monthly['year_month_str'] = monthly['year_month'].astype(str)
    monthly['phase'] = monthly['year_month_str'].apply(lambda x: get_phase_label(x[:7] + '-15'))
    cat_monthly = cat_pivot.resample('M').mean().round(1)
    monthly.to_csv(OUT_DIR / 'q1_monthly_trend.csv', index=False)
    cat_monthly.to_csv(OUT_DIR / 'q1_cat_monthly.csv')
    return monthly, cat_monthly

# ---- 论文手作图接口 ----
def plot_stl_decomposition(data_path=None, colors=None, figsize=None, dpi=None,
                           title='STL Decomposition of Daily Vegetable Sales (Period=7 days)',
                           save_name='q1_stl_decompose.png'):
    """4面板STL分解图: 原始/趋势/季节(周规律)/残差, 每面板加疫情背景色"""
    if data_path is None: data_path = OUT_DIR / 'q1_stl_result.csv'
    if colors is None: colors = {'observed': COLORS['primary'], 'trend': COLORS['trend'], 'seasonal': COLORS['seasonal'], 'residual': COLORS['residual']}
    df = pd.read_csv(data_path, parse_dates=['date'])
    fig, axes = plt.subplots(4, 1, figsize=figsize or (14, 12), sharex=True)
    axes[0].plot(df['date'], df['observed'], linewidth=0.4, color=colors['observed']); axes[0].set_ylabel('Observed (kg)'); axes[0].set_title(title, fontweight='bold')
    axes[1].plot(df['date'], df['trend'], linewidth=1.2, color=colors['trend']); axes[1].set_ylabel('Trend (kg)')
    axes[2].plot(df['date'], df['seasonal'], linewidth=0.3, color=colors['seasonal']); axes[2].set_ylabel('Seasonal (kg)')
    axes[3].scatter(df['date'], df['residual'], s=1, color=colors['residual'], alpha=0.4); axes[3].axhline(y=0, color='black', linewidth=0.5, linestyle='--'); axes[3].set_ylabel('Residual (kg)'); axes[3].set_xlabel('Date')
    for ax in axes: add_phase_background(ax); ax.grid(True, alpha=0.2)
    format_date_axis(axes[3]); fig.tight_layout(); save_fig(fig, save_name, dpi=dpi); plt.close()
    return fig

def plot_monthly_trend(data_path=None, cat_data_path=None, colors=None, figsize=None, dpi=None,
                       title='Monthly Sales Trend & Category Breakdown', save_name='q1_monthly_trend.png'):
    """月度趋势: 上=总量柱状图(按疫情阶段着色), 下=6品类堆叠面积图"""
    if data_path is None: data_path = OUT_DIR / 'q1_monthly_trend.csv'
    if cat_data_path is None: cat_data_path = OUT_DIR / 'q1_cat_monthly.csv'
    if colors is None: colors = CAT_COLORS
    monthly = pd.read_csv(data_path)
    cat_monthly = pd.read_csv(cat_data_path, parse_dates=['sale_date'], index_col='sale_date')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize or (14, 10))
    months = pd.to_datetime(monthly['year_month_str'] + '-01')
    ax1.bar(months, monthly['total_kg'] / 1000, width=25, color=[PHASE_COLORS.get(p, COLORS['muted']) for p in monthly['phase']], alpha=0.85)
    ax1.set_ylabel('Monthly Total (ton)'); ax1.set_title(title, fontweight='bold'); add_phase_background(ax1)
    ax2.stackplot(cat_monthly.index, *[cat_monthly[c] / 1000 for c in cat_monthly.columns], labels=cat_monthly.columns, colors=[colors.get(c, COLORS['muted']) for c in cat_monthly.columns], alpha=0.8)
    ax2.set_ylabel('Daily Mean by Category (ton)'); ax2.set_xlabel('Date'); add_phase_background(ax2); style_legend(ax2, loc='upper left')
    format_date_axis(ax2); fig.tight_layout(); save_fig(fig, save_name, dpi=dpi); plt.close()
    return fig

if __name__ == '__main__':
    stl_decompose(); monthly_trend(); plot_stl_decomposition(); plot_monthly_trend()
