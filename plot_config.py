# -*- coding: utf-8 -*-
# ============================================================
# plot_config.py — 全局作图配置 (v2.0)
#   职责: 仅负责matplotlib样式、配色、工具函数
#   路径: 从 step0_config 导入 (不再在此定义)
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import pandas as pd, numpy as np
from step0_config import *   # OUT_DIR, FIG_DIR 从此导入

# ---- 通用配色 ----
COLORS = {
    'primary': '#2C3E50', 'secondary': '#E74C3C', 'tertiary': '#3498DB',
    'quaternary': '#27AE60', 'highlight': '#F39C12', 'muted': '#95A5A6',
    'trend': '#E74C3C', 'seasonal': '#27AE60', 'residual': '#7F8C8D',
    'weekday': '#3498DB', 'weekend': '#E74C3C',
    'abc_A': '#E74C3C', 'abc_B': '#F39C12', 'abc_C': '#3498DB',
    'lgbm': '#3498DB', 'hbm': '#E74C3C', 'fusion': '#27AE60',
    'timesfm': '#9B59B6', 'simple': '#F39C12',
}

# ---- 6品类专用配色 ----
CAT_COLORS = {
    '花叶类': '#27AE60', '花菜类': '#F39C12', '水生根茎类': '#3498DB',
    '茄类': '#9B59B6', '辣椒类': '#E74C3C', '食用菌': '#1ABC9C',
}

# ---- 疫情6阶段专用配色 ----
PHASE_COLORS = {
    '疫情平稳期': '#27AE60', '局部疫情期': '#F39C12', 'Delta封控期': '#E67E22',
    '上海封城期': '#E74C3C', '解封恢复期': '#3498DB', '后疫情期': '#2C3E50',
}

# ---- 全局字体/分辨率 ----
FONT_FAMILY = 'sans-serif'
FONT_SIZE = 11; TITLE_SIZE = 14; LABEL_SIZE = 12; TICK_SIZE = 10
DPI = 200
FIGSIZE_WIDE   = (14, 6)
FIGSIZE_SQUARE = (8, 8)
FIGSIZE_HALF   = (7, 5)
FIGSIZE_COL2   = (16, 6)   # 2列对比图
FIGSIZE_COL3   = (18, 5)   # 3列对比图

plt.rcParams.update({
    'font.family': FONT_FAMILY,
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': FONT_SIZE,
    'axes.titlesize': TITLE_SIZE, 'axes.labelsize': LABEL_SIZE,
    'xtick.labelsize': TICK_SIZE, 'ytick.labelsize': TICK_SIZE,
    'figure.dpi': DPI, 'savefig.dpi': DPI,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.3,
    'axes.grid': True, 'grid.alpha': 0.3,
    'axes.spines.top': False, 'axes.spines.right': False,
})

# ---- 通用绘图工具函数 ----
def save_fig(fig, name, dpi=None):
    """保存图片到 figures/ 目录"""
    path = FIG_DIR / name
    fig.savefig(path, dpi=dpi or DPI, bbox_inches='tight')
    plt.close(fig)
    return fig

def add_phase_background(ax, xlim=None):
    """在时间序列图上添加疫情阶段背景色块"""
    phases = [
        ('2020-07-01', '2021-01-01', '#2ECC7120'),
        ('2021-01-01', '2021-07-01', '#F39C1220'),
        ('2021-07-01', '2022-03-01', '#E67E2220'),
        ('2022-03-01', '2022-06-01', '#E74C3C20'),
        ('2022-06-01', '2023-01-01', '#3498DB20'),
        ('2023-01-01', '2023-07-01', '#2C3E5020'),
    ]
    for start, end, color in phases:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), alpha=0.3, color=color[:7], zorder=0)
    if xlim: ax.set_xlim(xlim)

def format_date_axis(ax, interval=3):
    """日期轴格式化: 按月显示, 每interval月一个刻度"""
    from matplotlib.dates import MonthLocator, DateFormatter
    ax.xaxis.set_major_locator(MonthLocator(interval=interval))
    ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
    for label in ax.get_xticklabels():
        label.set_rotation(45); label.set_ha('right')

def style_legend(ax, **kwargs):
    """图例统一样式"""
    if 'fontsize' not in kwargs:
        kwargs['fontsize'] = TICK_SIZE
    ax.legend(frameon=True, fancybox=False, edgecolor='#CCCCCC', **kwargs)

def add_value_labels(ax, bars, fmt='{:.1f}', offset=0.3):
    """在柱状图上添加数值标签"""
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + offset,
                    fmt.format(height), ha='center', va='bottom', fontsize=TICK_SIZE-1)
