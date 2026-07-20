# -*- coding: utf-8 -*-
# ============================================================
# step1.3_granger_causality.py - Q1④ 纵截面-品类关联: 格兰杰因果+分阶段对比
#   1. 全时段: 检验 A的过去(差分) → 能否预测B的现在(F检验)
#   2. 分阶段: 按6个疫情阶段分别跑格兰杰, 看因果关系是否随疫情改变
#   关键发现: 封城期因果关系断裂, 解封后恢复
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt, networkx as nx

def granger_test(df, col_A, col_B, maxlag=3):
    """格兰杰因果检验: A的过去(lag1-3)是否显著改善对B的预测"""
    data = pd.DataFrame({'A': df[col_A].diff(), 'B': df[col_B].diff()}).dropna()  # 差分使平稳
    if len(data) < 50: return None
    try:
        result = grangercausalitytests(data[['B', 'A']], maxlag=maxlag, verbose=False)
        return {f'lag_{k}': round(result[k][0]['ssr_ftest'][1], 6) for k in range(1, maxlag+1)}
    except: return None

def granger_analysis():
    """主函数: 全时段 + 6阶段分别算格兰杰因果"""
    df = pd.read_csv(OUT_DIR / 'cat_daily_pivot.csv', parse_dates=['sale_date'], index_col='sale_date')
    cats = list(df.columns)

    # ---- 全时段: 30对品类逐一检验 ----
    full_results = []
    for A in cats:
        for B in cats:
            if A == B: continue
            r = granger_test(df, A, B)
            if r: full_results.append({'source': A, 'target': B, 'lag1_p': r['lag_1'], 'lag2_p': r['lag_2'], 'lag3_p': r['lag_3'], 'significant': 1 if r['lag_1'] < 0.05 else 0})
    full_df = pd.DataFrame(full_results)
    full_df.to_csv(OUT_DIR / 'q1_granger_full.csv', index=False)

    # ---- 分阶段: 6个疫情阶段分别算 ----
    phase_results = []
    for phase_name, (start, end, label) in COVID_PHASES.items():
        phase_data = df.loc[start:end].copy()
        if len(phase_data) < 60: continue
        for A in cats:
            for B in cats:
                if A == B: continue
                r = granger_test(phase_data, A, B)
                if r: phase_results.append({'phase': label, 'source': A, 'target': B, 'lag1_p': r['lag_1'], 'significant': 1 if r['lag_1']<0.05 else 0})
    phase_df = pd.DataFrame(phase_results)
    phase_df.to_csv(OUT_DIR / 'q1_granger_by_phase.csv', index=False)

    n_sig = full_df['significant'].sum()
    print(f"[step1.3] 全时段显著因果边: {n_sig}/{len(full_df)}条")
    return full_df, phase_df

# ---- 论文手作图接口 ----
def plot_granger_dag(data_path=None, p_threshold=0.05, node_colors=None, figsize=None, dpi=None,
                     title='Granger Causality DAG among Vegetable Categories', save_name='q1_granger_dag.png'):
    """格兰杰因果DAG: 有向边表示A的过去→B的现在(p<p_threshold), 品类颜色=品类配色"""
    if data_path is None: data_path = OUT_DIR / 'q1_granger_full.csv'
    if node_colors is None: node_colors = CAT_COLORS
    df = pd.read_csv(data_path); sig = df[df['lag1_p'] < p_threshold]
    G = nx.DiGraph()
    for c in CAT_COLORS: G.add_node(c)
    for _, row in sig.iterrows(): G.add_edge(row['source'], row['target'], weight=1-row['lag1_p'])
    fig, ax = plt.subplots(figsize=figsize or FIGSIZE_SQUARE)
    pos = nx.spring_layout(G, seed=0, k=2)
    nc = [node_colors.get(n, COLORS['muted']) for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_size=2500, node_color=nc, alpha=0.9, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color=COLORS['secondary'], alpha=0.6, arrows=True, arrowsize=20, connectionstyle='arc3,rad=0.1', ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=10, ax=ax)
    ax.set_title(f'{title} (p<{p_threshold})', fontweight='bold'); ax.axis('off'); fig.tight_layout()
    save_fig(fig, save_name, dpi=dpi); plt.close()
    return fig

def plot_granger_phase_heatmap(data_path=None, figsize=None, dpi=None,
                               title='Granger Causality Stability Across COVID Phases', save_name='q1_granger_phase_heatmap.png'):
    """因果关系×疫情阶段热力图: 红=显著(因果存在), 绿=不显著(因果断裂)"""
    if data_path is None: data_path = OUT_DIR / 'q1_granger_by_phase.csv'
    df = pd.read_csv(data_path); df['edge'] = df['source'] + '->' + df['target']
    pivot = df.pivot_table(values='significant', index='edge', columns='phase', aggfunc='mean')
    fig, ax = plt.subplots(figsize=figsize or (12, 8))
    sns.heatmap(pivot, annot=True, fmt='.0f', cmap='RdYlGn', vmin=0, vmax=1, cbar_kws={'label': 'Significant (1=Yes)'}, linewidths=0.5, ax=ax)
    ax.set_title(title, fontweight='bold'); ax.set_ylabel('Causal Edge'); ax.set_xlabel('COVID Phase')
    fig.tight_layout(); save_fig(fig, save_name, dpi=dpi); plt.close()
    return fig

if __name__ == '__main__':
    granger_analysis(); plot_granger_dag(); plot_granger_phase_heatmap()
