# -*- coding: utf-8 -*-
# ============================================================
# step1.2_mutual_info_network.py - Q1③ 横截面-品类关联: 互信息网络+社区检测
#   1. 品类日销量离散化(3分位数→L/M/H)
#   2. 逐对计算互信息 I(X;Y) = 知道X后对Y的不确定性减少量(bit)
#   3. 归一化NMI + 置换检验筛选显著边(p<0.05)
#   4. Louvain社区检测 → 验证与题目6品类结构的一致性
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, json
from sklearn.metrics import mutual_info_score
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt, networkx as nx

def discretize(series, n_bins=3):
    """连续销量→离散标签(L/M/H)"""
    return pd.qcut(series, n_bins, labels=['L','M','H'], duplicates='drop')

def entropy(series):
    """香农熵 H(X) = -Σ p(x)·log2(p(x))"""
    disc = discretize(series)
    _, counts = np.unique(disc, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log2(probs + 1e-10))

def permutation_test_mi(x, y, n_perm=500, alpha=0.05):
    """置换检验: 将y打乱500次, MI超过95%分位数才保留(排除随机关联)"""
    observed = mutual_info_score(discretize(x), discretize(y))
    permuted = []
    y_shuffled = y.copy()
    for _ in range(n_perm):
        np.random.shuffle(y_shuffled.values if hasattr(y_shuffled, 'values') else y_shuffled)
        permuted.append(mutual_info_score(discretize(x), discretize(y_shuffled)))
    threshold = np.percentile(permuted, (1 - alpha) * 100)
    return observed, threshold, observed > threshold

def mutual_info_analysis():
    """主函数: MI矩阵→NMI归一化→置换检验→Louvain社区"""
    df = pd.read_csv(OUT_DIR / 'cat_daily_pivot.csv', parse_dates=['sale_date'], index_col='sale_date')
    cats = list(df.columns)

    # 互信息矩阵
    mi_raw = pd.DataFrame(index=cats, columns=cats, dtype=float)
    for i in cats:
        for j in cats:
            mi_raw.loc[i, j] = mutual_info_score(discretize(df[i]), discretize(df[j]))
    mi_raw.to_csv(OUT_DIR / 'q1_mi_matrix.csv')

    # 归一化 NMI = 2·I/(Hi+Hj)
    nmi = pd.DataFrame(index=cats, columns=cats, dtype=float)
    for i in cats:
        H_i = entropy(df[i])
        for j in cats:
            H_j = entropy(df[j])
            nmi.loc[i, j] = 2 * mi_raw.loc[i, j] / (H_i + H_j + 1e-10)
    nmi.to_csv(OUT_DIR / 'q1_nmi_matrix.csv')

    # 置换检验筛选显著边
    sig_edges = []
    for i in cats:
        for j in cats:
            if i >= j: continue
            obs, thresh, sig = permutation_test_mi(df[i], df[j])
            if sig: sig_edges.append({'source': i, 'target': j, 'nmi': round(nmi.loc[i, j], 4), 'mi': round(obs, 4), 'threshold': round(thresh, 4)})

    # Louvain社区检测
    G = nx.Graph()
    for e in sig_edges: G.add_edge(e['source'], e['target'], weight=e['nmi'])
    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G)
    except ImportError:
        partition = {c: 0 for c in cats}

    community_result = {'partition': partition, 'n_communities': len(set(partition.values())), 'significant_edges': sig_edges}
    with open(OUT_DIR / 'q1_community.json', 'w', encoding='utf-8') as f:
        json.dump(community_result, f, ensure_ascii=False, indent=2)

    print(f"[step1.2] 显著边: {len(sig_edges)}条, Louvain社区: {community_result['n_communities']}个")
    return nmi, sig_edges, community_result

# ---- 论文手作图接口 ----
def plot_mi_network(nmi_path=None, community_path=None, node_colors=None, figsize=None, dpi=None,
                    title='Mutual Information Network of Vegetable Categories', save_name='q1_mi_network.png'):
    """互信息网络图: 节点=品类, 边=显著NMI, 颜色=社区分组"""
    if nmi_path is None: nmi_path = OUT_DIR / 'q1_nmi_matrix.csv'
    if community_path is None: community_path = OUT_DIR / 'q1_community.json'
    if node_colors is None: node_colors = CAT_COLORS
    nmi = pd.read_csv(nmi_path, index_col=0)
    with open(community_path, 'r', encoding='utf-8') as f: comm = json.load(f)
    G = nx.Graph()
    for c in nmi.columns: G.add_node(c)
    for e in comm['significant_edges']: G.add_edge(e['source'], e['target'], weight=e['nmi'])
    fig, ax = plt.subplots(figsize=figsize or FIGSIZE_SQUARE)
    pos = nx.spring_layout(G, seed=0, k=2, iterations=100)
    partition = comm['partition']; unique_comms = list(set(partition.values()))
    comm_colors_list = [list(CAT_COLORS.values())[i % len(CAT_COLORS)] for i in range(len(unique_comms))]
    node_color_list = [comm_colors_list[partition.get(c, 0) % len(comm_colors_list)] for c in G.nodes()]
    edge_widths = [G[u][v]['weight'] * 8 for u, v in G.edges()]
    nx.draw_networkx_nodes(G, pos, node_size=2500, node_color=node_color_list, alpha=0.9, ax=ax)
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.5, edge_color=COLORS['muted'], ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=10, font_family=FONT_FAMILY, ax=ax)
    edge_labels = {(u, v): f"{G[u][v]['weight']:.2f}" for u, v in G.edges()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, alpha=0.7, ax=ax)
    ax.set_title(title, fontweight='bold'); ax.axis('off'); fig.tight_layout(); save_fig(fig, save_name, dpi=dpi); plt.close()
    return fig

if __name__ == '__main__':
    mutual_info_analysis(); plot_mi_network()
