# -*- coding: utf-8 -*-
# ============================================================
# step3.1_sa_search.py - Q3 模拟退火选品优化
#   目标函数: max J = Σ入选品利润 - λ×Σ替代惩罚 + γ×品类多样性
#   约束: 27≤入选数≤33, 每品补货≥2.5kg
#   智能初始化(利润排名+品类均衡) → 模拟退火 → 50次独立运行 → 频率统计
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, random, warnings; warnings.filterwarnings('ignore')
from step0_config import *
from plot_config import *

# ---- SA参数 ----
T0=1000; ALPHA=0.95; MAX_ITER=5000; T_MIN=0.01; STAGNATION_LIMIT=50
N_MIN=27; N_MAX=33; MIN_QTY=2.5; LAMBDA_PENALTY=0.1; GAMMA_DIVERSITY=0.05

def shannon_diversity(selected_indices, cat_list):
    """品类多样性: 香农熵(值大=品类分布均匀)"""
    if len(selected_indices) == 0: return 0
    selected_cats = [cat_list[i] for i in selected_indices]
    cat_counts = {}
    for c in selected_cats: cat_counts[c] = cat_counts.get(c, 0) + 1
    total = len(selected_indices); probs = [v / total for v in cat_counts.values()]
    return -sum(p * np.log(p + 1e-10) for p in probs)

def energy(selected_indices, profits, penalty_matrix, cats):
    """能量 = -目标函数 (越小越好)"""
    if len(selected_indices) < N_MIN or len(selected_indices) > N_MAX: return -1e9
    profit_sum = sum(profits[i] for i in selected_indices)
    penalty_sum = sum(penalty_matrix[i, j] for i in selected_indices for j in selected_indices if i < j)
    div = shannon_diversity(selected_indices, cats)
    J = profit_sum - LAMBDA_PENALTY * penalty_sum + GAMMA_DIVERSITY * div
    return -J

def smart_initialize(profits, penalty_matrix, cats, k=30):
    """智能初始化: 每品类至少选floor(k/6)个利润最高的, 剩余按利润补齐"""
    n = len(profits)
    cat_groups = {}
    for i, c in enumerate(cats):
        cat_groups.setdefault(c, []).append((profits[i], i))
    selected = set()
    per_cat = max(1, k // 6)
    for cat, items in cat_groups.items():
        items.sort(key=lambda x: -x[0])
        for _, idx in items[:per_cat]:
            selected.add(idx)
    remaining = sorted([(profits[i], i) for i in range(n) if i not in selected], key=lambda x: -x[0])
    for _, idx in remaining[:k - len(selected)]:
        selected.add(idx)
    return set(list(selected)[:k])

def simulated_annealing(profits, penalty_matrix, cats, seed=None):
    """单次SA: 智能初始化 → swap1/swap2/nudge邻域 → Metropolis准则"""
    if seed is not None: random.seed(seed); np.random.seed(seed)
    n = len(profits)
    current = smart_initialize(profits, penalty_matrix, cats)
    current_E = energy(current, profits, penalty_matrix, cats)
    best = current.copy(); best_E = current_E; T = T0; stagnation = 0

    for _ in range(MAX_ITER):
        if T < T_MIN: break
        new = current.copy(); op = random.choice(['swap1', 'swap2', 'nudge'])
        if op == 'swap1':       # 替换1品
            if len(new) > 0:
                out = random.choice(list(new))
                available = [i for i in range(n) if i not in new]
                if available: new.remove(out); new.add(random.choice(available))
        elif op == 'swap2':     # 替换2品
            for _ in range(2):
                if len(new) > 0:
                    out = random.choice(list(new))
                    available = [i for i in range(n) if i not in new]
                    if available: new.remove(out); new.add(random.choice(available))
        else:                   # 微调(+/-1品)
            if random.random() < 0.5 and len(new) < N_MAX:
                available = [i for i in range(n) if i not in new]
                if available: new.add(random.choice(available))
            elif len(new) > N_MIN: new.remove(random.choice(list(new)))
        if len(new) < N_MIN or len(new) > N_MAX: continue

        new_E = energy(new, profits, penalty_matrix, cats)
        delta_E = new_E - current_E
        # Metropolis准则: 更好→接受, 更差→以exp(-ΔE/T)概率接受
        if delta_E <= 0 or random.random() < np.exp(-delta_E / T):
            current = new; current_E = new_E
            if current_E < best_E: best = current.copy(); best_E = current_E; stagnation = 0
            else: stagnation += 1
        else: stagnation += 1

        if stagnation >= STAGNATION_LIMIT: T *= 1.2; stagnation = 0  # 自适应回温
        else: T *= ALPHA
    return best, -best_E

def sa_search(n_runs=50):
    """50次独立SA运行 + 频率统计 + 最终方案"""
    candidates = pd.read_csv(OUT_DIR / 'q3_candidates.csv')
    penalty_df = pd.read_csv(OUT_DIR / 'q3_penalty_matrix.csv', index_col=0)
    codes = candidates['product_code'].tolist(); profits = candidates['profit'].tolist()
    cats = candidates['cat_name'].tolist(); penalty = penalty_df.values

    all_best = []; frequency = {code: 0 for code in codes}
    for run in range(n_runs):
        best_set, best_J = simulated_annealing(profits, penalty, cats, seed=run)
        best_codes = [codes[i] for i in best_set]
        for c in best_codes: frequency[c] += 1
        all_best.append({'run': run+1, 'n_selected': len(best_set), 'objective_J': round(best_J, 2), 'selected_codes': ','.join(str(c) for c in sorted(best_codes))})

    # 频率排序 → 筛选高频率品(>=50%运行次数入选)
    freq_rank = sorted(frequency.items(), key=lambda x: x[1], reverse=True)
    final_selected = [c for c, f in freq_rank[:N_MAX] if f >= n_runs * 0.5]
    if len(final_selected) > N_MAX: final_selected = final_selected[:N_MAX]
    elif len(final_selected) < N_MIN:
        extra = [c for c, f in freq_rank if c not in final_selected]
        final_selected.extend(extra[:N_MIN - len(final_selected)])

    freq_df = pd.DataFrame(freq_rank, columns=['product_code', 'selection_freq'])
    freq_df['selection_rate'] = (freq_df['selection_freq'] / n_runs * 100).round(1)

    final_detail = candidates[candidates['product_code'].isin(final_selected)].copy()
    final_detail['selection_rate'] = final_detail['product_code'].map(dict(zip(freq_df['product_code'], freq_df['selection_rate'])))
    final_detail = final_detail.sort_values('profit', ascending=False)
    final_detail = final_detail[[c for c in final_detail.columns if c != 'product_code'] + ['selection_rate', 'product_code']]

    pd.DataFrame(all_best).to_csv(OUT_DIR / 'q3_sa_runs.csv', index=False)
    freq_df.to_csv(OUT_DIR / 'q3_selection_frequency.csv', index=False)
    final_detail.to_csv(OUT_DIR / 'q3_final_selection.csv', index=False)

    print(f"[step3.1] SA选品: {len(final_selected)}品, 利润{final_detail['profit'].sum():.0f}元")
    print(f"[step3.1] 品类分布: {final_detail['cat_name'].value_counts().to_dict()}")
    return final_detail, freq_df

if __name__ == '__main__':
    sa_search(n_runs=10)
