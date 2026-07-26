# -*- coding: utf-8 -*-
# ============================================================
# step3.2_rule_extraction.py - Q3 决策树规则提取
#   从50次SA选品频率中学习: 什么特征的品容易入选?
#   决策树(max_depth=3)输出IF-THEN规则
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from step0_config import *
from plot_config import *

def extract_rules(threshold_pct=60):
    """用决策树提取选品规则: 频率>threshold_pct% → 标签=1(高频入选)"""
    freq = pd.read_csv(OUT_DIR / 'q3_selection_frequency.csv')
    candidates = pd.read_csv(OUT_DIR / 'q3_candidates.csv')
    df = freq.merge(candidates, on='product_code', how='inner')

    # 标签: 入选率>=阈值标记为"高频入选"
    df['high_freq'] = (df['selection_rate'] >= threshold_pct).astype(int)

    # 特征: 利润, 弹性, 补货量
    feature_cols = ['profit', 'eta', 'qty_kg']
    X = df[feature_cols].fillna(0).values; y = df['high_freq'].values

    if y.sum() == 0 or y.sum() == len(y):
        print("[step3.2] 标签过于集中, 无法提取规则")
        return

    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42)
    tree.fit(X, y)
    rules = export_text(tree, feature_names=feature_cols)

    with open(OUT_DIR / 'q3_selection_rules.txt', 'w', encoding='utf-8') as f:
        f.write(f"Selection Rules (threshold={threshold_pct}%)\n")
        f.write(f"Accuracy: {tree.score(X, y):.2%}\n\n")
        f.write(rules)

    imp = pd.DataFrame({'feature': feature_cols, 'importance': tree.feature_importances_})
    print(f"[step3.2] 规则已提取, 特征重要性: {dict(zip(imp['feature'], imp['importance'].round(3)))}")
    return rules

if __name__ == '__main__':
    extract_rules()
