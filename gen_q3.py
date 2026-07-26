# -*- coding: utf-8 -*-
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, json
from step0_config import *

q3_final = pd.read_csv(os.path.join(OUT_DIR, 'q3_final_selection.csv'))
q3_rules = ''
try:
    with open(os.path.join(OUT_DIR, 'q3_selection_rules.txt'), 'r', encoding='utf-8') as f:
        q3_rules = f.read()
except:
    q3_rules = '见 q3_selection_rules.txt'

with open(os.path.join(ANSWER_DIR, 'Q3_选品方案.txt'), 'w', encoding='utf-8') as f:
    f.write('='*60 + '\n')
    f.write('Q3: 有限空间选品方案 (27-33品)\n')
    f.write('='*60 + '\n\n')

    f.write('最终选品数: {}品\n'.format(len(q3_final)))
    f.write('日利润(7月1日): {:.0f}元\n'.format(q3_final['profit'].sum()))
    f.write('品类分布: {}\n\n'.format(q3_final['cat_name'].value_counts().to_dict()))

    f.write('入选单品清单:\n')
    f.write('{:<6s} {:<20s} {:<12s} {:>8s} {:>8s} {:>8s}\n'.format(
        '编号', '单品名称', '品类', '日利润', '补货kg', '入选率'))
    f.write('-'*70 + '\n')
    for _, r in q3_final.iterrows():
        name = str(r.get('product_name', ''))
        f.write('{:<6d} {:<20s} {:<12s} {:>8.2f} {:>8.2f} {:>7.0f}%\n'.format(
            int(r['product_code']), name, r['cat_name'],
            r['profit'], r['qty_kg'], r['selection_rate']))

    f.write('\n选品规则 (决策树 max_depth=3):\n')
    f.write('-'*40 + '\n')
    f.write(q3_rules + '\n')

    q3_final.to_csv(os.path.join(ANSWER_DIR, 'Q3_选品清单_final.csv'), index=False, encoding='utf-8-sig')

print('Q3 done')
