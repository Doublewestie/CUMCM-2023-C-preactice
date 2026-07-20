# -*- coding: utf-8 -*-
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt

Q1_PLOT_CONFIG = {
    'dpi': 200, 'abc_top_n': 30,
    'abc_colors': {'A': '#C0392B', 'B': '#E67E22', 'C': '#2980B9'},
    'stl_colors': {'observed': '#2C3E50', 'trend': '#E74C3C', 'seasonal': '#27AE60', 'residual': '#95A5A6'},
    'mi_figsize': (9, 9), 'granger_threshold': 0.05,
}

def _load_func(fname, func_name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(fname.replace('.py','').replace('.','_'), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, func_name)

def generate_all_q1_figures(config=None):
    if config is None: config = Q1_PLOT_CONFIG

    fn = _load_func('step1.0_abc_pareto.py', 'plot_abc_pareto')
    fn(top_n=config['abc_top_n'], colors=config['abc_colors'], dpi=config['dpi'])
    plt.close('all')

    fn1 = _load_func('step1.1_stl_decompose.py', 'plot_stl_decomposition')
    fn1(colors=config['stl_colors'], dpi=config['dpi']); plt.close('all')
    fn2 = _load_func('step1.1_stl_decompose.py', 'plot_monthly_trend')
    fn2(dpi=config['dpi']); plt.close('all')

    fn3 = _load_func('step1.2_mutual_info_network.py', 'plot_mi_network')
    fn3(figsize=config['mi_figsize'], dpi=config['dpi']); plt.close('all')

    fn4 = _load_func('step1.3_granger_causality.py', 'plot_granger_dag')
    fn4(p_threshold=config['granger_threshold'], dpi=config['dpi']); plt.close('all')
    fn5 = _load_func('step1.3_granger_causality.py', 'plot_granger_phase_heatmap')
    fn5(dpi=config['dpi']); plt.close('all')

    fn6 = _load_func('step1.4_spearman_dynamic.py', 'plot_dynamic_spearman')
    fn6(dpi=config['dpi']); plt.close('all')

    print("[step1.5] All 7 Q1 figures generated.")

if __name__ == '__main__':
    generate_all_q1_figures()
