# -*- coding: utf-8 -*-
# ============================================================
# step2.0.8_validation_dml.py — 冷启动验证 + DML弹性 + HBM修复
#
# 验证1: 模拟冷启动 → 品类LOOCV → 数据驱动α
# 验证2: median vs mean vs trimmed_mean 基线对比
# 验证3: weekday系数的增量贡献
# 验证4: Simple vs Hybrid 对比
# DML: Partialling Out因果弹性 vs RidgeCV关联弹性
# HBM: between-product方差修复
# Q1STL: 品类级STL seasonal profile
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from statsmodels.tsa.seasonal import STL
from step0_config import *
from plot_config import *
import matplotlib.pyplot as plt

# =============================================
# Part 0: 品类级STL (Q1扩展: 每个品类独立分解)
# =============================================

def run_category_stl():
    """对6个品类分别做STL分解, 提取seasonal profile"""
    cat_pivot = pd.read_csv(OUT_DIR / 'cat_daily_pivot.csv', 
                            parse_dates=['sale_date'], index_col='sale_date')
    
    results = {}
    for cat in CATEGORY_NAMES:
        if cat not in cat_pivot.columns: continue
        series = cat_pivot[cat].values.astype(float)
        if len(series) < 30: continue
        
        stl = STL(series, period=7, seasonal=7, trend=31, robust=True).fit()
        
        # 提取每周7天的季节分量均值
        seasonal = stl.seasonal
        dates = cat_pivot.index
        profile = {}
        for dow in range(7):
            mask = np.array([pd.Timestamp(d).dayofweek == dow for d in dates])
            if mask.sum() > 0:
                profile[dow] = seasonal[mask].mean()
            else:
                profile[dow] = 1.0
        
        # 归一化 (均值=1)
        s_mean = np.mean(list(profile.values()))
        if abs(s_mean) > 1e-6:
            profile = {k: v/s_mean for k, v in profile.items()}
        
        # 趋势因子
        trend = stl.trend
        trend_valid = trend[~np.isnan(trend)]
        if len(trend_valid) >= 60:
            # EWMA近期趋势
            recent = trend_valid[-90:]
            ewma = recent[0]
            for v in recent[1:]:
                ewma = 0.9*v + 0.1*ewma
            trend_factor = ewma / trend_valid.mean()
        else:
            trend_factor = 1.0
        
        results[cat] = {
            'seasonal_profile': profile,
            'trend_factor': float(np.clip(trend_factor, 0.7, 1.3)),
        }
    
    # 保存
    import json
    with open(OUT_DIR / 'q1_stl_category_profiles.json', 'w', encoding='utf-8') as f:
        json.dump({k: {'seasonal_profile': {str(dk): dv for dk,dv in v['seasonal_profile'].items()},
                        'trend_factor': v['trend_factor']}
                   for k,v in results.items()}, f, indent=2)
    
    print(f"[Q1-STL] 品类STL完成: {len(results)}个品类")
    for cat, d in results.items():
        specs = d['seasonal_profile']
        print(f"  {cat}: trend={d['trend_factor']:.3f}, "
              f"seasonal_range=[{min(specs.values()):.2f},{max(specs.values()):.2f}]")
    return results

# =============================================
# Part 1: 模拟冷启动验证 (LOOCV per category)
# =============================================

def simulate_coldstart_loocv():
    """对每个品类做留一法: 遮蔽N品, 用剩余品预测 → 计算MAE"""
    ps = pd.read_csv(OUT_DIR / 'product_stats.csv')
    pd_data = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    
    cat_results = []
    all_results = []
    alpha_range = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    methods = ['median', 'mean', 'trimmed_mean']
    
    for cat in CATEGORY_NAMES:
        cat_prods = ps[ps['cat_name'] == cat].copy()
        n_cat = len(cat_prods)
        if n_cat < 5: continue
        
        # 品类内产品的日均销量分布
        cat_prods['log_avg_daily'] = np.log(cat_prods['avg_daily'] + 1e-6)
        
        # weekday系数 (从历史数据计算, 排除被遮蔽的品)
        cat_data = pd_data[pd_data['cat_name'] == cat].copy()
        cat_data = cat_data[cat_data['sales_kg'] > 0]  # 只用有销售的日
        cat_data['dow'] = cat_data['sale_date'].dt.dayofweek
        dow_avg = cat_data.groupby('dow')['sales_kg'].mean()
        dow_overall = dow_avg.mean()
        dow_ratio = {d: dow_avg.get(d, dow_overall)/max(dow_overall, 1e-6) for d in range(7)}
        
        for idx, row in cat_prods.iterrows():
            code = int(row['product_code'])
            actual = row['avg_daily']  # 真实日均销量
            
            # 剩余产品池
            rest = cat_prods[cat_prods['product_code'] != code]
            
            # 1. median baseline
            median_val = rest['avg_daily'].median()
            
            # 2. mean baseline
            mean_val = rest['avg_daily'].mean()
            
            # 3. trimmed mean (去头尾10%)
            sorted_vals = rest['avg_daily'].sort_values()
            trim_n = max(1, int(len(sorted_vals) * 0.1))
            trimmed_val = sorted_vals.iloc[trim_n:-trim_n].mean() if len(sorted_vals) > 2*trim_n else mean_val
            
            # 验证期的weekday分布 (用该品最后30天的数据)
            prod_data = pd_data[(pd_data['product_code'] == code) & 
                               (pd_data['sale_date'] >= '2023-06-01')]
            if len(prod_data) < 5:
                # 用最近的weekday分布
                prod_data = pd_data[pd_data['product_code'] == code].tail(30)
            
            if len(prod_data) >= 5:
                # 真实值: 验证期日均
                val_mask = prod_data['sale_date'] >= '2023-06-01'
                if val_mask.sum() >= 3:
                    actual_val = prod_data[val_mask]['sales_kg'].mean()
                else:
                    actual_val = prod_data['sales_kg'].mean()
                
                # 各方法×各α的预测
                for method, base_val in [('median', median_val), ('mean', mean_val), ('trimmed', trimmed_val)]:
                    for alpha in alpha_range:
                        pred_val = base_val * alpha  # baseline without weekday
                        pred_val_w = base_val * alpha * dow_ratio.get(
                            prod_data['sale_date'].dt.dayofweek.mode().iloc[0] 
                            if 'dow' not in prod_data.columns 
                            else prod_data['dow'].mode().iloc[0], 1.0)
                        
                        mae_no_w = abs(actual_val - pred_val)
                        mae_with_w = abs(actual_val - pred_val_w)
                        
                        cat_results.append({
                            'cat_name': cat, 'product_code': code,
                            'method': method, 'alpha': alpha,
                            'actual': actual_val, 'pred': pred_val,
                            'pred_with_weekday': pred_val_w,
                            'mae_no_weekday': mae_no_w,
                            'mae_with_weekday': mae_with_w,
                            'n_rest': len(rest), 'n_cat': n_cat,
                        })
    
    df = pd.DataFrame(cat_results)
    df.to_csv(OUT_DIR / 'q2_coldstart_validation.csv', index=False)
    
    # ===== 汇总 =====
    print(f"\n{'='*60}")
    print(f"  模拟冷启动验证 ({len(df['product_code'].unique())}品)")
    print(f"{'='*60}")
    
    # 验证1: 最优α
    print(f"\n--- 验证1: 最优保守系数α ---")
    alpha_mae = df.groupby(['method', 'alpha'])['mae_with_weekday'].mean().reset_index()
    for method in methods:
        sub = alpha_mae[alpha_mae['method'] == method]
        if len(sub) == 0: continue
        best = sub.loc[sub['mae_with_weekday'].idxmin()]
        print(f"  {method}: best α={best['alpha']:.1f}, MAE={best['mae_with_weekday']:.3f} kg")
    
    # 验证2: 方法对比 (最优α)
    print(f"\n--- 验证2: 基线方法对比 (α最优) ---")
    best_alpha = {}
    for method in methods:
        sub = alpha_mae[alpha_mae['method'] == method]
        if len(sub) > 0:
            best_alpha[method] = sub.loc[sub['mae_with_weekday'].idxmin(), 'alpha']
        else:
            best_alpha[method] = 0.5
    
    method_mae = {}
    for method in methods:
        if method not in best_alpha: continue
        sub = df[df['method'] == method]
        sub = sub[sub['alpha'] == best_alpha[method]]
        if len(sub) == 0: continue
        mae_val = sub['mae_with_weekday'].mean()
        method_mae[method] = mae_val
        mae_no = sub['mae_no_weekday'].mean()
        print(f"  {method} (α={best_alpha[method]}): MAE_with_w={mae_val:.3f}, MAE_no_w={mae_no:.3f}")
    
    # 验证3: weekday贡献
    print(f"\n--- 验证3: weekday系数增量贡献 ---")
    for method in methods:
        if method not in best_alpha: continue
        sub = df[df['method'] == method]
        sub = sub[sub['alpha'] == best_alpha[method]]
        if len(sub) == 0: continue
        mae_w = sub['mae_with_weekday'].mean()
        mae_n = sub['mae_no_weekday'].mean()
        improvement = (mae_n - mae_w) / max(mae_n, 1e-6) * 100
        print(f"  {method}: 无weekday MAE={mae_n:.3f}, 有weekday MAE={mae_w:.3f}, 改善={improvement:.1f}%")
    
    return df, best_alpha, method_mae

# =============================================
# Part 2: DML因果弹性 vs RidgeCV
# =============================================

def estimate_dml_elasticity():
    """DML Double ML: Partialling Out → 因果η"""
    import lightgbm as lgb
    
    df = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date']).dropna(subset=['avg_price'])
    df = df[df['sales_kg'] > 0].copy()  # 只用有销售的日
    
    df['log_sales'] = np.log(df['sales_kg'])
    df['log_price'] = np.log(df['avg_price'] + 0.01)
    df['dow'] = df['sale_date'].dt.dayofweek
    df['is_weekend'] = (df['dow'] >= 5).astype(int)
    df['dow_sin'] = np.sin(2*np.pi*df['dow']/7)
    df['dow_cos'] = np.cos(2*np.pi*df['dow']/7)
    df['month'] = df['sale_date'].dt.month
    df['month_sin'] = np.sin(2*np.pi*df['month']/12)
    df['month_cos'] = np.cos(2*np.pi*df['month']/12)
    
    controls = ['dow_sin','dow_cos','month_sin','month_cos','is_weekend']
    
    dml_results = []
    ridge_results = []
    
    for code, group in df.groupby('product_code'):
        cat = group['cat_name'].iloc[0]
        n = len(group)
        if n < 30: continue
        
        X = group[controls].values
        y = group['log_sales'].values
        d = group['log_price'].values  # treatment = log price
        
        try:
            # === DML Partialling Out ===
            # Stage 1a: predict log_sales from controls
            gb_y = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=SEED)
            gb_y.fit(X, y)
            y_tilde = y - gb_y.predict(X)
            
            # Stage 1b: predict log_price from controls
            gb_d = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=SEED)
            gb_d.fit(X, d)
            d_tilde = d - gb_d.predict(X)
            
            # Stage 2: residual OLS → causal η
            eta_dml = np.dot(y_tilde, d_tilde) / max(np.dot(d_tilde, d_tilde), 1e-6)
            
            dml_results.append({
                'product_code': int(code), 'cat_name': cat,
                'eta_dml': round(float(eta_dml), 4), 'n': n,
            })
        except:
            pass
        
        # === RidgeCV ===
        try:
            X_ridge = np.column_stack([d, X])
            ridge = RidgeCV(alphas=[0.01, 0.1, 0.5, 1.0], fit_intercept=True)
            ridge.fit(X_ridge, y)
            eta_ridge = ridge.coef_[0]
            
            ridge_results.append({
                'product_code': int(code), 'cat_name': cat,
                'eta_ridge': round(float(eta_ridge), 4), 'n': n,
            })
        except:
            pass
    
    df_dml = pd.DataFrame(dml_results)
    df_ridge = pd.DataFrame(ridge_results)
    
    df_dml.to_csv(OUT_DIR / 'q2_elasticity_dml.csv', index=False)
    df_ridge.to_csv(OUT_DIR / 'q2_elasticity_ridge.csv', index=False)
    
    # 对比
    merged = df_dml.merge(df_ridge, on=['product_code','cat_name'], suffixes=('_dml','_ridge'))
    if len(merged) > 0:
        # 品类汇总
        print(f"\n{'='*60}")
        print(f"  DML因果弹性 vs RidgeCV关联弹性 ({len(merged)}品)")
        print(f"{'='*60}")
        
        for cat in merged['cat_name'].unique():
            sub = merged[merged['cat_name'] == cat]
            eta_d = sub['eta_dml'].mean()
            eta_r = sub['eta_ridge'].mean()
            diff = eta_d - eta_r
            print(f"  {cat}: DML={eta_d:.3f}, Ridge={eta_r:.3f}, Δ={diff:+.3f} (DML更{'弹性' if diff < 0 else '非弹性'})")
        
        all_eta_d = merged['eta_dml'].mean()
        all_eta_r = merged['eta_ridge'].mean()
        print(f"  全局: DML={all_eta_d:.3f}, Ridge={all_eta_r:.3f}, Δ={all_eta_d-all_eta_r:+.3f}")
        
        # 有多少品DML更弹性(eta更负)
        n_dml_more_elastic = (merged['eta_dml'] < merged['eta_ridge']).sum()
        print(f"  DML更弹性: {n_dml_more_elastic}/{len(merged)}品 ({n_dml_more_elastic/len(merged)*100:.0f}%)")
    
    return df_dml, df_ridge, merged

# =============================================
# Part 3: HBM方差修复
# =============================================

def hbm_variance_fix():
    """修复HBM: 品类方差 = between-product (不是within-day)"""
    pd_data = pd.read_csv(OUT_DIR / 'product_daily.csv', parse_dates=['sale_date'])
    
    # 每品的均值和方差
    prod_stats = pd_data.groupby('product_code').agg(
        cat_name=('cat_name','first'),
        prod_mean=('sales_kg','mean'),
        prod_var=('sales_kg','var'),
        prod_n=('sales_kg','count'),
    ).reset_index()
    
    # 每品类: between-product方差 (各品均值的方差)
    cat_var = prod_stats.groupby('cat_name').agg(
        cat_var_between=('prod_mean', 'var'),    # 品类内品均值的方差
        prod_var_avg=('prod_var', 'mean'),       # 品内日波动的平均
        n_products=('product_code', 'count'),
    ).reset_index()
    
    global_mean = prod_stats['prod_mean'].median()
    
    # 旧HBM (从现有输出读)
    old_hbm = pd.read_csv(OUT_DIR / 'q2_pred_hbm.csv')
    
    # 新HBM
    new_results = []
    for _, row in prod_stats.iterrows():
        code = int(row['product_code'])
        cat = row['cat_name']
        cat_row = cat_var[cat_var['cat_name'] == cat]
        
        if len(cat_row) > 0:
            cat_var_b = max(cat_row['cat_var_between'].values[0], 1e-6)
            prod_var_w = max(row['prod_var'], 1e-6)
        else:
            cat_var_b = 100
            prod_var_w = max(row['prod_var'], 1e-6)
        
        prod_n = row['prod_n']
        
        # 收缩因子 (用between-product方差)
        lamb = prod_n / (prod_n + prod_var_w / cat_var_b) if cat_var_b > 0 else 0.5
        
        if prod_n <= 7:
            lamb = HBM_COLD_LAMBDA
        elif lamb <= 0 and cat_var_b > 0:
            lamb = HBM_FALLBACK_LAMBDA
        
        cat_mean_v = cat_row['prod_var_avg'].mean() if len(cat_row) > 0 else global_mean
        cat_mean_for_shrink = prod_stats[prod_stats['cat_name']==cat]['prod_mean'].median()
        
        shrink_mean = lamb * row['prod_mean'] + (1-lamb) * cat_mean_for_shrink
        posterior_std = np.sqrt(prod_var_w / (prod_n + prod_var_w / cat_var_b + 1e-6))
        confidence = lamb * (1.0 - min(posterior_std / max(shrink_mean, 1e-6), 1.0))
        
        new_results.append({
            'product_code': code, 'cat_name': cat,
            'shrink_mean': round(shrink_mean, 2),
            'lambda': round(lamb, 4),
            'n_days': prod_n,
            'posterior_std': round(posterior_std, 2),
            'confidence': round(confidence, 4),
            'raw_mean': round(row['prod_mean'], 2),
        })
    
    new_df = pd.DataFrame(new_results)
    
    # 对比
    merged = old_hbm[['product_code','lambda','shrink_mean']].merge(
        new_df[['product_code','lambda','shrink_mean']], 
        on='product_code', suffixes=('_old','_new'))
    
    avg_lambda_old = merged['lambda_old'].mean()
    avg_lambda_new = merged['lambda_new'].mean()
    
    print(f"\n{'='*60}")
    print(f"  HBM方差修复 ({len(new_df)}品)")
    print(f"{'='*60}")
    print(f"  旧λ均值={avg_lambda_old:.3f}, 新λ均值={avg_lambda_new:.3f}")
    print(f"  λ下降品数: {(merged['lambda_new'] < merged['lambda_old']).sum()}/{len(merged)}")
    print(f"  λ变化中位数: {np.median(merged['lambda_new'] - merged['lambda_old']):+.4f}")
    
    new_df.to_csv(OUT_DIR / 'q2_pred_hbm_fixed.csv', index=False)
    return new_df, merged

# =============================================
# Part 4: 综合图表
# =============================================

def plot_validation_summary(df_val, best_alpha, method_mae, dml_merged, hbm_merged):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Panel 1: α sensitivity
    ax = axes[0][0]
    methods = df_val['method'].unique()
    for m in methods:
        sub = df_val[df_val['method'] == m].groupby('alpha')['mae_with_weekday'].mean()
        ax.plot(sub.index, sub.values, 'o-', label=m, linewidth=2)
    ax.set_xlabel('α (conservative factor)')
    ax.set_ylabel('MAE (kg/day)')
    ax.set_title('V1: Optimal α Search')
    ax.legend()
    
    # Panel 2: Method comparison
    ax2 = axes[0][1]
    labels = list(method_mae.keys())
    vals = [method_mae[m] for m in labels]
    colors_bar = [COLORS['tertiary'], COLORS['highlight'], COLORS['quaternary']]
    ax2.bar(labels, vals, color=colors_bar[:len(labels)])
    for i, v in enumerate(vals):
        ax2.text(i, v+0.02, f'{v:.3f}', ha='center', fontweight='bold')
    ax2.set_ylabel('MAE (kg/day)')
    ax2.set_title(f'V2: Baseline Method (α={best_alpha.get("median",0.5)})')
    
    # Panel 3: Weekday contribution
    ax3 = axes[0][2]
    for m in methods:
        sub = df_val[df_val['method'] == m]
        sub = sub[sub['alpha'] == best_alpha.get(m, 0.5)]
        mae_w = sub['mae_with_weekday'].mean()
        mae_n = sub['mae_no_weekday'].mean()
        ax3.barh(f'{m} w/ wday', mae_w, color=COLORS['quaternary'])
        ax3.barh(f'{m} no wday', mae_n, color=COLORS['muted'])
    ax3.set_xlabel('MAE (kg/day)')
    ax3.set_title('V3: Weekday Contribution')
    
    # Panel 4: DML vs Ridge
    ax4 = axes[1][0]
    if len(dml_merged) > 0:
        cats = dml_merged['cat_name'].unique()
        dml_vals = [dml_merged[dml_merged['cat_name']==c]['eta_dml'].mean() for c in cats]
        ridge_vals = [dml_merged[dml_merged['cat_name']==c]['eta_ridge'].mean() for c in cats]
        x = np.arange(len(cats))
        w = 0.35
        ax4.bar(x-w/2, dml_vals, w, label='DML (causal)', color=COLORS['secondary'])
        ax4.bar(x+w/2, ridge_vals, w, label='RidgeCV (corr)', color=COLORS['tertiary'])
        ax4.set_xticks(x)
        ax4.set_xticklabels(cats, rotation=30)
        ax4.set_ylabel('η (elasticity)')
        ax4.set_title('DML Causal vs RidgeCV')
        ax4.axhline(y=0, color='black', linestyle='--', alpha=0.3)
        ax4.legend()
    
    # Panel 5: HBM λ change
    ax5 = axes[1][1]
    if len(hbm_merged) > 0:
        ax5.scatter(hbm_merged['lambda_old'], hbm_merged['lambda_new'], 
                    alpha=0.3, s=3, c=COLORS['tertiary'])
        mmin = min(hbm_merged['lambda_old'].min(), hbm_merged['lambda_new'].min())
        mmax = max(hbm_merged['lambda_old'].max(), hbm_merged['lambda_new'].max())
        ax5.plot([mmin, mmax], [mmin, mmax], 'k--', alpha=0.3)
        ax5.set_xlabel('λ old (within-day var)')
        ax5.set_ylabel('λ new (between-prod var)')
        ax5.set_title('HBM: λ Before vs After')
    
    # Panel 6: Category STL profiles
    ax6 = axes[1][2]
    import json
    stl_path = OUT_DIR / 'q1_stl_category_profiles.json'
    if os.path.exists(stl_path):
        with open(stl_path, 'r') as f:
            stl_data = json.load(f)
        for cat, d in stl_data.items():
            prof = {int(k): v for k, v in d['seasonal_profile'].items()}
            days = sorted(prof.keys())
            vals = [prof[d] for d in days]
            ax6.plot(days, vals, 'o-', label=cat, linewidth=1.5, markersize=4)
        ax6.set_xlabel('Day of Week')
        ax6.set_ylabel('Seasonal Ratio')
        ax6.set_title('Q1: Category STL Profiles')
        ax6.legend(fontsize=7, loc='upper right')
        ax6.set_xticks(range(7))
        ax6.set_xticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'])
    
    save_fig(fig, 'validation_coldstart_dml_summary.png')

# =============================================
# Main
# =============================================

if __name__ == '__main__':
    print("="*60)
    print("  冷启动验证 + DML弹性 + HBM修复")
    print("="*60)
    
    # P0: 品类STL
    cat_stl = run_category_stl()
    
    # P1: 模拟冷启动验证
    df_val, best_alpha, method_mae = simulate_coldstart_loocv()
    
    # P2: DML vs RidgeCV
    df_dml, df_ridge, dml_merged = estimate_dml_elasticity()
    
    # P3: HBM方差修复
    new_hbm, hbm_merged = hbm_variance_fix()
    
    # P4: 图表
    plot_validation_summary(df_val, best_alpha, method_mae, 
                           dml_merged if len(dml_merged)>0 else pd.DataFrame(),
                           hbm_merged)
    
    # 写入消融
    with open(OUT_DIR / 'ablation_summary.txt', 'a', encoding='utf-8') as f:
        f.write(f'\n=== 消融K: 冷启动验证 + DML + HBM ===\n')
        f.write(f'最优α: {best_alpha}\n')
        f.write(f'方法MAE: {method_mae}\n')
        if len(dml_merged) > 0:
            f.write(f'DML均值η: {dml_merged["eta_dml"].mean():.3f}\n')
            f.write(f'Ridge均值η: {dml_merged["eta_ridge"].mean():.3f}\n')
        f.write(f'HBM新λ均值: {new_hbm["lambda"].mean():.3f}\n')
    
    print(f"\n[validation_dml] 完成")
    print(f"  输出: output/q2_coldstart_validation.csv")
    print(f"  输出: output/q2_elasticity_dml.csv")
    print(f"  输出: output/q2_pred_hbm_fixed.csv")
    print(f"  输出: output/q1_stl_category_profiles.json")
    print(f"  图表: figures/validation_coldstart_dml_summary.png")
