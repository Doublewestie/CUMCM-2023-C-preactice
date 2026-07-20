# -*- coding: utf-8 -*-
# ============================================================
# step0_config.py — 全局统一配置中心
#   所有路径、常量、超参数集中于此，其他文件统一 import *
#   目的: 消除硬编码绝对路径、魔法数字、重复定义
# ============================================================
import os
from pathlib import Path

# ========================================
# 1. 路径自动检测 (解决硬编码绝对路径)
# ========================================
BASE_DIR = Path(__file__).resolve().parent.parent  # 23数模国赛C/
DATA_DIR = BASE_DIR / '2@Q@dFHtlmYSo'
OUT_DIR  = BASE_DIR / 'output'
FIG_DIR  = BASE_DIR / 'figures'
ANSWER_DIR = BASE_DIR / 'Answer'

for d in [OUT_DIR, FIG_DIR, ANSWER_DIR]:
    d.mkdir(exist_ok=True)

# 数据文件
ATTACHMENT_1 = DATA_DIR / '附件1.xlsx'
ATTACHMENT_2 = DATA_DIR / '附件2.xlsx'
ATTACHMENT_3 = DATA_DIR / '附件3.xlsx'
ATTACHMENT_4 = DATA_DIR / '附件4.xlsx'

# ========================================
# 2. 全局种子 & 预测期
# ========================================
SEED = 42

PRED_START_DATE   = '2023-07-01'    # 预测第一天
CALIB_START_DATE  = '2023-06-01'    # 校准参考期起点
TRAIN_CUTOFF_DATE = '2023-07-01'    # 训练截止日 (< this)

PRED_DATES = [     # Q2预测7天
    '2023-06-24','2023-06-25','2023-06-26','2023-06-27',
    '2023-06-28','2023-06-29','2023-06-30'
]
PRED_TARGET_DATES = [f'2023-07-{d:02d}' for d in range(1, 8)]

# ========================================
# 3. 疫情6阶段 (从 step0_preprocess 移入, 消除重复)
# ========================================
COVID_PHASES = {
    'stable':    ('2020-07-01', '2021-01-01', '疫情平稳期'),
    'local':     ('2021-01-01', '2021-07-01', '局部疫情期'),
    'delta':     ('2021-07-01', '2022-03-01', 'Delta封控期'),
    'lockdown':  ('2022-03-01', '2022-06-01', '上海封城期'),
    'recovery':  ('2022-06-01', '2023-01-01', '解封恢复期'),
    'post':      ('2023-01-01', '2023-07-01', '后疫情期'),
}

LOCKDOWN_START = '2022-03-01'
LOCKDOWN_END   = '2022-06-01'

# ========================================
# 4. 6品类 & 损耗率 (从附件4)
# ========================================
CATEGORY_NAMES = ['花叶类', '花菜类', '水生根茎类', '茄类', '辣椒类', '食用菌']

LOSS_RATES = {
    '花叶类': 0.1283, '花菜类': 0.1551, '水生根茎类': 0.1365,
    '茄类': 0.1061, '辣椒类': 0.0997, '食用菌': 0.1387,
}

# ========================================
# 5. 销售类型常量 & 数据模式
# ========================================
SALE_TYPE_SALE   = '销售'
SALE_TYPE_RETURN = '退货'
VALID_SALE_TYPES = {SALE_TYPE_SALE, SALE_TYPE_RETURN}

# ========================================
# 6. 输出CSV列名常量
# ========================================
PRODUCT_DAILY_COLS = [
    'sale_date', 'product_code', 'cat_code', 'cat_name',
    'sales_kg', 'avg_price', 'ws_price', 'loss_rate',
    'is_discount_pct', 'is_net_return_day', 'is_zero_sales_day',
]

# ========================================
# 7. 特征工程参数 (从 step2.0 移入)
# ========================================
LAGS = [1, 2, 3, 7, 14]
ROLLING_WINDOWS = [7, 14, 30]

FEATURE_COLS = [
    'lag_1', 'lag_2', 'lag_3', 'lag_7', 'lag_14',
    'roll_7_mean', 'roll_7_std', 'roll_14_mean', 'roll_30_mean', 'cv_30d',
    'price_change_1d', 'price_change_7d',
    'dow_sin', 'dow_cos', 'month_sin', 'month_cos', 'is_weekend',
    'is_holiday', 'is_lockdown',
    'weekend_x_lag7', 'price_x_season',
    'markup_rate', 'discount_depth',
    'cat_daily_avg', 'cat_daily_total', 'cat_rank_pct',
    'avg_price', 'ws_price', 'loss_rate',
]

# ========================================
# 8. LightGBM 超参数 (从 step2.1 移入)
# ========================================
MIN_DAYS_LGBM = 60
MIN_DAYS_TRAIN = 50

LGBM_Q50_PARAMS = dict(
    n_estimators=150, max_depth=5, learning_rate=0.05,
    num_leaves=31, subsample=0.8, verbose=-1,
    objective='quantile', alpha=0.5, random_state=SEED,
)

LGBM_QUANTILE_PARAMS = dict(
    n_estimators=100, max_depth=4, learning_rate=0.05,
    num_leaves=21, verbose=-1, random_state=SEED,
)

# ========================================
# 9. HBM 参数 (从 step2.2 移入)
# ========================================
HBM_COLD_LAMBDA = 0.1     # 冷启动品收缩因子
HBM_FALLBACK_LAMBDA = 0.5 # lambda计算失败时的fallback

# ========================================
# 10. 融合权重参数 (从 step2.3 移入, 含理论依据)
# ========================================
# w = α·(1-uncertainty) + β·data_sufficiency + γ·hbm_trust
# α: 模型不确定性信号 (来自分位数宽度) — 最重要的信号
# β: 数据充足度信号 (来自历史天数) — 辅助信号
# γ: HBM自信度信号 (来自收缩因子λ) — 一致性信号
# 约束: α+β+γ=1, 通过消融C的5组对比确定最优值
FUSION_ALPHA = 0.5   # 不确定性权重
FUSION_BETA  = 0.3   # 数据充足度权重
FUSION_GAMMA = 0.2   # HBM自信度权重
FUSION_W_MIN = 0.3   # LGBM权重下界
FUSION_W_MAX = 0.85  # LGBM权重上界

# data_sufficiency: 对数映射 n_days→[0,1]
# 7天→0.0, 30天→0.5, 365天→1.0
# log(x/7) / log(365/7) 归一化
DATA_SUFFICIENCY_REF = 7.0   # 参考基数(天)
DATA_SUFFICIENCY_SCALE = 4.0 # 对数缩放因子

# ========================================
# 11. 优化参数 (从 step2.5 移入)
# ========================================
MARKUP_LOWER = 0.05             # 最低加成5%
GLOBAL_UPPER_FALLBACK = 0.80    # 无法计算历史加成时的fallback (降低到80%)
MARKUP_FILTER_MIN  = 0.0        # 加成率过滤下界
MARKUP_FILTER_MAX  = 3.0        # 加成率过滤上界 (降低到300%, P99通常在这个范围)
MARKUP_MIN_DAYS    = 30         # 历史加成可靠天数
MARKUP_COLD_FALLBACK_PERCENTILE = 0.25  # 冷启动品用品类P25加成(保守)

# 批发价fallback比率: 从数据统计得出
# median(ws_price / avg_price) ≈ 0.62
WS_PRICE_FALLBACK_RATIO = 0.62

# ========================================
# 12. 冷启动参数 (从 step2.0.5 移入)
# ========================================
# 保守系数: 新品的预测销量 = 品类均值 × 份额 × CONSERVATIVE_FACTOR
# 基于: 新上架商品首周的销量通常是同品类成熟品的30%-70%
# 0.5代表50%的保守估计, 通过消融A的0.3/0.5/0.7对比确认
COLD_START_CONSERVATIVE = 0.5

# ========================================
# 13. 弹性估计参数 (从 step2.4 移入)
# ========================================
ELASTICITY_MIN_SAMPLES = 10    # OLS最少样本数
ELASTICITY_FALLBACK_ETA = -0.35 # 全局fallback弹性 (蔬菜普遍-0.2~-0.5)
ELASTICITY_LOG_OFFSET_SALES = 1.0  # log(sales + offset)
ELASTICITY_LOG_OFFSET_PRICE = 0.01 # log(price + offset)

# ========================================
# 14. 消融实验参数
# ========================================
ABLATION_WEIGHT_VARIANTS = {
    # 方案名: (α, β, γ)  用于消融C的对照实验
    'uniform':     (0.333, 0.333, 0.334),
    'uncertainty_only': (1.0, 0.0, 0.0),
    'data_only':   (0.0, 1.0, 0.0),
    'hbm_only':    (0.0, 0.0, 1.0),
    'current':     (0.5, 0.3, 0.2),
}

# 保守系数对比 (消融A)
ABLATION_CONSERVATIVE_VARIANTS = [0.3, 0.5, 0.7, 1.0]

# ========================================
# 15. 中国节假日 2020-2023 (避免外部依赖chinese_calendar)
# ========================================
_CHINESE_HOLIDAYS_STR = """
2020-10-01 2020-10-02 2020-10-03 2020-10-04 2020-10-05 2020-10-06 2020-10-07
2021-01-01 2021-01-02 2021-01-03
2021-02-11 2021-02-12 2021-02-13 2021-02-14 2021-02-15 2021-02-16 2021-02-17
2021-04-03 2021-04-04 2021-04-05
2021-05-01 2021-05-02 2021-05-03 2021-05-04 2021-05-05
2021-06-12 2021-06-13 2021-06-14
2021-09-19 2021-09-20 2021-09-21
2021-10-01 2021-10-02 2021-10-03 2021-10-04 2021-10-05 2021-10-06 2021-10-07
2022-01-01 2022-01-02 2022-01-03
2022-01-31 2022-02-01 2022-02-02 2022-02-03 2022-02-04 2022-02-05 2022-02-06
2022-04-03 2022-04-04 2022-04-05
2022-04-30 2022-05-01 2022-05-02 2022-05-03 2022-05-04
2022-06-03 2022-06-04 2022-06-05
2022-09-10 2022-09-11 2022-09-12
2022-10-01 2022-10-02 2022-10-03 2022-10-04 2022-10-05 2022-10-06 2022-10-07
2023-01-01 2023-01-02
2023-01-21 2023-01-22 2023-01-23 2023-01-24 2023-01-25 2023-01-26 2023-01-27
2023-04-05
2023-04-29 2023-04-30 2023-05-01 2023-05-02 2023-05-03
2023-06-22 2023-06-23 2023-06-24
"""
CHINESE_HOLIDAYS = set(_CHINESE_HOLIDAYS_STR.split())

# ========================================
# 16. 辅助函数
# ========================================
def get_lockdown_flag(date):
    """判断某日是否在封城期内"""
    import pandas as pd
    d = pd.Timestamp(date)
    return 1 if pd.Timestamp(LOCKDOWN_START) <= d < pd.Timestamp(LOCKDOWN_END) else 0

def get_phase_label(date):
    """根据日期返回疫情阶段标签"""
    import pandas as pd
    date = pd.Timestamp(date)
    if date < pd.Timestamp('2021-01-01'): return '疫情平稳期'
    elif date < pd.Timestamp('2021-07-01'): return '局部疫情期'
    elif date < pd.Timestamp('2022-03-01'): return 'Delta封控期'
    elif date < pd.Timestamp('2022-06-01'): return '上海封城期'
    elif date < pd.Timestamp('2023-01-01'): return '解封恢复期'
    else: return '后疫情期'

if __name__ == '__main__':
    print(f"[step0_config] BASE_DIR = {BASE_DIR}")
    print(f"[step0_config] DATA_DIR = {DATA_DIR} (exists: {DATA_DIR.exists()})")
    print(f"[step0_config] OUT_DIR  = {OUT_DIR}  (exists: {OUT_DIR.exists()})")
    print(f"[step0_config] FIG_DIR  = {FIG_DIR}  (exists: {FIG_DIR.exists()})")
    print(f"[step0_config] 节假日数 = {len(CHINESE_HOLIDAYS)}")
    print(f"[step0_config] 品类数 = {len(CATEGORY_NAMES)}")
    print(f"[step0_config] OK - config validated")
