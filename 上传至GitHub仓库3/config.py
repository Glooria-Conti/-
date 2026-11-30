"""
config.py — 全项目唯一的口径来源
======================================================================
这个文件不属于四个核心模块，但四个模块都依赖它。把所有"会被质疑数字
从哪儿来"的东西集中在这里，好处是答辩时只需要翻一个文件。

放在这里的理由分类：
    1) 标的池与资产角色  —— 谁能持有、谁只做防御、谁只是基准
    2) 样本内 / 样本外   —— 防止偷偷用样本外数据调参
    3) 交易成本          —— 佣金、滑点、最小交易单位
    4) 指标计算口径      —— 年化因子、无风险利率
    5) 策略超参数        —— 由样本内网格搜索选出，见 README
    6) 网格搜索的搜索空间

约定：本文件只有常量和一个 dataclass，不写任何逻辑，也不 import
pandas/numpy。这样任何模块 import config 都不会有副作用。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# ============================================================== 路径 ====
# 全部从本文件位置推出来，保证在任意工作目录下运行结果一致
ROOT_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = ROOT_DIR / "data"
CLEAN_DIR: Path = DATA_DIR / "clean"      # 已清洗数据，只读，程序不覆盖
RAW_DIR: Path = DATA_DIR / "raw"          # akshare 原始拉取结果

OUTPUT_DIR: Path = ROOT_DIR / "output"
FIGURE_DIR: Path = OUTPUT_DIR / "figures"
TABLE_DIR: Path = OUTPUT_DIR / "tables"

# ============================================================ 标的池 ====
# 资产在策略里有三种角色，这个划分是策略设计的关键，不能混。
#
# ① 风险资产：参与动量排名，可以被选中持有
RISK_ASSETS: List[str] = ["510300", "510500", "159915", "518880"]

# ② 防御资产：永不参与排名，只在风险资产不满足趋势条件时承接仓位
#    国债 ETF 年化波动只有 2% 出头，一旦放进排名池，任何带低波动惩罚的
#    打分都会把它顶到前二，策略就退化成"债券 + 黄金"配置了。所以必须隔离。
DEFENSIVE_ASSET: str = "511010"

# ③ 基准：只用来算超额，不参与交易，不会出现在权重表里
BENCHMARK: str = "000300"

# 需要从磁盘读取的全部代码（顺序即 CSV 读取顺序）
ALL_CODES: List[str] = RISK_ASSETS + [DEFENSIVE_ASSET, BENCHMARK]

# 代码到中文名，图表标签和终端输出都用它，避免图上出现数字代码
CODE_NAME: Dict[str, str] = {
    "510300": "沪深300ETF",
    "510500": "中证500ETF",
    "159915": "创业板ETF",
    "518880": "黄金ETF",
    "511010": "国债ETF",
    "000300": "沪深300指数",
}

# ======================================================= 样本内 / 外 ====
# 参数只在样本内挑，样本外只做验证，绝不参与任何调参。
# 这条规则写在这里是为了让"样本外有没有被污染"一眼可查。
IN_SAMPLE: Tuple[str, str] = ("2018-01-01", "2022-12-31")
OUT_SAMPLE: Tuple[str, str] = ("2023-01-01", "2025-11-30")

# ============================================================ 成本 ====
INIT_CAPITAL: float = 1_000_000.0   # 初始资金 100 万，让最低 5 元佣金不至于失真
COMMISSION_RATE: float = 0.0003     # 佣金万 3，单边。ETF 免印花税，卖出无额外税费
COMMISSION_MIN: float = 5.0         # 单笔最低 5 元
SLIPPAGE_RATE: float = 0.0001       # 滑点万 1，单边，直接作用在成交价上
LOT_SIZE: int = 100                 # ETF 最小交易单位 100 份

# 一次"卖旧买新"的往返成本约 = 2×(万3 + 万1) = 万 8，README 里要写清这个数

# ======================================================== 指标口径 ====
TRADING_DAYS_PER_YEAR: int = 252    # A 股年化因子
RISK_FREE_RATE: float = 0.02        # 无风险利率年化 2%，夏普比率用
# 说明：国债 ETF 本身年化 3.4% 左右，用 2% 作 rf 是偏保守的选择，
# 会让夏普略高一点。这个假设在指标表下方注明，不藏着。

# ======================================================= 策略参数 ====
@dataclass(frozen=True)
class StrategyParams:
    """
    策略超参数。

    默认值来自样本内（2018-2022）网格搜索选出的平台解，
    搜索空间见文件末尾 GRID，结果见 output/tables/grid_top10.csv。
    选参过程见 README「参数怎么定的」一节。

    冻结（frozen=True）是为了防止运行过程中被意外改写 —— 用 --ret-short
    这类命令行参数时是新建一个实例，而不是改这个默认值。
    """

    ret_short: int = 20        # 短期动量回看窗口（交易日）
    ret_long: int = 40         # 长期动量回看窗口（交易日）
    vol_window: int = 20       # 波动率因子估计窗口（交易日）
    ma_window: int = 120       # 趋势过滤均线窗口（交易日）
    top_n: int = 2             # 每期持有几只风险资产
    lam: float = 0.0           # 低波动惩罚系数 λ；0 = 纯动量，与最初设计一致
    rebalance: str = "W"       # 调仓频率：W 周频 / M 月频
    w_short: float = 0.5       # 短期动量在合成打分里的权重
    w_long: float = 0.5        # 长期动量在合成打分里的权重

    def __post_init__(self) -> None:
        """构造时就把明显不合法的参数打回去，避免跑到一半才炸。"""
        if self.ret_short >= self.ret_long:
            raise ValueError(
                f"要求 ret_short < ret_long，收到 {self.ret_short} >= {self.ret_long}"
            )
        if self.top_n < 1 or self.top_n > len(RISK_ASSETS):
            raise ValueError(f"top_n 必须落在 1~{len(RISK_ASSETS)}，收到 {self.top_n}")
        if self.rebalance.upper() not in ("W", "M"):
            raise ValueError(f"rebalance 只支持 W / M，收到 {self.rebalance}")
        if not -1e-12 <= self.lam <= 10.0:
            raise ValueError(f"lam 取值异常：{self.lam}")


# 全局默认参数。四个模块通过它拿到"用的哪套参数"
DEFAULT_PARAMS: StrategyParams = StrategyParams()

# ==================================================== 参数搜索空间 ====
# 维度 3×3×3×2×4 = 216 组，加上 ret_short < ret_long 的约束后有效组数更少。
# 只用来跑样本内，不碰样本外。
GRID: Dict[str, list] = {
    "ret_short": [10, 20, 40],
    "ret_long": [40, 60, 120],
    "ma_window": [20, 60, 120],
    "rebalance": ["W", "M"],
    "lam": [0.0, 0.25, 0.5, 1.0],
}

# 网格选参时看前多少组、邻域半径取多大
GRID_TOP_K: int = 10
GRID_NEIGHBOR_RADIUS: int = 1
# "邻域平均夏普"这个指标是为了避免选到孤立的尖峰解：把一组参数周围
# ±GRID_NEIGHBOR_RADIUS 的所有组合的夏普取平均，如果某组自己很高但邻居
# 很差，说明它只是运气，不是稳健的平台区。

# ======================================================== 其他 ====
# 输出图表的分辨率，答辩投影时别糊
FIGURE_DPI: int = 150
# 数据预热：最长窗口是 ma_window，回测开始时前这么久策略处于空仓，
# 净值恒为 1.0。指标表会同时给出"全区间"和"剔除预热期"两列。
