"""
presets.py — 三套参数预设
======================================================================
这个文件只有一个作用：把"我们在答辩时要对比的几套参数"变成有名字的常量。

为什么单独拎一个文件出来
--------------------------------------------------------------
对比图要画三套、报告素材要跑三套、Streamlit 上要能切三套。如果每处
各写一遍参数，早晚会有一处写错，三处的数字就对不上了。所以统一在这里
定义一次，别处 import 就好。

三套预设的关系，正好对应答辩时"参数是怎么定的"这条叙事线：

    docs     设计文档最初写的方案：20/60 动量 + MA20 + 周频
             样本内年化 2.46%、夏普 0.029、最大回撤 −31.70%
             → 被网格搜索否掉了，但是"原假设"，要保留在对比里

    default  样本内网格搜索的单点最优，也是 config.DEFAULT_PARAMS
             样本内年化 13.67%、夏普 0.677、最大回撤 −20.30%
             → 正式交付用的就是这一套

    robust   低频稳健解：40/120 动量 + MA20 + 月频
             样本内年化 9.66%、夏普 0.535、最大回撤 −14.68%
             → 收益低一点，但换手只有 5.18x，用来回答
               "策略是不是靠高频调仓赚的"这个质疑

上面每个数字都能在 output/tables/grid_in_sample.csv 里按参数找到原行，
不是手填的。跑 python run_report.py 会重新算一遍并写进 preset_compare.csv。
"""

from __future__ import annotations

from typing import Dict, Tuple

from config import StrategyParams


# ========================================================== 三套预设 ====
# 值是一个二元组：(给图例和表格用的中文标签, 参数对象)。
# 标签写得长一点是因为它会直接出现在图表图例里，答辩时观众要能一眼看懂。
PRESETS: Dict[str, Tuple[str, StrategyParams]] = {
    # 设计文档原方案。保留它不是为了好看，是为了让"原假设被数据否定"这件事有据可查。
    "docs": (
        "原设计方案 20/60 + MA20 周频",
        StrategyParams(
            ret_short=20,
            ret_long=60,
            ma_window=20,
            top_n=2,
            lam=0.0,
            rebalance="W",
        ),
    ),
    # 网格单点最优，与 config.DEFAULT_PARAMS 完全一致（tests/test_presets.py 会校验这一点）。
    "default": (
        "网格最优 20/40 + MA120 周频",
        StrategyParams(
            ret_short=20,
            ret_long=40,
            ma_window=120,
            top_n=2,
            lam=0.0,
            rebalance="W",
        ),
    ),
    # 低频稳健解。月频 + 长动量窗口，换手最低，用来证明收益不是靠频繁交易堆出来的。
    "robust": (
        "低频稳健 40/120 + MA20 月频",
        StrategyParams(
            ret_short=40,
            ret_long=120,
            ma_window=20,
            top_n=2,
            lam=0.0,
            rebalance="M",
        ),
    ),
}

# 默认用哪一套。写在这里，Streamlit 和对比脚本都读它，改一处就全改。
DEFAULT_PRESET: str = "default"

# 画图时的线条样式与颜色。放这里而不是 plot.py，是因为"哪套预设配哪个颜色"
# 属于预设的属性，不属于画图的技术细节。
# 颜色说明：docs 用浅红虚线，表示"被否定的方案"；default 用主红实线，是主角；
# robust 用蓝色点划线，与红色系区分开。都避开绿色 —— 绿色在 A 股语境里是"跌"。
PRESET_LINESTYLE: Dict[str, Dict[str, str]] = {
    "docs":    {"color": "#E8A0A0", "linestyle": "--", "linewidth": 1.8},
    "default": {"color": "#C0392B", "linestyle": "-",  "linewidth": 2.4},
    "robust":  {"color": "#2E86C1", "linestyle": "-.", "linewidth": 1.8},
}


# ============================================================ 指纹 ====
def fingerprint(params: StrategyParams) -> str:
    """
    把一套参数压成一个短字符串，例如 "20-40-ma120-W-lam0"。

    用途：写进 metrics.json，出问题时能一眼核对"网页上的数字和 CSV 里的
    数字是不是同一套参数跑出来的"。参数一改，指纹就变，对不上就是跑了两次。
    """
    return (
        f"{params.ret_short}-{params.ret_long}"
        f"-ma{params.ma_window}"
        f"-{params.rebalance.upper()}"
        f"-lam{params.lam:g}"
    )


def label_of(name: str) -> str:
    """取某套预设的中文标签，名字写错时给个明确的报错而不是 KeyError 堆栈。"""
    if name not in PRESETS:
        raise KeyError(f"没有叫 {name!r} 的预设，可选：{list(PRESETS)}")
    return PRESETS[name][0]


def params_of(name: str) -> StrategyParams:
    """取某套预设的参数对象。"""
    if name not in PRESETS:
        raise KeyError(f"没有叫 {name!r} 的预设，可选：{list(PRESETS)}")
    return PRESETS[name][1]


# ============================================================ 自检 ====
if __name__ == "__main__":
    # 直接 python presets.py 跑一下，确认三套预设都合法（StrategyParams 在
    # 构造时会校验 ret_short < ret_long 之类的约束，这里能提前暴露写错）。
    for _name, (_label, _p) in PRESETS.items():
        print(f"{_name:8s} {_label:28s} {fingerprint(_p)}")
    print(f"\n默认预设：{DEFAULT_PRESET} → {label_of(DEFAULT_PRESET)}")
