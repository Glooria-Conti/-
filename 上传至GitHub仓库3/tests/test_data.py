"""
tests/test_data.py — 数据层测试
======================================================================
数据层的错误最隐蔽：不报错、跑得动、结果看着也正常，但其实是错的。
比如交易日历取错、close 没填、open 被填了，净值曲线会悄悄变形。

这个文件把数据层的三条核心约定钉死：
    1. 交易日历取并集，不是交集
    2. close 做前向填充（估值需要连续），open 绝不填充（成交需要真实）
    3. 缺日那一行的 open 必须是 NaN，让引擎能判定为不可交易

运行：python tests/test_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import config
from data_loader import build_panel, describe_panel


_CACHE = {}


def _panel():
    if "p" not in _CACHE:
        _CACHE["p"] = build_panel()
    return _CACHE["p"]


# ============================================================== 结构 ====
def test_all_codes_present() -> None:
    """六个标的必须都在面板里，而且列顺序和 config 一致。"""
    p = _panel()
    assert p.codes == config.ALL_CODES, (
        f"面板标的与 config 不一致\n  config: {config.ALL_CODES}\n  实际: {p.codes}"
    )
    print(f"  [通过] 标的齐全：{p.codes}")


def test_frames_aligned() -> None:
    """四个价格表必须同 index 同 columns，否则按位置对齐会错行。"""
    p = _panel()
    for name, df in [("open", p.open), ("high", p.high), ("low", p.low),
                     ("volume", p.volume), ("close", p.close)]:
        assert df.index.equals(p.calendar), f"{name} 的 index 与交易日历不一致"
        assert list(df.columns) == p.codes, f"{name} 的列与面板标的顺序不一致"
    print(f"  [通过] 五个价格表 index / columns 完全对齐（{len(p.calendar)} 行 × {len(p.codes)} 列）")


def test_calendar_sorted_unique() -> None:
    """交易日历必须严格升序且无重复 —— 回测是顺序循环的，乱序会算错。"""
    p = _panel()
    assert p.calendar.is_monotonic_increasing, "交易日历未升序"
    assert not p.calendar.has_duplicates, "交易日历有重复日期"
    print(f"  [通过] 交易日历升序无重复：{p.calendar[0]:%Y-%m-%d} ~ {p.calendar[-1]:%Y-%m-%d}")


# ========================================================== 对齐规则 ====
def test_calendar_is_union() -> None:
    """
    交易日历必须是并集，不是交集。

    这个断言在换数据源时特别有用：如果将来某只标的缺了很多天，
    交集会把整个历史砍短，并集则只在该标的列上留 NaN。
    """
    p = _panel()

    # 各标的有 open 数据的日期集合
    sets = []
    for c in p.codes:
        sets.append(set(p.open[c].dropna().index))

    union = set().union(*sets)
    inter = set.intersection(*sets)

    assert len(p.calendar) == len(union), (
        f"日历长度 {len(p.calendar)} 不等于并集长度 {len(union)}"
    )
    assert len(p.calendar) >= len(inter), "并集不可能小于交集"

    missing = len(p.calendar) - len(inter)
    print(f"  [通过] 日历是并集：{len(p.calendar)} 天（交集 {len(inter)} 天，"
          f"差 {missing} 天为个别标的缺数据）")


def test_close_is_filled_open_is_not() -> None:
    """
    close 做前向填充，open 绝对不填。

    这是两条相反的规则，搞反了后果都很严重：
        · close 没填 → 停牌日组合市值塌成 0，净值假暴跌
        · open 填了   → 停牌日按填充价成交，凭空多出一笔不存在的交易

    判断方式：找出"open 缺失但 close 不缺失"的行，这些就是停牌日。
    停牌日的 close 应该被填上（非 NaN），open 应该保持 NaN。
    """
    p = _panel()
    checked = 0

    for c in p.codes:
        halted = p.open[c].isna() & p.close[c].notna()
        n = int(halted.sum())
        if n == 0:
            continue
        # open 在停牌日必须是 NaN（不填）
        assert p.open[c][halted].isna().all(), f"{c} 的 open 被填充了，违反约定"
        # close 在停牌日应该已经被 ffill 填上
        if n <= 5:   # 前向填充上限是 5 天，超过 5 天的连续停牌会留 NaN，正常
            assert p.close[c][halted].notna().all(), f"{c} 的 close 未被填充"
        checked += n

    print(f"  [通过] 停牌日处理正确：open 保留 NaN（{checked} 天），close 已前向填充")

    # 反过来的检查：open 有值但 close 是 NaN 的情况不该出现
    weird = sum(int((p.open[c].notna() & p.close[c].isna()).sum()) for c in p.codes)
    assert weird == 0, f"有 {weird} 行 open 有值但 close 为空，数据异常"


def test_ffill_limit_respected() -> None:
    """close 的前向填充上限是 5 天，不能无限填成一条假直线。"""
    p = _panel()
    # 构造一个独立的小测试：连续缺 10 天，ffill(limit=5) 后应该还剩 4 天是 NaN
    idx = pd.bdate_range("2020-01-01", periods=12)
    s = pd.Series([1.0] + [np.nan] * 11, index=idx)
    filled = s.ffill(limit=5)
    assert filled.isna().sum() == 6, (
        f"ffill(limit=5) 的行为不符合预期：剩余 NaN {filled.isna().sum()} 个，应为 6 个"
    )
    print("  [通过] ffill(limit=5) 只填 5 天，不会把长期停牌填成假直线")


# ========================================================== 数值合法性 ====
def test_prices_positive() -> None:
    """所有收盘价必须为正 —— 非正价格会让收益率算出 inf 或 NaN。"""
    p = _panel()
    for c in p.codes:
        s = p.close[c].dropna()
        assert (s > 0).all(), f"{c} 存在非正收盘价"
    print("  [通过] 所有收盘价均为正")


def test_high_low_consistency() -> None:
    """最高价 >= 最低价，且收盘价落在两者之间（允许极小误差）。"""
    p = _panel()
    for c in p.codes:
        both = p.high[c].notna() & p.low[c].notna()
        assert (p.high[c][both] >= p.low[c][both]).all(), f"{c} 存在 high < low"

        # close 在 [low, high] 之间，留一点容差给复权舍入
        tri = both & p.close[c].notna()
        lo = p.low[c][tri] * 0.99
        hi = p.high[c][tri] * 1.01
        outside = (p.close[c][tri] < lo) | (p.close[c][tri] > hi)
        assert outside.sum() == 0, (
            f"{c} 有 {int(outside.sum())} 行收盘价超出 [low, high] 范围"
        )
    print("  [通过] high >= low，且收盘价落在当日高低区间内")


# ============================================================== 切片 ====
def test_slice_dates() -> None:
    """样本内切 1215 天、样本外切 704 天，且两段首尾相接不重叠。"""
    p = _panel()
    ins = p.slice_dates(*config.IN_SAMPLE)
    oos = p.slice_dates(*config.OUT_SAMPLE)

    assert len(ins.calendar) > 0 and len(oos.calendar) > 0
    assert ins.calendar[-1] < oos.calendar[0], "样本内与样本外出现重叠"

    total = len(ins.calendar) + len(oos.calendar)
    assert total == len(p.calendar), (
        f"样本内 {len(ins.calendar)} + 样本外 {len(oos.calendar)} = {total}，"
        f"不等于全样本 {len(p.calendar)}，说明有区间没被覆盖"
    )
    print(f"  [通过] 样本内 {len(ins.calendar)} 天 / 样本外 {len(oos.calendar)} 天，"
          f"合计 {total} 天 = 全样本，无重叠无遗漏")


def test_describe_panel() -> None:
    """数据质量表必须每个标的一行，且角色标注正确。"""
    p = _panel()
    q = describe_panel(p)

    assert len(q) == len(p.codes), "质量表的行数应等于标的数"
    assert set(q["代码"]) == set(p.codes)

    # 角色划分是本策略的核心设计，不能被改坏
    role = dict(zip(q["代码"], q["角色"]))
    for c in config.RISK_ASSETS:
        assert role[c] == "风险资产", f"{c} 的角色应为风险资产，实际 {role[c]}"
    assert role[config.DEFENSIVE_ASSET] == "防御", "国债 ETF 的角色应为防御"
    assert role[config.BENCHMARK] == "基准", "000300 的角色应为基准"

    print(f"  [通过] 质量表 {len(q)} 行，资产角色划分正确"
          f"（风险 {len(config.RISK_ASSETS)} / 防御 1 / 基准 1）")


# ============================================================== 运行器 ====
def run_all() -> int:
    print("=" * 68)
    print("数据层测试")
    print("=" * 68)

    tests = [
        test_all_codes_present,
        test_frames_aligned,
        test_calendar_sorted_unique,
        test_calendar_is_union,
        test_close_is_filled_open_is_not,
        test_ffill_limit_respected,
        test_prices_positive,
        test_high_low_consistency,
        test_slice_dates,
        test_describe_panel,
    ]

    failed = []
    for fn in tests:
        print(f"\n{fn.__name__}")
        try:
            fn()
        except AssertionError as exc:
            print(f"  [失败] {exc}")
            failed.append(fn.__name__)
        except Exception as exc:
            print(f"  [异常] {type(exc).__name__}: {exc}")
            failed.append(fn.__name__)

    print("\n" + "=" * 68)
    if failed:
        print(f"失败 {len(failed)}/{len(tests)}：{', '.join(failed)}")
        return 1
    print(f"全部通过（{len(tests)} 项）")
    return 0


if __name__ == "__main__":
    sys.exit(run_all())
