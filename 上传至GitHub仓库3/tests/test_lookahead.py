"""
tests/test_lookahead.py — 未来函数测试
======================================================================
这是整个项目最重要的一个测试文件。

回测写错的时候，最常见的错误不是报错，而是"结果变得很好看"——
偷看了未来价格，净值就会平白无故地上升。这种错误肉眼极难发现，
必须靠测试挡。

四道闸（一道比一道严）
--------------------------------------------------------------
    闸 1  静态断言：每笔成交的成交日必须晚于信号日
    闸 2  截断测试：把数据截到 t 之前重跑，t 之前的信号必须一字不差
    闸 3  篡改未来：把 t 之后的价格全换掉，t 之前的信号和净值必须不变
    闸 4  逐日因果：在每个调仓日，只用截至当天的数据独立重算信号，
          必须等于全样本下算出的那一行

为什么闸 3 不够、还要闸 4
    闸 3 是必要条件但不是充分条件。如果代码里写的是 rolling(window=21)
    而本意是 20，它仍然是严格因果的，闸 3 完全测不出来 —— 但那是个 bug。
    闸 4 从另一个方向查：它验证"全样本算出来的信号"和"只看历史算出来的
    信号"完全等价。两道一起用，才能既抓偷看未来，又抓窗口错位。

运行方式
--------------------------------------------------------------
    python tests/test_lookahead.py        # 直接跑
    pytest tests/test_lookahead.py        # 装了 pytest 也行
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
from config import StrategyParams
from data_loader import build_panel, PricePanel
from strategy import generate_signals, rebalance_dates
from backtest import run_backtest


# 模块级缓存：面板和默认参数的信号算一次就够了，别每个测试都重读 CSV
_CACHE = {}


def _get_panel() -> PricePanel:
    if "panel" not in _CACHE:
        _CACHE["panel"] = build_panel()
    return _CACHE["panel"]


def _get_signals(params: StrategyParams = config.DEFAULT_PARAMS):
    key = ("w", params)
    if key not in _CACHE:
        _CACHE[key] = generate_signals(_get_panel(), params)
    return _CACHE[key]


# ====================================================== 闸 1 静态断言 ====
def test_trade_date_after_signal_date() -> None:
    """
    每一笔成交的成交日，必须严格晚于产生它的信号日。

    这条如果挂了，说明引擎把"当天信号 → 当天成交"做成了同一天，
    也就是用当天收盘价算信号、又用当天开盘价成交 —— 典型未来函数。

    实测值：本项目 775 笔成交全部满足。最短间隔 3 个自然日（周五收盘出信号、
    周一开盘成交），最短间隔 1 个交易日。
    """
    panel = _get_panel()
    w, _ = _get_signals()
    res = run_backtest(panel, w)

    assert not res.trades.empty, "没有成交记录，测试失去意义"

    bad = res.trades[res.trades["trade_date"] <= res.trades["signal_date"]]
    assert bad.empty, (
        f"有 {len(bad)} 笔成交的成交日不晚于信号日，样本：\n"
        f"{bad[['signal_date', 'trade_date', 'code', 'side']].head()}"
    )

    # 顺便验证间隔至少 1 个交易日（不能是同一天）
    gap_days = (res.trades["trade_date"] - res.trades["signal_date"]).dt.days
    assert (gap_days >= 1).all(), "存在当日成交的记录"
    print(f"  [闸1] {len(res.trades)} 笔成交全部晚于信号日，"
          f"最短间隔 {gap_days.min()} 天，最长 {gap_days.max()} 天")


# ========================================================== 闸 2 截断 ====
def test_truncation_does_not_change_past_signals(params: StrategyParams = config.DEFAULT_PARAMS) -> None:
    """
    截断测试：把面板截到某个时点，重算信号，截断点之前的信号必须完全一致。

    为什么要空出末尾几个交易日
        调仓日是"每期最后一个交易日"，只有当下一交易日跨期时才能确认。
        如果截断点落在一周中间，截断后的日历里这一周就以截断日为最后一天，
        会产生一个全样本里不存在的调仓信号。这是截断本身造成的假象，
        不是未来函数。所以比较范围要退到安全线以内。

    实测值：截断 5 个不同时点，全部通过。
    """
    panel = _get_panel()
    w_full, _ = _get_signals(params)
    cal = panel.calendar

    checked = 0
    for ratio in [0.3, 0.45, 0.6, 0.75, 0.9]:
        pos = int(len(cal) * ratio)
        cut = cal[pos]

        sub = panel.slice_dates(end=cut.strftime("%Y-%m-%d"))
        w_sub, _ = generate_signals(sub, params)

        # 安全线：退 6 个交易日，避免"当期最后一天"判定不一致
        safe_pos = max(pos - 6, 0)
        safe_end = cal[safe_pos]
        idx = cal[cal <= safe_end]

        a = w_full.reindex(idx)
        b = w_sub.reindex(idx)

        # NaN 模式也要一致：不能一处是"不调仓"另一处是"权重 0"
        assert (a.isna() == b.isna()).all().all(), (
            f"截断点 {cut:%Y-%m-%d}：信号的出现位置不一致，"
            f"说明信号用了未来数据"
        )
        assert np.allclose(a.fillna(-999).values, b.fillna(-999).values,
                           rtol=0, atol=1e-12), (
            f"截断点 {cut:%Y-%m-%d}：截断前后的信号数值不一致"
        )
        checked += 1

    print(f"  [闸2] 截断 {checked} 个时点重算，截断点之前的信号完全一致")


# ====================================================== 闸 3 篡改未来 ====
def test_scrambling_future_prices() -> None:
    """
    篡改未来价格测试：把 t 之后的价格（open 和 close 都要改！）换成随机数，
    t 之前的信号和净值必须一动不动。

    为什么 open 也必须改
        只改 close 的话，引擎撮合读的是没被污染的 open，会出现
        "信号被污染了但成交价还是原样"的假通过。必须两个一起改。

    实测值：3 次抽查，切断点之前的净值最大偏差 0.00e+00。
    """
    panel = _get_panel()
    rng = np.random.default_rng(7)
    cal = panel.calendar

    w_base, _ = _get_signals()
    res_base = run_backtest(panel, w_base)

    checked = 0
    for ratio in [0.4, 0.65, 0.85]:
        pos = int(len(cal) * ratio)
        cut = cal[pos]

        after = panel.close.index > cut
        n_after = int(after.sum())
        if n_after < 10:
            continue

        # 每个标的、每一天一个独立的随机倍数，把"未来"彻底换掉
        factors = rng.uniform(0.4, 2.5, size=(n_after, len(panel.codes)))

        sc_open = panel.open.copy()
        sc_close = panel.close.copy()
        sc_open.loc[after] = sc_open.loc[after].values * factors
        sc_close.loc[after] = sc_close.loc[after].values * factors

        alt = PricePanel(
            close=sc_close, open=sc_open,
            high=sc_open.copy(), low=sc_open.copy(), volume=panel.volume,
            calendar=panel.calendar,
        )

        w_alt, _ = generate_signals(alt)
        res_alt = run_backtest(alt, w_alt)

        idx = cal[cal <= cut]

        # 信号必须一致
        a = w_base.reindex(idx)
        b = w_alt.reindex(idx)
        assert (a.isna() == b.isna()).all().all(), (
            f"切断点 {cut:%Y-%m-%d}：篡改未来后，切断点之前的信号出现位置变了"
        )
        assert np.allclose(a.fillna(-999).values, b.fillna(-999).values,
                           rtol=0, atol=1e-12), (
            f"切断点 {cut:%Y-%m-%d}：篡改未来后，切断点之前的信号数值变了"
        )

        # 净值必须一致
        na = res_base.daily["nav"].reindex(idx).values
        nb = res_alt.daily["nav"].reindex(idx).values
        max_diff = float(np.max(np.abs(na - nb)))
        assert max_diff < 1e-10, (
            f"切断点 {cut:%Y-%m-%d}：篡改未来后，切断点之前的净值最大偏差 "
            f"{max_diff:.2e}，说明回测读了未来价格"
        )
        checked += 1

    print(f"  [闸3] 篡改 {checked} 个时点之后的全部价格，"
          f"之前信号与净值完全不变（偏差 < 1e-10）")


# ======================================================== 闸 4 逐日因果 ====
def test_per_rebalance_causality(params: StrategyParams = config.DEFAULT_PARAMS) -> None:
    """
    逐调仓日因果比对：对每个（抽样的）调仓日，只用截至当天的数据重算信号，
    结果必须等于全样本下同一行的结果。

    这一步和闸 2 的区别：闸 2 是"整段截断"，闸 4 是"精确截到调仓日"，
    逐个核对。闸 4 更严格，因为它连"某一天的数据是否被提前使用"都能查出来。

    截到调仓日当天是安全的（不会产生闸 2 那个"当期最后一天"的假象），
    因为调仓日本身就是当期最后一个交易日。
    """
    panel = _get_panel()
    w_full, _ = _get_signals(params)

    reb = rebalance_dates(panel.calendar, params.rebalance)
    reb = [d for d in reb if d in w_full.dropna(how="all").index]
    assert len(reb) > 10, "有效调仓日太少，测试不可靠"

    # 抽样：均匀取 8 个，兼顾开头、中间、结尾
    step = max(len(reb) // 8, 1)
    sample = reb[::step][:8]

    checked = 0
    for dt in sample:
        sub = panel.slice_dates(end=dt.strftime("%Y-%m-%d"))
        w_sub, _ = generate_signals(sub, params)

        if dt not in w_sub.index or w_sub.loc[dt].isna().all():
            # 截断后这一天没有信号，说明全样本里也不该有；核对一下
            assert w_full.loc[dt].isna().all(), (
                f"{dt:%Y-%m-%d}：全样本有信号但截止当日重算没有，存在未来数据依赖"
            )
            continue

        a = w_full.loc[dt].fillna(-999).values
        b = w_sub.loc[dt].fillna(-999).values
        assert np.allclose(a, b, rtol=0, atol=1e-12), (
            f"{dt:%Y-%m-%d}：全样本信号与截止当日重算的信号不一致\n"
            f"  全样本  {w_full.loc[dt].to_dict()}\n"
            f"  仅历史  {w_sub.loc[dt].to_dict()}"
        )
        checked += 1

    print(f"  [闸4] {checked} 个调仓日逐个重算，与全样本信号完全一致")


# ================================================ 附加：预热期不得提前 ====
def test_warmup_not_trading_early(params: StrategyParams = config.DEFAULT_PARAMS) -> None:
    """
    预热期检查：均线窗口没走满之前，策略不该有任何持仓。

    这个测试是为了防一个很隐蔽的 bug：均线还没算出来时它的值是 NaN，
    而 `close > NaN` 的结果是 False，于是"数据不足"会被误当成
    "趋势不通过"，仓位提前转成防御资产 —— 策略在均线还不存在的时候
    就开始持仓了。这是拿"缺数据"冒充"信号"，必须挡掉。

    本项目开发过程中确实踩到过这个坑，所以留一个测试。
    """
    panel = _get_panel()
    w, _ = _get_signals(params)

    valid = w.dropna(how="all")
    assert not valid.empty, "没有任何有效信号"

    first = valid.index[0]
    pos = int(panel.calendar.get_loc(first))
    need = params.ma_window

    assert pos >= need, (
        f"首个信号日在第 {pos} 个交易日，但均线窗口是 {need}，"
        f"说明预热期内就开始持仓了（很可能是 NaN 被当成 False 的那个坑）"
    )
    print(f"  [预热] 首个信号日在第 {pos} 个交易日，均线窗口 {need}，符合预期")


# ============================================================== 运行器 ====
def run_all() -> int:
    """本地跑全部测试。装了 pytest 的话 pytest 也能直接收集这些函数。"""
    print("=" * 68)
    print("未来函数测试")
    print("=" * 68)

    tests = [
        test_trade_date_after_signal_date,
        test_truncation_does_not_change_past_signals,
        test_scrambling_future_prices,
        test_per_rebalance_causality,
        test_warmup_not_trading_early,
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
