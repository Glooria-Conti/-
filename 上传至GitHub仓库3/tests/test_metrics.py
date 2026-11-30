"""
tests/test_metrics.py — 指标与撮合记账测试
======================================================================
分两类：

    一类是"指标公式对不对"。做法是构造一条已知答案的净值序列，
    手算出正确答案再和函数返回值比。比如单调上涨的序列最大回撤必须为 0，
    先跌 50% 再涨回去的序列最大回撤必须是 -50% 且修复日要算对。

    另一类是"账记对没有"。做法是造一个只有两三天的迷你行情，
    手工算出应该有多少股、剩多少现金、净值是多少，再和引擎比。
    这类测试最有价值 —— 它能抓住"佣金算错""滑点方向搞反"这种
    在大样本回测里完全看不出来的错误。

运行：python tests/test_metrics.py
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
from data_loader import PricePanel
from backtest import BacktestEngine
from metrics import (
    annualized_return, annualized_vol, max_drawdown, max_drawdown_detail,
    sharpe_ratio, calmar_ratio, win_rate, annualized_turnover,
    compute_metrics, compare_table, to_frame, fmt,
)


# ==================================================== 一、指标公式校验 ====
def test_annualized_return_known_value() -> None:
    """
    年化收益：构造每天恰好涨 0.1% 的 100 天净值，手算年化。

        (1.001^99)^(252/99) - 1

    注意这里是几何年化，不是"0.1% × 252 = 25.2%"。
    如果实现写成了算术平均，算出来会明显偏大。
    """
    n = 100
    idx = pd.bdate_range("2020-01-01", periods=n)
    nav = pd.Series(1.001 ** np.arange(n), index=idx)

    expected = (1.001 ** (n - 1)) ** (252 / (n - 1)) - 1
    got = annualized_return(nav)

    assert abs(got - expected) < 1e-9, f"年化收益算错：期望 {expected:.6f}，得到 {got:.6f}"
    # 顺便确认它不等于算术年化，防止有人把它改成 mean*252
    assert abs(got - 0.001 * 252) > 1e-4, "年化似乎在用算术平均，应该用几何年化"
    print(f"  [通过] 几何年化：{got:.4%}（算术年化会是 25.20%，两者必须不同）")


def test_annualized_vol_known_value() -> None:
    """
    年化波动：构造日收益率恒为 ±1% 交替的序列，日标准差可手算。

        收益率序列 [+1%, -1%, +1%, -1% ...]，样本标准差 = 2% / √n 左右
        这里用简单的 [0.01, -0.01] 重复，std(ddof=1) ≈ 0.01，
        年化 = 0.01 × √252 ≈ 15.87%
    """
    rets = np.array([0.01, -0.01] * 50)
    # 注意要有 101 个净值点才对应 100 个收益率，所以开头补一个初始值 100
    nav = pd.Series(
        np.concatenate([[100.0], 100.0 * np.cumprod(1 + rets)]),
        index=pd.bdate_range("2020-01-01", periods=len(rets) + 1),
    )
    got = annualized_vol(nav)
    expected = float(np.std(rets, ddof=1) * np.sqrt(252))

    assert abs(got - expected) < 1e-6, f"年化波动算错：期望 {expected:.6f}，得到 {got:.6f}"
    print(f"  [通过] 年化波动：{got:.4%}（手算 {expected:.4%}）")


def test_max_drawdown_and_dates() -> None:
    """
    最大回撤必须给出完整区间：从哪天开始跌、哪天见底、哪天修复。

    构造：1.0 → 0.8 → 0.5 → 0.7 → 0.9 → 1.0 → 1.1
    最大回撤在第三个数（0.5/1.0 - 1 = -50%）：
        起跌日 = 第 1 天（1.0 是前高）
        谷底日 = 第 3 天（0.5）
        修复日 = 第 6 天（1.0 重新站上前高）
    """
    idx = pd.bdate_range("2020-01-01", periods=7)
    nav = pd.Series([1.0, 0.8, 0.5, 0.7, 0.9, 1.0, 1.1], index=idx)

    assert abs(max_drawdown(nav) + 0.5) < 1e-12, "最大回撤应为 -50%"

    info = max_drawdown_detail(nav)
    assert info["trough_date"] == idx[2], f"谷底日期错：{info['trough_date']} 应为 {idx[2]}"
    assert info["peak_date"] == idx[0], f"起跌日期错：{info['peak_date']} 应为 {idx[0]}"
    assert info["recover_date"] == idx[5], f"修复日期错：{info['recover_date']} 应为 {idx[5]}"
    assert info["recover_days"] == 3, f"修复天数错：{info['recover_days']} 应为 3"

    print(f"  [通过] 回撤 {info['mdd']:.2%}，谷底 {info['trough_date']:%m-%d}，"
          f"修复 {info['recover_date']:%m-%d}（{info['recover_days']} 天）")


def test_unrecovered_drawdown() -> None:
    """
    还没修复的回撤，修复日应该是 None，而不是拿最后一天凑数。

    这是"诚实"的细节：报告里如果说"回撤已修复"但实际没修复，
    被追问会很难看。所以数据结构上就要能表达"没有修复"。
    """
    idx = pd.bdate_range("2020-01-01", periods=4)
    nav = pd.Series([1.0, 0.6, 0.7, 0.75], index=idx)

    info = max_drawdown_detail(nav)
    assert info["mdd"] < -0.2
    assert info["recover_date"] is None, "尚未修复却给出了修复日期"
    print(f"  [通过] 未修复的回撤正确返回 None（当前回撤 {info['mdd']:.2%}）")


def test_sharpe_and_calmar() -> None:
    """
    夏普和卡玛的基本性质。

    注意不能用"每天涨完全相同的幅度"来构造序列 —— 那样日收益率恒定，
    标准差为 0，夏普按定义就是分母为零，返回值本来就该是 NaN。
    这里用 [+0.1%, +0.2%] 交替：每天都涨（所以没有回撤），但幅度不同
    （所以波动不为零）。这样才能同时验证两件事：
        夏普是有限正数；无回撤时卡玛返回 NaN 而不是抛异常。
    """
    rets = np.tile([0.001, 0.002], 25)
    idx = pd.bdate_range("2020-01-01", periods=len(rets) + 1)
    nav = pd.Series(np.concatenate([[1.0], np.cumprod(1 + rets)]), index=idx)

    # 每天都涨 -> 没有回撤 -> 卡玛分母为 0 -> 应返回 NaN 而不是抛异常
    c = calmar_ratio(nav)
    assert not np.isfinite(c), f"无回撤时卡玛应为 NaN，得到 {c}"

    s = sharpe_ratio(nav)
    assert np.isfinite(s) and s > 0, f"收益全为正时夏普应为正有限值，得到 {s}"
    print(f"  [通过] 夏普 {s:.2f}；无回撤时卡玛返回 NaN（不抛异常）")

    # 反过来验一下：收益恒定时波动为 0，夏普也应该是 NaN
    flat = pd.Series(1.001 ** np.arange(50), index=pd.bdate_range("2020-01-01", periods=50))
    assert not np.isfinite(sharpe_ratio(flat)), "零波动时夏普应为 NaN"


def test_win_rate() -> None:
    """胜率：构造 3 涨 1 跌，日胜率应为 75%。"""
    idx = pd.bdate_range("2020-01-01", periods=5)
    nav = pd.Series([1.0, 1.01, 0.99, 1.00, 1.02], index=idx)
    r = nav.pct_change().dropna()   # [+1%, -1.98%, +1.01%, +2%]
    expected = float((r > 0).mean())
    got = win_rate(nav, "D")
    assert abs(got - expected) < 1e-12, f"日胜率错：{got} 应为 {expected}"
    print(f"  [通过] 日胜率 {got:.1%}")


# ==================================================== 二、撮合记账校验 ====
def _tiny_panel(prices: list, codes: list) -> PricePanel:
    """
    造一个迷你面板。prices 是每行 [open, close] 的列表。

    只用来做手算验证，所以 high/low 直接复制 open，volume 给个正数。
    """
    idx = pd.bdate_range("2020-01-01", periods=len(prices))
    open_ = pd.DataFrame({c: [p[0] for p in prices] for c in codes}, index=idx)
    close = pd.DataFrame({c: [p[1] for p in prices] for c in codes}, index=idx)
    vol = pd.DataFrame(10000.0, index=idx, columns=codes)
    return PricePanel(close=close, open=open_,
                      high=open_.copy(), low=open_.copy(),
                      volume=vol, calendar=idx)


def test_hand_computed_backtest_no_cost() -> None:
    """
    手算验证：零成本下，全仓买入后净值应精确等于价格涨幅。

    行情：
        D1  开 10  收 10
        D2  开 10  收 20      <- 在 D2 开盘买
        D3  开 20  收 20

    信号：D1 收盘给出"100% 持有 A"，D2 开盘执行。
        初始资金 10 万，买入价 10 元 -> 10000 股（整手），现金归零
        D2 收盘 20 元 -> 市值 20 万，净值 2.0
        D3 收盘 20 元 -> 净值仍是 2.0

    这个测试能抓住"成交价用错了"（比如误用收盘价成交，D2 就会变成 1.0）
    和"份额算错了"。
    """
    panel = _tiny_panel([[10, 10], [10, 20], [20, 20]], ["510300"])
    w = pd.DataFrame(np.nan, index=panel.calendar, columns=["510300"])
    w.loc[panel.calendar[0]] = [1.0]     # D1 收盘挂单，D2 开盘执行

    eng = BacktestEngine(panel, initial_capital=100_000,
                         commission_rate=0.0, commission_min=0.0,
                         slippage_rate=0.0, benchmark=None)
    res = eng.run(w)

    nav = res.daily["nav"]
    assert abs(nav.iloc[0] - 1.0) < 1e-12, "D1 还没建仓，净值应为 1.0"
    assert abs(nav.iloc[1] - 2.0) < 1e-12, f"D2 净值应为 2.0，得到 {nav.iloc[1]:.6f}"
    assert abs(nav.iloc[2] - 2.0) < 1e-12, f"D3 净值应为 2.0，得到 {nav.iloc[2]:.6f}"

    assert abs(res.daily["cash"].iloc[-1]) < 1e-6, "满仓后现金应为 0"
    print(f"  [通过] 手算验证：净值 {nav.iloc[1]:.4f} / {nav.iloc[2]:.4f}，现金归零")


def test_commission_and_slippage_reduce_nav() -> None:
    """
    加了成本之后净值必须下降，而且滑点方向不能反。

    买入价应该被抬高（open × (1+s)），卖出价应该被压低。
    如果滑点方向搞反了，买入变便宜，净值会不降反升 —— 这是个
    很难在大样本里发现的错误，所以要专门测。
    """
    panel = _tiny_panel([[10, 10], [10, 20], [20, 20]], ["510300"])
    w = pd.DataFrame(np.nan, index=panel.calendar, columns=["510300"])
    w.loc[panel.calendar[0]] = [1.0]

    eng = BacktestEngine(panel, initial_capital=100_000)
    res = eng.run(w)

    t = res.trades
    assert len(t) == 1, f"应该只有 1 笔买入，实际 {len(t)} 笔"
    buy = t.iloc[0]

    assert buy["side"] == "BUY"
    # 成交价必须高于开盘价（滑点把买入价抬高了）
    assert buy["price"] > buy["ref_price"], (
        f"买入成交价 {buy['price']:.4f} 未高于开盘价 {buy['ref_price']:.4f}，滑点方向反了"
    )
    # 佣金至少 5 元
    assert buy["commission"] >= config.COMMISSION_MIN - 1e-9

    nav = res.daily["nav"]
    assert nav.iloc[-1] < 2.0, f"有成本时净值应低于零成本的 2.0，得到 {nav.iloc[-1]:.6f}"
    print(f"  [通过] 成本生效：买入价 {buy['price']:.4f} > 开盘 {buy['ref_price']:.4f}，"
          f"佣金 {buy['commission']:.2f} 元，净值 {nav.iloc[-1]:.4f} < 2.0")


def test_sell_price_direction() -> None:
    """卖出时滑点要把成交价压低，方向不能反。构造先买后卖两段。"""
    panel = _tiny_panel([[10, 10], [10, 10], [10, 10], [10, 10]], ["510300"])
    w = pd.DataFrame(np.nan, index=panel.calendar, columns=["510300"])
    w.loc[panel.calendar[0]] = [1.0]    # 建仓
    w.loc[panel.calendar[2]] = [0.0]    # 清仓

    eng = BacktestEngine(panel, initial_capital=100_000)
    res = eng.run(w)

    sells = res.trades[res.trades["side"] == "SELL"]
    assert len(sells) == 1, f"应该有 1 笔卖出，实际 {len(sells)} 笔"
    s = sells.iloc[0]
    assert s["price"] < s["ref_price"], (
        f"卖出价 {s['price']:.4f} 未低于开盘价 {s['ref_price']:.4f}，滑点方向反了"
    )
    print(f"  [通过] 卖出价 {s['price']:.4f} < 开盘 {s['ref_price']:.4f}，滑点方向正确")


def test_accounting_identity() -> None:
    """
    记账恒等式：每日 equity = 现金 + Σ(持仓权重 × equity)。

    这条如果不成立，说明持仓估值和总市值用了两个不同的价格，
    后面的所有指标都不可信。
    """
    panel = _tiny_panel([[10, 10.5], [10.2, 11], [11, 10.8], [10.8, 11.5]], ["510300"])
    w = pd.DataFrame(np.nan, index=panel.calendar, columns=["510300"])
    w.loc[panel.calendar[0]] = [0.5]     # 半仓，留一半现金

    eng = BacktestEngine(panel, initial_capital=100_000, benchmark=None)
    res = eng.run(w)

    d = res.daily
    recon = d["cash"] + res.weights.mul(d["equity"], axis=0).sum(axis=1)
    gap = float((recon - d["equity"]).abs().max())
    assert gap < 1e-8, f"记账恒等式偏差 {gap:.2e}，过大"
    print(f"  [通过] 记账恒等式成立（最大偏差 {gap:.2e}）")


def test_cash_never_negative() -> None:
    """现金在任何时候都不能为负 —— 那是透支，撮合逻辑就错了。"""
    panel = _tiny_panel([[10, 10], [10, 12], [12, 9]], ["510300"])
    w = pd.DataFrame(np.nan, index=panel.calendar, columns=["510300"])
    w.loc[panel.calendar[0]] = [1.0]

    res = BacktestEngine(panel, initial_capital=100_000, benchmark=None).run(w)
    assert (res.daily["cash"] >= -1e-6).all(), "出现负现金"
    print(f"  [通过] 现金最小值 {res.daily['cash'].min():.4f}，未透支")


# ==================================================== 三、口径与表格 ====
def test_turnover_one_side_is_half_two_side() -> None:
    """
    单边换手必须是双边的一半。这是报告里最容易搞混的口径。

    周期内：卖 1 万 + 买 1 万 = 双边 2 万，单边 1 万。
    如果两个数相等，说明有一处算错了。
    """
    idx = pd.bdate_range("2020-01-01", periods=5)
    daily = pd.DataFrame({"equity": 1_000_000.0}, index=idx)
    trades = pd.DataFrame({
        "trade_date": [idx[1], idx[1]],
        "amount": [10_000.0, 10_000.0],
        "commission": [5.0, 5.0],
        "slippage_cost": [1.0, 1.0],
    })

    two, one = annualized_turnover(daily, trades)
    assert abs(two - one * 2) < 1e-12, "单边换手应为双边的一半"
    print(f"  [通过] 换手口径：双边 {two:.4f}x，单边 {one:.4f}x（正好一半）")


def test_fmt_and_compare_table() -> None:
    """格式化与对比表的结构检查。NaN 必须显示成「-」而不是 nan。"""
    assert fmt("年化收益率", 0.1311) == "13.11%"
    assert fmt("夏普比率", 0.63) == "0.63"
    assert fmt("年化单边换手", 10.02) == "10.02x"
    assert fmt("年化收益率", np.nan) == "-"
    assert fmt("夏普比率", None) == "-"

    s = {"累计收益率": 1.554, "年化收益率": 0.1311, "夏普比率": 0.63,
         "最大回撤": -0.2249, "年化波动率": 0.1776, "卡玛比率": 0.58,
         "月胜率": 0.5368, "年化单边换手": 10.02, "Beta": 0.58,
         "Alpha（年化）": 0.1118}
    b = {"累计收益率": 0.1075, "年化收益率": 0.0135, "夏普比率": -0.03,
         "最大回撤": -0.456, "年化波动率": 0.1948, "卡玛比率": 0.03,
         "月胜率": 0.4947, "年化单边换手": 0.0}

    ct = compare_table(s, b, "策略", "沪深300指数")
    assert list(ct.columns) == ["指标", "策略", "沪深300指数", "超额"], \
        f"对比表列名不对：{list(ct.columns)}"
    assert len(ct) >= 8, "对比表行数太少"

    frame = to_frame(s, "全样本")
    assert not frame["指标"].str.startswith("_").any(), "内部字段不该出现在表里"

    print(f"  [通过] 格式化与对比表：{len(ct)} 行 × {len(ct.columns)} 列")


def test_metrics_keys_complete() -> None:
    """compute_metrics 必须给出作业要求的那四个必报指标，一个都不能少。"""
    idx = pd.bdate_range("2020-01-01", periods=300)
    nav = pd.Series(np.cumprod(1 + np.tile([0.001, -0.0005], 150)), index=idx)
    bench = pd.Series(np.cumprod(1 + np.tile([0.0005, -0.0008], 150)), index=idx)
    daily = pd.DataFrame({"nav": nav, "bench_nav": bench,
                          "equity": nav * 1e6, "cash": 0.0})

    m = compute_metrics(daily, None)

    required = ["累计收益率", "年化收益率", "最大回撤", "夏普比率"]
    for k in required:
        assert k in m, f"缺少必报指标：{k}"
        assert np.isfinite(m[k]), f"{k} 不是有限值：{m[k]}"

    # 超额相关也要有
    for k in ["超额收益（年化）", "信息比率", "Beta", "Alpha（年化）"]:
        assert k in m, f"缺少指标：{k}"

    print(f"  [通过] 必报指标齐全：" + "、".join(required))


# ============================================================== 运行器 ====
def run_all() -> int:
    print("=" * 68)
    print("指标与撮合记账测试")
    print("=" * 68)

    tests = [
        test_annualized_return_known_value,
        test_annualized_vol_known_value,
        test_max_drawdown_and_dates,
        test_unrecovered_drawdown,
        test_sharpe_and_calmar,
        test_win_rate,
        test_hand_computed_backtest_no_cost,
        test_commission_and_slippage_reduce_nav,
        test_sell_price_direction,
        test_accounting_identity,
        test_cash_never_negative,
        test_turnover_one_side_is_half_two_side,
        test_fmt_and_compare_table,
        test_metrics_keys_complete,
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
