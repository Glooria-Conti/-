"""
analysis.py — 因子检验与稳健性（补充分析层）
======================================================================
职责：回答"超额到底是不是因子带来的"这个问题。

四模块（数据 / 策略 / 回测 / 输出）回答的是"这套系统赚了多少"，
这一层回答的是另外几个更难的问题：

    1. 动量因子本身有没有预测力？         → RankIC
    2. 分数高的那几只，后面真的涨得多吗？ → 分层回测
    3. 如果成交晚一天，还赚不赚？         → 信号延迟敏感性
    4. 哪些年份赚、哪些年份亏？           → 逐年收益
    5. 超额是稳定的还是靠某一段？         → 滚动 12 个月超额

这一层**不参与任何交易决策**，只做检验。所以它算的东西不影响回测结果，
删掉它，策略的收益一分都不会变 —— 这一点在 README 里也写了。

口径说明（容易和回测搞混的地方）
    因子检验用的是**收盘价到收盘价**的区间收益：从本期信号日的收盘价，
    持有到下一期信号日的收盘价。标准做法就是这样，因为 IC 要衡量的是
    "打分和未来收益的相关性"，不是"这套执行规则赚多少钱"。
    真实回测里是 T+1 开盘成交、还扣了佣金滑点，两套数不完全一样，
    不能拿分层组合的收益去和策略净值对比。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import config
from config import StrategyParams
from data_loader import PricePanel
from strategy import composite_score, rebalance_dates
from backtest import run_backtest
from metrics import (
    annualized_return,
    annualized_turnover,
    annualized_vol,
    max_drawdown,
    sharpe_ratio,
)

# 因子检验一次也不需要太多期，最后一期没有"下一期"可算，直接砍掉


# ============================================================ 因子面板 ====
def factor_frames(
    panel: PricePanel,
    params: StrategyParams,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """
    把"每期打分"和"每期之后的收益"对齐成两张同形状的表。

    Args:
        panel: 已对齐的行情面板
        params: 策略参数（决定回看窗口和调仓频率）

    Returns:
        score: index=调仓日, columns=风险资产，值是当期复合打分
        fwd:   同形状，值是"从本期收盘持有到下一期收盘"的收益
        dates: 参与检验的调仓日（去掉了最后一期）

    为什么要去掉最后一期：最后一期后面没有下一期，算不出持有收益，
    留着只会多一行 NaN。
    """
    score = composite_score(panel.close, params)
    risk = [c for c in config.RISK_ASSETS if c in score.columns]

    dates = [d for d in rebalance_dates(panel.calendar, params.rebalance) if d in score.index]
    if len(dates) < 2:
        empty = pd.DataFrame(columns=risk)
        return empty, empty, pd.DatetimeIndex([])

    # 前 n-1 期有"下一期"，最后一期丢掉
    signal_dates = pd.DatetimeIndex(dates[:-1])
    next_dates = pd.DatetimeIndex(dates[1:])

    close = panel.close[risk]
    # 用 reindex 而不是 loc：万一某个调仓日不在行情表里，会得到 NaN 而不是报错
    p0 = close.reindex(signal_dates)
    p1 = close.reindex(next_dates)
    p0.index = signal_dates
    p1.index = signal_dates          # 对齐到"信号日"，方便后面逐期相除
    fwd = p1 / p0 - 1.0

    return score.reindex(signal_dates)[risk], fwd, signal_dates


# ============================================================== IC ====
def rank_ic(score: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """
    逐期计算 RankIC（斯皮尔曼秩相关）。

    为什么用秩相关而不是皮尔逊相关：
        皮尔逊看的是"线性关系"，秩相关看的是"排序是否一致"。策略只用
        打分的前两名，用得到的信息就是排序，所以秩相关才是对口的指标。
        而且我们只有 4 只标的，皮尔逊很容易被一个极值带偏。

    每期至少要 3 只有效标的才算 IC —— 两只有效时秩相关只能是 ±1，
    全是噪声，放进去会把均值抬得不真实。

    Returns:
        index=调仓日 的 Series，值域 [-1, 1]
    """
    values: List[float] = []
    index: List[pd.Timestamp] = []

    for dt in score.index:
        s = score.loc[dt]
        f = fwd.loc[dt]
        mask = s.notna() & f.notna()
        if int(mask.sum()) < 3:
            continue
        rs = s[mask].rank()
        rf = f[mask].rank()
        # 两只标的分一模一样时秩相关无定义，corr 会给 NaN，跳过
        ic = rs.corr(rf)
        if pd.isna(ic):
            continue
        values.append(float(ic))
        index.append(dt)

    return pd.Series(values, index=pd.DatetimeIndex(index), name="RankIC")


def ic_summary(ic: pd.Series) -> Dict[str, float]:
    """
    把一条 IC 序列压成几个能写进报告的数。

    指标含义
        IC 均值     每期 IC 的平均。A 股上日频因子能到 0.02~0.05 就算有效，
                    这里用的是周频、只有 4 只标的，量级会更大也更不稳定，
                    所以还要看下面三个一起判断。
        ICIR        IC 均值 / IC 标准差。衡量"预测力稳不稳定"，
                    比单看均值可靠。
        t 值        ICIR × √期数。粗略判断是否显著异于 0，
                    绝对值大于 2 通常认为不是纯噪声。
        正 IC 比例   有多少期的 IC 为正。这个最直观：
                    如果只有 50% 上下，说明因子时灵时不灵。
    """
    ic = ic.dropna()
    n = int(len(ic))
    if n == 0:
        return {"期数": 0, "IC均值": np.nan, "IC标准差": np.nan,
                "ICIR": np.nan, "t值": np.nan, "正IC比例": np.nan,
                "累计IC": np.nan}

    mean = float(ic.mean())
    std = float(ic.std(ddof=1)) if n > 1 else np.nan
    icir = mean / std if std and np.isfinite(std) and std > 0 else np.nan
    tstat = icir * np.sqrt(n) if np.isfinite(icir) else np.nan

    return {
        "期数": n,
        "IC均值": mean,
        "IC标准差": std,
        "ICIR": icir,
        "t值": tstat,
        "正IC比例": float((ic > 0).mean()),
        "累计IC": float(ic.sum()),
    }


# ========================================================== 分层回测 ====
def layered_backtest(
    score: pd.DataFrame,
    fwd: pd.DataFrame,
    n_group: int = 2,
) -> pd.DataFrame:
    """
    每期按打分切成"高分组 / 低分组"，看两组的收益差。

    正常的多因子研究是分五层或十层，但这套系统只有 4 只风险 ETF，
    分层再多每层就只剩 1 只，等于在赌单一标的。所以只分两层：
    打分前 2 名一组、后 2 名一组。这一点写进报告，别装成十分层。

    口径
        · 组内等权，不做成本扣除 —— 这是在检验因子，不是在模拟交易
        · 每期收益率 = 组内标的的区间收益均值（收盘到收盘）
        · 多空净值 = 高分组净值 / 低分组净值，用比值而不是相减，
          这样"多空赚了 30%"和"高分组涨 30%"在同一量纲上

    Returns:
        index=调仓日，columns=["高分组收益", "低分组收益", "多空收益",
                               "高分组净值", "低分组净值", "多空净值"]
    """
    highs: List[float] = []
    lows: List[float] = []
    index: List[pd.Timestamp] = []

    for dt in score.index:
        s = score.loc[dt].dropna()
        f = fwd.loc[dt]
        if len(s) < n_group * 2:
            continue
        ranked = s.sort_values(ascending=False)
        high_codes = list(ranked.index[:n_group])
        low_codes = list(ranked.index[-n_group:])

        h = f.reindex(high_codes).dropna()
        l = f.reindex(low_codes).dropna()
        if h.empty or l.empty:
            continue

        highs.append(float(h.mean()))
        lows.append(float(l.mean()))
        index.append(dt)

    idx = pd.DatetimeIndex(index)
    df = pd.DataFrame({"高分组收益": highs, "低分组收益": lows}, index=idx)
    df["多空收益"] = df["高分组收益"] - df["低分组收益"]
    df["高分组净值"] = (1.0 + df["高分组收益"]).cumprod()
    df["低分组净值"] = (1.0 + df["低分组收益"]).cumprod()
    df["多空净值"] = df["高分组净值"] / df["低分组净值"]
    return df


def layered_summary(layered: pd.DataFrame, periods_per_year: float = 52.0) -> Dict[str, float]:
    """
    分层组合的汇总：两组各自的年化、多空年化、高分组跑赢低分组的期数比例。

    periods_per_year 由调仓频率决定（周频 52、月频 12），不要用期数去猜 ——
    月频跑满 8 年是 96 期，比周频的阈值还大，猜错会把年化算高好几倍。
    """
    if layered.empty:
        return {}
    n = len(layered)

    def _ann(series: pd.Series) -> float:
        total = float(series.iloc[-1])
        if total <= 0:
            return np.nan
        return total ** (periods_per_year / n) - 1.0

    return {
        "期数": float(n),
        "高分组年化": _ann(layered["高分组净值"]),
        "低分组年化": _ann(layered["低分组净值"]),
        "多空年化": _ann(layered["多空净值"]),
        "高分组跑赢比例": float((layered["多空收益"] > 0).mean()),
    }


# ==================================================== 信号延迟敏感性 ====
def shift_weights(
    weights: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    k: int,
) -> pd.DataFrame:
    """
    把调仓信号整体往后挪 k 个交易日。

    回测引擎的规则是"信号日收盘出信号，下一交易日开盘成交"。
    把信号日期往后挪 1 天，成交就顺延到 T+2 —— 用来模拟"下单晚了"。

    Args:
        weights: 原权重表（只在调仓日有值，其余 NaN）
        calendar: 交易日历
        k: 往后挪几个交易日，0 表示不动（结果应与原回测完全一致）

    Returns:
        新的权重表，形状和列与原表一致
    """
    base = weights.reindex(calendar)
    if k == 0:
        return base

    pos = {d: i for i, d in enumerate(calendar)}
    out = pd.DataFrame(np.nan, index=calendar, columns=base.columns)

    for dt, row in base.dropna(how="all").iterrows():
        i = pos[dt] + k
        if i < len(calendar):
            out.loc[calendar[i], :] = row.values

    return out


def delay_sensitivity(
    panel: PricePanel,
    weights: pd.DataFrame,
    delays: Sequence[int] = (0, 1, 2),
) -> pd.DataFrame:
    """
    成交延迟 0 / 1 / 2 个交易日，各跑一遍完整回测。

    为什么值得做：这个策略是周频动量，赚的是短期趋势的钱。
    如果晚一天成交收益就掉一半，说明它的超额依赖于"信号出来马上执行"，
    实盘里手续费冲击、人工下单延迟都会吃掉这部分 —— 这属于必须如实
    写进报告的局限性，藏起来不如自己先说。

    Returns:
        DataFrame，每行一个延迟档位
    """
    rows: List[Dict[str, object]] = []

    for k in delays:
        w = shift_weights(weights, panel.calendar, int(k))
        res = run_backtest(panel, w)
        m = res.daily
        # 注意 annualized_turnover 返回的是 (双边, 单边)，报告里统一用单边
        _two_side, one_side = annualized_turnover(m, res.trades)
        rows.append(
            {
                "成交延迟（交易日）": int(k),
                "累计收益率": float(m["nav"].iloc[-1] - 1.0),
                "年化收益率": annualized_return(m["nav"]),
                "年化波动率": annualized_vol(m["nav"]),
                "最大回撤": max_drawdown(m["nav"]),
                "夏普比率": sharpe_ratio(m["nav"]),
                "年化单边换手": one_side,
                "成交笔数": int(len(res.trades)),
            }
        )

    return pd.DataFrame(rows)


# ========================================================== 逐年收益 ====
def yearly_returns(daily: pd.DataFrame) -> pd.DataFrame:
    """
    按自然年统计策略、基准和超额。

    算法：取每年最后一个交易日的净值，除以上一年最后一个交易日的净值。
    第一年用 1.0 当起点（净值本来就是从 1.0 归一化出来的）。

    Returns:
        columns = 年份 / 策略 / 沪深300 / 超额
    """
    nav = daily["nav"].dropna()
    if nav.empty:
        return pd.DataFrame(columns=["年份", "策略", "沪深300", "超额"])

    year_end = nav.groupby(nav.index.year).last()
    prev = year_end.shift(1)
    prev.iloc[0] = 1.0
    strat = year_end / prev - 1.0

    bench = None
    if "bench_nav" in daily.columns and daily["bench_nav"].notna().any():
        b = daily["bench_nav"].dropna()
        b_end = b.groupby(b.index.year).last().reindex(year_end.index)
        b_prev = b_end.shift(1)
        b_prev.iloc[0] = 1.0
        bench = b_end / b_prev - 1.0

    out = pd.DataFrame({"年份": [f"{y}年" for y in year_end.index], "策略": strat.values})
    if bench is not None:
        out["沪深300"] = bench.values
        out["超额"] = out["策略"] - out["沪深300"]
    return out


def rolling_excess(daily: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """
    滚动 12 个月超额收益。

    算法：每一天都回头看 window 个交易日，算策略这段涨了多少、基准涨了多少，
    两者相减。这样能看出"超额是一直有，还是集中在某几个月"。

    window 默认 252 个交易日，正好是一个自然年。

    Returns:
        columns = 策略12月 / 沪深300_12月 / 超额
    """
    nav = daily["nav"].dropna()
    if "bench_nav" not in daily.columns:
        return pd.DataFrame()

    bench = daily["bench_nav"].reindex(nav.index)
    s12 = nav / nav.shift(window) - 1.0
    b12 = bench / bench.shift(window) - 1.0

    df = pd.DataFrame({"策略12月": s12, "沪深300_12月": b12})
    df["超额"] = df["策略12月"] - df["沪深300_12月"]
    df.index.name = "date"
    return df.dropna(how="all")


# ====================================================== 一次跑完 ====
def run_analysis(
    panel: PricePanel,
    result,
    params: StrategyParams,
    weights: pd.DataFrame,
) -> Dict[str, object]:
    """
    把上面五项一次算完，返回一个字典。main.py 负责落表，app.py 负责展示。

    Args:
        panel: 行情面板
        result: BacktestResult（拿 daily）
        params: 策略参数
        weights: **目标权重表**（generate_signals 的输出）。
            注意不能传 result.weights —— 那是回测引擎记账用的逐日实际持仓，
            每天都有值，当成目标权重喂回去会变成"每天都调仓"，
            成交笔数会从 775 笔暴涨到两千多笔，收益也不是原策略的了。

    Returns:
        {
            "ic": Series, "ic_summary": dict, "ic_detail": DataFrame,
            "layered": DataFrame, "layered_summary": dict,
            "delay": DataFrame,
            "yearly": DataFrame,
            "rolling": DataFrame,
        }
    """
    score, fwd, dates = factor_frames(panel, params)
    ic = rank_ic(score, fwd)

    # IC 明细表：每期一行，标出当期打分前排和实际涨幅第一，方便逐期核对
    detail_rows: List[Dict[str, object]] = []
    for dt in ic.index:
        s = score.loc[dt].dropna()
        f = fwd.loc[dt]
        if s.empty:
            continue
        top = s.idxmax()
        best = f.dropna().idxmax() if f.notna().any() else None
        detail_rows.append(
            {
                "调仓日": dt,
                "RankIC": float(ic.loc[dt]),
                "打分第一": top,
                "打分第一名称": config.CODE_NAME.get(top, top),
                "打分第一收益": float(f.get(top, np.nan)),
                "实际涨幅第一": best,
                "实际涨幅第一收益": float(f.get(best, np.nan)) if best else np.nan,
            }
        )
    ic_detail = pd.DataFrame(detail_rows)
    if not ic_detail.empty:
        ic_detail = ic_detail.set_index("调仓日")

    layered = layered_backtest(score, fwd)
    periods = 52.0 if str(params.rebalance).upper() == "W" else 12.0

    return {
        "ic": ic,
        "ic_summary": ic_summary(ic),
        "ic_detail": ic_detail,
        "layered": layered,
        "layered_summary": layered_summary(layered, periods),
        "delay": delay_sensitivity(panel, weights),
        "yearly": yearly_returns(result.daily),
        "rolling": rolling_excess(result.daily),
    }
