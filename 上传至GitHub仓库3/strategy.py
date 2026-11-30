"""
strategy.py — 模块②　策略/信号（对应作业要求：策略/信号模块）
======================================================================
职责：把价格面板变成"每个调仓日的目标权重表"。
输入：PricePanel（data_loader.py 的产物）
输出：目标权重表（调仓日 × 代码，每行权重和 ≤ 1，现金不单独占一列）

本模块只算信号。不碰撮合、不碰成本、不碰账户余额、不碰净值 ——
那些全是 backtest.py 的事。这条边界是刻意划的：

    策略的输出是一张纯粹的权重表（日期 × 代码 → 目标权重），
    回测引擎拿到这张表就能跑出净值，它完全不知道因子长什么样。

好处有两个。一是换策略不用改引擎（改 strategy.py 就行）；二是答辩时
被问"你的信号和回测是不是耦合在一起"时，能指着这张表说清楚：信号只
依赖 t 日及之前的收盘价，它的全部输出就是这张表。

策略结构分三层，对应课程里的两个方法
--------------------------------------------------------------
    第 1 层  选券（横截面多因子）
             双窗口动量 + 低波动惩罚，在 4 只风险资产之间打分排名，取前 K 名。
             动量效应 + 低波动异象，这层是"选什么"。

    第 2 层  择时（时间序列趋势）
             价格站上 MA 才允许持有，否则这一份仓位让给防御资产。
             这层是"什么时候拿"。

    第 3 层  组合（等权 + 兜底）
             前 K 名等权，每份 1/K；不合格的那份转给国债 ETF；国债也没有就留现金。

一个必须遵守的约束（写在这里防止以后改错）
--------------------------------------------------------------
z-score 只能在"当日横截面"上算 —— 在同一天的 4 只 ETF 之间做标准化。
绝对不能跨时间算（用整段样本的均值和方差），那等于用未来的分布信息
处理今天的数据，是最典型也最难发现的未来函数。
本文件所有标准化都走 zscore_cross_section()，它按行（=按日）算。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

import config
from config import StrategyParams
from data_loader import PricePanel


# ============================================================== 因子 ====
def calc_momentum(close: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    动量因子：过去 window 个交易日的累计涨幅。

        mom(t) = close(t) / close(t - window) - 1

    实现上就是一个 shift。t 日算出的值只用到 t 日和 t-window 日的收盘价，
    没有触碰任何 t 之后的数据。窗口没走满之前是 NaN，不做外推、不补零 ——
    补零会造出"这段时间涨跌为零"的假信号，让最新上市/数据不足的标的
    在排名里占了不该占的位置。

    Args:
        close: 收盘价宽表（date × code）
        window: 回看窗口，单位为交易日

    Returns:
        与 close 同形状的动量矩阵
    """
    return close / close.shift(window) - 1.0


def calc_volatility(close: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    波动率因子：过去 window 日收益率的标准差，年化。

    用 ddof=1（样本标准差，无偏估计）。min_periods=window 保证窗口内
    观测数不够时给 NaN，而不是用更少的样本硬算出一个看起来正常的数。

    这个因子用来做低波动惩罚：同样动量的两只标的，波动大的那只更可能
    是"靠一两次跳空涨上去的"，扣分之后能少配一点。

    Args:
        close: 收盘价宽表
        window: 估计窗口，单位为交易日

    Returns:
        年化波动率矩阵
    """
    daily_ret = close.pct_change()
    return daily_ret.rolling(window=window, min_periods=window).std(ddof=1) * np.sqrt(
        config.TRADING_DAYS_PER_YEAR
    )


def zscore_cross_section(df: pd.DataFrame) -> pd.DataFrame:
    """
    横截面标准化：每一行（= 同一天）在若干只标的内减均值、除标准差。

    为什么必须标准化：动量的量纲是"涨了百分之几十"，波动率的量纲也是
    "百分之几十"，两者看着像可加，实际尺度完全不同（动量 20 日能到 0.15，
    波动率常年 0.20~0.30）。不标准化直接相加，等于让波动率主导打分。

    分母为 0（当天所有标的取值完全相同时）会产生 inf，这里 replace 成
    NaN，下游 dropna 会把这天跳过 —— 没有区分度的日子本来也不该排名。

    Args:
        df: date × code 的因子矩阵

    Returns:
        同形状的 z 值矩阵
    """
    mean = df.mean(axis=1)
    std = df.std(axis=1, ddof=1).replace(0.0, np.nan)
    return df.sub(mean, axis=0).div(std, axis=0)


def composite_score(
    close: pd.DataFrame,
    params: StrategyParams,
    risk_assets: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    合成打分：

        Score = w_short · z(mom_short) + w_long · z(mom_long) − λ · z(vol)

    λ = 0 时退化成纯双窗口动量，这就是最初设计的那个策略；λ > 0 时叠加
    低波动惩罚。默认 λ = 0，因为样本内网格显示加惩罚反而变差（见
    output/tables/grid_top10.csv 里 λ=0 的组排名更靠前）。

    注意这里只取风险资产这几列。防御资产（国债 ETF）**故意不在这个池子里**
    —— 它年化波动只有 2% 出头，一旦进入 −λ·z(vol) 的打分，λ 一大于 0
    它就会稳定占据前两名，策略名存实亡地退化成"债券 + 黄金"配置。
    它的角色在 generate_signals 里，是兜底，不是候选。

    Args:
        close: 收盘价宽表
        params: 策略超参数
        risk_assets: 参与排名的标的。默认 config.RISK_ASSETS；
            网页端「用自己的数据跑」会传上传文件里的标的，所以做成参数。

    Returns:
        DataFrame(index=日期, columns=风险资产代码)，值为当日横截面打分。
        预热期（窗口未走满）为 NaN。
    """
    pool = list(risk_assets) if risk_assets is not None else list(config.RISK_ASSETS)
    risk = [c for c in pool if c in close.columns]
    if len(risk) < 2:
        raise ValueError(f"风险资产不足 2 只，无法横截面排名：{risk}")
    px = close[risk]

    z_short = zscore_cross_section(calc_momentum(px, params.ret_short))
    z_long = zscore_cross_section(calc_momentum(px, params.ret_long))

    score = params.w_short * z_short + params.w_long * z_long

    if params.lam > 0:
        z_vol = zscore_cross_section(calc_volatility(px, params.vol_window))
        score = score - params.lam * z_vol

    return score


# ========================================================== 调仓日历 ====
def rebalance_dates(calendar: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """
    生成调仓日：每周（或每月）的**最后一个交易日**。

    为什么取每期最后一天而不是第一天
        信号要用当天收盘价才算得出来。只有当这一期结束了，才知道哪一天
        是"这一期的最后一天"。所以信号在每期最后一天的收盘后产生，
        成交统一推迟到下一交易日开盘，由 backtest.py 执行。
        取第一天的话，那天的收盘价还没出来，要么用前一天的（滞后），
        要么偷看当天收盘（未来函数）。

    "用每期最后一天"算不算未来函数
        不算。交易日历是交易所提前公告的外生信息，不是价格数据。
        就像你知道下周一是交易日，不会因此获得任何价格上的优势。
        这一点在 README 和报告里写清楚，属于容易被误判的地方。

    实现细节
        · W 用 to_period("W-SUN")。W-SUN 表示"以周日为周末"，也就是
          周一到周日为一组，取组内最后一个交易日 = 周五（遇节假日则更早）。
        · M 用 to_period("M")。
        · **不用 resample("W")** —— resample 会在没有交易日的周上造出
          空行，还需要额外 dropna，容易出错。
        · **不用 isocalendar()** —— pandas 2.x 里 DatetimeIndex.isocalendar()
          返回的是 DataFrame，字段访问方式和 1.x 不同，跨版本不稳定。

    Args:
        calendar: 交易日历
        freq: "W" 周频 / "M" 月频

    Returns:
        升序的调仓日 DatetimeIndex
    """
    cal = pd.DatetimeIndex(calendar)
    if len(cal) == 0:
        return cal

    freq = freq.upper()
    if freq == "W":
        period = cal.to_period("W-SUN")
    elif freq == "M":
        period = cal.to_period("M")
    else:
        raise ValueError(f"不支持的调仓频率：{freq}（只支持 W / M）")

    s = pd.Series(cal, index=period)
    # 每组取最大日期 = 该期最后一个交易日
    last_days = s.groupby(level=0).max()
    return pd.DatetimeIndex(sorted(last_days.values))


# ========================================================== 目标权重 ====
def generate_signals(
    panel: PricePanel,
    params: StrategyParams = config.DEFAULT_PARAMS,
    risk_assets: Optional[List[str]] = None,
    defensive: Optional[str] = None,
    benchmark: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    生成目标权重表与信号明细表。这是策略层的唯一出口。

    执行逻辑（逐期循环调仓日）：

        1. 取该调仓日的复合打分，去掉 NaN（打分不全的标的不参与排名）
        2. 打分降序排列，取前 top_n 名作为本期候选
        3. 逐个候选检查趋势条件：
             收盘价 > MA(ma_window)  → 这一份 1/top_n 给它
             否则                    → 这一份 1/top_n 转给防御资产
             防御资产当天也没数据      → 这一份留现金（不加任何权重）
        4. 写进权重表第 dt 行

    Args:
        panel: 已对齐的行情面板
        params: 策略超参数
        risk_assets: 参与排名的标的，默认 config.RISK_ASSETS。
            网页端用自己的数据跑时，这里传上传文件里的标的。
        defensive: 趋势不通过时的兜底标的，默认 config.DEFENSIVE_ASSET；
            传空字符串表示不需要兜底（仓位直接转现金）。
        benchmark: 基准代码，默认 config.BENCHMARK。基准不参与持仓，
            只是从权重列里剔掉，否则净值图上会多一条恒为 0 的线。

    Returns:
        weights: DataFrame(index=全交易日历, columns=可交易代码)
                 只在调仓日有值，其余为 NaN。NaN 的语义是"这天不调仓"，
                 不是"权重为 0"，回测引擎靠它判断要不要挂单。
                 每行权重和 <= 1，不足 1 的部分就是现金。
        detail:  DataFrame(index=调仓日)，每期的入选标的、打分、趋势是否
                 通过、防御权重。报告里"关键买卖点"的说明和答辩时解释
                 信号怎么来的，都靠这张表。
    """
    close = panel.close
    pool = list(risk_assets) if risk_assets is not None else list(config.RISK_ASSETS)
    defensive_code = config.DEFENSIVE_ASSET if defensive is None else (defensive or "")
    bench_code = config.BENCHMARK if benchmark is None else benchmark

    # 基准不参与持仓，从权重的列里剔掉，否则图上会多出一条恒为 0 的线
    trade_codes = [c for c in close.columns if c != bench_code]
    risk = [c for c in pool if c in close.columns]
    defensive = defensive_code if (defensive_code and defensive_code in close.columns) else None

    if defensive is None:
        print(f"[警告] 面板里没有防御资产 {defensive_code or '（未指定）'}，"
              f"趋势不通过的仓位将转为现金。")

    score = composite_score(close, params, risk_assets=risk)

    # 趋势过滤：收盘价是否站上均线。
    # rolling.mean() 默认只往回看，不含未来值；比较用的是当天收盘价，合法。
    #
    # 这里有个很不显眼的坑：均线窗口没走满时 ma 是 NaN，而
    #     close > NaN  →  False
    # 于是"数据不足"会被当成"趋势不通过"，该仓位提前转成防御资产，
    # 策略在均线根本还不存在的时候就开始持仓了。这是用"缺数据"冒充
    # "趋势向下"，必须显式挡掉：ma 还没算出来的候选，本期不参与调仓。
    ma = close[risk].rolling(window=params.ma_window, min_periods=params.ma_window).mean()
    above_ma = close[risk] > ma

    weights = pd.DataFrame(np.nan, index=panel.calendar, columns=trade_codes)
    detail_rows: List[dict] = []

    base_w = 1.0 / params.top_n

    for dt in rebalance_dates(panel.calendar, params.rebalance):
        if dt not in score.index:
            continue

        scores_today = score.loc[dt].dropna()
        # 打分不完整的标的（数据不足窗口）不参与本轮排名。
        # 若连 top_n 只都凑不齐，这一期就不调仓，保持上期持仓。
        if len(scores_today) < params.top_n:
            continue

        ranked = scores_today.sort_values(ascending=False)
        picked = list(ranked.index[: params.top_n])

        # 均线还没算出来的候选，本期整体跳过（保持上一期持仓不动）。
        # 只检查入选的这几只，而不是要求全部风险资产都就绪 —— 这样将来
        # 池子里加了新上市的标的，也不会因为它一只是 NaN 就卡住整个策略。
        if any(pd.isna(ma.at[dt, c]) for c in picked):
            continue

        row = {c: 0.0 for c in trade_codes}
        n_pass = 0
        n_defensive = 0
        n_cash = 0

        for code in picked:
            passed = bool(above_ma.at[dt, code])
            if passed:
                row[code] += base_w
                n_pass += 1
            elif defensive is not None and pd.notna(close.at[dt, defensive]):
                row[defensive] += base_w
                n_defensive += 1
            else:
                n_cash += 1   # 防御资产也没数据，这份就是空仓

        weights.loc[dt] = pd.Series(row)

        detail_rows.append(
            {
                "调仓信号日": dt,
                "入选": "/".join(picked),
                "入选名称": "、".join(config.CODE_NAME.get(c, c) for c in picked),
                "打分": "/".join(f"{ranked[c]:+.3f}" for c in picked),
                "完整排名": " > ".join(ranked.index),
                "趋势通过数": n_pass,
                "转防御份数": n_defensive,
                "留现金份数": n_cash,
                "防御权重": float(row[defensive]) if defensive else 0.0,
                "风险仓位": float(sum(row[c] for c in risk)),
            }
        )

    detail = pd.DataFrame(detail_rows)
    if not detail.empty:
        detail = detail.set_index("调仓信号日")

    return weights, detail


def describe_signal(weights: pd.DataFrame) -> pd.DataFrame:
    """
    把目标权重表整理成人能直接读的样子：每期持了谁、各多少仓位。

    只用于终端打印和报告附录，不参与任何计算。

    Args:
        weights: generate_signals 返回的权重表

    Returns:
        DataFrame，每行一个调仓日
    """
    rows = weights.dropna(how="all")
    out = []
    for dt, row in rows.iterrows():
        held = row[row > 1e-9]
        defensive_w = float(held.get(config.DEFENSIVE_ASSET, 0.0))
        out.append(
            {
                "信号日": dt.strftime("%Y-%m-%d"),
                "持仓": "、".join(
                    f"{config.CODE_NAME.get(c, c)}{w:.0%}" for c, w in held.items()
                ) or "空仓",
                "风险仓位": f"{sum(w for c, w in held.items() if c != config.DEFENSIVE_ASSET):.0%}",
                "防御仓位": f"{defensive_w:.0%}",
            }
        )
    return pd.DataFrame(out)


def warmup_end(panel: PricePanel, params: StrategyParams) -> Optional[pd.Timestamp]:
    """
    预热期结束的那一天，也就是第一个能产出信号的调仓日。

    最长窗口是 ma_window（默认 120），所以前 120 个交易日策略必然是
    空仓、净值恒为 1.0。把这段算进年化收益会系统性低估策略表现，
    因此指标表要单独给一个"剔除预热期"的版本。

    Returns:
        第一个有信号的调仓日；若整段都没有信号则返回 None
    """
    w, _ = generate_signals(panel, params)
    valid = w.dropna(how="all")
    if valid.empty:
        return None
    return valid.index[0]


# ============================================================== 自检 ====
if __name__ == "__main__":
    from data_loader import build_panel

    print("=" * 62)
    print("策略信号层自检")
    print("=" * 62)

    p = build_panel()
    params = config.DEFAULT_PARAMS
    print(f"\n参数：{params}")

    w, d = generate_signals(p, params)
    n_reb = int(w.dropna(how="all").shape[0])
    print(f"\n调仓次数：{n_reb}")
    print(f"首个信号日：{w.dropna(how='all').index[0]:%Y-%m-%d}")

    print("\n各资产平均目标权重（只在调仓日上平均）：")
    avg = w.dropna(how="all").mean().round(3)
    for code, v in avg.items():
        print(f"  {code} {config.CODE_NAME.get(code, code):<10s} {v:.1%}")

    print("\n前 8 期信号：")
    print(describe_signal(w).head(8).to_string(index=False))

    # ---- 关键断言：防御资产绝不能出现在排名明细里 ----
    # 这是本策略最重要的一条设计约束，一旦被改坏，整个策略会悄悄退化
    risk_set = set(config.RISK_ASSETS)
    leaked = []
    for codes_str in d["入选"].tolist():
        for c in str(codes_str).split("/"):
            if c not in risk_set:
                leaked.append(c)
    assert not leaked, f"防御资产/基准混进了排名池：{set(leaked)}"
    print("\n[通过] 排名池里只有风险资产，防御资产未参与排名")

    # ---- 断言：基准不在权重表的列里 ----
    assert config.BENCHMARK not in w.columns, "基准不该出现在权重表里"
    print("[通过] 基准未进入权重表")

    # ---- 断言：每行权重和 <= 1 ----
    sums = w.dropna(how="all").sum(axis=1)
    assert (sums <= 1.0 + 1e-9).all(), f"有权重和超过 1：\n{sums[sums > 1 + 1e-9]}"
    print(f"[通过] 权重和均 <= 1（最大 {sums.max():.4f}，最小 {sums.min():.4f}）")

    # ---- 断言：预热期与最长窗口一致 ----
    first = w.dropna(how="all").index[0]
    pos = p.calendar.get_loc(first)
    print(f"[检查] 首个信号日在第 {pos} 个交易日（MA 窗口 {params.ma_window}）")
    assert pos >= params.ma_window, f"首个信号日早于预热期结束，可能用了未来数据"

    print("\n自检通过。")
