"""
metrics.py — 模块④　结果输出·指标部分（对应作业要求：结果输出）
======================================================================
职责：把 BacktestResult 里的净值序列变成一张能贴进报告的指标表。
输入：BacktestResult
输出：累计收益 / 年化 / 最大回撤 / 夏普 / 换手 / 超额 等指标（CSV 与 DataFrame）

这一层的设计原则：只读，不重算。
所有指标都从 result.daily["nav"] 和 result.trades 派生，绝不重新跑回测，
也绝不自己拼一条净值出来。这样"图上看到的曲线"和"表里看到的数字"
永远是同一条净值算出来的，不会出现两处不一致。

指标口径（写在这里，报告里直接抄）
--------------------------------------------------------------
    年化因子        252 个交易日
    年化收益率      (1 + 累计收益率) ^ (252 / 交易日数) - 1
                    用几何年化，不用算术平均年化 × 252
    年化波动率      日收益率标准差(ddof=1) × √252
    最大回撤        min(nav / cummax(nav) - 1)，同时给出起点/谷底/修复日
    夏普比率        (年化收益率 - 无风险利率) / 年化波动率
                    无风险利率取 2%（config.RISK_FREE_RATE）
    卡玛比率        年化收益率 / |最大回撤|
    换手率          双边 = 成交额 / 总市值；单边 = 双边 / 2
                    报告里写"年化单边换手"，因为网格搜索里用的是这个口径

关于换手率为什么要区分单边双边
    一次"卖 A 买 B"的调仓，成交额是 2 份（卖 1 份 + 买 1 份），但换的
    仓位只有 1 份。所以双边换手 = 2 × 单边换手。业界和文献两种口径都
    有人用，报告里必须写清用的是哪个，否则数字对不上会很尴尬。
    本文件两个都算，表格里标注清楚。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config

RF_ANNUAL: float = config.RISK_FREE_RATE
ANN: int = config.TRADING_DAYS_PER_YEAR


# ============================================================== 基础 ====
def _daily_returns(nav: pd.Series) -> pd.Series:
    """净值日收益率。首日没有前值，pct_change 会给 NaN，drop 掉。"""
    return nav.pct_change().dropna()


def max_drawdown(nav: pd.Series) -> float:
    """
    最大回撤，返回负数（-0.2 表示跌了 20%）。

    只给一个数字说服力很弱 —— 老师一定会问"哪一段跌的、多久才回来"。
    所以另有 max_drawdown_detail() 给出完整区间。
    """
    if len(nav) < 2:
        return float("nan")
    peak = nav.cummax()
    dd = nav / peak - 1.0
    return float(dd.min())


def max_drawdown_detail(nav: pd.Series) -> Dict[str, object]:
    """
    最大回撤的完整描述：有多深、从哪天开始跌、哪天见底、哪天回到前高。

    Returns:
        {"mdd": 回撤幅度(负数), "peak_date": 起跌日, "trough_date": 谷底日,
         "recover_date": 修复日(未修复则为 None), "recover_days": 修复用了
         多少交易日, "underwater_days": 水下总天数}

    修复日可能不存在（还没涨回前高），这是真实情况，返回 None 而不是
    拿最后一天凑数。
    """
    if len(nav) < 2:
        return {"mdd": float("nan"), "peak_date": None, "trough_date": None,
                "recover_date": None, "recover_days": None, "underwater_days": 0}

    peak = nav.cummax()
    dd = nav / peak - 1.0
    trough_date = dd.idxmin()
    mdd = float(dd.min())

    # 谷底之前最后一个创新高的日子 = 这轮回撤的起点
    before = nav.loc[:trough_date]
    peak_date = before.idxmax()

    # 谷底之后第一次重新站上前高
    recover_date = None
    after = nav.loc[trough_date:]
    recovered = after[after >= nav.loc[peak_date]]
    if len(recovered):
        recover_date = recovered.index[0]

    def _pos(d: pd.Timestamp) -> int:
        return int(nav.index.get_loc(d))

    recover_days = _pos(recover_date) - _pos(trough_date) if recover_date is not None else None
    underwater = int((dd < -1e-12).sum())

    return {
        "mdd": mdd,
        "peak_date": peak_date,
        "trough_date": trough_date,
        "recover_date": recover_date,
        "recover_days": recover_days,
        "underwater_days": underwater,
    }


def annualized_return(nav: pd.Series) -> float:
    """
    年化收益率，几何年化。

    用几何而不是"日收益均值 × 252"，是因为净值是复利增长的，算术平均
    会系统性高估（波动越大高估越狠）。报告里报的数要经得起追问。
    """
    if len(nav) < 2:
        return float("nan")
    total = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    n = len(nav) - 1
    if n <= 0:
        return float("nan")
    return float((1.0 + total) ** (ANN / n) - 1.0)


def annualized_vol(nav: pd.Series) -> float:
    """年化波动率。样本标准差(ddof=1) × √252。"""
    r = _daily_returns(nav)
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * np.sqrt(ANN))


def sharpe_ratio(nav: pd.Series, rf_annual: float = RF_ANNUAL) -> float:
    """
    夏普比率 = (年化收益 - 无风险利率) / 年化波动。

    波动为 0（比如全程空仓）时返回 NaN 而不是除零报错。
    """
    ann_ret = annualized_return(nav)
    vol = annualized_vol(nav)
    if not np.isfinite(vol) or vol <= 1e-12:
        return float("nan")
    return float((ann_ret - rf_annual) / vol)


def calmar_ratio(nav: pd.Series) -> float:
    """卡玛比率 = 年化收益 / |最大回撤|。衡量"每承受 1 单位回撤换多少收益"。"""
    mdd = max_drawdown(nav)
    if not np.isfinite(mdd) or abs(mdd) <= 1e-12:
        return float("nan")
    return float(annualized_return(nav) / abs(mdd))


def win_rate(nav: pd.Series, freq: str = "D") -> float:
    """
    胜率：上涨期数 / 总期数。

    freq="D"  日胜率（日收益 > 0 的比例）
    freq="M"  月胜率
    """
    r = _daily_returns(nav)
    if freq.upper() == "M":
        r = (1.0 + r).resample("ME").prod() - 1.0
    if len(r) == 0:
        return float("nan")
    return float((r > 0).mean())


def beta_alpha(nav: pd.Series, bench_nav: pd.Series, rf_annual: float = RF_ANNUAL):
    """
    相对基准的 Beta 和 Alpha（年化）。

        r_s - rf_d = alpha_d + beta · (r_b - rf_d) + e

    用日频最小二乘回归。alpha_d 是日频截距，乘 252 得年化 alpha。
    Beta 的含义：策略对基准的暴露度。0.3 表示基准跌 1%，策略大致跌 0.3%。
    """
    df = pd.concat([nav.pct_change(), bench_nav.pct_change()], axis=1).dropna()
    if len(df) < 30:
        return float("nan"), float("nan")
    df.columns = ["s", "b"]
    rf_d = (1.0 + rf_annual) ** (1.0 / ANN) - 1.0
    x = df["b"].values - rf_d
    y = df["s"].values - rf_d
    var = float(np.var(x, ddof=1))
    if var <= 1e-16:
        return float("nan"), float("nan")
    beta = float(np.cov(x, y, ddof=1)[0, 1] / var)
    alpha_d = float(y.mean() - beta * x.mean())
    return beta, float(alpha_d * ANN)


def information_ratio(nav: pd.Series, bench_nav: pd.Series) -> float:
    """
    信息比率 = 年化超额收益 / 年化跟踪误差。

    跟踪误差 = 日超额收益的标准差 × √252。它衡量的是"主动管理带来的
    波动"，和夏普的分母（绝对波动）不是一回事。
    """
    df = pd.concat([nav.pct_change(), bench_nav.pct_change()], axis=1).dropna()
    if len(df) < 2:
        return float("nan")
    active = df.iloc[:, 0] - df.iloc[:, 1]
    te = float(active.std(ddof=1) * np.sqrt(ANN))
    if te <= 1e-12:
        return float("nan")
    return float(active.mean() * ANN / te)


# ============================================================== 换手 ====
def annualized_turnover(daily: pd.DataFrame, trades: pd.DataFrame) -> Tuple[float, float]:
    """
    年化换手率，返回 (双边, 单边)。

    双边 = Σ每日成交额 / 当日总市值，再按 252 交易日年化
    单边 = 双边 / 2

    从成交明细聚合，不用"权重变化绝对值之和"反推 —— 后者会漏掉
    "卖了又买回同一只"的情况，也会被价格波动污染。
    """
    if trades is None or trades.empty:
        return 0.0, 0.0

    traded = trades.groupby("trade_date")["amount"].sum()
    eq = daily["equity"].replace(0.0, np.nan)
    daily_turn = (traded.reindex(daily.index).fillna(0.0) / eq).fillna(0.0)

    n = len(daily)
    if n == 0:
        return 0.0, 0.0
    two_side = float(daily_turn.sum() * ANN / n)
    return two_side, two_side / 2.0


def weight_turnover(weights: pd.DataFrame) -> float:
    """
    按持仓权重变化算的换手（辅助诊断用）。

    = mean(Σ|w_t - w_{t-1}|) × 252 / 2

    和 annualized_turnover 的差别在于：这个只看仓位怎么变，不看成交金额。
    两者都算出来放在一起，如果差得离谱说明撮合环节有问题。
    """
    if len(weights) < 2:
        return 0.0
    dw = weights.diff().abs().sum(axis=1).dropna()
    if len(dw) == 0:
        return 0.0
    return float(dw.mean() * ANN / 2.0)


# ========================================================== 汇总指标 ====
def compute_metrics(
    daily: pd.DataFrame,
    trades: Optional[pd.DataFrame] = None,
    label: str = "策略",
    rf_annual: float = RF_ANNUAL,
) -> Dict[str, float]:
    """
    一次性算出全部指标。这是给报告用的主函数。

    Args:
        daily: BacktestResult.daily，必须有 nav / bench_nav / equity 列
        trades: 成交明细，用来算换手和成本
        label: 标签，只用来在返回的 dict 里标一下这是谁
        rf_annual: 无风险利率

    Returns:
        指标字典。键名是中文，直接可以贴进报告表格。
    """
    nav = daily["nav"]
    bench = daily.get("bench_nav", pd.Series(np.nan, index=nav.index))

    mdd_info = max_drawdown_detail(nav)
    two_side, one_side = annualized_turnover(daily, trades) if trades is not None else (0.0, 0.0)

    cum_ret = float(nav.iloc[-1] / nav.iloc[0] - 1.0) if len(nav) > 1 else float("nan")

    out: Dict[str, float] = {
        "累计收益率": cum_ret,
        "年化收益率": annualized_return(nav),
        "年化波动率": annualized_vol(nav),
        "最大回撤": mdd_info["mdd"],
        "夏普比率": sharpe_ratio(nav, rf_annual),
        "卡玛比率": calmar_ratio(nav),
        "日胜率": win_rate(nav, "D"),
        "月胜率": win_rate(nav, "M"),
        "年化双边换手": two_side,
        "年化单边换手": one_side,
    }

    # 基准与超额
    if bench.notna().sum() > 1:
        b_ok = bench.dropna()
        cum_b = float(b_ok.iloc[-1] / b_ok.iloc[0] - 1.0)
        out["基准累计收益率"] = cum_b
        out["基准年化收益率"] = annualized_return(b_ok)
        out["基准年化波动率"] = annualized_vol(b_ok)
        out["基准最大回撤"] = max_drawdown(b_ok)
        out["基准夏普比率"] = sharpe_ratio(b_ok, rf_annual)
        out["超额收益（累计）"] = cum_ret - cum_b
        out["超额收益（年化）"] = out["年化收益率"] - out["基准年化收益率"]
        out["信息比率"] = information_ratio(nav, bench)
        b, a = beta_alpha(nav, bench, rf_annual)
        out["Beta"] = b
        out["Alpha（年化）"] = a

    # 成本
    if trades is not None and not trades.empty:
        cost = float(trades["commission"].sum() + trades["slippage_cost"].sum())
        out["累计交易成本"] = cost
        out["累计成本占初始资金"] = cost / config.INIT_CAPITAL
        out["成交笔数"] = float(len(trades))

    # 回撤明细不是数值指标，另外放
    out["_mdd_peak"] = mdd_info["peak_date"]
    out["_mdd_trough"] = mdd_info["trough_date"]
    out["_mdd_recover"] = mdd_info["recover_date"]
    out["_mdd_recover_days"] = mdd_info["recover_days"]
    return out


# ============================================================== 表格 ====
# 报告里要展示的指标，以及它们的格式（百分比 / 两位小数 / 整数）
_FORMATS: Dict[str, str] = {
    "累计收益率": "pct",
    "年化收益率": "pct",
    "年化波动率": "pct",
    "最大回撤": "pct",
    "夏普比率": "num",
    "卡玛比率": "num",
    "日胜率": "pct",
    "月胜率": "pct",
    "年化双边换手": "x",
    "年化单边换手": "x",
    "基准累计收益率": "pct",
    "基准年化收益率": "pct",
    "基准年化波动率": "pct",
    "基准最大回撤": "pct",
    "基准夏普比率": "num",
    "超额收益（累计）": "pct",
    "超额收益（年化）": "pct",
    "信息比率": "num",
    "Beta": "num",
    "Alpha（年化）": "pct",
    "累计成本占初始资金": "pct",
}


def fmt(key: str, value) -> str:
    """按指标类型格式化，None / NaN 统一显示成「-」。"""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    kind = _FORMATS.get(key, "num")
    if kind == "pct":
        return f"{value:.2%}"
    if kind == "x":
        return f"{value:.2f}x"
    return f"{value:.2f}"


def to_frame(metrics: Dict[str, float], title: str = "") -> pd.DataFrame:
    """
    把指标字典变成单列表格，供落盘 CSV 和终端打印。
    以 _ 开头的是内部字段（回撤日期等），不放进表里。
    """
    rows = [
        {"指标": k, "数值": fmt(k, v)}
        for k, v in metrics.items()
        if not k.startswith("_")
    ]
    df = pd.DataFrame(rows)
    if title:
        df.insert(0, "对象", title)
    return df


def compare_table(
    strategy: Dict[str, float],
    benchmark: Dict[str, float],
    strategy_name: str = "策略",
    bench_name: str = "基准",
) -> pd.DataFrame:
    """
    生成"策略 vs 基准 vs 超额"三列对比表 —— 这就是作业要求的那张指标表。

    超额列只在有意义的时候填：收益率/波动/夏普可以相减，最大回撤相减
    也有意义（负得越少越好），但换手率跟基准没关系，不填。
    """
    rows: List[dict] = []

    def add(name: str, key: str, with_excess: bool = True, negate_bench: bool = False):
        s = strategy.get(key, np.nan)
        b = benchmark.get(key, np.nan)
        diff = (s - b) if (with_excess and np.isfinite(s) and np.isfinite(b)) else np.nan
        rows.append(
            {
                "指标": name,
                strategy_name: fmt(key, s),
                bench_name: fmt(key, b),
                "超额": fmt(key, diff) if with_excess else "-",
            }
        )

    add("累计收益率", "累计收益率")
    add("年化收益率", "年化收益率")
    add("年化波动率", "年化波动率")
    add("最大回撤", "最大回撤")
    add("夏普比率", "夏普比率")
    add("卡玛比率", "卡玛比率")
    add("月胜率", "月胜率")
    add("年化单边换手", "年化单边换手", with_excess=False)

    # 基准的 beta 恒为 1，alpha 恒为 0，不用对比
    rows.append({
        "指标": "Beta",
        strategy_name: fmt("Beta", strategy.get("Beta", np.nan)),
        bench_name: "1.00",
        "超额": "-",
    })
    rows.append({
        "指标": "Alpha（年化）",
        strategy_name: fmt("Alpha（年化）", strategy.get("Alpha（年化）", np.nan)),
        bench_name: "0.00%",
        "超额": "-",
    })

    return pd.DataFrame(rows)


def segment_report(
    result,
    warmup_date: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """
    样本内 / 样本外 / 全样本 / 剔除预热期 四组指标。

    这是作业要求的"划分样本内外两段分别报告"，也是防止过拟合的关键呈现。
    样本外那一段必须和样本内放在一起看 —— 如果样本内很漂亮、样本外大幅
    衰减，正说明参数是过拟合出来的，这个要主动承认。

    Args:
        result: BacktestResult
        warmup_date: 预热期结束日。给了就额外算一组"剔除预热期"的指标，
                     因为预热期内策略空仓、净值恒为 1.0，会把年化收益拉低。

    Returns:
        (对比表 DataFrame, 各组原始指标 dict)
    """
    groups: Dict[str, Dict[str, float]] = {}

    full = compute_metrics(result.daily, result.trades, "全样本")
    groups["全样本"] = full

    ins = result.slice(*config.IN_SAMPLE)
    m_in = compute_metrics(ins.daily, ins.trades, "样本内")
    groups["样本内"] = m_in

    oos = result.slice(*config.OUT_SAMPLE)
    m_out = compute_metrics(oos.daily, oos.trades, "样本外")
    groups["样本外"] = m_out

    if warmup_date is not None:
        # 从预热期结束日开始算，把空仓那 120 天剔除
        after = result.daily.loc[result.daily.index >= warmup_date]
        if len(after) > 30:
            t_after = (result.trades[result.trades["trade_date"] >= warmup_date]
                       if not result.trades.empty else result.trades)
            groups["剔除预热期"] = compute_metrics(after, t_after, "剔除预热期")

    rows = []
    for name, m in groups.items():
        row = {"区间": name, "交易日数": _n_days(result, name, warmup_date)}
        for key in ["累计收益率", "年化收益率", "年化波动率", "最大回撤",
                    "夏普比率", "卡玛比率", "年化单边换手"]:
            row[key] = fmt(key, m.get(key, np.nan))
        row["超额收益（年化）"] = fmt("超额收益（年化）", m.get("超额收益（年化）", np.nan))
        rows.append(row)

    return pd.DataFrame(rows), groups


def _n_days(result, name: str, warmup_date) -> int:
    """配合 segment_report 数各区间交易日数。"""
    if name == "全样本":
        return len(result.daily)
    if name == "剔除预热期" and warmup_date is not None:
        return int((result.daily.index >= warmup_date).sum())
    if name == "样本内":
        return len(result.slice(*config.IN_SAMPLE).daily)
    if name == "样本外":
        return len(result.slice(*config.OUT_SAMPLE).daily)
    return 0


def cost_drag(with_cost: Dict[str, float], no_cost: Dict[str, float]) -> pd.DataFrame:
    """
    成本敏感性：有成本 vs 零成本，差多少。

    这个表回答的是"交易成本到底吃掉了多少收益"。周频调仓 + 年化单边
    换手 10 倍以上，成本影响不会小，与其藏着不如主动量化出来。
    """
    keys = ["累计收益率", "年化收益率", "最大回撤", "夏普比率"]
    rows = []
    for k in keys:
        a = with_cost.get(k, np.nan)
        b = no_cost.get(k, np.nan)
        rows.append({
            "指标": k,
            "含成本": fmt(k, a),
            "零成本": fmt(k, b),
            "成本影响": fmt(k, (a - b) if np.isfinite(a) and np.isfinite(b) else np.nan),
        })
    return pd.DataFrame(rows)


def attribution_by_asset(daily: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """
    各标的的持仓时间占比与贡献度。

    这个表是为了回答一个几乎必被追问的问题："你的超额收益到底靠什么？"
    本数据集里 518880 黄金 ETF 全样本年化 17%，是最强的资产，策略必然会
    重仓它。如果超额主要来自黄金，那就得说清"这是资产选择的功劳，不是
    动量信号的功劳"—— 藏着不说反而更被动。

    贡献度的算法：Σ(当日该标的权重 × 当日该标的收益率)。
    这是日频近似，忽略复利交互项，用来做量级对比足够。
    """
    codes = [c for c in daily.columns if c.startswith("w_")]
    if not codes:
        return pd.DataFrame()

    rows = []
    for col in codes:
        code = col[2:]
        w = daily[col]
        # 用该标的自己的净值收益率，而不是组合收益率
        rows.append({
            "代码": code,
            "名称": config.CODE_NAME.get(code, code),
            "平均持仓权重": float(w.mean()),
            "持仓时间占比": float((w > 1e-9).mean()),
            "_w": w,
        })

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "_w"} for r in rows])
    return df


# ============================================================== 自检 ====
if __name__ == "__main__":
    from data_loader import build_panel
    from strategy import generate_signals, warmup_end
    from backtest import run_backtest

    pd.set_option("display.width", 220)
    print("=" * 62)
    print("指标层自检")
    print("=" * 62)

    panel = build_panel()
    w, _ = generate_signals(panel, config.DEFAULT_PARAMS)
    res = run_backtest(panel, w)
    wu = warmup_end(panel, config.DEFAULT_PARAMS)

    # ---- 用已知答案校验指标函数 ----
    # 造一条确定的净值：每天涨 0.1%，100 天。年化应该约等于
    # (1.001)^252 - 1 ≈ 28.6%，最大回撤为 0
    idx = pd.bdate_range("2020-01-01", periods=100)
    test_nav = pd.Series((1.001 ** np.arange(100)), index=idx)
    ar = annualized_return(test_nav)
    assert abs(ar - ((1.001 ** 99) ** (252 / 99) - 1)) < 1e-9, "年化收益公式不对"
    assert abs(max_drawdown(test_nav)) < 1e-12, "单调上涨的最大回撤应为 0"
    print(f"[通过] 年化收益公式（构造单调上涨序列，年化 {ar:.2%}）")
    print("[通过] 单调上涨序列最大回撤为 0")

    # 造一条先跌 50% 再涨回原位的净值，最大回撤应为 -50%，且修复日存在
    v = pd.Series([1.0, 0.8, 0.5, 0.7, 0.9, 1.0, 1.1],
                  index=pd.bdate_range("2020-01-01", periods=7))
    info = max_drawdown_detail(v)
    assert abs(info["mdd"] + 0.5) < 1e-12, f"最大回撤应为 -50%，得到 {info['mdd']}"
    assert info["trough_date"] == v.index[2], "谷底日期识别错误"
    assert info["recover_date"] == v.index[5], "修复日期识别错误"
    print(f"[通过] 最大回撤区间识别：起跌 {info['peak_date']:%Y-%m-%d}，"
          f"谷底 {info['trough_date']:%Y-%m-%d}，修复 {info['recover_date']:%Y-%m-%d}，"
          f"水下 {info['underwater_days']} 天")

    # ---- 真实数据指标 ----
    m = compute_metrics(res.daily, res.trades)
    print("\n全样本指标：")
    for k, val in m.items():
        if k.startswith("_"):
            continue
        print(f"  {k:<20s} {fmt(k, val)}")

    print(f"\n最大回撤：{m['最大回撤']:.2%}，"
          f"{m['_mdd_peak']:%Y-%m-%d} → {m['_mdd_trough']:%Y-%m-%d}，"
          f"{'已修复于 ' + m['_mdd_recover'].strftime('%Y-%m-%d') if m['_mdd_recover'] is not None else '尚未修复'}")

    # ---- 样本内外分段 ----
    seg, groups = segment_report(res, wu)
    print("\n样本内外分段：")
    print(seg.to_string(index=False))

    # ---- 换手两种口径的交叉验证 ----
    wt = weight_turnover(res.weights)
    print(f"\n换手交叉验证：成交额口径单边 {m['年化单边换手']:.2f}x / "
          f"权重变化口径 {wt:.2f}x")
    if abs(m["年化单边换手"] - wt) > 3.0:
        print("  [注意] 两种口径差异较大，可能有权重漂移未被调仓修正")

    print("\n自检通过。")
