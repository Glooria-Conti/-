"""
backtest.py — 模块③　回测引擎（对应作业要求：回测引擎）
======================================================================
职责：拿 strategy.py 给出的目标权重表，在行情上逐日撮合，产出一条真实的净值曲线。
输入：目标权重表 + PricePanel
输出：BacktestResult（逐日净值、持仓权重、成交明细、换手率）

引擎只做三件事：执行、记账、估值。它不认识因子，也不认识均线 ——
换一套策略，只要同样输出目标权重表，这个引擎一行都不用改。
这就是把策略和回测分开的意义。

时间轴上的顺序是硬约束（写错就是未来函数）
--------------------------------------------------------------
    ┌─ T 日 ────────────────────────────────────────────────┐
    │ 开盘：执行 T-1 日收盘后挂出的调仓单                    │
    │ 收盘：按 close(T) 更新估值，记录当日净值               │
    │ 收盘后：读 T 日的信号，挂 T+1 日开盘执行的单           │
    └───────────────────────────────────────────────────────┘

为什么这个顺序不能换：
    成交在开盘、估值在收盘。如果反过来「先估值再成交」，那么成交当天的
    收益里会混进"开盘就已经持有"的那部分，等于把 T+1 的收益提前算到了
    T 日，净值曲线会莫名其妙变好看，而且很难看出来错在哪。

关于成本的三个假设（写清楚，答辩会被问）
--------------------------------------------------------------
    1. 佣金万 3，单边。ETF 免印花税，所以卖出没有额外税费。
       这和股票不一样 —— 股票卖出要交千一印花税，成本量级完全不同。
    2. 滑点万 1，单边，**直接作用在成交价上**：
       买入按 open × (1 + 万1)，卖出按 open × (1 − 万1)。
       这比"事后统一扣一笔钱"更接近真实，因为它同时影响了买到的份额
       和后续的持仓收益，而不只是让现金少一点点。
    3. 一次完整的"卖旧买新"往返约 = 2 × (万3 + 万1) = 万 8。

最小交易单位 100 份（ETF 一手），买入数量向下取整到整手。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config
from data_loader import PricePanel


# ============================================================== 结果 ====
@dataclass
class BacktestResult:
    """
    回测产出。下游（metrics / plot / main）只读这里，不重新计算任何东西。

    Attributes:
        daily:   index=日期，列包括
                     equity        组合总市值（现金 + 持仓市值）
                     cash          现金
                     nav           策略净值（初始 1.0）
                     bench_nav     基准净值（同起点归一化到 1.0）
                     turnover      当日换手率 = 当日成交额 / 总市值
                     n_hold        当日持仓只数
                     w_<code>      各标的的持仓市值权重
        trades:  逐笔成交明细，一行一笔
        weights: 每日实际持仓权重（宽表），用于核对目标权重和实际权重的偏离
        stats:   便于答辩解释的汇总计数
    """

    daily: pd.DataFrame
    trades: pd.DataFrame
    weights: pd.DataFrame
    stats: Dict[str, float] = field(default_factory=dict)

    def slice(self, start: Optional[str] = None, end: Optional[str] = None) -> "BacktestResult":
        """
        按日期切一段出来，样本内 / 样本外分段报告用。

        净值需要重新归一化到 1.0，否则切出来的片段是从 1.37 开始的，
        和基准放在一起看没有可比性。
        """
        d = self.daily
        mask = pd.Series(True, index=d.index)
        if start is not None:
            mask &= d.index >= pd.Timestamp(start)
        if end is not None:
            mask &= d.index <= pd.Timestamp(end)
        idx = d.index[mask.values]
        if len(idx) == 0:
            raise ValueError(f"切片 {start} ~ {end} 没有数据")

        daily = d.loc[idx].copy()
        daily["nav"] = daily["nav"] / daily.loc[idx[0], "nav"]
        if "bench_nav" in daily.columns:
            base_b = daily.loc[idx[0], "bench_nav"]
            if pd.notna(base_b) and base_b != 0:
                daily["bench_nav"] = daily["bench_nav"] / base_b

        t = self.trades
        if not t.empty:
            t = t[(t["trade_date"] >= idx[0]) & (t["trade_date"] <= idx[-1])].reset_index(drop=True)

        return BacktestResult(
            daily=daily,
            trades=t,
            weights=self.weights.loc[idx],
            stats=dict(self.stats),
        )


# ============================================================== 引擎 ====
class BacktestEngine:
    """
    逐日撮合引擎。

    用法::

        engine = BacktestEngine(panel)
        result = engine.run(target_weights)

    设计上刻意保持"笨"：不做向量化、不并行，一天一天循环。
    1919 个交易日 × 6 只标的，跑一遍不到一秒，换来的是每一步都能下断点
    核对中间变量。学生项目最怕的不是慢，是算错了自己不知道。

    同一个引擎对象可以反复 run（参数网格搜索需要跑几百次），
    每次 run 开头会调 _reset_state() 把账户清干净。
    """

    def __init__(
        self,
        panel: PricePanel,
        initial_capital: float = config.INIT_CAPITAL,
        commission_rate: float = config.COMMISSION_RATE,
        commission_min: float = config.COMMISSION_MIN,
        slippage_rate: float = config.SLIPPAGE_RATE,
        lot_size: int = config.LOT_SIZE,
        benchmark: str = config.BENCHMARK,
    ) -> None:
        self.panel = panel
        self.codes: List[str] = list(panel.close.columns)
        self.initial_capital = float(initial_capital)
        self.commission_rate = float(commission_rate)
        self.commission_min = float(commission_min)
        self.slippage_rate = float(slippage_rate)
        self.lot_size = int(lot_size)
        self.benchmark: Optional[str] = benchmark if benchmark in self.codes else None

        self._reset_state()

    # -------------------------------------------------------- 内部状态 ----
    def _reset_state(self) -> None:
        """把账户状态清回初始值，让同一个引擎能重复 run。"""
        self.cash: float = self.initial_capital
        self.shares: Dict[str, float] = {c: 0.0 for c in self.codes}
        self._last_close: Dict[str, float] = {c: np.nan for c in self.codes}
        self._pending_target: Optional[pd.Series] = None
        self._pending_signal_date: Optional[pd.Timestamp] = None
        self._defer_days: int = 0
        self._records: List[dict] = []
        self._trades: List[dict] = []

    # -------------------------------------------------------- 撮合工具 ----
    def _is_tradable(self, dt: pd.Timestamp, code: str) -> bool:
        """
        当日能不能成交。

        判据是 open 非空且 volume > 0。**不能查 close** —— close 在数据层
        做过 ffill，停牌日的 close 会被填成前一天的值，用它判断会把停牌日
        误判成可交易日，然后按一个不存在的价格成交。
        """
        o = self.panel.open.at[dt, code]
        v = self.panel.volume.at[dt, code]
        return bool(pd.notna(o) and pd.notna(v) and v > 0)

    def _mark_price(self, dt: pd.Timestamp, code: str) -> float:
        """
        估值用的参考价：优先用当日开盘价，缺失则退回上一交易日收盘价。

        只在"算该买多少"时用来估算组合总值，不代表成交价。
        """
        o = self.panel.open.at[dt, code]
        if pd.notna(o) and o > 0:
            return float(o)
        lc = self._last_close.get(code, np.nan)
        return float(lc) if pd.notna(lc) else np.nan

    def _equity_at_open(self, dt: pd.Timestamp) -> float:
        """
        按开盘参考价估算组合总市值。调仓时的目标权重就是乘这个数。
        """
        eq = self.cash
        for c in self.codes:
            if self.shares[c] > 0:
                px = self._mark_price(dt, c)
                if pd.notna(px):
                    eq += self.shares[c] * px
        return float(eq)

    def _commission(self, amount: float) -> float:
        """佣金 = 成交额 × 万3，但有最低 5 元的门槛。"""
        return max(amount * self.commission_rate, self.commission_min)

    def _record_trade(
        self,
        dt: pd.Timestamp,
        code: str,
        side: str,
        shares: float,
        price: float,
        commission: float,
        ref_price: float,
    ) -> None:
        """记一笔成交。滑点成本单独算出数值，方便统计总成本。"""
        amount = shares * price
        slip_cost = shares * abs(price - ref_price)
        self._trades.append(
            {
                "signal_date": self._pending_signal_date,
                "trade_date": dt,
                "code": code,
                "name": config.CODE_NAME.get(code, code),
                "side": side,
                "shares": float(shares),
                "price": float(price),
                "ref_price": float(ref_price),
                "amount": float(amount),
                "commission": float(commission),
                "slippage_cost": float(slip_cost),
            }
        )

    # ------------------------------------------------------------ 撮合 ----
    def _execute(self, dt: pd.Timestamp) -> bool:
        """
        在 dt 开盘，把挂单的目标权重执行掉。

        执行顺序是「先卖后买」，这是为了腾出现金。如果先买后卖，在满仓
        调仓时现金根本不够，会出现买不进的情况。

        Args:
            dt: 成交日

        Returns:
            True 表示这张挂单已经处理完（可以清掉）；
            False 表示还有腿因为停牌没成交，挂单要继续顺延到下一交易日。
        """
        target = self._pending_target
        assert target is not None

        # ---- 1) 按开盘价估组合总值，算出每只的目标市值 ----
        equity = self._equity_at_open(dt)
        if equity <= 0:
            return True   # 钱都没了，挂单作废

        target_w = target.reindex(self.codes).fillna(0.0)

        # ---- 2) 算每只的差额（正数 = 要买，负数 = 要卖） ----
        deltas: Dict[str, float] = {}
        blocked: List[str] = []
        prices: Dict[str, float] = {}

        for c in self.codes:
            w = float(target_w.get(c, 0.0))
            ref = self._mark_price(dt, c)

            if pd.isna(ref) or ref <= 0:
                # 没有参考价：如果本来就不该持有，无需操作；否则记为受阻
                if w <= 1e-9 and self.shares[c] <= 0:
                    deltas[c] = 0.0
                else:
                    blocked.append(c)
                continue

            prices[c] = ref
            want_shares = (w * equity) / ref
            # 向下取整到整手。买的时候宁少不多，避免现金被挤成负数。
            want_shares = np.floor(want_shares / self.lot_size) * self.lot_size
            delta = want_shares - self.shares[c]

            # 差额不到一手就别折腾了，省一笔成本
            if abs(delta) < self.lot_size - 1e-9:
                delta = 0.0
            else:
                deltas[c] = delta
                if not self._is_tradable(dt, c):
                    blocked.append(c)

        # ---- 3) 先卖 ----
        for c in self.codes:
            d = deltas.get(c, 0.0)
            if d >= -1e-9 or c in blocked:
                continue
            shares = -d
            ref = prices[c]
            # 滑点作用在成交价上：卖出价 = 开盘价 × (1 − 滑点)
            px = ref * (1.0 - self.slippage_rate)
            amount = shares * px
            comm = self._commission(amount)

            self.shares[c] -= shares
            self.cash += amount - comm
            self._record_trade(dt, c, "SELL", shares, px, comm, ref)

        # ---- 4) 再买 ----
        for c in self.codes:
            d = deltas.get(c, 0.0)
            if d <= 1e-9 or c in blocked:
                continue
            ref = prices[c]
            px = ref * (1.0 + self.slippage_rate)

            # 现金约束：买不起就按能买得起的整手数缩减
            # 留一点余量给佣金，避免最后几分钱把现金打成负数
            max_shares = np.floor(
                max(self.cash - self.commission_min, 0.0) / (px * (1.0 + self.commission_rate))
                / self.lot_size
            ) * self.lot_size
            shares = float(min(d, max_shares))
            if shares < self.lot_size:
                continue

            amount = shares * px
            comm = self._commission(amount)
            if amount + comm > self.cash + 1e-6:
                continue

            self.shares[c] += shares
            self.cash -= amount + comm
            self._record_trade(dt, c, "BUY", shares, px, comm, ref)

        # 浮点误差清理：允许一分钱级别的负数，不允许真的透支
        assert self.cash >= -1e-3, (
            f"{dt:%Y-%m-%d} 现金为负（{self.cash:.4f}），撮合逻辑有问题"
        )
        if self.cash < 0:
            self.cash = 0.0

        # 有腿被停牌挡住 -> 挂单顺延，明天继续试
        return len(blocked) == 0

    # ---------------------------------------------------------- 主循环 ----
    def run(self, target_weights: pd.DataFrame) -> BacktestResult:
        """
        跑完整段回测。

        Args:
            target_weights: strategy.generate_signals 返回的权重表。
                            只有调仓日有值，其余为 NaN。NaN 表示"这天不调仓"，
                            不要理解成"权重为 0"。

        Returns:
            BacktestResult
        """
        self._reset_state()

        calendar = self.panel.calendar
        first_dt = calendar[0]

        # 基准净值：用第一天的收盘价做分母，全程归一化到 1.0 起
        if self.benchmark is not None:
            bench_close = self.panel.close[self.benchmark]
            bench_base = float(bench_close.loc[first_dt])
        else:
            bench_close = pd.Series(np.nan, index=calendar)
            bench_base = np.nan

        for dt in calendar:
            # ---------- ① 开盘：先执行上一交易日收盘后挂出的单 ----------
            if self._pending_target is not None:
                done = self._execute(dt)
                if done:
                    self._pending_target = None
                    self._pending_signal_date = None
                else:
                    self._defer_days += 1

            # ---------- ② 收盘：更新估值价 ----------
            for c in self.codes:
                cl = self.panel.close.at[dt, c]
                if pd.notna(cl):
                    self._last_close[c] = float(cl)

            holdings_value = {
                c: (self.shares[c] * self._last_close[c]
                    if pd.notna(self._last_close[c]) else 0.0)
                for c in self.codes
            }
            equity = self.cash + sum(holdings_value.values())
            nav = equity / self.initial_capital

            if self.benchmark is not None and pd.notna(bench_close.loc[dt]) and bench_base:
                bench_nav = float(bench_close.loc[dt]) / bench_base
            else:
                bench_nav = np.nan

            # ---------- ③ 记录当日 ----------
            rec = {
                "date": dt,
                "equity": equity,
                "cash": self.cash,
                "nav": nav,
                "bench_nav": bench_nav,
                "n_hold": sum(1 for v in holdings_value.values() if v > 1e-9),
            }
            for c in self.codes:
                rec[f"w_{c}"] = holdings_value[c] / equity if equity > 0 else 0.0
            self._records.append(rec)

            # ---------- ④ 收盘后：读今天的信号，挂明天开盘的单 ----------
            if dt in target_weights.index:
                row = target_weights.loc[dt]
                # 全 NaN 的行不算信号；全 0 的行是有效信号（= 清仓）
                if row.notna().any():
                    self._pending_target = row.astype(float)
                    self._pending_signal_date = dt

        # ---------------------------------------------------- 收尾整理 ----
        daily = pd.DataFrame(self._records).set_index("date")

        trades = pd.DataFrame(self._trades)
        if not trades.empty:
            trades["signal_date"] = pd.to_datetime(trades["signal_date"])
            trades["trade_date"] = pd.to_datetime(trades["trade_date"])
            trades = trades.sort_values(["trade_date", "code", "side"]).reset_index(drop=True)

        weight_cols = [f"w_{c}" for c in self.codes]
        weights = daily[weight_cols].copy()
        weights.columns = self.codes

        # 换手率从成交明细聚合，不用权重差反推 ——
        # 权重差会漏掉"卖了又买回同一个标的"这种情况，也会被价格变动污染
        if not trades.empty:
            traded = trades.groupby("trade_date")["amount"].sum()
            daily["turnover"] = (traded.reindex(daily.index).fillna(0.0)
                                 / daily["equity"].replace(0.0, np.nan))
        else:
            daily["turnover"] = 0.0
        daily["turnover"] = daily["turnover"].fillna(0.0)

        total_comm = float(trades["commission"].sum()) if not trades.empty else 0.0
        total_slip = float(trades["slippage_cost"].sum()) if not trades.empty else 0.0
        total_amount = float(trades["amount"].sum()) if not trades.empty else 0.0

        stats = {
            "成交笔数": int(len(trades)),
            "调仓次数": int(target_weights.dropna(how="all").shape[0]),
            "实际调仓次数": int(trades["trade_date"].nunique()) if not trades.empty else 0,
            "停牌顺延天数": int(self._defer_days),
            "累计成交额": total_amount,
            "累计佣金": total_comm,
            "累计滑点成本": total_slip,
            "累计成本合计": total_comm + total_slip,
            "成本占初始资金": (total_comm + total_slip) / self.initial_capital,
        }

        return BacktestResult(daily=daily, trades=trades, weights=weights, stats=stats)


# ============================================================== 便捷 ====
def run_backtest(panel: PricePanel, target_weights: pd.DataFrame, **kwargs) -> BacktestResult:
    """一行调用版，main.py 和测试脚本用。"""
    return BacktestEngine(panel, **kwargs).run(target_weights)


def check_no_lookahead(
    panel: PricePanel,
    weights_fn,
    n_trials: int = 5,
    seed: int = 42,
) -> List[str]:
    """
    未来函数的事后抽查：把某个时点之后的价格全部揉烂，看之前的净值变不变。

    做法：随机挑一个切断点 cut，把 cut 之后所有标的的 open 和 close
    都乘上一个随机倍数（相当于把未来行情彻底换掉），然后重跑整条链路
    （信号生成 + 回测）。如果 cut 之前的净值有任何一点变化，说明链路里
    某处偷看了未来。

    **为什么 open 也要一起改**：只改 close 的话，引擎读的是没被污染的
    open，会出现"信号被污染了但成交价还是原样"的假通过。两个价格必须
    同时改，才算真的把未来换掉。

    这个检查是必要条件而不是充分条件 —— 像 rolling(window=21) 写错成 22
    这种笔误它抓不到，因为那仍然是因果的。所以 test_lookahead.py 里还有
    一道"逐调仓日因果比对"。

    Args:
        panel: 完整面板
        weights_fn: 接收 PricePanel、返回 (weights, detail) 的函数
        n_trials: 抽查次数
        seed: 随机种子，保证可复现

    Returns:
        问题描述列表。空列表表示通过。
    """
    rng = np.random.default_rng(seed)
    problems: List[str] = []
    calendar = panel.calendar

    base_w, _ = weights_fn(panel)
    base_res = run_backtest(panel, base_w)

    lo = max(len(calendar) // 5, 1)
    hi = max(len(calendar) * 4 // 5, lo + 1)

    for _ in range(n_trials):
        pos = int(rng.integers(lo, hi))
        cut = calendar[pos]

        after = panel.close.index > cut
        n_after = int(after.sum())
        if n_after == 0:
            continue

        factors = rng.uniform(0.5, 2.0, size=(n_after, len(panel.codes)))

        sc_open = panel.open.copy()
        sc_close = panel.close.copy()
        sc_open.loc[after] = sc_open.loc[after].values * factors
        sc_close.loc[after] = sc_close.loc[after].values * factors

        alt_panel = PricePanel(
            close=sc_close, open=sc_open,
            high=panel.high, low=panel.low, volume=panel.volume,
            calendar=panel.calendar,
        )

        alt_w, _ = weights_fn(alt_panel)

        # 信号层面：cut 及之前的权重必须完全一致
        idx = calendar[calendar <= cut]
        a = base_w.reindex(idx)
        b = alt_w.reindex(idx)
        if not a.fillna(-999).equals(b.fillna(-999)):
            diff = ~np.isclose(a.fillna(-999).values, b.fillna(-999).values)
            problems.append(
                f"切断点 {cut:%Y-%m-%d}：信号在切断点之前发生了变化"
                f"（{int(diff.sum())} 处），说明信号用了未来数据"
            )

        # 净值层面：cut 之前的净值必须完全一致
        alt_res = run_backtest(alt_panel, alt_w)
        na = base_res.daily["nav"].reindex(idx)
        nb = alt_res.daily["nav"].reindex(idx)
        if not np.allclose(na.values, nb.values, rtol=1e-10, atol=1e-12):
            bad = int((~np.isclose(na.values, nb.values, rtol=1e-10, atol=1e-12)).sum())
            problems.append(
                f"切断点 {cut:%Y-%m-%d}：净值在切断点之前发生了变化"
                f"（{bad} 个交易日），说明回测用了未来数据"
            )

    return problems


# ============================================================== 自检 ====
if __name__ == "__main__":
    from data_loader import build_panel
    from strategy import generate_signals

    pd.set_option("display.width", 200)
    print("=" * 62)
    print("回测引擎自检")
    print("=" * 62)

    panel = build_panel()
    w, _ = generate_signals(panel, config.DEFAULT_PARAMS)
    res = run_backtest(panel, w)

    d = res.daily
    print(f"\n回测区间：{d.index[0]:%Y-%m-%d} ~ {d.index[-1]:%Y-%m-%d}，{len(d)} 个交易日")
    print(f"期末净值：{d['nav'].iloc[-1]:.4f}")
    print(f"基准期末：{d['bench_nav'].iloc[-1]:.4f}")

    print("\n汇总计数：")
    for k, v in res.stats.items():
        if isinstance(v, float) and abs(v) < 1:
            print(f"  {k:<12s} {v:.4%}")
        else:
            print(f"  {k:<12s} {v:,.2f}" if isinstance(v, float) else f"  {k:<12s} {v}")

    # ---- 记账一致性检查 ----
    assert d["nav"].notna().all(), "净值出现 NaN"
    assert (d["cash"] >= -1e-3).all(), "现金出现负数"
    assert (d["equity"] > 0).all(), "组合总市值出现非正值"
    print("\n[通过] 净值无 NaN，现金非负，总市值恒正")

    # 期末：现金 + 持仓市值 = equity，逐日核对
    recon = d["cash"] + res.weights.mul(d["equity"], axis=0).sum(axis=1)
    gap = (recon - d["equity"]).abs().max()
    assert gap < 1e-6, f"现金+持仓 与 equity 对不上，最大偏差 {gap}"
    print(f"[通过] 现金 + 持仓市值 = 总市值（最大偏差 {gap:.2e}）")

    # ---- 权重偏离：目标与实际的差距应该很小 ----
    target_sum = w.dropna(how="all").sum(axis=1)
    print(f"\n目标权重和：均值 {target_sum.mean():.4f}，"
          f"最小 {target_sum.min():.4f}，最大 {target_sum.max():.4f}")

    # ---- 成交明细抽样 ----
    if not res.trades.empty:
        print(f"\n成交 {len(res.trades)} 笔，前 5 笔：")
        cols = ["trade_date", "name", "side", "shares", "price", "amount", "commission"]
        print(res.trades[cols].head(5).to_string(index=False))
        # 每笔成交日必须晚于信号日
        assert (res.trades["trade_date"] > res.trades["signal_date"]).all(), \
            "存在成交日 <= 信号日的记录，出现未来函数"
        print("[通过] 所有成交日都晚于信号日")

    print("\n未来函数抽查（5 次）：")
    problems = check_no_lookahead(panel, generate_signals, n_trials=5)
    if problems:
        for p in problems:
            print("  [失败]", p)
        raise SystemExit(1)
    print("  [通过] 篡改未来价格后，切断点之前的信号与净值均未改变")

    print("\n自检通过。")
