"""
upload_viz.py — 为「上传自己的数据」画图（结果只在内存里，不落盘）
======================================================================
网页里那一页拿到的是一份用户临时上传的数据，和仓库自带的 6 只 ETF 不是一回事。
所以不能直接调 plot.py 里现成的函数，原因有三个：

    1. plot.py 的每个函数都强制写文件（save_path 不给就写进 output/figures），
       而上传数据属于用户的东西，不该落在仓库目录里；
    2. 它们的脚注写死"数据来源：akshare"，用在用户上传的表上属于事实错误；
    3. 标题里写死了"沪深300指数""样本内 2018-2022"这类只对仓库数据成立的标签。

于是这里另起一层：输入还是那些 DataFrame，输出是 **PNG 字节串**，
交给 st.image / st.download_button 直接吃，全程不碰磁盘。

样式尽量和 plot.py 保持一致（同样的中文字体、同样的红涨绿跌、同样的脚注位置），
这样用户看上传结果和看仓库自带结果不会觉得是两套东西。
"""

from __future__ import annotations

import io
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

import config
from plot import C_BENCH, C_BUY, C_DRAWDOWN, C_SELL, C_STRATEGY, _apply_style, setup_chinese_font

# 仓位堆叠图用的配色。不用红绿，因为这里的颜色表示"不同的标的"，
# 不表示涨跌，用红绿会和其它图混淆。
_PALETTE = ["#C0392B", "#2E86C1", "#B7950B", "#1E8449", "#7D3C98", "#CA6F1E", "#5D6D7E"]


# ============================================================ 工具 ====
def _pct(x, _pos=None) -> str:
    """0.15 → '15%'。"""
    return f"{x:.0%}"


def _prep() -> None:
    """每张图开头都调一次：统一样式 + 确保中文字体能显示。"""
    _apply_style()
    setup_chinese_font(verbose=False)


def _to_png(fig) -> bytes:
    """
    把 figure 画到内存缓冲区，返回 PNG 字节。

    这里是整个模块跟 plot.py 最大的区别：不传路径、不 mkdir、不 savefig 到磁盘。
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _note(ax, start: Optional[pd.Timestamp], end: Optional[pd.Timestamp], y: float = -0.16) -> None:
    """
    图下方的数据来源说明。

    刻意不写"akshare"——这张图的数据来自用户上传的表格，写 akshare 是错的。
    也不出现任何本机路径。
    """
    s = f"{start:%Y-%m-%d}" if start is not None else "—"
    e = f"{end:%Y-%m-%d}" if end is not None else "—"
    ax.text(
        0.0, y,
        f"数据来源：本次上传的表格　区间：{s} ~ {e}　"
        f"成本假设：佣金万{config.COMMISSION_RATE * 10000:.0f} + "
        f"滑点万{config.SLIPPAGE_RATE * 10000:.0f}（单边）",
        transform=ax.transAxes, fontsize=7.6, color="#777777",
    )


def _short_bench(bench_label: str) -> str:
    """把"等权买入持有（上传的标的各买一份，不做择时）"这类长名压短。"""
    s = str(bench_label)
    if "等权" in s:
        return "等权买入持有"
    if "沪深300" in s:
        return "沪深300指数"
    return s[:16]


# ==================================================== 图 1：净值 ====
def fig_nav(daily: pd.DataFrame, mdd_info: Optional[dict] = None,
            bench_label: str = "基准") -> bytes:
    """
    策略与基准的归一化净值，标出最大回撤区间。

    和 plot.plot_nav_full 的区别：不标买卖点（上传数据的标的不固定，
    三角标记的图例解释不清楚），其余结构一致。
    """
    _prep()
    nav = daily["nav"].dropna()
    fig, ax = plt.subplots(figsize=(12, 5.0))

    if mdd_info and mdd_info.get("peak_date") is not None and mdd_info.get("trough_date") is not None:
        ax.axvspan(mdd_info["peak_date"], mdd_info["trough_date"],
                   color=C_DRAWDOWN, alpha=0.22, linewidth=0,
                   label=f"最大回撤区间（{mdd_info['mdd']:.2%}）")

    ax.plot(nav.index, nav.values, color=C_STRATEGY, linewidth=1.6, label="策略净值", zorder=3)
    if "bench_nav" in daily.columns and daily["bench_nav"].notna().any():
        b = daily["bench_nav"].reindex(nav.index)
        ax.plot(b.index, b.values, color=C_BENCH, linewidth=1.3,
                label=f"基准（{_short_bench(bench_label)}）", zorder=2)

    ax.axhline(1.0, color="#555555", linewidth=0.8, linestyle=(0, (5, 4)))

    end = float(nav.iloc[-1])
    ax.annotate(f"{end:.2f}", xy=(nav.index[-1], end), xytext=(6, 0),
                textcoords="offset points", color=C_STRATEGY,
                fontsize=10, fontweight="bold", va="center")

    ax.set_title("策略与基准的净值对比（起点 = 1.0）", fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("净值（起点 = 1.0）")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlim(nav.index[0], nav.index[-1])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _note(ax, nav.index[0], nav.index[-1])
    return _to_png(fig)


# ================================================== 图 2：回撤 ====
def fig_drawdown(daily: pd.DataFrame, mdd_info: Optional[dict] = None) -> bytes:
    """水下曲线：净值相对此前最高点回落了多少。"""
    _prep()
    nav = daily["nav"].dropna()
    dd = nav / nav.cummax() - 1.0

    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.fill_between(dd.index, dd.values, 0, color=C_STRATEGY, alpha=0.25, linewidth=0)
    ax.plot(dd.index, dd.values, color=C_STRATEGY, linewidth=1.0)

    if mdd_info and mdd_info.get("trough_date") is not None:
        t, v = mdd_info["trough_date"], mdd_info["mdd"]
        ax.scatter([t], [v], color=C_STRATEGY, s=45, zorder=6)
        ax.annotate(f"谷底 {v:.2%}　{t:%Y-%m-%d}", xy=(t, v), xytext=(26, 18),
                    textcoords="offset points", fontsize=9, color="#7B241C", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="#C0392B", linewidth=0.8, alpha=0.92),
                    arrowprops=dict(arrowstyle="->", color="#C0392B", linewidth=1.0,
                                    shrinkA=0, shrinkB=4))

    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title("回撤曲线（相对历史最高净值）", fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("回撤幅度")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    ax.set_ylim(min(float(dd.min()) * 1.18, -0.02), 0.01)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _note(ax, dd.index[0], dd.index[-1])
    return _to_png(fig)


# ============================================== 图 3：逐年收益 ====
def fig_yearly(yearly: pd.DataFrame) -> bytes:
    """
    逐年收益对比，柱顶标出当年超额。

    yearly 来自 analysis.yearly_returns，列名是 年份 / 策略 / 沪深300 / 超额。
    上传数据没有 000300 时基准是等权持有，那一列仍然叫"沪深300"——
    这是 analysis 里写死的，这里不改名，只在图例上写"基准"避免误导。
    """
    _prep()
    labels = list(yearly["年份"])
    x = np.arange(len(labels))
    w = 0.38

    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.bar(x - w / 2, yearly["策略"], width=w, color=C_STRATEGY, alpha=0.85, label="策略")
    has_bench = "沪深300" in yearly.columns
    if has_bench:
        ax.bar(x + w / 2, yearly["沪深300"], width=w, color=C_BENCH, alpha=0.85, label="基准")
    ax.axhline(0, color="#333333", linewidth=0.8)

    if "超额" in yearly.columns:
        tops = float(yearly["策略"].abs().max())
        if has_bench:
            tops = max(tops, float(yearly["沪深300"].abs().max()))
        for xi, exc, s in zip(x, yearly["超额"], yearly["策略"]):
            color = C_BUY if exc >= 0 else C_SELL
            y = max(float(s), 0.0) + tops * 0.05
            ax.text(xi, y, f"{exc:+.1%}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("逐年收益（柱顶为当年相对基准的超额）", fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("年度收益率")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    ax.legend(loc="upper left", fontsize=9)
    return _to_png(fig)


# ============================================ 图 4：月度热力图 ====
def fig_monthly(daily: pd.DataFrame) -> Optional[bytes]:
    """
    年 × 月的收益热力图，红正绿负。

    日收益不足 60 个点时返回 None —— 两三个月的样本摊到月度上只有两三个格子，
    画出来没有信息量，不如不画。
    """
    nav = daily["nav"].dropna()
    ret = nav.pct_change().dropna()
    if len(ret) < 60:
        return None

    try:
        m = (1.0 + ret).resample("ME").prod() - 1.0
    except ValueError:                      # 老版本 pandas 没有 "ME"
        m = (1.0 + ret).resample("M").prod() - 1.0
    if len(m) < 6:
        return None

    pivot = pd.DataFrame({
        "y": m.index.year, "m": m.index.month, "r": m.values,
    }).pivot(index="y", columns="m", values="r").reindex(columns=range(1, 13))

    _prep()
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(pivot) + 1.5))
    vmax = float(np.nanmax(np.abs(pivot.values))) if np.isfinite(np.nanmax(np.abs(pivot.values))) else 0.1
    vmax = max(vmax, 0.02)

    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                    color="#222222" if abs(v) < vmax * 0.6 else "white")

    ax.set_xticks(range(12))
    ax.set_xticklabels([f"{i}月" for i in range(1, 13)])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(y) for y in pivot.index])
    ax.set_title("月度收益热力图（红正绿负，空格为该月无数据）", fontsize=13, fontweight="bold", pad=10)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015, format=FuncFormatter(_pct))
    fig.tight_layout()
    return _to_png(fig)


# ========================================== 图 5：滚动 12 月超额 ====
def fig_rolling(rolling: pd.DataFrame) -> Optional[bytes]:
    """滚动 12 个月超额收益：任一时点回看一年，比基准多赚多少。"""
    if rolling is None or rolling.empty or "超额" not in rolling.columns:
        return None
    s = rolling["超额"].dropna()
    if len(s) < 30:
        return None

    _prep()
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.fill_between(s.index, s.values, 0, where=(s.values >= 0), color=C_BUY, alpha=0.22, linewidth=0)
    ax.fill_between(s.index, s.values, 0, where=(s.values < 0), color=C_SELL, alpha=0.22, linewidth=0)
    ax.plot(s.index, s.values, color="#1F3A5F", linewidth=1.2)
    ax.axhline(0, color="#333333", linewidth=0.9)

    ax.set_title("滚动 12 个月超额收益（策略 − 基准）", fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("超额收益")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _note(ax, s.index[0], s.index[-1])
    return _to_png(fig)


# ============================================== 图 6：仓位变化 ====
def fig_exposure(daily: pd.DataFrame) -> Optional[bytes]:
    """
    各标的仓位随时间变化的堆叠面积图。

    数据直接取 daily 里的 w_<代码> 列（逐日实际持仓权重）。
    权重加起来不到 1 的部分单独画成一层"现金" —— 这套策略在趋势不通过、
    又没配防御资产时会把仓位全转成现金，如果不画出来，那几天在图上是空白，
    看起来像数据缺了。
    """
    cols = [c for c in daily.columns if c.startswith("w_")]
    if not cols:
        return None
    w = daily[cols].fillna(0.0)
    if len(w) == 0 or float(w.to_numpy().max()) <= 0:
        return None

    total = w.sum(axis=1).clip(upper=1.0)
    cash = (1.0 - total).clip(lower=0.0)

    _prep()
    fig, ax = plt.subplots(figsize=(12, 3.8))
    codes = [c[2:] for c in cols]

    stack = [w[c].values for c in cols] + [cash.values]
    labels = codes + ["现金"]
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(cols))] + ["#D5D8DC"]
    ax.stackplot(w.index, stack, labels=labels, colors=colors, alpha=0.9, linewidth=0)

    ax.set_ylim(0, 1)
    ax.set_title("仓位变化：各期持有的标的与权重（灰色为现金）",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("仓位占比")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10),
              ncol=min(len(labels), 8), fontsize=8.5, frameon=False)
    ax.set_xlim(w.index[0], w.index[-1])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _note(ax, w.index[0], w.index[-1], y=-0.30)
    return _to_png(fig)


# ================================================== 一次画完 ====
def build_all(
    daily: pd.DataFrame,
    mdd_info: Optional[dict] = None,
    yearly: Optional[pd.DataFrame] = None,
    rolling: Optional[pd.DataFrame] = None,
    bench_label: str = "基准",
) -> dict:
    """
    把 6 张图一次画完，返回 {键: PNG 字节 或 None}。

    返回 dict 而不是列表，是为了让调用方按固定顺序取用、缺图时好判断。
    任何一张画不出来都不应拖垮整页，所以每张单独兜异常。
    """
    jobs = {
        "nav": lambda: fig_nav(daily, mdd_info, bench_label),
        "drawdown": lambda: fig_drawdown(daily, mdd_info),
        "yearly": lambda: fig_yearly(yearly) if yearly is not None and not yearly.empty else None,
        "monthly": lambda: fig_monthly(daily),
        "rolling": lambda: fig_rolling(rolling) if rolling is not None else None,
        "exposure": lambda: fig_exposure(daily),
    }
    out: dict = {}
    for key, fn in jobs.items():
        try:
            out[key] = fn()
        except Exception:
            out[key] = None
    return out
