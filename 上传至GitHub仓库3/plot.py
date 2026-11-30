"""
plot.py — 模块④　结果输出·图表部分（对应作业要求：结果输出）
======================================================================
职责：把净值、回撤、参数网格画成图，落盘成 PNG。
输入：BacktestResult + 指标表
输出：output/figures/ 下七张 PNG（净值对比、样本内外、回撤、参数热力图等）

设计原则：
    · 所有图都是"能直接贴进报告/PPT"的成品，带标题、轴标签、图例、数据来源
    · 中文标签处理是硬要求。matplotlib 默认字体没有中文，会画出一堆方框。
      这里不写死 'SimHei'，而是运行时去系统字体列表里找，找到第一个能用的。
      原因很简单：组员机器不一样，写死字体在别人电脑上就变方框了。
    · 颜色遵循 A 股习惯：红涨绿跌。策略用红色、基准用灰色，
      不用红绿对比是因为基准不是"跌"，只是参照系。

关于"标注关键买卖点"
    作业明确要求"标注关键买卖点"。这里标的是**仓位发生实质切换**的调仓日，
    不是每一笔成交 —— 每周都调仓，379 个点全标上去图就糊了。
    标的规则：
        · 红色上三角：从空仓/防御转入风险资产（开始进攻）
        · 绿色下三角：从风险资产全部转入防御（开始防守）
    这两类点正好对应趋势过滤的信号，讲图的时候能直接对着讲。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")          # 不弹窗，只存文件，服务器/无显示器环境也能跑

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager, rcParams
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

import config


# ============================================================== 字体 ====
# 中文字体候选名。按"Windows 上最可能有的"往下排，再排 Linux / macOS。
_CJK_FONT_NAMES = [
    "Microsoft YaHei",     # Windows 微软雅黑
    "SimHei",              # Windows 黑体
    "Noto Sans CJK SC",    # Linux（Debian/Ubuntu 的 noto-cjk 包）
    "Source Han Sans SC",  # Linux 思源黑体
    "PingFang SC",         # macOS 苹方
    "Hiragino Sans GB",    # macOS 冬青黑
    "WenQuanYi Zen Hei",   # Linux 文泉驿
    "SimSun",              # Windows 宋体，最后兜底
]

# 字体文件路径兜底。有些情况下 matplotlib 的字体缓存里认不出字体名
# （缓存文件损坏、或者装的是精简版系统），但字体文件其实好好躺在系统目录里。
# 这时按文件路径直接注册，比"名字匹配失败就放弃"可靠得多。
_CJK_FONT_FILES = [
    r"C:\Windows\Fonts\msyh.ttc",                                  # 微软雅黑
    r"C:\Windows\Fonts\simhei.ttf",                                # 黑体
    r"C:\Windows\Fonts\simsun.ttc",                                # 宋体
    "/System/Library/Fonts/PingFang.ttc",                          # macOS
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",      # Linux
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]


def _font_has_cjk(path) -> bool:
    """查一下这个字体文件里到底有没有「中」字，没有就不是中文字体。"""
    try:
        from matplotlib.ft2font import FT2Font
        return FT2Font(str(path)).get_char_index(ord("中")) != 0
    except Exception:
        return False


def _apply_font(family: str) -> None:
    """把字体名写进 matplotlib 全局配置。"""
    # 后跟 DejaVu Sans 是为了万一这个字体缺某个西文字形时不至于变方框
    rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
    rcParams["font.family"] = "sans-serif"
    # 负号用 ASCII，否则微软雅黑下负号会变成方框
    rcParams["axes.unicode_minus"] = False


def setup_chinese_font(verbose: bool = True) -> bool:
    """
    找一个能显示中文的字体并设成 matplotlib 默认。

    顺序按"Windows 上最可能有的"往下排：微软雅黑 → 黑体 → 思源黑体
    → 苹方 → 文泉驿。找到就返回 True；一个都没有则返回 False，
    并提示装字体（此时图上的中文会显示成方框，但不影响数据正确性）。

    为什么要这一步：matplotlib 自带的 DejaVu Sans 不含 CJK 字形，
    直接画中文会满屏豆腐块。而不同机器装的字体又不一样，所以只能运行时探测。

    这个函数被坑过两次，所以做了三层兜底：
        1. 按字体名在字体列表里找（正常情况走这条）
        2. 字体列表是空的 → 说明 matplotlib 的字体缓存坏了，强制重建一次
        3. 名字还是找不到 → 直接按文件路径 addfont 注册，再取出真实 family 名
    只做第 1 层的时候，遇到过"网页端重新回测时图里全是方框、命令行出图却正常"
    的情况 —— 同一个进程里字体缓存状态不一样，光靠名字匹配会静默失败。
    """
    fm = font_manager.fontManager
    available = {f.name for f in fm.ttflist}

    # ---- 第 2 层：字体列表空了就重建缓存 ----
    if not available:
        try:
            font_manager._load_fontmanager(try_read_cache=False)
            available = {f.name for f in fm.ttflist}
        except Exception:
            pass

    # ---- 第 1 层：按名字匹配 ----
    for name in _CJK_FONT_NAMES:
        if name in available:
            _apply_font(name)
            if verbose:
                print(f"[字体] 使用中文字体：{name}")
            return True

    # ---- 第 3 层：按文件路径注册 ----
    for path_str in _CJK_FONT_FILES:
        p = Path(path_str)
        if not p.exists():
            continue
        try:
            fm.addfont(str(p))
        except Exception:
            continue
        if not _font_has_cjk(p):
            continue
        try:
            from matplotlib.ft2font import FT2Font
            family = FT2Font(str(p)).family_name
        except Exception:
            family = None
        if family:
            _apply_font(family)
            if verbose:
                print(f"[字体] 按文件注册中文字体：{family}（{p}）")
            return True

    rcParams["axes.unicode_minus"] = False
    if verbose:
        print("[警告] 未找到可用中文字体，图中的中文可能显示为方框。"
              "建议安装「微软雅黑」或「SimHei」。")
    return False


# ============================================================== 样式 ====
# 颜色：策略用红（A 股涨的颜色，且是全图主角），基准用中性灰
C_STRATEGY = "#C0392B"
C_BENCH = "#7F8C8D"
C_DRAWDOWN = "#E8A0A0"
C_GRID = "#D5D8DC"
C_BUY = "#C0392B"
C_SELL = "#1E8449"

def _apply_style() -> None:
    """统一图表样式，避免每张图都写一遍。"""
    rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "axes.axisbelow": True,
        "figure.dpi": 110,
        "savefig.dpi": config.FIGURE_DPI,
        "savefig.bbox": "tight",
        "legend.frameon": False,
        "font.size": 10,
    })


def _pct_fmt(x, _pos=None):
    """把 0.15 显示成 15%。"""
    return f"{x:.0%}"


# ======================================================== 关键买卖点 ====
def find_switch_points(weights: pd.DataFrame) -> Tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """
    找出仓位发生实质切换的日子，用来在净值图上做标记。

    判据：
        风险仓位 = 风险资产权重之和
        · 从 0 变成 > 0  → 进攻点（买）
        · 从 > 0 变成 0  → 防守点（卖）

    只在"开关切换"时标，不标每一次换手，否则图上密密麻麻看不清。

    Args:
        weights: 每日实际持仓权重（BacktestResult.weights）

    Returns:
        (买入点, 卖出点) 两个 DatetimeIndex
    """
    risk_codes = [c for c in config.RISK_ASSETS if c in weights.columns]
    if not risk_codes:
        return pd.DatetimeIndex([]), pd.DatetimeIndex([])

    risk_w = weights[risk_codes].sum(axis=1)
    on = risk_w > 1e-9
    prev = on.shift(1, fill_value=False)

    buys = on.index[on & ~prev]
    sells = on.index[~on & prev]
    return pd.DatetimeIndex(buys), pd.DatetimeIndex(sells)


# ============================================================ 图 1 ====
def plot_nav_full(
    daily: pd.DataFrame,
    weights: pd.DataFrame,
    mdd_info: Optional[Dict] = None,
    title: str = "策略 vs 沪深300指数 · 归一化净值",
    save_path: Optional[Path] = None,
    show_markers: bool = True,
    figsize: Tuple[float, float] = (12, 5.6),
    show_footnote: bool = True,
) -> Path:
    """
    全样本归一化净值曲线。这是报告里最重要的一张图。

    要素（对应作业要求）：
        · 策略与基准均归一化到 1.0 起算
        · 标注关键买卖点
        · 阴影标出最大回撤区间，讲图时能直接说"这三年的回撤是这么来的"
        · 右下角注明数据来源与截止日期

    Args:
        daily: BacktestResult.daily
        weights: BacktestResult.weights
        mdd_info: max_drawdown_detail 的返回值，给了就画回撤阴影
        title: 图标题
        save_path: 保存路径，默认 output/figures/nav_full.png
        show_markers: 是否标买卖点（点数太多时可以关掉）
        figsize: 画布英寸尺寸。字号是绝对的 pt，画布越小、文字相对越大。
            给 PPT 单独出图时用它把图缩到"贴上去刚好"的尺寸，否则一张
            12 英寸宽的图塞进 4 英寸的卡片，字号只剩 3pt 多，投影看不清。
        show_footnote: 是否在下方标数据来源。PPT 用的矮图关掉它，否则
            那行小字会和横轴刻度叠在一起。
    """
    save_path = save_path or (config.FIGURE_DIR / "nav_full.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)

    # ---- 最大回撤阴影：画在最底层，别盖住线 ----
    if mdd_info and mdd_info.get("peak_date") is not None and mdd_info.get("trough_date") is not None:
        ax.axvspan(mdd_info["peak_date"], mdd_info["trough_date"],
                   color=C_DRAWDOWN, alpha=0.22, linewidth=0, zorder=0,
                   label=f"最大回撤区间（{mdd_info['mdd']:.2%}）")

    ax.plot(daily.index, daily["nav"], color=C_STRATEGY, linewidth=1.6,
            label="策略净值", zorder=3)
    if "bench_nav" in daily.columns and daily["bench_nav"].notna().any():
        ax.plot(daily.index, daily["bench_nav"], color=C_BENCH, linewidth=1.4,
                label=f"基准（{config.CODE_NAME[config.BENCHMARK]}）", zorder=2)

    # ---- 关键买卖点 ----
    if show_markers:
        buys, sells = find_switch_points(weights)
        nav_at_buy = daily["nav"].reindex(buys)
        nav_at_sell = daily["nav"].reindex(sells)
        if len(buys):
            ax.scatter(buys, nav_at_buy, marker="^", s=34, color=C_BUY,
                       edgecolor="white", linewidth=0.5, zorder=5,
                       label=f"转入风险资产（{len(buys)} 次）")
        if len(sells):
            ax.scatter(sells, nav_at_sell, marker="v", s=34, color=C_SELL,
                       edgecolor="white", linewidth=0.5, zorder=5,
                       label=f"转入防御资产（{len(sells)} 次）")

    # ---- 起点 1.0 参考线 ----
    ax.axhline(1.0, color="#555555", linewidth=0.8, linestyle=(0, (5, 4)), zorder=1)

    # ---- 期末收益标注 ----
    end_nav = float(daily["nav"].iloc[-1])
    ax.annotate(
        f"{end_nav:.2f}",
        xy=(daily.index[-1], end_nav),
        xytext=(6, 0), textcoords="offset points",
        color=C_STRATEGY, fontsize=10, fontweight="bold", va="center",
    )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("净值（起点 = 1.0）")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlim(daily.index[0], daily.index[-1])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    if show_footnote:
        _footnote(ax, daily)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ============================================================ 图 2 ====
def plot_nav_is_oos(
    ins: pd.DataFrame,
    oos: pd.DataFrame,
    ins_weights: pd.DataFrame,
    oos_weights: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> Path:
    """
    样本内 / 样本外两联图。

    这是回应"防止过拟合"最直接的一张图：如果样本内曲线漂亮、样本外立刻
    变平，说明参数是拟合出来的；如果两段形状相近，说明逻辑站得住。
    两段各自重新归一化到 1.0，否则放在一起没有可比性。

    Args:
        ins / oos: 已切好并归一化的 daily DataFrame
        ins_weights / oos_weights: 对应的每日权重
    """
    save_path = save_path or (config.FIGURE_DIR / "nav_is_oos.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    panels = [
        (axes[0], ins, ins_weights, "样本内（2018-2022）· 参数在这段选定"),
        (axes[1], oos, oos_weights, "样本外（2023-2025）· 只做验证不调参"),
    ]

    for ax, df, wts, title in panels:
        ax.plot(df.index, df["nav"], color=C_STRATEGY, linewidth=1.6, label="策略")
        if "bench_nav" in df.columns and df["bench_nav"].notna().any():
            ax.plot(df.index, df["bench_nav"], color=C_BENCH, linewidth=1.4, label="基准")

        buys, sells = find_switch_points(wts)
        if len(buys):
            ax.scatter(buys, df["nav"].reindex(buys), marker="^", s=22,
                       color=C_BUY, edgecolor="white", linewidth=0.4, zorder=5)
        if len(sells):
            ax.scatter(sells, df["nav"].reindex(sells), marker="v", s=22,
                       color=C_SELL, edgecolor="white", linewidth=0.4, zorder=5)

        ax.axhline(1.0, color="#555555", linewidth=0.8, linestyle=(0, (5, 4)))

        # 每张分图右上角标出期末净值，一眼能比两段的差距
        ax.annotate(
            f"期末 {df['nav'].iloc[-1]:.2f}",
            xy=(0.97, 0.06), xycoords="axes fraction", ha="right",
            fontsize=9.5, color=C_STRATEGY, fontweight="bold",
        )

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel("净值（区间起点 = 1.0）")
        ax.legend(loc="upper left", fontsize=9)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle("样本内外分段验证：同一套参数，两段独立表现",
                 fontsize=13, fontweight="bold", y=1.00)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ============================================================ 图 3 ====
def plot_drawdown(
    nav: pd.Series,
    mdd_info: Optional[Dict] = None,
    save_path: Optional[Path] = None,
) -> Path:
    """
    回撤曲线（水下曲线）。

    这张图回答"什么时候难受、难受多久"。净值图只能看出"跌了"，看不出
    "从上一高点算跌了多少"。回撤曲线填的就是这个空。
    """
    save_path = save_path or (config.FIGURE_DIR / "drawdown.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    dd = nav / nav.cummax() - 1.0

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.fill_between(dd.index, dd.values, 0, color=C_STRATEGY, alpha=0.25, linewidth=0)
    ax.plot(dd.index, dd.values, color=C_STRATEGY, linewidth=1.0)

    if mdd_info and mdd_info.get("trough_date") is not None:
        t = mdd_info["trough_date"]
        v = mdd_info["mdd"]
        ax.scatter([t], [v], color=C_STRATEGY, s=45, zorder=6,
                   edgecolor="white", linewidth=1.0)
        # 标注加白底和引线 —— 直接写字会压在密密麻麻的回撤曲线上看不清
        ax.annotate(
            f"谷底 {v:.2%}　{t:%Y-%m-%d}",
            xy=(t, v), xytext=(28, 26), textcoords="offset points",
            fontsize=9, color="#7B241C", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white",
                      edgecolor="#C0392B", linewidth=0.8, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#C0392B", linewidth=1.0,
                            shrinkA=0, shrinkB=4),
            zorder=7,
        )

    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title("策略回撤曲线（相对历史最高净值）", fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("回撤幅度")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax.set_ylim(min(dd.min() * 1.15, -0.02), 0.01)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    _footnote(ax, pd.DataFrame(index=nav.index))
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ============================================================ 图 4 ====
def plot_param_heatmap(
    grid_df: pd.DataFrame,
    metric: str = "夏普比率",
    save_path: Optional[Path] = None,
    selected: Optional[Dict] = None,
) -> Optional[Path]:
    """
    参数敏感性热力图：每个短期动量窗口一格，格内横轴均线窗口、纵轴长期动量窗口。

    为什么不要只画一张
        参数一共五个维度，硬压成一张二维图必然要"平均掉"剩下的维度。
        第一版就是这么写的：把短期动量窗口平均掉了，结果真正的最优格子
        （夏普 0.68）被平均成 0.37，图上标的"最优"其实是错的。
        所以改成按短期动量窗口分格并排画 —— 每个格子内部只剩两个维度，
        是精确值不是平均值，看到哪格最优就是哪格最优。

        同理，调仓频率和 λ 仍然要固定住（它们是两套不同策略，不能平均），
        固定在哪个取值会在图注里写明，不藏着。

    为什么要这张图
        单点最优没有说服力，老师会问"换个参数还行不行"。热力图能把
        "哪一片区域整体都不错"直接看出来。如果最优是个亮点、周围一片浅，
        那就该承认过拟合风险，而不是继续吹最优值。

    Args:
        grid_df: main.py grid 产出的结果表
        metric: 画哪个指标
        save_path: 保存路径
        selected: 实际采用的参数组合，给了就在图上用红框标出来
    """
    if grid_df is None or grid_df.empty or metric not in grid_df.columns:
        return None
    if "ret_long" not in grid_df.columns or "ma_window" not in grid_df.columns:
        return None

    save_path = save_path or (config.FIGURE_DIR / "heatmap_param.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    df = grid_df.copy()

    # 固定两个质变维度：取出现最多的取值（通常是 λ=0 和某个调仓频率）
    fixed_note = []
    if "rebalance" in df.columns:
        freq = df["rebalance"].value_counts().index[0]
        df = df[df["rebalance"] == freq]
        fixed_note.append(f"调仓 {freq}")
    if "lam" in df.columns:
        lam = df["lam"].value_counts().index[0]
        df = df[df["lam"] == lam]
        fixed_note.append(f"λ={lam}")

    if df.empty:
        return None

    # 按短期动量窗口分格
    rs_values = sorted(df["ret_short"].unique()) if "ret_short" in df.columns else [None]
    panels = []
    for rs in rs_values:
        sub = df[df["ret_short"] == rs] if rs is not None else df
        if sub["ret_long"].nunique() < 1 or sub["ma_window"].nunique() < 1:
            continue
        pivot = sub.pivot_table(index="ret_long", columns="ma_window",
                                values=metric, aggfunc="mean")
        pivot = pivot.sort_index(ascending=False)
        panels.append((rs, pivot))

    if not panels:
        return None

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 5.0), squeeze=False)
    axes = axes[0]

    all_vals = np.concatenate([p.values[np.isfinite(p.values)].ravel() for _, p in panels])
    vmin, vmax = (float(all_vals.min()), float(all_vals.max())) if all_vals.size else (0, 1)

    # 找到全局最优的那一格（用于画红框）
    best = None
    if selected is not None:
        best = (selected.get("ret_short"), selected.get("ret_long"),
                selected.get("ma_window"))
    elif np.isfinite(all_vals).any():
        best_val = -np.inf
        for rs, pv in panels:
            if not np.isfinite(pv.values).any():
                continue
            flat = np.nanargmax(pv.values)
            i, j = np.unravel_index(flat, pv.shape)
            if pv.values[i, j] > best_val:
                best_val = float(pv.values[i, j])
                best = (rs, pv.index[i], pv.columns[j])

    for ax, (rs, pivot) in zip(axes, panels):
        im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto",
                       vmin=vmin, vmax=vmax)

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"MA{c}" for c in pivot.columns], fontsize=9)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{int(i)} 日" for i in pivot.index], fontsize=9)
        ax.set_xlabel("趋势过滤均线窗口", fontsize=9)

        title = f"短期动量 {int(rs)} 日" if rs is not None else metric
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(False)

        # 每格标数值 —— 光看颜色分不出 0.36 和 0.37 的差别
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=9.5, color="#1a1a1a")

        # 标出实际采用的组合
        if best is not None and best[0] == rs:
            b_long, b_ma = best[1], best[2]
            if b_long in pivot.index and b_ma in pivot.columns:
                bi = list(pivot.index).index(b_long)
                bj = list(pivot.columns).index(b_ma)
                ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False,
                                           edgecolor="#C0392B", linewidth=2.6))
                ax.text(bj, bi - 0.60, "采用", ha="center", va="bottom",
                        fontsize=8.5, color=C_STRATEGY, fontweight="bold")

    axes[0].set_ylabel("长期动量窗口", fontsize=9)

    fig.suptitle(f"参数敏感性：{metric}（样本内 2018-2022，每格一个短期动量窗口）",
                 fontsize=12.5, fontweight="bold", y=0.97)

    # 色标做成横的放在最下面。
    # 不能直接用 fig.colorbar(im, ax=axes)，那样色标会盖住最后一个子图
    # （竖向色标默认贴在最后一个 axes 右侧，和它重叠）—— 第一版就这么糊了。
    fig.subplots_adjust(left=0.095, right=0.985, top=0.85, bottom=0.24, wspace=0.30)
    cbar_ax = fig.add_axes([0.32, 0.13, 0.36, 0.018])
    cb = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cb.set_label(metric, fontsize=9)
    cb.ax.tick_params(labelsize=8)

    fig.text(0.5, 0.035,
             f"注：其余维度固定为 {'、'.join(fixed_note)}；每格内部是精确值（不再平均其他维度）。"
             f"红框为实际采用的参数。判断是否稳健要看整片区域，而不是单一格子。",
             fontsize=7.8, color="#666666", ha="center", va="top")

    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ============================================================ 图 5 ====
def plot_cost_sensitivity(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[Path] = None,
) -> Path:
    """
    成本敏感性：成本设成 0 倍 / 1 倍 / 2 倍 / 3 倍时，年化收益和夏普怎么变。

    对周频高换手的策略，成本是最容易被质疑的点。与其躲，不如把曲线画出来：
    如果 2 倍成本下还是正的，说明策略不是靠零成本假设撑起来的。

    Args:
        results: {"0x": metrics_dict, "1x": ..., "2x": ..., "3x": ...}
    """
    save_path = save_path or (config.FIGURE_DIR / "cost_sensitivity.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    labels = list(results.keys())
    ann = [results[k].get("年化收益率", np.nan) for k in labels]
    sharpe = [results[k].get("夏普比率", np.nan) for k in labels]

    fig, ax1 = plt.subplots(figsize=(8.2, 4.4))

    x = np.arange(len(labels))
    width = 0.36

    bars = ax1.bar(x - width / 2, ann, width, color=C_STRATEGY, alpha=0.85,
                   label="年化收益率（左轴）")
    ax1.set_ylabel("年化收益率")
    ax1.yaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"成本 {l}" for l in labels])
    ax1.axhline(0, color="#333333", linewidth=0.8)

    for b, v in zip(bars, ann):
        if np.isfinite(v):
            ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.2%}",
                     ha="center", va="bottom", fontsize=8.5, color="#7B241C")

    ax2 = ax1.twinx()
    ax2.plot(x, sharpe, color="#1F4E79", marker="o", linewidth=1.8,
             label="夏普比率（右轴）")
    ax2.set_ylabel("夏普比率")
    ax2.grid(False)

    # 给右轴上下留余量，否则第一个点的数值标签会和左轴的柱顶标签撞在一起
    if np.isfinite(sharpe).any():
        s_min, s_max = float(np.nanmin(sharpe)), float(np.nanmax(sharpe))
        span = max(s_max - s_min, 1e-6)
        ax2.set_ylim(s_min - span * 0.18, s_max + span * 0.42)

    for xi, v in zip(x, sharpe):
        if np.isfinite(v):
            ax2.annotate(f"{v:.2f}", (xi, v), textcoords="offset points",
                         xytext=(0, 9), ha="center", fontsize=8.5, color="#1F4E79")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=9)

    ax1.set_title("交易成本敏感性：成本翻倍后策略还剩多少",
                  fontsize=12.5, fontweight="bold", pad=12)
    fig.text(0.01, -0.03,
             "注：1x 为本项目基准假设（佣金万3 + 滑点万1，单边）。"
             "0x 表示零成本（不现实，仅作参照）；2x/3x 模拟成本恶化的情形。",
             fontsize=7.8, color="#666666")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ============================================================ 图 6 ====
def plot_monthly_returns(
    nav: pd.Series,
    save_path: Optional[Path] = None,
) -> Optional[Path]:
    """
    月度收益热力图（年 × 月）。

    用途：把"整体看起来不错"拆到每个月，就能看出收益是均匀分布还是集中在
    少数几个月。如果一年里只有两个月赚钱，那策略的稳定性就要打问号。
    """
    save_path = save_path or (config.FIGURE_DIR / "monthly_returns.png")

    r = nav.pct_change().dropna()
    if len(r) < 60:
        return None

    monthly = (1.0 + r).resample("ME").prod() - 1.0
    if monthly.empty:
        return None

    table = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "ret": monthly.values,
    }).pivot(index="year", columns="month", values="ret")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.2, 0.55 * len(table) + 1.6))

    vmax = float(np.nanmax(np.abs(table.values))) if table.size else 0.1
    # RdYlGn_r 是反向的 RdYlGn：高值偏红、低值偏绿。
    # 这里必须反过来用 —— A 股习惯红涨绿跌，用默认的 RdYlGn 会让"赚钱的月份"
    # 显示成绿色，读起来完全是拧的。
    im = ax.imshow(table.values, cmap="RdYlGn_r", aspect="auto",
                   vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels([f"{m}月" for m in table.columns])
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels(table.index)

    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1%}", ha="center", va="center",
                        fontsize=8, color="#222222")

    ax.set_title("策略月度收益分布（同比看稳定性）",
                 fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=8)
    cb.set_label("月收益率", fontsize=9)

    fig.text(0.01, -0.02,
             "配色遵循 A 股习惯：红色为正收益，绿色为负收益。"
             "颜色深浅按全表最大绝对值统一标定，可以横向比强弱。",
             fontsize=7.8, color="#666666")

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ============================================================ 工具 ====
def _footnote(ax, df: pd.DataFrame) -> None:
    """
    在图下方加一行数据来源与截止日期。

    作业要求"数据必须标注来源"，放在图上比只写在报告里更保险 ——
    图被单独截出去贴 PPT 时，来源信息还在。
    """
    if len(df) == 0:
        start = end = ""
    else:
        start = f"{df.index[0]:%Y-%m-%d}"
        end = f"{df.index[-1]:%Y-%m-%d}"

    ax.text(
        0.0, -0.13,
        f"数据来源：akshare（ETF 日频前复权）　区间：{start} ~ {end}　"
        f"成本假设：佣金万3 + 滑点万1（单边，ETF 免印花税）",
        transform=ax.transAxes, fontsize=7.8, color="#777777",
    )


# ==================================================== 图 8：因子 IC ====
def plot_ic_series(ic: pd.Series, save_path: Optional[Path] = None) -> Path:
    """
    逐期 RankIC 柱状图 + 12 期滚动均值。

    怎么看这张图：柱子大多在 0 以上，说明打分高的后来确实涨得多；
    如果正负参半，说明这个因子时灵时不灵，超额更多来自趋势过滤那一层。
    滚动均值的线是为了压住噪声 —— 单期 IC 在 4 只标的的池子里太跳了。
    """
    save_path = save_path or (config.FIGURE_DIR / "factor_ic.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    ic = ic.dropna()
    fig, ax = plt.subplots(figsize=(12, 3.8))

    pos = ic[ic >= 0]
    neg = ic[ic < 0]
    ax.bar(pos.index, pos.values, width=5, color=C_BUY, alpha=0.55, linewidth=0, label="IC 为正")
    ax.bar(neg.index, neg.values, width=5, color=C_SELL, alpha=0.55, linewidth=0, label="IC 为负")

    roll = ic.rolling(12, min_periods=4).mean()
    ax.plot(roll.index, roll.values, color="#1F3A5F", linewidth=1.5, label="12 期滚动均值")
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.axhline(ic.mean(), color="#B7950B", linewidth=1.0, linestyle="--",
               label=f"全样本均值 {ic.mean():+.3f}")

    ax.set_title("动量因子 RankIC（正 = 打分高的标的后来确实涨得多）",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("RankIC")
    ax.set_ylim(-1.05, 1.05)
    ax.legend(loc="lower left", fontsize=9, ncol=4)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    _footnote(ax, pd.DataFrame(index=ic.index))
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ================================================ 图 9：分层回测 ====
def plot_layered(layered: pd.DataFrame, save_path: Optional[Path] = None) -> Path:
    """
    高分组 / 低分组 / 多空 三条净值。

    这张图的用途只有一个：证明"分数高"和"后来涨得好"之间有单调关系。
    如果三条线缠在一起，那这个因子的排序能力就不成立，得如实写。
    组内等权、不扣成本，属于因子检验，不是可交易策略。
    """
    save_path = save_path or (config.FIGURE_DIR / "factor_layered.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.plot(layered.index, layered["高分组净值"], color=C_STRATEGY, linewidth=1.7,
            label="高分组（打分前 2 名，等权）")
    ax.plot(layered.index, layered["低分组净值"], color=C_SELL, linewidth=1.5,
            label="低分组（打分后 2 名，等权）")
    ax.plot(layered.index, layered["多空净值"], color="#1F3A5F", linewidth=1.3,
            linestyle="--", label="多空净值（高分 / 低分）")
    ax.axhline(1.0, color="#555555", linewidth=0.8, linestyle=(0, (5, 4)))

    ax.set_title("分层回测：按动量打分分组后的净值（组内等权，未扣成本）",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("净值（起点 = 1.0）")
    ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    _footnote(ax, layered)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ============================================ 图 10：逐年收益 ====
def plot_yearly(yearly: pd.DataFrame, save_path: Optional[Path] = None) -> Path:
    """
    逐年收益对比柱状图，柱子上方标出当年超额。

    报告里只给一个全样本累计收益，很容易遮住"某一年输得很惨"。
    拆到年才看得清哪几年跑输。这种图答辩时反而加分 ——
    说明自己知道哪里不好，而不是只挑好看的数字讲。
    """
    save_path = save_path or (config.FIGURE_DIR / "yearly_returns.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    labels = list(yearly["年份"])
    x = np.arange(len(labels))
    w = 0.38

    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.bar(x - w / 2, yearly["策略"], width=w, color=C_STRATEGY, alpha=0.85, label="策略")
    has_bench = "沪深300" in yearly.columns
    if has_bench:
        ax.bar(x + w / 2, yearly["沪深300"], width=w, color=C_BENCH, alpha=0.85,
               label=f"基准（{config.CODE_NAME[config.BENCHMARK]}）")
    ax.axhline(0, color="#333333", linewidth=0.8)

    # 超额标在柱子上方，正的红字、负的绿字，和 A 股习惯一致
    if "超额" in yearly.columns:
        tops = yearly["策略"].abs().max()
        if has_bench:
            tops = max(tops, yearly["沪深300"].abs().max())
        for xi, exc, s in zip(x, yearly["超额"], yearly["策略"]):
            color = C_BUY if exc >= 0 else C_SELL
            y = max(float(s), 0.0) + float(tops) * 0.05
            ax.text(xi, y, f"{exc:+.1%}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("逐年收益：策略 vs 基准（柱上标的是当年超额）",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("年度收益率")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ====================================== 图 11：滚动 12 个月超额 ====
def plot_rolling_excess(rolling: pd.DataFrame, save_path: Optional[Path] = None) -> Path:
    """
    滚动 12 个月超额收益曲线。

    横轴每一天都回头看一年，所以每个点都是"如果一年前买入，到现在比
    基准多赚了多少"。零轴以上越连续，说明超额越稳；只有一两段鼓起来，
    说明超额靠的是某一次行情。
    """
    save_path = save_path or (config.FIGURE_DIR / "rolling_excess.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    s = rolling["超额"].dropna()
    fig, ax = plt.subplots(figsize=(12, 3.8))

    ax.fill_between(s.index, s.values, 0, where=(s.values >= 0), color=C_BUY,
                    alpha=0.22, linewidth=0)
    ax.fill_between(s.index, s.values, 0, where=(s.values < 0), color=C_SELL,
                    alpha=0.22, linewidth=0)
    ax.plot(s.index, s.values, color="#1F3A5F", linewidth=1.2)
    ax.axhline(0, color="#333333", linewidth=0.9)

    ax.set_title("滚动 12 个月超额收益（策略 − 基准，任一交易日回看一年）",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("超额收益")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    _footnote(ax, pd.DataFrame(index=s.index))
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ================================== 图 12：成交延迟敏感性 ====
def plot_delay_sensitivity(delay: pd.DataFrame, save_path: Optional[Path] = None) -> Path:
    """
    成交延迟 0 / 1 / 2 个交易日下的年化收益与夏普。

    画成左右两个子图而不是双轴 —— 年化收益是百分比、夏普是倍数，
    叠在一张图上两套刻度会让人误读，标注也会互相压住。分开画反而更清楚。
    """
    save_path = save_path or (config.FIGURE_DIR / "delay_sensitivity.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(delay))
    labels = [f"T+{int(v) + 1}\n（延迟 {int(v)} 日）" for v in delay["成交延迟（交易日）"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # 左：年化收益率
    bars = ax1.bar(x, delay["年化收益率"], width=0.52, color=C_STRATEGY, alpha=0.85)
    ax1.set_ylabel("年化收益率")
    ax1.yaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax1.set_ylim(0, max(float(delay["年化收益率"].max()) * 1.28, 0.05))
    for b, v in zip(bars, delay["年化收益率"]):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2%}",
                 ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#7B241C")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_title("年化收益率：延迟一天少赚多少", fontsize=11.5, fontweight="bold", pad=8)
    ax1.grid(axis="y", alpha=0.35)

    # 右：夏普比率
    ax2.plot(x, delay["夏普比率"], color="#1F3A5F", marker="o", markersize=7, linewidth=2.0)
    ax2.set_ylabel("夏普比率")
    ax2.set_ylim(0, max(float(delay["夏普比率"].max()) * 1.45, 0.3))
    for xi, v in zip(x, delay["夏普比率"]):
        ax2.annotate(f"{v:.2f}", xy=(xi, v), xytext=(0, 12), textcoords="offset points",
                     ha="center", fontsize=10.5, color="#1F3A5F", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_title("夏普比率：稳定性掉得比收益更快", fontsize=11.5, fontweight="bold", pad=8)
    ax2.grid(axis="y", alpha=0.35)

    fig.suptitle("成交延迟敏感性（横轴是成交比信号晚几个交易日）",
                 fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ============================================ 一次画完全部分析图 ====
def plot_analysis(out: Dict[str, object], verbose: bool = True) -> List[Path]:
    """
    把因子检验那五张图一次画完。main.py 的 run 命令在第 6 步调这个。

    Args:
        out: analysis.run_analysis() 的返回值
    """
    _apply_style()
    setup_chinese_font(verbose=False)

    paths: List[Path] = []
    jobs = [
        ("因子IC", lambda: plot_ic_series(out["ic"])),
        ("分层回测", lambda: plot_layered(out["layered"])),
        ("逐年收益", lambda: plot_yearly(out["yearly"])),
        ("滚动超额", lambda: plot_rolling_excess(out["rolling"])),
        ("延迟敏感性", lambda: plot_delay_sensitivity(out["delay"])),
    ]
    for name, fn in jobs:
        try:
            p = fn()
            paths.append(p)
            if verbose:
                print(f"  [图] {p.relative_to(config.ROOT_DIR)}")
        except Exception as exc:      # 单张图出错不该拖垮整条流水线
            if verbose:
                print(f"  [跳过] {name} 图生成失败：{exc}")
    return paths


def plot_all(
    result,
    metrics_dict: Optional[Dict[str, float]] = None,
    mdd_info: Optional[Dict] = None,
    grid_df: Optional[pd.DataFrame] = None,
    cost_results: Optional[Dict[str, Dict[str, float]]] = None,
    warmup_date=None,
    params=None,
    verbose: bool = True,
) -> List[Path]:
    """
    一次性生成全部图表。main.py 的 run 命令调这个。

    Args:
        result: BacktestResult
        metrics_dict: 全样本指标（用来取回撤信息）
        mdd_info: 回撤明细
        grid_df: 参数网格结果，给了才画热力图
        cost_results: 成本敏感性结果，给了才画成本图
        params: 实际采用的策略参数，用来在热力图上标红框

    Returns:
        生成的文件路径列表
    """
    _apply_style()
    setup_chinese_font(verbose=verbose)

    paths: List[Path] = []

    if mdd_info is None:
        from metrics import max_drawdown_detail
        mdd_info = max_drawdown_detail(result.daily["nav"])

    # 图 1：全样本净值
    p = plot_nav_full(result.daily, result.weights, mdd_info)
    paths.append(p)
    if verbose:
        print(f"  [图] {p.relative_to(config.ROOT_DIR)}")

    # 图 2：样本内外
    ins = result.slice(*config.IN_SAMPLE)
    oos = result.slice(*config.OUT_SAMPLE)
    p = plot_nav_is_oos(ins.daily, oos.daily, ins.weights, oos.weights)
    paths.append(p)
    if verbose:
        print(f"  [图] {p.relative_to(config.ROOT_DIR)}")

    # 图 3：回撤
    p = plot_drawdown(result.daily["nav"], mdd_info)
    paths.append(p)
    if verbose:
        print(f"  [图] {p.relative_to(config.ROOT_DIR)}")

    # 图 4：参数热力图（有网格结果才画）
    if grid_df is not None and not grid_df.empty:
        sel = None
        if params is not None:
            sel = {
                "ret_short": params.ret_short,
                "ret_long": params.ret_long,
                "ma_window": params.ma_window,
            }
        p = plot_param_heatmap(grid_df, selected=sel)
        if p is not None:
            paths.append(p)
            if verbose:
                print(f"  [图] {p.relative_to(config.ROOT_DIR)}")

    # 图 5：成本敏感性
    if cost_results:
        p = plot_cost_sensitivity(cost_results)
        paths.append(p)
        if verbose:
            print(f"  [图] {p.relative_to(config.ROOT_DIR)}")

    # 图 6：月度收益
    p = plot_monthly_returns(result.daily["nav"])
    if p is not None:
        paths.append(p)
        if verbose:
            print(f"  [图] {p.relative_to(config.ROOT_DIR)}")

    return paths


# ============================================================ 图 7 ====
def plot_preset_compare(
    curves: Dict[str, pd.Series],
    bench: Optional[pd.Series] = None,
    stats: Optional[Dict[str, Dict[str, float]]] = None,
    preset_labels: Optional[Dict[str, str]] = None,
    title: str = "三套参数预设 · 样本内归一化净值对比",
    save_path: Optional[Path] = None,
) -> Path:
    """
    把几套参数预设的净值画在一张图上，回答"参数是怎么定的"。

    这张图是给答辩用的。作业评分里"策略设计逻辑"占 50%，光说"我做了网格
    搜索"没有说服力，得让人看见：最初设计的 MA20 方案在 2018-2022 基本贴着
    1.0 横盘，换成 MA120 之后才真正跑起来。一眼能看懂，比贴一张 192 行的表强。

    Args:
        curves: {预设名: 归一化净值 Series}，index 是 DatetimeIndex，
                每条都从 1.0 起算（调用方负责归一化，这里不猜起点）
        bench: 基准的归一化净值，给了就画一条灰色参照线
        stats: {预设名: {指标名: 数值}}，给了就在右下角附一个小指标框，
               省得观众在"图好不好看"和"夏普是多少"之间来回问
        preset_labels: {预设名: 中文标签}，不给就用 presets.PRESETS 里的标签
        title: 图标题
        save_path: 保存路径，默认 output/figures/preset_nav.png

    Returns:
        生成的图片路径
    """
    from presets import PRESET_LINESTYLE, PRESETS

    # 这个函数可以被 run_report.py 直接调用，不经过 plot_all，
    # 所以不能指望别人先设好字体和样式，这里自己设一遍。
    _apply_style()
    setup_chinese_font(verbose=False)

    save_path = save_path or (config.FIGURE_DIR / "preset_nav.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not curves:
        raise ValueError("curves 是空的，没有东西可画")

    # 没有显式给标签，就从 presets 里查；查不到就退回用 key 本身，
    # 这样临时加一套实验参数也不会因为没登记而报错。
    if preset_labels is None:
        preset_labels = {k: PRESETS.get(k, (k, None))[0] for k in curves}

    fig, ax = plt.subplots(figsize=(12, 5.6))

    # ---- 起点 1.0 参考线 ----
    ax.axhline(1.0, color="#555555", linewidth=0.8, linestyle=(0, (5, 4)), zorder=1)

    # ---- 基准先画，压在策略线下面当背景参照 ----
    if bench is not None and len(bench.dropna()) > 1:
        b = bench.dropna()
        ax.plot(b.index, b, color=C_BENCH, linewidth=1.3, zorder=2,
                label=f"基准（{config.CODE_NAME[config.BENCHMARK]}）")

    # ---- 三套预设 ----
    for name, nav in curves.items():
        if nav is None or len(nav.dropna()) < 2:
            continue
        s = nav.dropna()
        style = PRESET_LINESTYLE.get(name, {"color": "#333333", "linestyle": "-", "linewidth": 1.6})
        ax.plot(s.index, s, zorder=3, label=preset_labels.get(name, name), **style)

    # ---- 期末净值标注，直接标在线的末端 ----
    # 只标策略线，不标基准，否则数字挤在一起。字体颜色跟线走，方便对上。
    for name, nav in curves.items():
        if nav is None or len(nav.dropna()) < 2:
            continue
        s = nav.dropna()
        style = PRESET_LINESTYLE.get(name, {"color": "#333333"})
        ax.annotate(
            f"{float(s.iloc[-1]):.2f}",
            xy=(s.index[-1], float(s.iloc[-1])),
            xytext=(7, 0), textcoords="offset points",
            color=style["color"], fontsize=9.5, fontweight="bold", va="center",
        )

    # ---- 右下角指标小框 ----
    # 用 transAxes 定位在左下角，避开左侧图例。
    # 这里刻意不用 monospace 字体做列对齐：等宽字体（DejaVu Sans Mono）没有中文字形，
    # 中文会变成方框。改成"名称 · 年化 · 夏普 · 回撤"的单行文本，不做列对齐，
    # 换行即对齐，中文和数字都能正常显示。
    if stats:
        lines = []
        for name in curves:
            st = stats.get(name)
            if not st:
                continue
            lines.append(
                f"{preset_labels.get(name, name)}　"
                f"年化 {st.get('年化收益率', float('nan')):.2%}　"
                f"夏普 {st.get('夏普比率', float('nan')):.2f}　"
                f"回撤 {st.get('最大回撤', float('nan')):.2%}"
            )
        if lines:
            ax.text(
                0.28, 0.035, "\n".join(lines),
                transform=ax.transAxes, fontsize=8.4,
                color="#333333", va="bottom", ha="left", linespacing=1.6,
                bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                          edgecolor=C_GRID, linewidth=0.8, alpha=0.92),
                zorder=6,
            )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("净值（起点 = 1.0）")
    ax.legend(loc="upper left", fontsize=9)

    # 横轴范围取所有曲线的并集，防止某套预设少几天被裁掉
    all_idx = [s.dropna().index for s in curves.values() if s is not None and len(s.dropna()) > 1]
    if all_idx:
        start = min(i[0] for i in all_idx)
        end = max(i[-1] for i in all_idx)
        ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # 脚注复用一个 Series 的索引取区间，_footnote 只用到 .index 和 len()
    _footnote(ax, next(iter(curves.values())))

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ============================================================== 自检 ====
if __name__ == "__main__":
    from data_loader import build_panel
    from strategy import generate_signals
    from backtest import run_backtest
    from metrics import max_drawdown_detail

    print("=" * 62)
    print("绘图层自检")
    print("=" * 62)

    panel = build_panel()
    w, _ = generate_signals(panel, config.DEFAULT_PARAMS)
    res = run_backtest(panel, w)
    mdd = max_drawdown_detail(res.daily["nav"])

    buys, sells = find_switch_points(res.weights)
    print(f"\n关键买卖点：转入风险资产 {len(buys)} 次，转入防御 {len(sells)} 次")

    paths = plot_all(res, mdd_info=mdd)
    print(f"\n共生成 {len(paths)} 张图")
    for p in paths:
        size = p.stat().st_size / 1024
        print(f"  {p.name:<24s} {size:7.1f} KB")

    print("\n自检通过。")


# ============================================================ 兜底 ====
# 导入本模块时就把中文字体设好。
#
# 原因：plot_all() 里面会调 setup_chinese_font()，但每个 plot_xxx() 都是
# 公开函数，脚本里单独调其中一张（比如只画样本内净值）时不会经过 plot_all，
# 字体就没设上，图上中文全成方框，而且只在 savefig 时冒一句 Glyph missing
# 的警告，很容易漏看。这个坑真踩过，所以在模块导入时兜一次底。
# 重复调用没有副作用，plot_all(verbose=True) 仍会再打印一次用的哪个字体。
setup_chinese_font(verbose=False)
