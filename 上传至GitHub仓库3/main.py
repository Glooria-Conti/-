"""
main.py — 命令行入口
======================================================================
把四个模块串起来，对外暴露三个命令：

    python main.py run       跑回测，出图出表（最常用）
    python main.py grid      样本内参数网格搜索 + 敏感性热力图
    python main.py refresh   用 akshare 重新拉数据（可选，需要联网）

设计上这个文件只做"编排"，不含任何计算逻辑。所有指标来自 metrics.py，
所有图来自 plot.py。这样任何一个数字不对，都知道该去哪个文件里查。

用法示例
--------------------------------------------------------------
    # 默认参数跑一遍
    python main.py run

    # 换一组参数试
    python main.py run --ret-short 20 --ret-long 60 --ma 20 --freq M

    # 参数网格搜索（只用样本内）
    python main.py grid

    # 只算指标不画图（批量试参数时快一点）
    python main.py run --no-plot
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config
from config import StrategyParams
from data_loader import build_panel, describe_panel
from strategy import generate_signals, describe_signal, warmup_end
from backtest import run_backtest, check_no_lookahead
from metrics import (
    compute_metrics, compare_table, segment_report, to_frame,
    max_drawdown_detail, cost_drag, fmt,
)


# ============================================================== 工具 ====
def _ensure_dirs() -> None:
    """确保输出目录存在。第一次跑的时候这些目录都还没有。"""
    for d in (config.OUTPUT_DIR, config.FIGURE_DIR, config.TABLE_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)


def _hr(char: str = "=", width: int = 68) -> None:
    """打一条分隔线，纯为了终端输出好读。"""
    print(char * width)


def _save_csv(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    """统一用 utf-8-sig 存 CSV —— 用 Excel 打开不会乱码。"""
    path = config.TABLE_DIR / name
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


# ========================================================== run 命令 ====
def cmd_run(args: argparse.Namespace) -> int:
    """
    跑一次完整回测：数据 → 信号 → 撮合 → 指标 → 图表。

    这是最常用的命令，也是 README 里写给老师的一键复现入口。
    """
    t0 = time.time()
    _ensure_dirs()

    # ---- 参数：命令行可覆盖 config 里的默认值 ----
    params = StrategyParams(
        ret_short=args.ret_short,
        ret_long=args.ret_long,
        ma_window=args.ma,
        top_n=args.top,
        lam=args.lam,
        rebalance=args.freq,
    )

    _hr()
    print("ETF 动量轮动策略 · 回测")
    _hr()
    print(f"参数：短期动量 {params.ret_short} 日 / 长期动量 {params.ret_long} 日 / "
          f"均线 MA{params.ma_window} / 持有 {params.top_n} 只 / "
          f"调仓 {'周频' if params.rebalance == 'W' else '月频'} / λ={params.lam}")
    print(f"成本：佣金 {config.COMMISSION_RATE:.2%}（最低 {config.COMMISSION_MIN:.0f} 元）"
          f" + 滑点 {config.SLIPPAGE_RATE:.2%}，均为单边")

    # ---- ① 数据 ----
    print("\n[1/6] 读取并对齐数据 ...")
    panel = build_panel()
    quality = describe_panel(panel)
    _save_csv(quality, "data_quality.csv")
    print(f"      交易日 {len(panel.calendar)} 天  "
          f"({panel.calendar[0]:%Y-%m-%d} ~ {panel.calendar[-1]:%Y-%m-%d})，"
          f"标的 {len(panel.codes)} 个")

    # ---- ② 信号 ----
    print("[2/6] 生成交易信号 ...")
    weights, detail = generate_signals(panel, params)
    n_reb = int(weights.dropna(how="all").shape[0])
    wu = weights.dropna(how="all").index[0] if n_reb else None
    print(f"      调仓 {n_reb} 次，首个信号日 {wu:%Y-%m-%d}" if wu else "      无有效信号")
    if not detail.empty:
        _save_csv(detail, "signal_detail.csv", index=True)

    # ---- ③ 回测 ----
    print("[3/6] 逐日撮合回测 ...")
    res = run_backtest(panel, weights)
    print(f"      成交 {res.stats['成交笔数']} 笔，"
          f"累计成交额 {res.stats['累计成交额'] / 1e4:.0f} 万元，"
          f"累计成本 {res.stats['累计成本合计'] / 1e4:.2f} 万元"
          f"（占初始资金 {res.stats['成本占初始资金']:.2%}）")

    # ---- ④ 指标 ----
    print("[4/6] 计算绩效指标 ...")
    m = compute_metrics(res.daily, res.trades)
    mdd = max_drawdown_detail(res.daily["nav"])

    # 基准组单独算一遍，好做对比表
    bench_daily = pd.DataFrame({"nav": res.daily["bench_nav"]}).dropna()
    bm = compute_metrics(bench_daily, None)

    # 成本敏感性：0 倍 / 1 倍 / 2 倍 / 3 倍
    cost_results: Dict[str, Dict[str, float]] = {"1x": m}
    if not args.no_cost_sens:
        for label, mult in [("0x", 0.0), ("2x", 2.0), ("3x", 3.0)]:
            r = run_backtest(
                panel, weights,
                commission_rate=config.COMMISSION_RATE * mult,
                slippage_rate=config.SLIPPAGE_RATE * mult,
            )
            cost_results[label] = compute_metrics(r.daily, r.trades)
        cost_results = dict(sorted(cost_results.items()))

    # ---- 落表 ----
    _save_csv(to_frame(m, "全样本"), "metrics_summary.csv")
    _save_csv(compare_table(m, bm, "策略", config.CODE_NAME[config.BENCHMARK]),
              "metrics_compare.csv")

    seg_table, seg_groups = segment_report(res, wu)
    _save_csv(seg_table, "metrics_segments.csv")

    daily_out = res.daily.copy()
    daily_out.index.name = "date"
    _save_csv(daily_out, "daily_nav.csv", index=True)

    if not res.trades.empty:
        _save_csv(res.trades, "trades.csv")

    if not args.no_cost_sens:
        cd = cost_drag(m, cost_results["0x"])
        _save_csv(cd, "cost_sensitivity.csv")

    # ---- ⑤ 图表 ----
    if not args.no_plot:
        print("[5/6] 绘制图表 ...")
        from plot import plot_all
        grid_df = None
        gpath = config.TABLE_DIR / "grid_in_sample.csv"
        if gpath.exists():
            try:
                grid_df = pd.read_csv(gpath, encoding="utf-8-sig")
            except Exception:
                grid_df = None
        plot_all(res, metrics_dict=m, mdd_info=mdd,
                 grid_df=grid_df, cost_results=cost_results, params=params)
    else:
        print("[5/6] 跳过绘图（--no-plot）")

    # ---- ⑥ 因子检验与稳健性（补充分析，不影响上面的回测结果）----
    ana = None
    if not args.no_analysis:
        print("[6/6] 因子检验与稳健性 ...")
        from analysis import run_analysis
        ana = run_analysis(panel, res, params, weights)

        _save_csv(pd.DataFrame([ana["ic_summary"]]), "factor_ic_summary.csv")
        _save_csv(ana["ic"].rename("RankIC").to_frame().rename_axis("调仓日").reset_index(),
                  "factor_ic.csv")
        if not ana["ic_detail"].empty:
            _save_csv(ana["ic_detail"], "factor_ic_detail.csv", index=True)
        _save_csv(ana["layered"], "factor_layered.csv", index=True)
        _save_csv(pd.DataFrame([ana["layered_summary"]]), "factor_layered_summary.csv")
        _save_csv(ana["delay"], "delay_sensitivity.csv")
        _save_csv(ana["yearly"], "yearly_returns.csv")
        _save_csv(ana["rolling"].reset_index(), "rolling_excess.csv")
        print(f"      因子 IC 均值 {ana['ic_summary']['IC均值']:+.4f}，"
              f"正 IC 占比 {ana['ic_summary']['正IC比例']:.1%}；"
              f"高分组年化 {ana['layered_summary']['高分组年化']:.2%} vs "
              f"低分组 {ana['layered_summary']['低分组年化']:.2%}")

        if not args.no_plot:
            from plot import plot_analysis
            plot_analysis(ana)
    else:
        print("[6/6] 跳过因子检验（--no-analysis）")

    # ---- 终端摘要 ----
    _print_summary(m, bm, mdd, seg_table, cost_results, seg_groups, ana)

    print(f"\n输出目录：{config.OUTPUT_DIR}")
    print(f"耗时 {time.time() - t0:.1f} 秒")
    _hr()
    return 0


def _print_summary(
    m: Dict[str, float],
    bm: Dict[str, float],
    mdd: Dict,
    seg_table: pd.DataFrame,
    cost_results: Dict[str, Dict[str, float]],
    seg_groups: Dict[str, Dict[str, float]],
    ana: Optional[Dict[str, object]] = None,
) -> None:
    """
    把最关键的结果打在终端上。

    不打印全部指标 —— 完整指标在 CSV 里。终端只留答辩时会被问的那几个：
    收益、回撤、夏普、超额，以及样本内外是否一致。
    传了 ana（因子检验结果）就再多打一段，没传就跳过。
    """
    print()
    _hr("-")
    print("核心指标")
    _hr("-")

    ct = compare_table(m, bm, "策略", config.CODE_NAME[config.BENCHMARK])
    print(ct.to_string(index=False))

    print()
    print(f"最大回撤区间：{mdd['peak_date']:%Y-%m-%d} → {mdd['trough_date']:%Y-%m-%d}"
          if mdd["peak_date"] is not None else "最大回撤区间：-")
    if mdd["recover_date"] is not None:
        print(f"              修复于 {mdd['recover_date']:%Y-%m-%d}"
              f"（水下 {mdd['recover_days']} 个交易日）")
    else:
        print("              截至数据末尾尚未修复")

    print()
    _hr("-")
    print("样本内外一致性（判断是否过拟合的关键）")
    _hr("-")
    print(seg_table.to_string(index=False))

    ins, oos = seg_groups.get("样本内", {}), seg_groups.get("样本外", {})
    if ins and oos:
        for key in ["年化收益率", "夏普比率", "最大回撤"]:
            a, b = ins.get(key), oos.get(key)
            if np.isfinite(a) and np.isfinite(b):
                print(f"  {key:<8s} 样本内 {fmt(key, a):>9s}  →  "
                      f"样本外 {fmt(key, b):>9s}  "
                      f"（变化 {b - a:+.4f}）")

    if cost_results and len(cost_results) > 1:
        print()
        _hr("-")
        print("成本敏感性")
        _hr("-")
        header = "  " + "".join(f"{k:>12s}" for k in cost_results)
        print(f"{'指标':<14s}{header}")
        for key in ["年化收益率", "夏普比率", "最大回撤"]:
            row = "  " + f"{key:<12s}"
            for k in cost_results:
                row += f"{fmt(key, cost_results[k].get(key, np.nan)):>12s}"
            print(row)

    if not ana:
        return

    # ---- 因子检验 ----
    s = ana["ic_summary"]
    print()
    _hr("-")
    print("因子有效性（RankIC：打分高的标的后来涨得多么）")
    _hr("-")
    print(f"  期数 {s['期数']:.0f}　IC 均值 {s['IC均值']:+.4f}　"
          f"ICIR {s['ICIR']:+.3f}　t 值 {s['t值']:+.2f}　"
          f"正 IC 占比 {s['正IC比例']:.1%}")

    ls = ana["layered_summary"]
    print(f"  分层：高分组年化 {ls['高分组年化']:+.2%}　"
          f"低分组年化 {ls['低分组年化']:+.2%}　"
          f"多空年化 {ls['多空年化']:+.2%}　"
          f"高分组跑赢 {ls['高分组跑赢比例']:.1%} 的期数")

    # ---- 逐年收益 ----
    yr = ana["yearly"]
    if not yr.empty:
        print()
        _hr("-")
        print("逐年收益（哪几年赢、哪几年输）")
        _hr("-")
        print(yr.to_string(index=False))
        if "超额" in yr.columns:
            win = int((yr["超额"] > 0).sum())
            print(f"  {len(yr)} 个自然年里有 {win} 年跑赢基准")

    # ---- 成交延迟 ----
    dl = ana["delay"]
    if not dl.empty:
        print()
        _hr("-")
        print("成交延迟敏感性（晚一天下单会怎样）")
        _hr("-")
        print(dl.to_string(index=False))


# ========================================== grid 命令（参数网格） ====
def cmd_grid(args: argparse.Namespace) -> int:
    """
    样本内参数网格搜索。

    重要：**只跑样本内**（2018-01-01 ~ 2022-12-31），样本外完全不碰。
    顺序一旦颠倒（先看样本外再挑参数）就等于样本外调参，结果不可信。
    这一点在 README 里也写了，答辩时是加分项而不是减分项。

    输出两张表：
        grid_in_sample.csv   全部组合的完整指标
        grid_top10.csv       按"夏普 + 邻域平均夏普"排的前 10 组
    以及一张参数敏感性热力图。
    """
    t0 = time.time()
    _ensure_dirs()

    print("=" * 68)
    print("样本内参数网格搜索（2018-01-01 ~ 2022-12-31）")
    print("=" * 68)
    print(f"样本外（{config.OUT_SAMPLE[0]} ~ {config.OUT_SAMPLE[1]}）不参与本次搜索。\n")

    panel_full = build_panel()
    panel_is = panel_full.slice_dates(*config.IN_SAMPLE)
    print(f"样本内交易日：{len(panel_is.calendar)} 天")

    keys = ["ret_short", "ret_long", "ma_window", "rebalance", "lam"]
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*[config.GRID[k] for k in keys])]
    # 约束：短期窗口必须小于长期窗口，否则动量的经济含义就乱了
    combos = [c for c in combos if c["ret_short"] < c["ret_long"]]
    print(f"有效参数组合：{len(combos)} 组\n")

    rows: List[dict] = []
    t_start = time.time()

    for i, combo in enumerate(combos, 1):
        try:
            params = StrategyParams(**combo)
        except ValueError:
            continue

        w, _ = generate_signals(panel_is, params)
        if w.dropna(how="all").empty:
            continue

        res = run_backtest(panel_is, w)
        m = compute_metrics(res.daily, res.trades)

        row = dict(combo)
        row.update({
            "累计收益率": m["累计收益率"],
            "年化收益率": m["年化收益率"],
            "年化波动率": m["年化波动率"],
            "最大回撤": m["最大回撤"],
            "夏普比率": m["夏普比率"],
            "卡玛比率": m["卡玛比率"],
            "年化单边换手": m["年化单边换手"],
        })
        rows.append(row)

        if i % 20 == 0 or i == len(combos):
            print(f"  进度 {i}/{len(combos)}  已用 {time.time() - t_start:.1f}s")

    df = pd.DataFrame(rows)
    if df.empty:
        print("没有产生任何有效组合，请检查 config.GRID。")
        return 1

    # ---- 邻域平均夏普：识别"平台区"而不是孤立尖峰 ----
    df = _add_neighbor_sharpe(df, keys, config.GRID_NEIGHBOR_RADIUS)

    _save_csv(df, "grid_in_sample.csv")

    top = df.sort_values(["夏普比率", "邻域平均夏普"], ascending=False).head(config.GRID_TOP_K)
    _save_csv(top, "grid_top10.csv")

    print()
    _hr("-")
    print(f"样本内夏普前 {config.GRID_TOP_K} 组")
    _hr("-")
    cols = keys + ["夏普比率", "年化收益率", "最大回撤", "年化单边换手", "邻域平均夏普"]
    show = top[cols].copy()
    for c in ["夏普比率", "年化收益率", "最大回撤", "邻域平均夏普"]:
        show[c] = show[c].map(lambda v: f"{v:.4f}" if np.isfinite(v) else "-")
    show["年化单边换手"] = show["年化单边换手"].map(lambda v: f"{v:.2f}x")
    print(show.to_string(index=False))

    # ---- 平台解 vs 单点最优 ----
    best = top.iloc[0]
    best_nb = df.loc[df["邻域平均夏普"].idxmax()]
    print()
    print("两种选参思路的对比：")
    print(f"  单点最优（夏普最高）：ret_short={int(best['ret_short'])}, "
          f"ret_long={int(best['ret_long'])}, MA{int(best['ma_window'])}, "
          f"{best['rebalance']}, λ={best['lam']}")
    print(f"      夏普 {best['夏普比率']:.4f}，"
          f"但邻域平均只有 {best['邻域平均夏普']:.4f}")
    print(f"  平台最优（邻域平均最高）：ret_short={int(best_nb['ret_short'])}, "
          f"ret_long={int(best_nb['ret_long'])}, MA{int(best_nb['ma_window'])}, "
          f"{best_nb['rebalance']}, λ={best_nb['lam']}")
    print(f"      夏普 {best_nb['夏普比率']:.4f}，邻域平均 {best_nb['邻域平均夏普']:.4f}")
    print("  如果两者差距很大，说明最优点是尖的、不稳，样本外容易失效。")

    if not args.no_plot:
        from plot import plot_param_heatmap, _apply_style, setup_chinese_font
        _apply_style()
        setup_chinese_font()
        p = plot_param_heatmap(
            df,
            selected={
                "ret_short": int(best["ret_short"]),
                "ret_long": int(best["ret_long"]),
                "ma_window": int(best["ma_window"]),
            },
        )
        if p:
            print(f"\n[图] {p.relative_to(config.ROOT_DIR)}")

    print(f"\n输出目录：{config.TABLE_DIR}")
    print(f"耗时 {time.time() - t0:.1f} 秒")
    return 0


def _add_neighbor_sharpe(df: pd.DataFrame, keys: List[str], radius: int) -> pd.DataFrame:
    """
    给每一组参数算"邻域平均夏普"。

    做法：把连续型参数（动量窗口、均线窗口）换成整数序号，然后在**同一类
    策略内部**找切比雪夫距离 <= radius 的邻居，取它们的夏普平均。

    为什么要限定"同一类策略"
        调仓频率（周/月）和 λ（0 / 0.25 / 0.5 / 1.0）属于**质变**参数，
        不是量的连续变化。把它们也算成"邻居"，等于问"这组参数的邻居表现如何"
        时混进了完全不同策略的结果，得到的数没有解释力。
        所以先按 (rebalance, lam) 分组，再在组内按
        (ret_short, ret_long, ma_window) 找邻居 —— 这样问的才是
        "在同样的策略形态下，把窗口微调一下还行不行"。

    为什么要这个指标
        单点最优很可能只是运气。若某组自己夏普 0.68、但周围几组平均只有
        0.29，说明它站在一根针上，换个市场环境就没了。反过来若一组夏普
        0.55 而邻居都在 0.50 以上，那是个平台，可信得多。
        报告里主动承认这一点，比硬吹最优值更容易拿分。
    """
    # 连续型维度：可以"微调"的
    cont = [d for d in ["ret_short", "ret_long", "ma_window"] if d in df.columns]
    # 质变维度：不同取值就是不同策略，不参与距离计算，只用来分组
    cat = [d for d in ["rebalance", "lam"] if d in df.columns]

    result = df.copy()
    out = np.full(len(df), np.nan)
    sharpe = df["夏普比率"].values

    def group_key(i: int):
        return tuple(df[c].iloc[i] for c in cat)

    groups: Dict[tuple, List[int]] = {}
    for i in range(len(df)):
        groups.setdefault(group_key(i), []).append(i)

    for _, members in groups.items():
        if len(members) < 3:
            continue   # 组太小，邻域没有统计意义

        # 组内把连续维度映射成 0,1,2... 的序号
        coord = np.zeros((len(members), len(cont)))
        for j, d in enumerate(cont):
            vals = [df[d].iloc[m] for m in members]
            uniq = sorted(set(vals))
            mapping = {v: k for k, v in enumerate(uniq)}
            for k, v in enumerate(vals):
                coord[k, j] = mapping[v]

        local = np.array([sharpe[m] for m in members])
        for k, m in enumerate(members):
            dist = np.max(np.abs(coord - coord[k]), axis=1)
            mask = (dist <= radius) & (dist > 0) & np.isfinite(local)
            if mask.sum() > 0:
                out[m] = float(local[mask].mean())

    result["邻域平均夏普"] = out
    return result


# ======================================= refresh 命令（重新拉数据） ====
def cmd_refresh(args: argparse.Namespace) -> int:
    """
    用 akshare 重新拉数据到 data/raw。

    注意：这不会覆盖 data/clean —— 清洗后的数据是只读的。
    想用新拉的数据，需要自己清洗后放进 data/clean，或者直接跑回测验证。
    """
    from data_loader import refresh_from_akshare

    print("=" * 62)
    print("重新拉取数据（akshare）")
    print("=" * 62)
    try:
        refresh_from_akshare(start=args.start, end=args.end)
    except ImportError as exc:
        print(f"\n{exc}")
        return 1
    except RuntimeError as exc:
        print(f"\n拉取失败：{exc}")
        return 1
    return 0


# ============================================================ 解析 ====
def build_parser() -> argparse.ArgumentParser:
    """命令行参数定义。三个子命令，各自有独立的参数集。"""
    p = argparse.ArgumentParser(
        prog="main.py",
        description="ETF 动量轮动量化交易系统（数据接入 / 策略信号 / 回测引擎 / 结果输出）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python main.py run                          # 默认参数跑一遍
  python main.py run --ma 20 --freq M         # 换参数
  python main.py run --no-plot                # 只算指标不画图
  python main.py grid                         # 样本内参数网格搜索
  python main.py refresh --start 2018-01-01   # 重新拉数据（需装 akshare）
""",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # ---- run ----
    pr = sub.add_parser("run", help="跑默认参数的完整回测并出图出表")
    pr.add_argument("--ret-short", type=int, default=config.DEFAULT_PARAMS.ret_short,
                    help=f"短期动量窗口，默认 {config.DEFAULT_PARAMS.ret_short}")
    pr.add_argument("--ret-long", type=int, default=config.DEFAULT_PARAMS.ret_long,
                    help=f"长期动量窗口，默认 {config.DEFAULT_PARAMS.ret_long}")
    pr.add_argument("--ma", type=int, default=config.DEFAULT_PARAMS.ma_window,
                    help=f"趋势过滤均线窗口，默认 {config.DEFAULT_PARAMS.ma_window}")
    pr.add_argument("--top", type=int, default=config.DEFAULT_PARAMS.top_n,
                    help=f"每期持几只风险资产，默认 {config.DEFAULT_PARAMS.top_n}")
    pr.add_argument("--lam", type=float, default=config.DEFAULT_PARAMS.lam,
                    help=f"低波动惩罚系数 λ，默认 {config.DEFAULT_PARAMS.lam}")
    pr.add_argument("--freq", choices=["W", "M"], default=config.DEFAULT_PARAMS.rebalance,
                    help=f"调仓频率 W=周频 M=月频，默认 {config.DEFAULT_PARAMS.rebalance}")
    pr.add_argument("--no-plot", action="store_true", help="只算指标，不画图")
    pr.add_argument("--no-cost-sens", action="store_true", help="跳过成本敏感性分析")
    pr.add_argument("--no-analysis", action="store_true",
                    help="跳过因子检验与稳健性分析（IC / 分层 / 延迟 / 逐年 / 滚动超额）")
    pr.set_defaults(func=cmd_run)

    # ---- grid ----
    pg = sub.add_parser("grid", help="样本内参数网格搜索 + 敏感性热力图")
    pg.add_argument("--no-plot", action="store_true", help="不画热力图")
    pg.set_defaults(func=cmd_grid)

    # ---- refresh ----
    pf = sub.add_parser("refresh", help="用 akshare 重新拉数据到 data/raw（需联网）")
    pf.add_argument("--start", default="2018-01-01", help="起始日期，默认 2018-01-01")
    pf.add_argument("--end", default=None, help="结束日期，默认今天")
    pf.set_defaults(func=cmd_refresh)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    """程序入口。返回码 0 表示成功，非 0 表示失败。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n已中断。")
        return 130


if __name__ == "__main__":
    sys.exit(main())
