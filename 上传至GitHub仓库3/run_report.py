"""
run_report.py — 报告素材包生成器
======================================================================
一条命令，把写技术报告的同学要的东西全产出来：

    python run_report.py

产出四个文件：
    output/tables/preset_compare.csv   三套预设 × 样本内/样本外 的指标并列
    output/tables/metrics.json         当前默认参数的完整指标（机器可读）
    output/tables/numbers_trace.csv    数字追溯表：报告里每个数字从哪来
    output/figures/preset_nav.png      三套预设的样本内净值对比图

为什么要有这个脚本
--------------------------------------------------------------
技术报告是另一位组员写的。如果他自己去算指标，很容易和我这套代码算得
不一样 —— 夏普用不用无风险利率、年化用 252 还是自然天数、最大回撤用日频
还是月末，随便一处口径不同，数就对不上。老师一看到报告里的夏普和仓库
CSV 里的夏普不是一个数，整份报告的可信度就没了。

所以这里不是"给个数字"，而是给"数字 + 它出自哪个函数的哪一行"。
numbers_trace.csv 就是干这个的：任何一个数字被质疑，都能在 30 秒内
定位到代码位置并当场复算。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config
import metrics as M
import plot as P
from data_loader import build_panel
from presets import DEFAULT_PRESET, PRESETS, fingerprint, label_of, params_of
from strategy import generate_signals
from backtest import run_backtest


# 对比表里要展示的指标。只挑报告正文会引用的，不要把所有指标都塞进去，
# 表格列太多组员反而不想用。
_IS_KEYS: List[str] = ["累计收益率", "年化收益率", "最大回撤", "夏普比率", "年化单边换手"]


# ====================================================== 三套预设对比 ====
def build_preset_comparison(
    panel=None,
    names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    把几套预设各跑一遍，产出"样本内 / 样本外"并列的指标表。

    注意这里的分段方式：先在**全样本**上跑一次回测，再切片取样本内和
    样本外。不分别在两段上跑，是因为切片前后的持仓是连续的 —— 在
    2023-01-01 切一刀重新起跑，等于强行在那天清仓重建，会凭空多出一笔
    换手成本，两段数字就都不真实了。

    Args:
        panel: 价格面板，不给就自己读 data/clean
        names: 要对比哪几套预设，默认全部

    Returns:
        index = 预设中文标签，columns = 预设 / 指纹 / 样本内五项 / 样本外五项
    """
    if panel is None:
        panel = build_panel()
    names = names or list(PRESETS)

    rows: List[Dict[str, object]] = []

    for name in names:
        params = params_of(name)
        weights, _ = generate_signals(panel, params)
        result = run_backtest(panel, weights)

        # 全样本 -> 切成样本内 / 样本外（slice 会把净值重新归一到 1.0）
        ins = result.slice(*config.IN_SAMPLE)
        oos = result.slice(*config.OUT_SAMPLE)
        m_is = M.compute_metrics(ins.daily, ins.trades)
        m_oos = M.compute_metrics(oos.daily, oos.trades)

        row: Dict[str, object] = {
            "预设": label_of(name),
            "参数指纹": fingerprint(params),
        }
        # 样本内指标按原名字段，样本外加后缀，避免两组数字混在一列里
        for k in _IS_KEYS:
            row[k] = m_is.get(k, np.nan)
        for k in _IS_KEYS:
            row[f"{k}_样本外"] = m_oos.get(k, np.nan)
        rows.append(row)

    return pd.DataFrame(rows)


# ======================================================== 数字追溯表 ====
def build_numbers_trace(
    m_full: Dict[str, float],
    m_is: Dict[str, float],
    m_oos: Dict[str, float],
    cmp_df: pd.DataFrame,
    params,
) -> pd.DataFrame:
    """
    把报告正文里会出现的数字，逐个挂上"来源函数 + 复算方法"。

    这张表存在的意义：报告不是我写的，但里面的数字必须是我这套代码算的。
    有了它，组员引用数字时不用问我，老师质疑时也能当场复算。
    """
    fp = fingerprint(params)

    def find_preset(label_prefix: str, key: str):
        """从对比表里按标签前缀取某个预设的某个指标，取不到就返回 NaN。"""
        hit = cmp_df[cmp_df["预设"].astype(str).str.startswith(label_prefix)]
        if hit.empty:
            return np.nan
        return hit.iloc[0].get(key, np.nan)

    rows = [
        {
            "报告里的数字": "累计收益率（全样本）",
            "数值": f"{m_full['累计收益率']:.2%}",
            "来源函数": "metrics.compute_metrics → 累计收益率",
            "来源文件": "output/tables/metrics_summary.csv",
            "复算方法": "daily_nav.csv 最后一行 nav − 1（nav 已扣佣金与滑点）",
        },
        {
            "报告里的数字": "年化收益率（全样本）",
            "数值": f"{m_full['年化收益率']:.2%}",
            "来源函数": "metrics.annualized_return",
            "来源文件": "output/tables/metrics_compare.csv",
            "复算方法": "(1+累计收益率)^(252/区间收益数) − 1，几何年化，非算术均值×252",
        },
        {
            "报告里的数字": "年化波动率（全样本）",
            "数值": f"{m_full['年化波动率']:.2%}",
            "来源函数": "metrics.annualized_vol",
            "来源文件": "output/tables/metrics_compare.csv",
            "复算方法": "std(日收益, ddof=1) × √252",
        },
        {
            "报告里的数字": "最大回撤（全样本）",
            "数值": f"{m_full['最大回撤']:.2%}",
            "来源函数": "metrics.max_drawdown",
            "来源文件": "output/tables/metrics_compare.csv",
            "复算方法": "min(nav / 历史最高 nav − 1)，基于日频净值而非月末",
        },
        {
            "报告里的数字": "夏普比率（全样本）",
            "数值": f"{m_full['夏普比率']:.2f}",
            "来源函数": "metrics.sharpe_ratio",
            "来源文件": "output/tables/metrics_compare.csv",
            "复算方法": "(年化收益率 − 2%) / 年化波动率；rf 取 2%，口径写在 config.RISK_FREE_RATE",
        },
        {
            "报告里的数字": "基准年化收益率",
            "数值": f"{m_full.get('基准年化收益率', np.nan):.2%}",
            "来源函数": "metrics.annualized_return（传 bench_nav）",
            "来源文件": "output/tables/metrics_compare.csv",
            "复算方法": "000300.csv 首末收盘价算累计收益，再几何年化",
        },
        {
            "报告里的数字": "超额收益（年化）",
            "数值": f"{m_full.get('超额收益（年化）', np.nan):.2%}",
            "来源函数": "metrics.compute_metrics → 超额收益（年化）",
            "来源文件": "output/tables/metrics_compare.csv",
            "复算方法": "策略年化 − 基准年化（算术差，不是几何差）",
        },
        {
            "报告里的数字": "年化单边换手",
            "数值": f"{m_full['年化单边换手']:.2f}x",
            "来源函数": "metrics.annualized_turnover",
            "来源文件": "output/tables/metrics_summary.csv",
            "复算方法": "Σ(成交额/当日总市值) × 252 / 交易日数 ÷ 2，双边的一半",
        },
        {
            "报告里的数字": "累计交易成本",
            "数值": f"{m_full.get('累计交易成本', np.nan):,.2f} 元",
            "来源函数": "metrics.compute_metrics → 累计交易成本",
            "来源文件": "output/tables/metrics_summary.csv",
            "复算方法": "trades 表 commission 与 slippage_cost 两列逐笔求和",
        },
        {
            "报告里的数字": "样本内夏普（2018-2022）",
            "数值": f"{m_is['夏普比率']:.2f}",
            "来源函数": "metrics.segment_report",
            "来源文件": "output/tables/metrics_segments.csv",
            "复算方法": "对 BacktestResult.slice('2018-01-01','2022-12-31') 重算指标",
        },
        {
            "报告里的数字": "样本外夏普（2023-2025）",
            "数值": f"{m_oos['夏普比率']:.2f}",
            "来源函数": "metrics.segment_report",
            "来源文件": "output/tables/metrics_segments.csv",
            "复算方法": "对 BacktestResult.slice('2023-01-01','2025-11-30') 重算指标",
        },
        {
            "报告里的数字": "原设计方案（MA20）样本内年化",
            "数值": f"{find_preset('原设计方案', '年化收益率'):.2%}",
            "来源函数": "run_report.build_preset_comparison",
            "来源文件": "output/tables/preset_compare.csv",
            "复算方法": "用 presets.PRESETS['docs'] 重跑，样本内切片后算指标",
        },
        {
            "报告里的数字": "网格最优（MA120）样本内年化",
            "数值": f"{find_preset('网格最优', '年化收益率'):.2%}",
            "来源函数": "run_report.build_preset_comparison",
            "来源文件": "output/tables/preset_compare.csv",
            "复算方法": "用 presets.PRESETS['default'] 重跑；与 grid_in_sample.csv 对应行一致",
        },
        {
            "报告里的数字": "本次参数指纹",
            "数值": fp,
            "来源函数": "presets.fingerprint",
            "来源文件": "output/tables/metrics.json",
            "复算方法": "短窗-长窗-ma均线-调仓频率-lam，参数一改指纹就变",
        },
    ]
    return pd.DataFrame(rows)


# ============================================================ 导出 ====
def _json_safe(obj):
    """指标字典里有 Timestamp 和 NaN，标准 json 处理不了，先转一圈。"""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.strftime("%Y-%m-%d")
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    return obj


def export_research_pack(names: Optional[List[str]] = None, verbose: bool = True) -> Dict[str, Path]:
    """
    一次性产出报告素材包。四个文件，见模块开头说明。

    Args:
        names: 要比对哪几套预设，默认全部
        verbose: 是否打印过程

    Returns:
        {产出名: 路径}
    """
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    panel = build_panel()
    names = names or list(PRESETS)
    out: Dict[str, Path] = {}

    if verbose:
        print("=" * 66)
        print("报告素材包生成")
        print("=" * 66)

    # ---- 1) 三套预设对比表 ----
    cmp_df = build_preset_comparison(panel, names)
    p = config.TABLE_DIR / "preset_compare.csv"
    cmp_df.to_csv(p, index=False, encoding="utf-8-sig")
    out["preset_compare"] = p
    if verbose:
        print(f"\n[1/4] {p.relative_to(config.ROOT_DIR)}  （{len(cmp_df)} 套预设）")
        show = cmp_df[["预设", "年化收益率", "夏普比率", "最大回撤", "年化单边换手"]].copy()
        for k in ["年化收益率", "最大回撤"]:
            show[k] = show[k].map(lambda x: f"{x:.2%}")
        for k in ["夏普比率", "年化单边换手"]:
            show[k] = show[k].map(lambda x: f"{x:.2f}")
        print(show.to_string(index=False))

    # ---- 2) 三套预设的样本内净值对比图 ----
    curves: Dict[str, pd.Series] = {}
    stats: Dict[str, Dict[str, float]] = {}
    bench: Optional[pd.Series] = None
    for name in names:
        params = params_of(name)
        weights, _ = generate_signals(panel, params)
        res = run_backtest(panel, weights)
        ins = res.slice(*config.IN_SAMPLE)
        curves[name] = ins.daily["nav"]
        stats[name] = M.compute_metrics(ins.daily, ins.trades)
        if name == DEFAULT_PRESET:
            bench = ins.daily.get("bench_nav")

    p = P.plot_preset_compare(
        curves=curves,
        bench=bench,
        stats=stats,
        title="三套参数预设 · 样本内（2018-2022）归一化净值对比",
    )
    out["preset_nav"] = p
    if verbose:
        print(f"\n[2/4] {p.relative_to(config.ROOT_DIR)}")

    # ---- 3) 默认参数的完整指标 JSON ----
    # 这份是机器可读的口径，Streamlit 和报告都从这里取，避免各算一遍。
    params = params_of(DEFAULT_PRESET)
    weights, _ = generate_signals(panel, params)
    full = run_backtest(panel, weights)
    m_full = M.compute_metrics(full.daily, full.trades)
    ins = full.slice(*config.IN_SAMPLE)
    oos = full.slice(*config.OUT_SAMPLE)
    m_is = M.compute_metrics(ins.daily, ins.trades)
    m_oos = M.compute_metrics(oos.daily, oos.trades)

    payload = {
        "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "预设": label_of(DEFAULT_PRESET),
        "参数指纹": fingerprint(params),
        "参数": {
            "ret_short": params.ret_short,
            "ret_long": params.ret_long,
            "ma_window": params.ma_window,
            "top_n": params.top_n,
            "lam": params.lam,
            "rebalance": params.rebalance,
        },
        "数据区间": {
            "全样本": list(config.IN_SAMPLE[:1]) + [config.OUT_SAMPLE[1]],
            "样本内": list(config.IN_SAMPLE),
            "样本外": list(config.OUT_SAMPLE),
        },
        "样本内": _json_safe(m_is),
        "样本外": _json_safe(m_oos),
    }
    # 全样本指标放最外层，方便 json["夏普比率"] 这样直接取
    payload.update({k: v for k, v in _json_safe(m_full).items() if not k.startswith("_")})

    p = config.TABLE_DIR / "metrics.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out["metrics_json"] = p
    if verbose:
        print(f"[3/4] {p.relative_to(config.ROOT_DIR)}  （指纹 {fingerprint(params)}）")

    # ---- 4) 数字追溯表 ----
    trace = build_numbers_trace(m_full, m_is, m_oos, cmp_df, params)
    p = config.TABLE_DIR / "numbers_trace.csv"
    trace.to_csv(p, index=False, encoding="utf-8-sig")
    out["numbers_trace"] = p
    if verbose:
        print(f"[4/4] {p.relative_to(config.ROOT_DIR)}  （{len(trace)} 个数字可追溯）")
        print("\n素材包完成。")

    return out


# ============================================================ 入口 ====
def main() -> int:
    export_research_pack()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
