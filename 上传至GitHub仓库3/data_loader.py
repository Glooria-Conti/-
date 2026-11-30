"""
data_loader.py — 模块①　数据接入（对应作业要求：数据接入模块）
======================================================================
职责：把磁盘上一堆 CSV 读成一个"按交易日对齐好的价格面板"，交给上层。
输入：data/clean/*.csv（六个标的的日频行情）
输出：PricePanel（date × code 的 open/high/low/close/volume 五个矩阵）

这一层只做三件事，别的一律不干：
    读文件 → 校验 → 对齐成面板

不在这里算因子、不在这里算收益、不在这里判能不能交易 —— 那些是
strategy.py 和 backtest.py 的事。边界清楚的好处是：换数据源时只需要
改这一个文件，上层一行都不用动。

关于"交易日对齐"的一个具体决定
--------------------------------------------------------------
各标的的交易日集合并不完全一致（159915 缺 2021-02-08，因为创业板 ETF
当天没有成交记录）。对齐有两条路：

    路线 A：取交集。所有标的都有数据的日子才算交易日。
            问题：一只标的少一行，另外五只干净的数据就被连坐砍掉一天。
            这个数据集上交集 1918 天，并集 1919 天，差别不大；但如果将来
            加一只晚上市的 ETF，交集会整体往后推，历史全丢。

    路线 B：取并集。所有标的数据日期的合集，缺的地方留 NaN。
            缺的那天某标的 open 是 NaN，回测引擎判定为不可交易、跳过即可。
            代价是面板里有 NaN，需要明确 close 和 open 的填充规则不同。

本文件选 B。并在下面把 close / open 的填充差异写清楚，这是容易搞错的地方。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config


# ============================================================== 容器 ====
@dataclass
class PricePanel:
    """
    对齐后的行情面板。六个字段的 index 都是同一个交易日历。

    Attributes:
        close:    收盘价，date × code。做过 ffill（见 build_panel 注释）
        open:     开盘价，date × code。**不填充**，NaN 表示当日无法成交
        high:     最高价，不填充
        low:      最低价，不填充
        volume:   成交量，不填充。为 0 或 NaN 视为停牌
        calendar: 交易日历（并集），DatetimeIndex，升序

    刻意不做成 dict 而是显式字段，是为了让 IDE 能补全、让拼写错误在
    运行前就暴露。四个 DataFrame 同 index 同 columns，可以放心按位置对齐。
    """

    close: pd.DataFrame
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame
    calendar: pd.DatetimeIndex

    @property
    def codes(self) -> List[str]:
        """面板里包含的全部代码，顺序即 close 的列顺序。"""
        return list(self.close.columns)

    def slice_dates(self, start: Optional[str] = None, end: Optional[str] = None) -> "PricePanel":
        """
        按日期切一段出来。样本内 / 样本外分段报告要用它。

        注意：切完之后各字段是同一次布尔索引，所以行列对齐不会错。
        """
        cal = self.calendar
        mask = pd.Series(True, index=cal)
        if start is not None:
            mask &= cal >= pd.Timestamp(start)
        if end is not None:
            mask &= cal <= pd.Timestamp(end)
        idx = cal[mask.values]
        return PricePanel(
            close=self.close.loc[idx],
            open=self.open.loc[idx],
            high=self.high.loc[idx],
            low=self.low.loc[idx],
            volume=self.volume.loc[idx],
            calendar=pd.DatetimeIndex(idx),
        )


# ========================================================== 单文件读取 ====
# 上游清洗后的 CSV 列名可能带大小写或中英混用，这里做一层兜底映射。
# data/clean 已经是统一过的，但重新拉数据时不一定，所以留着更稳。
_COLUMN_ALIASES: Dict[str, str] = {
    "日期": "date", "时间": "date", "trade_date": "date", "Date": "date",
    "开盘": "open", "开盘价": "open", "Open": "open",
    "最高": "high", "最高价": "high", "High": "high",
    "最低": "low", "最低价": "low", "Low": "low",
    "收盘": "close", "收盘价": "close", "Close": "close",
    "成交量": "volume", "Volume": "volume", "vol": "volume",
}


def _read_one_csv(code: str, clean_dir: Path) -> pd.DataFrame:
    """
    读一个标的的 CSV，并把列名统一成 date/open/high/low/close/volume。

    校验放在这里而不是后面统一做，是为了报错时能直接指出是哪个文件错了。
    校验不通过直接抛异常，不做静默修补 —— 数据有问题应该让人知道，
    悄悄改掉是最危险的。

    Args:
        code: 标的代码，同时也是文件名（不含扩展名）
        clean_dir: 清洗后数据目录

    Returns:
        DataFrame(index=DatetimeIndex, columns=open/high/low/close/volume)

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 缺必需列、日期无法解析、日期重复或非单调、存在非正收盘价
    """
    path = clean_dir / f"{code}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"找不到数据文件：{path}\n"
            f"（请确认 data/clean/ 下有 {code}.csv，或先运行 python main.py refresh）"
        )

    # utf-8-sig 是必须的：上游用 Excel 存过的 CSV 开头会带 BOM，
    # 用普通 utf-8 读会让第一列名变成 "\ufeffdate"，后面 rename 全失败。
    df = pd.read_csv(path, encoding="utf-8-sig")

    df = df.rename(columns={c: _COLUMN_ALIASES.get(c, c) for c in df.columns})
    df.columns = [str(c).strip().lower() for c in df.columns]

    need = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(
            f"{code}.csv 缺少列 {missing}，现有列：{list(df.columns)}"
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        bad = int(df["date"].isna().sum())
        raise ValueError(f"{code}.csv 有 {bad} 行日期无法解析")

    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.set_index("date").sort_index()

    # ---- 校验 ----
    if df.index.has_duplicates:
        dup = df.index[df.index.duplicated()].strftime("%Y-%m-%d").tolist()[:5]
        raise ValueError(f"{code}.csv 存在重复日期：{dup}")
    if not df.index.is_monotonic_increasing:
        raise ValueError(f"{code}.csv 日期未按升序排列")

    close_ok = df["close"].notna() & (df["close"] > 0)
    if (df["close"].notna() & ~close_ok).any():
        n = int((df["close"].notna() & ~close_ok).sum())
        raise ValueError(f"{code}.csv 有 {n} 行收盘价 <= 0")

    # high >= low 只在两者都有值时才检查，NaN 不参与判断
    both = df["high"].notna() & df["low"].notna()
    if both.any() and (df.loc[both, "high"] < df.loc[both, "low"]).any():
        n = int((df.loc[both, "high"] < df.loc[both, "low"]).sum())
        raise ValueError(f"{code}.csv 有 {n} 行 high < low，数据异常")

    return df[["open", "high", "low", "close", "volume"]]


# ============================================================== 建面板 ====
def build_panel(
    clean_dir: Path = config.CLEAN_DIR,
    codes: Optional[List[str]] = None,
) -> PricePanel:
    """
    读全部标的并对齐成面板。

    对齐规则（这部分是本节的重点，也是回测正确性的前提）：

      · 交易日历 = 所有标的日期索引的**并集**，升序
      · close  做 ffill(limit=5)
           为什么：close 用于"估值"。如果某标的停牌一天，不填的话当日
           组合市值会突然塌成 0，净值曲线出现假暴跌。前向填充 5 天的
           上限是为了防止长期停牌被无限填充成一条假直线。
      · open / high / low / volume **不填充**
           为什么：open 是成交价。填出来的 open 会造出一笔根本不存在的
           成交，比缺数据更糟。NaN 保留下来，引擎的 _is_tradable 会
           据此跳过这一天，等下一交易日再补。这才是停牌的正确表达。

    Args:
        clean_dir: 清洗后数据目录
        codes: 要读的代码列表，默认 config.ALL_CODES

    Returns:
        PricePanel
    """
    codes = list(codes) if codes is not None else list(config.ALL_CODES)
    if not codes:
        raise ValueError("codes 不能为空")

    frames = {code: _read_one_csv(code, Path(clean_dir)) for code in codes}

    # ---- 交易日历：并集 ----
    calendar = frames[codes[0]].index
    for code in codes[1:]:
        calendar = calendar.union(frames[code].index)
    calendar = pd.DatetimeIndex(sorted(calendar))

    def _stack(field: str) -> pd.DataFrame:
        """把各标的的某一列拼成 date × code 的宽表，按并集日历重索引。"""
        return pd.DataFrame(
            {code: frames[code][field].reindex(calendar) for code in codes},
            index=calendar,
        )

    close = _stack("close")
    open_ = _stack("open")
    high = _stack("high")
    low = _stack("low")
    volume = _stack("volume")

    # 只在 close 上做前向填充，理由见 docstring
    close = close.ffill(limit=5)

    # 成交量缺失填 0 是安全的：0 在语义上就是"没有成交"，与停牌一致。
    # 注意不要填成 NaN，因为 _is_tradable 用的是 volume > 0。
    volume = volume.fillna(0.0)

    return PricePanel(
        close=close,
        open=open_,
        high=high,
        low=low,
        volume=volume,
        calendar=calendar,
    )


# ============================================================== 体检 ====
def describe_panel(panel: PricePanel) -> pd.DataFrame:
    """
    输出每个标的的数据质量摘要，落盘成 data_quality.csv，报告里直接引用。

    列含义：
        行数            该标的非空收盘价的行数
        开始/结束日期    首末有效日期
        缺失交易日       并集日历里有、但该标的 open 为 NaN 的天数
        缺失收盘价       close 填充后仍为 NaN 的天数（通常是长期停牌）
        重复日期         读取时已校验，这里恒为 0，留着是给报告看的
        年化波动         日收益标准差 × √252，用来解释策略为什么选它
        年化收益         区间累计收益按 252 交易日年化

    年化收益和波动放进来不是为了回测，而是为了让"策略为什么重仓黄金"
    这种问题在数据层面就有答案 —— 518880 是这个池子里最强的资产，
    超额收益有一部分来自它，归因时必须说清。
    """
    rows = []
    n_days = len(panel.calendar)
    for code in panel.codes:
        cl = panel.close[code]
        op = panel.open[code]
        valid = cl.dropna()
        ret = cl.pct_change().dropna()

        if len(ret) > 1:
            vol = float(ret.std(ddof=1) * np.sqrt(config.TRADING_DAYS_PER_YEAR))
            total = float(valid.iloc[-1] / valid.iloc[0] - 1.0)
            ann = float((1.0 + total) ** (config.TRADING_DAYS_PER_YEAR / len(ret)) - 1.0)
        else:
            vol = ann = float("nan")

        rows.append(
            {
                "代码": code,
                "名称": config.CODE_NAME.get(code, code),
                "角色": (
                    "基准" if code == config.BENCHMARK
                    else "防御" if code == config.DEFENSIVE_ASSET
                    else "风险资产"
                ),
                "行数": int(valid.shape[0]),
                "开始日期": valid.index[0].strftime("%Y-%m-%d") if len(valid) else "",
                "结束日期": valid.index[-1].strftime("%Y-%m-%d") if len(valid) else "",
                "缺失交易日": int(op.isna().sum()),
                "缺失收盘价": int(cl.isna().sum()),
                "重复日期": 0,
                "年化收益": round(ann, 4),
                "年化波动": round(vol, 4),
            }
        )

    df = pd.DataFrame(rows)
    df.attrs["总交易日"] = n_days
    return df


# ========================================================= 可选数据拉取 ====
def refresh_from_akshare(
    start: str = "2018-01-01",
    end: Optional[str] = None,
    codes: Optional[List[str]] = None,
) -> None:
    """
    用 akshare 重新拉数据，写到 data/raw（不动 data/clean）。

    这是可选功能：不装 akshare 也能完整跑回测，因为 data/clean 里有
    已经清洗好的数据。把 akshare 做成本文件内的局部 import，就是为了
    让没装它的人不会在 import data_loader 时就报错。

    之所以写 data/raw 而不是直接覆盖 data/clean，是想保留"原始拉取结果"
    和"清洗后结果"的分离 —— 否则一旦清洗规则改了，原始数据就没了。

    Args:
        start: 起始日期 YYYY-MM-DD
        end: 结束日期，None 表示今天
        codes: 要拉的代码，默认 config.ALL_CODES

    Raises:
        ImportError: 没装 akshare
        RuntimeError: 接口被限流或返回空数据
    """
    try:
        import akshare as ak  # noqa: F401  局部导入，故意不在文件顶部
    except ImportError as exc:
        raise ImportError(
            "未安装 akshare，无法联网拉取数据。\n"
            "安装方式：pip install akshare\n"
            "或者跳过这一步 —— data/clean/ 里已有清洗好的数据，回测不需要联网。"
        ) from exc

    import akshare as ak

    codes = list(codes) if codes is not None else list(config.ALL_CODES)
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    s, e = pd.Timestamp(start).strftime("%Y%m%d"), pd.Timestamp(end).strftime("%Y%m%d")

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    ok, failed = 0, []

    for code in codes:
        try:
            if code == config.BENCHMARK:
                # 指数走 index_zh_a_hist，它的列名和 ETF 接口不一样
                df = ak.index_zh_a_hist(symbol=code, period="daily", start_date=s, end_date=e)
            else:
                df = ak.fund_etf_hist_em(symbol=code, period="daily",
                                         start_date=s, end_date=e, adjust="qfq")
            if df is None or df.empty:
                raise RuntimeError("接口返回空数据")

            df = df.rename(columns=_COLUMN_ALIASES)
            df.columns = [str(c).strip().lower() for c in df.columns]
            keep = [c for c in ["date", "open", "high", "low", "close", "volume"] if c in df.columns]
            df[keep].to_csv(config.RAW_DIR / f"{code}.csv", index=False, encoding="utf-8-sig")
            ok += 1

        except Exception as exc:  # 单只失败不影响其他标的
            failed.append(f"{code}: {exc}")

    print(f"拉取完成：成功 {ok}/{len(codes)}，输出目录 {config.RAW_DIR}")
    if failed:
        print("失败明细：")
        for item in failed:
            print("  -", item)
        raise RuntimeError(f"{len(failed)} 个标的拉取失败，详见上方明细")


# ============================================================== 自检 ====
if __name__ == "__main__":
    print("=" * 62)
    print("数据接入层自检")
    print("=" * 62)

    panel = build_panel()
    print(f"\n并集交易日历：{len(panel.calendar)} 天  "
          f"({panel.calendar[0]:%Y-%m-%d} ~ {panel.calendar[-1]:%Y-%m-%d})")

    # 各标的的有效交易日数，用来确认 159915 确实少一天
    print("\n各标的有效开盘价天数：")
    for code in panel.codes:
        n = int(panel.open[code].notna().sum())
        print(f"  {code} {config.CODE_NAME[code]:<10s} {n} 天")

    print("\n数据质量摘要：")
    q = describe_panel(panel)
    print(q.to_string(index=False))

    # 交集 vs 并集：如果差了，说明确实有标的缺日，走并集是对的
    inter = panel.open.dropna().index
    print(f"\n交集 {len(inter)} 天 / 并集 {len(panel.calendar)} 天，"
          f"差 {len(panel.calendar) - len(inter)} 天")

    # 缺的那天到底是谁缺的
    gap = panel.calendar.difference(inter)
    if len(gap):
        print("缺口日期：", [d.strftime("%Y-%m-%d") for d in gap])
        for d in gap:
            who = [c for c in panel.codes if pd.isna(panel.open.at[d, c])]
            print(f"  {d:%Y-%m-%d} 缺数据：{who}")

    # 样本内外行数，跟 PPT 里的 1215 / 704 对一下
    ins = panel.slice_dates(*config.IN_SAMPLE)
    oos = panel.slice_dates(*config.OUT_SAMPLE)
    print(f"\n样本内 {len(ins.calendar)} 天，样本外 {len(oos.calendar)} 天")

    print("\n自检通过。")
