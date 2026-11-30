"""
upload_data.py — 网页端「上传自己的数据」的解析与执行
======================================================================
这个模块只做三件事：

    1. 把用户从本机选择的 Excel / CSV 读成内存里的 DataFrame
    2. 拼成和 data/clean 同构的 PricePanel
    3. 用同一套策略与回测引擎跑一遍，返回指标、净值、成交

安全边界（这一段是设计约束，改代码时不要破坏）
--------------------------------------------------------------
    · 文件只在**内存**里解析：用 io.BytesIO 交给 pandas，全程不落盘，
      不往项目目录里写任何东西，也不把路径拼进命令。
    · 不联网：本模块没有任何 requests / urllib / socket 调用。
    · 不执行文件里的内容：只读单元格的值，不执行宏、不 eval、不 exec。
      所以只接受 .xlsx/.xls/.csv，不接受 .xlsm/.xlsb（含宏的那几种）。
    · 有上限：单文件 350MB、单表 100 万行。Excel 是压缩包，防止有人
      用超小体积的大表撑爆内存。
    · 读进来的表只用于算指标，页面上原样回显时会做截断（只显示前若干行）。

为什么单独写一个模块而不是塞进 data_loader
    data_loader 负责的是"仓库自带的、已经清洗好的那份数据"，
    它对列名、日期、价格都做了强校验，因为回测结果的正确性依赖它。
    用户上传的数据质量无法预期，所以要有一套宽松得多的解析规则
    （列名中英混用、缺 open、缺 volume 都得能接住），并且要能给出
    "你这张表哪里不对"的具体提示。两套逻辑混在一起会互相拖累。
"""

from __future__ import annotations

import io
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config
from config import StrategyParams
from data_loader import PricePanel
from strategy import generate_signals
from backtest import run_backtest
import metrics as M


# ============================================================== 限制 ====
ALLOWED_SUFFIXES = (".xlsx", ".xls", ".et", ".csv")
MAX_BYTES = 350 * 1024 * 1024     # 350 MB，够放几百只标的十年的日线
MAX_ROWS = 1_000_000              # 单表 100 万行

# 提示阈值：超过这个体量就提醒用户"解析会比较慢、占内存"。
# 不是硬限制，只是别让人以为页面卡死了。
HEAVY_BYTES = 100 * 1024 * 1024   # 100 MB


# ========================================================== 列名识别 ====
# 用户表里的列名千奇百怪，这里做一层同义映射。
# 键是归一化之后的写法：小写、去空格、去下划线。
_ALIASES: Dict[str, str] = {
    # 日期
    "date": "date", "datetime": "date", "time": "date", "tradedate": "date",
    "日期": "date", "时间": "date", "交易日": "date", "交易日期": "date",
    # 开高低收
    "open": "open", "openprice": "open", "开盘": "open", "开盘价": "open",
    "high": "high", "highprice": "high", "最高": "high", "最高价": "high",
    "low": "low", "lowprice": "low", "最低": "low", "最低价": "low",
    "close": "close", "closeprice": "close", "adjclose": "close",
    "收盘": "close", "收盘价": "close", "最新价": "close", "价格": "close",
    "volume": "volume", "vol": "volume", "成交量": "volume",
    # 标的
    "code": "code", "symbol": "code", "ticker": "code", "secid": "code",
    "代码": "code", "证券代码": "code", "基金代码": "code", "标的": "code",
    "name": "name", "名称": "name", "证券名称": "name", "基金名称": "name",
}

_CODE_RE = re.compile(r"(\d{6})")


def _norm_col(c: object) -> str:
    """列名归一化：转字符串、去空白、去下划线、转小写。"""
    s = str(c)
    for ch in (" ", "\u3000", "_", "-", "\t", "\n"):
        s = s.replace(ch, "")
    return s.strip().lower()


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """按同义表把列名统一成 date/open/high/low/close/volume/code/name。"""
    mapping = {}
    for c in df.columns:
        key = _norm_col(c)
        mapping[c] = _ALIASES.get(key, key)
    return df.rename(columns=mapping)


# ======================================================== 单表解析 ====
def _slice_one(df: pd.DataFrame, hint: str) -> Dict[str, pd.DataFrame]:
    """
    把一张二维表拆成 {代码: 行情表}。

    支持两种常见形态：
        形态 A（单标的）：一列日期 + 若干价格列，代码从表名/文件名里取
        形态 B（多标的长表）：多一列"代码"，同一张表里上下堆叠多只标的

    Args:
        df: 已统一列名的表
        hint: 表名或文件名，用来在没有代码列时推断标的代码

    Returns:
        {代码: DataFrame(index=日期, columns=open/high/low/close/volume)}
    """
    if df.empty:
        return {}

    if "date" not in df.columns:
        raise ValueError("缺少日期列。请把日期列命名为「日期」「date」或「trade_date」之一。")
    if "close" not in df.columns:
        raise ValueError("缺少收盘价列。请把收盘价列命名为「收盘」「收盘价」或「close」之一。")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date"].notna()]
    if df.empty:
        raise ValueError("日期列里没有一行能解析成日期，请检查格式（建议 2024-01-31 或 20240131）。")

    # 价格列数值化，转不了的当缺失，不报错 —— 用户表里常有"—""/""空"这类占位
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    out: Dict[str, pd.DataFrame] = {}

    if "code" in df.columns:
        # 形态 B：长表，按代码分组
        df["code"] = df["code"].astype(str).str.strip()
        for code, g in df.groupby("code"):
            if not code or code.lower() in ("nan", "none"):
                continue
            out.update(_finalize(g, code))
    else:
        # 形态 A：单表，代码从提示里抠
        code = _guess_code(hint)
        out.update(_finalize(df, code))

    return out


def _guess_code(hint: str) -> str:
    """从表名/文件名里抠 6 位数字当代码；抠不出来就用提示本身。"""
    m = _CODE_RE.search(str(hint))
    if m:
        return m.group(1)
    base = str(hint).rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    base = base.rsplit(".", 1)[0].strip()
    return base or "标的"


def _finalize(g: pd.DataFrame, code: str) -> Dict[str, pd.DataFrame]:
    """
    单只标的的收尾：补列、排序、去重、校验。

    补列规则（会在界面上提示用户，不静默处理）
        · 有 close、没有 open/high/low → 用 close 顶替，仅影响成交价的估计
        · 没有 volume → 全部填 1，表示"每天都能成交"
    """
    g = g.set_index("date").sort_index()
    g = g[~g.index.duplicated(keep="last")]

    if "close" not in g.columns or g["close"].isna().all():
        raise ValueError(f"{code}：收盘价整列为空，无法回测。")

    for c in ("open", "high", "low"):
        if c not in g.columns or g[c].isna().all():
            g[c] = g["close"]

    if "volume" not in g.columns or g["volume"].isna().all():
        g["volume"] = 1.0

    # 收盘价必须为正，否则无法算收益
    g = g[g["close"].notna() & (g["close"] > 0)]
    if g.empty:
        raise ValueError(f"{code}：剔除无效收盘价后没有剩余数据。")

    return {code: g[["open", "high", "low", "close", "volume"]]}


# ======================================================== 读整个文件 ====
def read_uploaded(payload: bytes, filename: str) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    """
    读用户上传的文件，返回 {代码: 行情表} 与提示信息列表。

    Args:
        payload: 文件原始字节（前端的 UploadedFile.getvalue()）
        filename: 原始文件名，用来判断格式和推断代码

    Returns:
        frames: 标的代码 → 行情表
        notes:  给用户看的提示（缺失列、Sheet 跳过原因等）
    """
    name = str(filename)
    low = name.lower()

    if not low.endswith(ALLOWED_SUFFIXES):
        raise ValueError(
            "只支持 .xlsx / .xls / .et / .csv 四种格式。"
            "如果文件是 WPS 的 .et，可以直接上传；其他格式请先另存为 .xlsx。"
        )
    if len(payload) > MAX_BYTES:
        raise ValueError(f"文件超过 {MAX_BYTES // 1024 // 1024} MB，请先精简后再上传。")

    notes: List[str] = []
    frames: Dict[str, pd.DataFrame] = {}

    if low.endswith(".csv"):
        raw = _read_csv_bytes(payload)
        if len(raw) > MAX_ROWS:
            raise ValueError(f"行数超过 {MAX_ROWS}，请先裁剪。")
        frames.update(_slice_one(_rename_columns(raw), name))
    else:
        # .xlsx 与 .et 内部通常都是 OOXML 压缩包，先试 openpyxl；
        # .xls 是老二进制格式，先试 xlrd。两个引擎都试一遍再报错，
        # 这样"扩展名写错但内容没问题"的文件也能读进来。
        order = ["xlrd", "openpyxl"] if low.endswith(".xls") else ["openpyxl", "xlrd"]
        book = None
        last_err: Optional[Exception] = None
        for engine in order:
            try:
                book = pd.ExcelFile(io.BytesIO(payload), engine=engine)
                break
            except ImportError as exc:
                raise ValueError(
                    f"缺少解析表格的依赖（{exc.name}）。请先执行 pip install -r requirements.txt。"
                ) from exc
            except Exception as exc:      # 换下一个引擎再试
                last_err = exc
        if book is None:
            if low.endswith(".et"):
                raise ValueError(
                    "这个 .et 文件读不出来。WPS 的 .et 有多种内部格式，"
                    "请在 WPS 里「另存为」→ 文件类型选「Excel 工作簿(*.xlsx)」后再上传。"
                ) from last_err
            raise ValueError(f"这个文件打不开：{last_err}") from last_err

        for sheet in book.sheet_names:
            raw = book.parse(sheet)
            if raw.empty:
                notes.append(f"工作表「{sheet}」是空的，已跳过。")
                continue
            if len(raw) > MAX_ROWS:
                raise ValueError(f"工作表「{sheet}」行数超过 {MAX_ROWS}，请先裁剪。")
            # 表名里带 6 位代码就用表名，否则退回文件名里找（很多人直接用 Sheet1）
            hint = sheet if _CODE_RE.search(str(sheet)) else (
                name if _CODE_RE.search(str(name)) else sheet
            )
            try:
                got = _slice_one(_rename_columns(raw), hint)
            except ValueError as exc:
                notes.append(f"工作表「{sheet}」没读成：{exc}")
                continue
            if not got:
                notes.append(f"工作表「{sheet}」里没有识别出有效数据，已跳过。")
            frames.update(got)

    if not frames:
        detail = "；".join(notes) if notes else "文件里没有可用的表格。"
        raise ValueError(f"没有从文件里读出任何可用数据。{detail}")

    # 同一只标的出现在多张表里时合并去重
    merged: Dict[str, pd.DataFrame] = {}
    for code, df in frames.items():
        if code in merged:
            merged[code] = pd.concat([merged[code], df])
            merged[code] = merged[code][~merged[code].index.duplicated(keep="last")].sort_index()
        else:
            merged[code] = df

    # 补列情况统一提示一次
    for code, df in merged.items():
        if (df["open"] == df["close"]).all():
            notes.append(f"{code}：没有开盘价，成交价用当日收盘价代替（回测结果会略偏乐观）。")
            break
    if all((df["volume"] == 1.0).all() for df in merged.values()):
        notes.append("没有成交量列，已全部按 1 处理，相当于假设每天都可正常成交。")

    return merged, notes


def _read_csv_bytes(payload: bytes) -> pd.DataFrame:
    """CSV 按几种常见编码依次尝试 —— WPS 存出来的中文 CSV 常有 GBK。"""
    last: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(io.BytesIO(payload), encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
        except Exception as exc:
            raise ValueError(f"这个 CSV 读不出来：{exc}") from exc
    raise ValueError(f"CSV 编码识别失败（最后一条错误：{last}）。请用 Excel 另存为 UTF-8 后再试。")


# ======================================================== 拼成面板 ====
def build_panel_from_frames(frames: Dict[str, pd.DataFrame]) -> PricePanel:
    """
    按 data_loader.build_panel 的同一套规则拼面板。

    规则保持完全一致，这样"用自己的数据跑"和"用仓库数据跑"是可比的：
        · 交易日历取并集
        · close 前向填充 5 天（估值用）
        · open/high/low 不填充（成交价不能编造）
        · volume 缺失填 0（0 就是"没成交"）
    """
    codes = list(frames.keys())
    if not codes:
        raise ValueError("没有任何标的。")

    calendar = frames[codes[0]].index
    for c in codes[1:]:
        calendar = calendar.union(frames[c].index)
    calendar = pd.DatetimeIndex(sorted(calendar))

    def _stack(field: str) -> pd.DataFrame:
        return pd.DataFrame(
            {c: frames[c][field].reindex(calendar) for c in codes},
            index=calendar,
        )

    close = _stack("close").ffill(limit=5)
    volume = _stack("volume").fillna(0.0)

    return PricePanel(
        close=close,
        open=_stack("open"),
        high=_stack("high"),
        low=_stack("low"),
        volume=volume,
        calendar=calendar,
    )


def describe_frames(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """给界面用的数据摘要表：每个标的多少行、从哪天到哪天、缺多少。"""
    rows = []
    for code, df in frames.items():
        close = df["close"]
        rows.append(
            {
                "代码": code,
                "行数": int(close.notna().sum()),
                "开始日期": close.first_valid_index().strftime("%Y-%m-%d") if close.notna().any() else "—",
                "结束日期": close.last_valid_index().strftime("%Y-%m-%d") if close.notna().any() else "—",
                "缺失收盘价": int(close.isna().sum()),
            }
        )
    return pd.DataFrame(rows)


# ====================================================== 角色划分 ====
def plan_roles(codes: List[str]) -> Tuple[List[str], Optional[str], Optional[str]]:
    """
    决定哪几只是风险资产、哪只是防御、哪只是基准。

    规则沿用仓库的约定：代码相同就自动认出来；认不出来就不设，
    不猜。宁可让用户看到"没有防御资产、空仓即现金"，也不去瞎指定。
    """
    bench = config.BENCHMARK if config.BENCHMARK in codes else None
    defensive = config.DEFENSIVE_ASSET if config.DEFENSIVE_ASSET in codes else None
    risk = [c for c in codes if c not in (bench, defensive) and c != config.DEFENSIVE_ASSET]

    if len(risk) < 2:
        raise ValueError(
            f"可参与排名的标的只有 {len(risk)} 只，至少要 2 只才能做横截面排名。"
            f"（当前读到：{codes}；基准和防御资产不参与排名）"
        )
    return risk, defensive, bench


# ======================================================== 跑一遍 ====
def run_on_frames(
    frames: Dict[str, pd.DataFrame],
    params: StrategyParams,
) -> Dict[str, object]:
    """
    用上传的数据完整跑一遍：面板 → 信号 → 回测 → 指标。

    Returns:
        {
          "panel", "roles", "daily", "trades", "metrics", "bench_metrics",
          "bench_label", "n_trades", "warmup_skip"
        }
    """
    panel = build_panel_from_frames(frames)
    risk, defensive, bench = plan_roles(list(frames.keys()))

    weights, detail = generate_signals(
        panel, params,
        risk_assets=risk,
        defensive=defensive or "",
        benchmark=bench or "",
    )

    if weights.dropna(how="all").empty:
        need = max(params.ret_long, params.ma_window)
        raise ValueError(
            f"数据太短，算不出任何一期信号。这个参数组合需要至少 {need + 10} 个交易日，"
            f"当前只有 {len(panel.calendar)} 天。可以把均线窗口调小，或换一段更长的数据。"
        )

    res = run_backtest(panel, weights, benchmark=bench or "")

    m = M.compute_metrics(res.daily, res.trades)

    # 基准：上传数据里有 000300 就用它，否则用"等权持有这些标的"当基准
    if bench is not None and "bench_nav" in res.daily.columns and res.daily["bench_nav"].notna().any():
        bench_series = res.daily["bench_nav"]
        bench_label = f"{config.CODE_NAME.get(bench, bench)}（沪深300指数）"
    else:
        sub = panel.close[risk].ffill()
        base = sub.iloc[0]
        eq = (sub / base).mean(axis=1)
        bench_series = eq.reindex(res.daily.index).ffill()
        bench_label = "等权买入持有（上传的标的各买一份，不做择时）"

    bm = M.compute_metrics(pd.DataFrame({"nav": bench_series.dropna()}), None)

    return {
        "panel": panel,
        "roles": {"risk": risk, "defensive": defensive, "benchmark": bench},
        "daily": res.daily.assign(bench_nav=bench_series.reindex(res.daily.index)),
        "trades": res.trades,
        "metrics": m,
        "bench_metrics": bm,
        "bench_label": bench_label,
        "n_trades": int(len(res.trades)),
        "n_rebalance": int(weights.dropna(how="all").shape[0]),
    }
