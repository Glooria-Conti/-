"""
tests/test_upload.py — 「上传自己的数据」功能的测试
======================================================================
这个功能的风险点不在算法，而在输入：用户的表格什么样子都有，列名中英混用、
缺开盘价、缺成交量、一张表里堆好几只标的、甚至日期写错。解析代码写松了会
静默算出错误的回测，写严了又让人传不进来。所以这四条是必须守住的底线：

    1  多工作表的 xlsx 能按工作表名识别出标的
    2  一张表内堆多只标的（带「代码」列）也能拆开
    3  只给日期和收盘价时，能补出开盘价与成交量，并且不崩
    4  解析出来的面板与回测引擎兼容：跑得动、净值从 1.0 起、成交笔数大于 0

顺带守住一条安全边界：超大文件必须在解析前就被拒掉，不能等读进内存再说。

运行方式
    python tests/test_upload.py
    python tests/run_all.py            # 全部测试一起跑
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import config
import upload_data as U


# ============================================================ 造数据 ====
def _ohlc(n: int = 300, drift: float = 0.0005, seed: int = 0) -> pd.DataFrame:
    """
    造一段看起来像行情的假数据。

    用几何随机游走而不是等差，是因为等比序列的收益率才符合价格的实际形态；
    等差序列做出来的回测会非常"平稳"，测不出真实问题。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    ret = rng.normal(drift, 0.012, n)
    close = 100.0 * np.exp(np.cumsum(ret))
    return pd.DataFrame(
        {
            "日期": dates.strftime("%Y-%m-%d"),
            "开盘": close * 0.999,
            "最高": close * 1.010,
            "最低": close * 0.990,
            "收盘": close,
            "成交量": rng.integers(10_000, 50_000, n),
        }
    )


def _to_xlsx(sheets: dict) -> bytes:
    """把 {工作表名: DataFrame} 写成 xlsx 的字节。"""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
    return buf.getvalue()


# ============================================================ 测试 ====
def test_multi_sheet_codes() -> None:
    """工作表名写成六位代码时，应当按代码识别出三只标的。"""
    data = _to_xlsx({
        "510300": _ohlc(seed=1),
        "510500": _ohlc(drift=0.0002, seed=2),
        "159915": _ohlc(drift=0.0009, seed=3),
    })
    frames, _ = U.read_uploaded(data, "我的数据.xlsx")

    assert set(frames) == {"510300", "510500", "159915"}, f"识别结果不对：{list(frames)}"
    for code, df in frames.items():
        assert list(df.columns) == ["open", "high", "low", "close", "volume"], f"{code} 列不对"
        assert df.index.is_monotonic_increasing, f"{code} 日期未升序"
        assert not df.index.has_duplicates, f"{code} 日期重复"
    print(f"  [通过] 三个工作表识别为 {sorted(frames)}")


def test_long_table_with_code_column() -> None:
    """一张表里用「代码」列堆多只标的，应当拆成三份。"""
    long_df = pd.concat(
        [_ohlc(seed=11).assign(代码="510300"),
         _ohlc(drift=0.0002, seed=12).assign(代码="510500"),
         _ohlc(drift=0.0009, seed=13).assign(代码="518880")],
        ignore_index=True,
    )[["代码", "日期", "开盘", "最高", "最低", "收盘", "成交量"]]
    frames, _ = U.read_uploaded(_to_xlsx({"全部": long_df}), "长表.xlsx")

    assert set(frames) == {"510300", "510500", "518880"}, f"识别结果不对：{list(frames)}"
    assert all(len(df) == 300 for df in frames.values()), "拆分后行数不对"
    print("  [通过] 带「代码」列的长表拆成 3 只标的")


def test_minimal_columns_filled() -> None:
    """只给日期和收盘价：应补出开盘价与成交量，并给出提示。"""
    n = 200
    dates = pd.bdate_range("2023-01-02", periods=n)
    minimal = pd.DataFrame({"date": dates, "close": np.linspace(10, 20, n)})

    frames, notes = U.read_uploaded(_to_xlsx({"Sheet1": minimal}), "510300_日线.xlsx")

    assert list(frames) == ["510300"], f"应退回文件名取代码，实际：{list(frames)}"
    df = frames["510300"]
    assert (df["open"] == df["close"]).all(), "缺开盘价时应以收盘价顶替"
    assert (df["volume"] == 1.0).all(), "缺成交量时应填 1"
    assert any("开盘价" in n for n in notes), f"应提示缺开盘价，实际：{notes}"
    print("  [通过] 极简表补列成功，提示：缺开盘价 / 缺成交量")


def test_panel_and_backtest_compatible() -> None:
    """解析出的面板必须能被回测引擎消化，净值从 1.0 起、有成交。"""
    data = _to_xlsx({
        "510300": _ohlc(seed=21),
        "510500": _ohlc(drift=0.0002, seed=22),
        "159915": _ohlc(drift=0.0009, seed=23),
    })
    frames, _ = U.read_uploaded(data, "三只.xlsx")
    out = U.run_on_frames(frames, config.DEFAULT_PARAMS)

    nav = out["daily"]["nav"].dropna()
    assert len(nav) == 300, f"净值长度 {len(nav)} != 交易日数 300"
    assert abs(float(nav.iloc[0]) - 1.0) < 1e-9, f"起点净值应为 1.0，实际 {nav.iloc[0]}"
    assert out["n_trades"] > 0, "应当产生成交"
    assert -1.0 < float(out["metrics"]["累计收益率"]) < 100.0, "累计收益异常"
    assert out["roles"]["benchmark"] is None, "上传数据里没有 000300，基准应为空"
    assert "等权" in out["bench_label"], f"基准说明不对：{out['bench_label']}"
    print(f"  [通过] 回测跑通：{out['n_trades']} 笔成交，"
          f"累计 {out['metrics']['累计收益率']:.2%}")


def test_oversize_rejected() -> None:
    """
    超过体积上限的文件应在解析前被拒，不能先读进内存。

    上限现在是 350MB，真造一个 350MB 的字节串既慢又占内存，所以这里
    临时把阈值调到 1KB 来测"超限是否被拦住"。测完一定要还原，
    否则后面的用例会跟着受影响。
    """
    original = U.MAX_BYTES
    U.MAX_BYTES = 1024
    try:
        try:
            U.read_uploaded(b"0" * 2048, "huge.xlsx")
        except ValueError as exc:
            assert "MB" in str(exc), f"提示不清楚：{exc}"
            print(f"  [通过] 超大文件被拒：{str(exc)[:40]}")
            return
        raise AssertionError("超大文件没有被拒绝")
    finally:
        U.MAX_BYTES = original


def test_et_extension_accepted() -> None:
    """
    WPS 的 .et 要能接住。

    WPS 保存的 .et 多数其实是 OOXML 压缩包，内容和 .xlsx 一样，
    只是扩展名不同 —— 用户不知道这一点，直接拖上来会以为程序坏了。
    所以这里按"能读就读、读不了也要给明确指引"两条都测。
    """
    data = _to_xlsx({"510300": _ohlc(seed=31), "510500": _ohlc(drift=0.0002, seed=32)})
    frames, _ = U.read_uploaded(data, "wps表格.et")
    assert set(frames) == {"510300", "510500"}, f"识别结果不对：{list(frames)}"

    try:
        U.read_uploaded(b"this is not a zip", "坏文件.et")
    except ValueError as exc:
        assert "另存为" in str(exc), f"坏 .et 的提示不够具体：{exc}"
        print("  [通过] .et 可读，坏 .et 给出另存为指引")
        return
    raise AssertionError("坏 .et 没有被拒绝")


def test_figures_are_valid_png() -> None:
    """
    六张图都要能画出来，且是合法的 PNG 字节。

    这一条守的是"上传页别白屏"：matplotlib 在缺字体、缺数据、参数为空
    等情况下可能抛异常或画出空图，页面会直接崩。要求字节以 PNG magic
    开头、且大于 3KB，能筛掉"画了但什么都没画"的退化情况。
    """
    import metrics as M
    import upload_viz as V
    from analysis import yearly_returns, rolling_excess

    data = _to_xlsx({
        "510300": _ohlc(seed=41),
        "510500": _ohlc(drift=0.0002, seed=42),
        "159915": _ohlc(drift=0.0009, seed=43),
    })
    frames, _ = U.read_uploaded(data, "三只.xlsx")
    out = U.run_on_frames(frames, config.DEFAULT_PARAMS)
    d = out["daily"]

    figs = V.build_all(
        d,
        M.max_drawdown_detail(d["nav"]),
        yearly_returns(d),
        rolling_excess(d),
        out["bench_label"],
    )
    assert set(figs) == {"nav", "drawdown", "yearly", "monthly", "rolling", "exposure"}, \
        f"图的数量或键名不对：{list(figs)}"
    for key, blob in figs.items():
        assert blob is not None, f"{key} 没画出来"
        assert blob[:4] == b"\x89PNG", f"{key} 不是 PNG"
        assert len(blob) > 3000, f"{key} 只有 {len(blob)} 字节，可能是空图"
    print(f"  [通过] 六张图均生成，合计 {sum(len(v) for v in figs.values()) / 1024:.0f} KB")


def test_short_data_skips_monthly() -> None:
    """
    数据太短时月度热力图返回 None，而不是抛异常。

    上传页允许用户传很短的表，这时候年化、月度这些统计没有意义。
    正确做法是这一张不画、其余照常，而不是让整页崩掉。
    """
    import upload_viz as V

    idx = pd.bdate_range("2024-01-01", periods=40)
    daily = pd.DataFrame({"nav": np.linspace(1.0, 1.05, len(idx)),
                          "bench_nav": np.linspace(1.0, 1.03, len(idx))}, index=idx)

    assert V.fig_monthly(daily) is None, "40 天数据不该画出月度热力图"
    nav_png = V.fig_nav(daily, None, "等权买入持有")
    assert nav_png[:4] == b"\x89PNG", "净值图应当照常画出来"
    print("  [通过] 短样本下月度图跳过、净值图正常")


def run_all() -> int:
    tests = [
        ("多工作表按代码识别", test_multi_sheet_codes),
        ("长表按代码列拆分", test_long_table_with_code_column),
        ("极简表补列", test_minimal_columns_filled),
        ("面板与回测兼容", test_panel_and_backtest_compatible),
        ("超大文件拒绝", test_oversize_rejected),
        ("WPS 的 .et 兼容", test_et_extension_accepted),
        ("六张图为合法 PNG", test_figures_are_valid_png),
        ("短样本跳过月度图", test_short_data_skips_monthly),
    ]
    failed = 0
    print("=" * 68)
    print("上传数据功能测试")
    print("=" * 68)
    for name, fn in tests:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"  [失败] {name}：{exc}")
    print()
    print(f"全部通过（{len(tests) - failed} 项）" if failed == 0 else f"失败 {failed} 项")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if run_all() else 0)
