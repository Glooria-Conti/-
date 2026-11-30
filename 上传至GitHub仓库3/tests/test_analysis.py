"""
tests/test_analysis.py — 因子检验层的自检
======================================================================
这一层的输出会直接写进报告，算错了比不写更糟，所以同样要有测试兜住。

四道检查
--------------------------------------------------------------
    1  延迟 0 档必须与原始回测**完全一致**。
       这条最重要：如果 shift_weights(…, 0) 改动了权重，那延迟 1、2 档的
       对比结果就全是错的，而且错得很隐蔽 —— 图上照样有柱子。
    2  IC 必须落在 [-1, 1]，且不能是空序列。
    3  逐年收益连乘起来，必须等于全样本累计收益。
       对不上说明年末取值的口径有问题（比如拿了年初的净值）。
    4  分层净值不能出现负数或 0，多空净值必须等于两组净值相除。

运行方式
    python tests/test_analysis.py      # 直接跑
    python tests/run_all.py            # 全部测试一起跑
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import config
import analysis as A
from data_loader import build_panel
from strategy import generate_signals
from backtest import run_backtest


_PANEL = None
_WEIGHTS = None
_RES = None


def _prepare():
    """面板和基线回测只算一次，四个测试共用。"""
    global _PANEL, _WEIGHTS, _RES
    if _PANEL is None:
        _PANEL = build_panel()
        _WEIGHTS, _ = generate_signals(_PANEL, config.DEFAULT_PARAMS)
        _RES = run_backtest(_PANEL, _WEIGHTS)
    return _PANEL, _WEIGHTS, _RES


def test_delay_zero_matches_baseline() -> None:
    """
    延迟 0 档必须一字不差地复现原回测。

    这是整个延迟敏感性分析的**前提**。如果 shift_weights 在 k=0 时
    动了权重（比如把 NaN 行丢了、或者重排了列序），后面 k=1、k=2 的
    结论就没有参照物，整张表作废。
    """
    panel, weights, res = _prepare()
    shifted = A.shift_weights(weights, panel.calendar, 0)

    assert shifted.shape == weights.reindex(panel.calendar).shape, "延迟 0 档的形状变了"
    assert list(shifted.columns) == list(weights.reindex(panel.calendar).columns), "列顺序变了"

    res0 = run_backtest(panel, shifted)
    a = res.daily["nav"].to_numpy()
    b = res0.daily["nav"].to_numpy()
    assert len(a) == len(b), "净值长度不一致"
    assert np.allclose(a, b, rtol=0, atol=1e-12), "延迟 0 档的净值与原回测不一致"
    print("  [通过] 延迟 0 档与基线回测完全一致（{} 个交易日）".format(len(a)))


def test_ic_in_range() -> None:
    """IC 是秩相关系数，必须落在 [-1, 1]，且样本量要够。"""
    panel, _, _ = _prepare()
    score, fwd, dates = A.factor_frames(panel, config.DEFAULT_PARAMS)
    ic = A.rank_ic(score, fwd)

    assert len(ic) > 100, f"IC 期数太少：{len(ic)}"
    assert ic.between(-1.0, 1.0).all(), "IC 越界了"
    assert not ic.isna().any(), "IC 里有 NaN"
    print(f"  [通过] IC 落在 [-1,1]，共 {len(ic)} 期，"
          f"均值 {ic.mean():+.4f}")


def test_yearly_compounds_to_total() -> None:
    """
    逐年收益连乘 = 全样本累计收益。

    这条能抓住"年末取了年初净值"这类错误 —— 那种错法之下每年的数
    看着都正常，但连乘起来对不上总收益。
    """
    _, _, res = _prepare()
    yr = A.yearly_returns(res.daily)
    assert not yr.empty, "逐年收益表是空的"

    total_from_years = float(np.prod(1.0 + yr["策略"].to_numpy()) - 1.0)
    total_from_nav = float(res.daily["nav"].iloc[-1] - 1.0)

    assert abs(total_from_years - total_from_nav) < 1e-9, (
        f"逐年连乘 {total_from_years:.6f} != 净值累计 {total_from_nav:.6f}"
    )
    print(f"  [通过] 逐年连乘 {total_from_years:.4%} == 净值累计 {total_from_nav:.4%}"
          f"（{len(yr)} 个自然年）")


def test_layered_nav_consistent() -> None:
    """分层净值不能非正，多空净值必须等于高分组 ÷ 低分组。"""
    panel, _, _ = _prepare()
    score, fwd, _ = A.factor_frames(panel, config.DEFAULT_PARAMS)
    layered = A.layered_backtest(score, fwd)

    assert not layered.empty, "分层结果是空的"
    for col in ["高分组净值", "低分组净值", "多空净值"]:
        assert (layered[col] > 0).all(), f"{col} 出现非正值"

    ratio = layered["高分组净值"] / layered["低分组净值"]
    assert np.allclose(ratio.to_numpy(), layered["多空净值"].to_numpy(), atol=1e-12), \
        "多空净值不等于两组相除"
    print(f"  [通过] 分层 {len(layered)} 期，高分组净值 {layered['高分组净值'].iloc[-1]:.3f}"
          f" / 低分组 {layered['低分组净值'].iloc[-1]:.3f}")


def run_all() -> int:
    """跑完本文件所有 test_ 函数，返回失败个数。"""
    tests = [
        ("延迟 0 档复现基线", test_delay_zero_matches_baseline),
        ("IC 取值范围", test_ic_in_range),
        ("逐年收益连乘一致", test_yearly_compounds_to_total),
        ("分层净值自洽", test_layered_nav_consistent),
    ]
    failed = 0
    print("=" * 68)
    print("因子检验层测试")
    print("=" * 68)
    for name, fn in tests:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"  [失败] {name}：{exc}")
    print()
    print(f"全部通过（{len(tests) - failed} 项）" if failed == 0
          else f"失败 {failed} 项")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if run_all() else 0)
