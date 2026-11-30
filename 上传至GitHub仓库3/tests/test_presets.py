"""
tests/test_presets.py — 参数预设测试
======================================================================
presets.py 看着只是个常量字典，其实它是整个"参数怎么定的"叙事的落地点：
对比图、Streamlit 下拉、报告素材表全都读它。这里写错的后果不是报错，
而是三处显示的参数不一样，答辩时数字对不上。

这个文件钉死四件事：
    1. 三套预设都合法，且参数互不重复（防止复制粘贴改漏一格）
    2. default 预设与 config.DEFAULT_PARAMS 完全一致
       —— 网页上选"网格最优"跑出来的，必须就是 README 里那组数字
    3. 每套预设的目标权重行和都不超过 1（超了就是偷偷加杠杆）
    4. 国债 ETF 在任何一套预设的排名里都不出现（防御资产不参与进攻）

运行：python tests/test_presets.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from data_loader import build_panel
from presets import DEFAULT_PRESET, PRESETS, fingerprint, label_of, params_of
from strategy import generate_signals


_CACHE = {}


def _panel():
    """面板读一次就够，三套预设共用。"""
    if "p" not in _CACHE:
        _CACHE["p"] = build_panel()
    return _CACHE["p"]


def _signals(name: str):
    """按预设名算一遍信号，结果缓存起来，别让四个测试各算一遍。"""
    if name not in _CACHE:
        _CACHE[name] = generate_signals(_panel(), params_of(name))
    return _CACHE[name]


# ============================================================== 结构 ====
def test_presets_well_formed() -> None:
    """
    三套预设必须存在、标签非空、指纹两两不同。

    指纹重复意味着两套预设参数完全一样 —— 那对比图里会有两条重合的线，
    看起来像"这套参数没用"，实际是复制粘贴漏改了。
    """
    assert len(PRESETS) == 3, f"预设数量应为 3，实际 {len(PRESETS)}"
    assert DEFAULT_PRESET in PRESETS, f"DEFAULT_PRESET={DEFAULT_PRESET!r} 不在预设里"

    prints = {}
    for name in PRESETS:
        label = label_of(name)
        assert label and label.strip(), f"{name} 的标签是空的，图例上会显示成空白"
        fp = fingerprint(params_of(name))
        assert fp not in prints, f"{name} 与 {prints[fp]} 的参数指纹相同（{fp}），疑似写重复"
        prints[fp] = name

    print(f"  [通过] 三套预设合法，指纹互不相同：{prints}")


def test_default_matches_config() -> None:
    """
    default 预设必须逐字段等于 config.DEFAULT_PARAMS。

    这条最容易在改参数时被漏掉：在 config 里调了均线窗口，忘了同步 presets，
    结果网页上选"网格最优"跑出一组和 README 对不上的数字。
    """
    a = params_of("default")
    b = config.DEFAULT_PARAMS
    fields = ["ret_short", "ret_long", "vol_window", "ma_window",
              "top_n", "lam", "rebalance", "w_short", "w_long"]
    for f in fields:
        va, vb = getattr(a, f), getattr(b, f)
        assert va == vb, f"字段 {f} 不一致：presets={va} vs config={vb}"
    print(f"  [通过] default 预设与 config.DEFAULT_PARAMS 完全一致（{fingerprint(a)}）")


# ============================================================== 约束 ====
def test_weights_never_leveraged() -> None:
    """
    每套预设的目标权重，每一行加起来都不能超过 1。

    超过 1 意味着同时买了两份钱的东西，也就是加杠杆。策略设计里没有杠杆，
    真出现了说明"转防御"的逻辑把同一份仓位分配了两次。
    """
    for name in PRESETS:
        weights, _ = _signals(name)
        if weights.empty:
            raise AssertionError(f"{name} 的目标权重表是空的")
        row_sum = weights.sum(axis=1)
        worst = float(row_sum.max())
        assert worst <= 1.0 + 1e-9, f"{name} 有 {int((row_sum > 1 + 1e-9).sum())} 行权重超过 1，最大 {worst:.4f}"
        print(f"  [通过] {name:8s} 权重行和最大 {worst:.4f} ≤ 1（共 {len(weights)} 个调仓日）")


def test_defensive_asset_never_ranked() -> None:
    """
    国债 ETF 不能被当成进攻标的选进来。

    config 里写得很清楚：它只在风险资产跌破均线时承接仓位。一旦它进了排名池，
    2% 出头的波动会让"低波动"这一项把它永远顶到第一，策略就退化成"买国债"了。
    所以这里查两处：入选名单、完整排名，都不许出现它。
    """
    d = config.DEFENSIVE_ASSET
    for name in PRESETS:
        _, detail = _signals(name)
        picked = detail["入选"].astype(str)
        ranked = detail["完整排名"].astype(str)
        bad = int(picked.str.contains(d).sum())
        assert bad == 0, f"{name} 有 {bad} 个调仓日把 {d} 选进了进攻名单"
        bad_rank = int(ranked.str.contains(d).sum())
        assert bad_rank == 0, f"{name} 的完整排名里出现了 {d}，说明它被放进了打分池"
        print(f"  [通过] {name:8s} 国债 ETF 未进入排名（{len(detail)} 个调仓日）")


# ============================================================== 运行器 ====
def run_all() -> int:
    print("=" * 68)
    print("参数预设测试")
    print("=" * 68)

    tests = [
        test_presets_well_formed,
        test_default_matches_config,
        test_weights_never_leveraged,
        test_defensive_asset_never_ranked,
    ]

    failed = []
    for fn in tests:
        print(f"\n{fn.__name__}")
        try:
            fn()
        except AssertionError as exc:
            print(f"  [失败] {exc}")
            failed.append(fn.__name__)
        except Exception as exc:
            print(f"  [异常] {type(exc).__name__}: {exc}")
            failed.append(fn.__name__)

    print("\n" + "=" * 68)
    if failed:
        print(f"失败 {len(failed)}/{len(tests)}：{', '.join(failed)}")
        return 1
    print(f"全部通过（{len(tests)} 项）")
    return 0


if __name__ == "__main__":
    sys.exit(run_all())
