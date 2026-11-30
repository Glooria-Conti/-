"""
tests/run_all.py — 一次跑完所有测试
======================================================================
四个测试文件都可以单独跑，这里只是为了省事：

    python tests/run_all.py

如果装了 pytest，也可以用：

    pytest tests/ -v

测试文件里每个 test_ 函数都是独立的，不依赖执行顺序（面板有缓存，
但缓存只影响速度不影响结果）。
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


MODULES = ["test_data", "test_metrics", "test_lookahead", "test_presets",
           "test_analysis", "test_upload"]


def main() -> int:
    total_fail = []

    for name in MODULES:
        print()
        mod = importlib.import_module(name)
        code = mod.run_all()
        if code != 0:
            total_fail.append(name)

    print()
    print("#" * 68)
    if total_fail:
        print(f"有测试失败的模块：{', '.join(total_fail)}")
        return 1
    print("全部测试通过。")
    print("#" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
