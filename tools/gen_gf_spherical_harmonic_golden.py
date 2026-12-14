"""生成 gf 一般 l 实球谐 C++ 内核的 **Python 对照基准**（任务卡 wave-14/25b-1）。

被测实现：``include/adm/scf/gf_spherical_harmonic.h::calc_gf_spherical_harmonic``
（一般 l、无 Condon-Shortley、m>0 cos(mφ)/m<0 sin(|m|φ) 全正号、正交归一）。

对照基线是 **25a Python oracle** ``python/adm/scf/spherical_harmonic.py::calc_real_spherical_harmonic``，
逐式同构（ADR-0052 D2）；本脚本只调用它产数据，**不改 Python 生产代码**。

方向集刻意不含零向量：Python oracle 的原始递推对零向量的 m>0 通道不强制归零
（docstring 契约是 l≥1 → 0），而 C++ 按任务卡在零向量分支显式置零；
零向量契约由 C++ 测试单独钉死，golden 只覆盖公式一致的方向。

用法（abk-py 环境，单线程 BLAS 已在 import numpy 前钉死）::

    micromamba run -n abk-py python tools/gen_gf_spherical_harmonic_golden.py

输出：``tests/data/gf_spherical_harmonic/harmonics.txt``（``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

# golden 必须逐字节可复现：多线程 BLAS 的求和序不确定，故在 import numpy 之前钉成单线程
# （numpy 在 import 时读取这些变量；须先于所有 adm/numpy 间接导入）。
import os

for _var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf.spherical_harmonic import calc_real_spherical_harmonic  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "gf_spherical_harmonic"
MAX_ANGULAR_MOMENTUM = 6

#: 一般取向（覆盖正负 x/y/z、轴向与斜向），归一化后写入 golden；C++ 读回同值逐点比较。
_RAW_DIRECTIONS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.6, -0.48, 0.64],
        [-0.5, 0.5, 0.7071067811865476],
        [0.3, 0.4, -0.5],
        [-0.2, -0.3, -0.4],
        [0.8, 0.0, -0.6],
        [0.0, -0.6, -0.8],
    ],
    dtype=np.float64,
)


def make_unit_directions() -> np.ndarray:
    """返回 (n, 3) 单位方向（行主序，全部非零）。"""
    lengths = np.linalg.norm(_RAW_DIRECTIONS, axis=1)
    return _RAW_DIRECTIONS / lengths[:, None]


def format_double(values: np.ndarray) -> str:
    """%.17g 平铺，保证 C++ strtod 精确回读。"""
    flat = np.asarray(values, dtype=np.float64).ravel()
    return " ".join(f"{float(value):.17g}" for value in flat)


def main() -> int:
    directions = make_unit_directions()
    channels = [
        (angular_momentum, magnetic)
        for angular_momentum in range(MAX_ANGULAR_MOMENTUM + 1)
        for magnetic in range(-angular_momentum, angular_momentum + 1)
    ]
    lines = [
        "version 1",
        "case gf_spherical_harmonics",
        "reference python_adm_scf_spherical_harmonic",
        f"ndirections {directions.shape[0]}",
        f"directions {directions.size} " + format_double(directions),
        f"nchannels {len(channels)}",
    ]
    for angular_momentum, magnetic in channels:
        values = calc_real_spherical_harmonic(angular_momentum, magnetic, directions)
        lines.append(
            f"channel {angular_momentum} {magnetic} {values.size} " + format_double(values)
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "harmonics.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
