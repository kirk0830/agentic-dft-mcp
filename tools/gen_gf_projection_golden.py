"""生成通用 ⟨G|f⟩ 投影核 C++ 实现的 **Python 对照基准**（任务卡 wave-14/25b-2）。

被测实现：``include/adm/scf/gf_projection.h::calc_gf_projection``
（组装层：4π(−i)^l·y_lm(Ĝ+k)·F_{lζ}(|G+k|)·e^{−i(G+k)·τ_a}，列序 (l,ζ) → m → atom）。

对照基线是 **Python oracle** ``python/adm/scf/gf_projection.py::calc_gf_projection``
（ADR-0052 D5：Python 参考实现保留作 oracle；本脚本只调用它产数据，不改 Python 生产代码）。

用例刻意覆盖三类风险：

1. ``si_diamond`` / ``h_multi_projector``：真实 UPF 的 β 径向表（``r·β`` 文件原样，l ≤ 1）+
   **natom = 2**（单原子会掩盖逐原子相位与列序错误）；H 的 ``l = [0, 0, 1]`` 额外钉住
   「同 l 多通道 ζ 排序」（两个 s 通道铺成两列）。
2. ``gaussian_l23``：**合成高斯径向通道 l = 2, 3**（``r·f = r^{l+1}·e^{−αr²}``）——一般 l
   覆盖不依赖赝势里恰好有 d/f 投影子。
3. ``g_shifted_zero``：k = −b₁ 让球内出现 **G+k = 0** 的行，钉住「l ≥ 1 列精确 0、
   l = 0 正常」（kb.h:104-106 先例）。

G 球沿 ``planewave.py`` 的枚举先例（``enumerate_planewaves`` + ``enumerate_planewaves_at_k``）；
本内核**无 comm 参数**，故基准文件与 rank 数无关（单进程一次生成即权威）。

用法（abk-py 环境，单线程 BLAS 已在 import numpy 前钉死）::

    micromamba run -n abk-py python tools/gen_gf_projection_golden.py

输出：``tests/data/gf_projection/projection.txt``（``%.17g`` 落盘，可精确回读）。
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

from adm.io import read_upf  # noqa: E402
from adm.scf import BOHR_PER_ANGSTROM  # noqa: E402
from adm.scf import planewave as pw  # noqa: E402
from adm.scf.gf_projection import calc_gf_projection  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "gf_projection"
SI_UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
H_UPF_PATH = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"


def channels_from_upf(path):
    """UPF 非局域 β → 通道表（``radial`` = r·β 原样；ζ 为同 l 内从 0 起的编号，按 (l, ζ) 升序）。"""
    pseudopotential = read_upf(path)
    zeta_counter = {}
    channels = []
    for beta in sorted(
        pseudopotential["nonlocal"]["beta"],
        key=lambda item: (int(item["angular_momentum"]), int(item["index"])),
    ):
        angular_momentum = int(beta["angular_momentum"])
        zeta_index = zeta_counter.get(angular_momentum, 0)
        zeta_counter[angular_momentum] = zeta_index + 1
        channels.append(
            {
                "radial": np.asarray(beta["radial"], dtype=np.float64),
                "angular_momentum": angular_momentum,
                "zeta_index": zeta_index,
            }
        )
    mesh = pseudopotential["mesh"]
    return (
        channels,
        np.asarray(mesh["r"], dtype=np.float64),
        np.asarray(mesh["rab"], dtype=np.float64),
    )


def gaussian_channels(angular_momenta, alpha=1.0, spacing=0.02, radius=8.0):
    """合成高斯通道 ``r·f(r) = r^{l+1}·e^{−αr²}``（f = r^l·e^{−αr²} 的一般 l 锚点）。"""
    mesh_r = np.arange(spacing, radius, spacing)
    mesh_rab = np.full_like(mesh_r, spacing)
    channels = [
        {
            "radial": np.exp(-alpha * mesh_r**2) * mesh_r ** (angular_momentum + 1),
            "angular_momentum": angular_momentum,
            "zeta_index": 0,
        }
        for angular_momentum in angular_momenta
    ]
    return channels, mesh_r, mesh_rab


def diamond_cell():
    """Si 金刚石 fcc 原胞（a = 5.43 Å → Bohr）。"""
    half = 5.43 / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM


def cubic_cell():
    """简立方 8 Bohr：倒格矢解析（2π/8），G+k=0 用例的 k = −b₁ 可直接写出。"""
    return 8.0 * np.eye(3)


def sphere(cell, cutoff, wavevector):
    """给定 k 的 G+k 球（沿 planewave.py 枚举；k = 0 时逐位退回 Γ 球）。"""
    planewaves = pw.enumerate_planewaves(cell, cutoff)
    return np.asarray(
        pw.enumerate_planewaves_at_k(
            planewaves["integer_triples"],
            planewaves["g_cart"],
            cutoff,
            np.asarray(wavevector, dtype=np.float64),
        )["gk_cart"],
        dtype=np.float64,
    )


def build_cases():
    """(case 名, 通道表, 网格 r, 网格 rab, 原子位置, G+k 球)。"""
    si_channels, si_radius, si_weights = channels_from_upf(SI_UPF_PATH)
    h_channels, h_radius, h_weights = channels_from_upf(H_UPF_PATH)
    gaussian, gaussian_radius, gaussian_weights = gaussian_channels((2, 3))

    diamond = diamond_cell()
    si_positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ diamond
    cubic = cubic_cell()
    h_positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cubic
    gaussian_positions = np.array([[0.3, -0.2, 0.5], [3.6, 2.9, 4.2]])
    wavevector_zero = np.zeros(3)
    wavevector_minus_first_reciprocal = np.array([-(2.0 * np.pi / 8.0), 0.0, 0.0])

    return (
        # 真实 Si：s + p 通道 × 2 原子（相位/列序风险）。
        ("si_diamond", si_channels, si_radius, si_weights, si_positions,
         sphere(diamond, 4.0, wavevector_zero)),
        # 真实 H：l = [0, 0, 1]（同 l 两通道的 ζ 排序）× 2 原子。
        ("h_multi_projector", h_channels, h_radius, h_weights, h_positions,
         sphere(cubic, 4.0, wavevector_zero)),
        # 合成高斯 l = 2, 3（一般 l 不依赖赝势 d/f 数据）× 2 原子。
        ("gaussian_l23", gaussian, gaussian_radius, gaussian_weights, gaussian_positions,
         sphere(cubic, 2.0, wavevector_zero)),
        # G+k = 0 行：l ≥ 1 列精确 0、l = 0 正常（k = −b₁ 让 G = +b₁ 落到球内）。
        ("g_shifted_zero", si_channels, si_radius, si_weights, h_positions,
         sphere(cubic, 2.0, wavevector_minus_first_reciprocal)),
    )


def format_double(values):
    """%.17g 平铺，保证 C++ strtod 精确回读。"""
    flat = np.asarray(values, dtype=np.float64).ravel()
    return " ".join(f"{float(value):.17g}" for value in flat)


def format_complex(values):
    """逐元素 ``re im`` 交错平铺（complex128）。"""
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def main() -> int:
    lines = ["version 1", "reference python_adm_scf_gf_projection"]
    for name, channels, mesh_r, mesh_rab, positions, gk_cart in build_cases():
        projection = calc_gf_projection(channels, positions, gk_cart, mesh_r, mesh_rab)
        # 通道表按 (l, ζ) 升序铺列（C++ 核要求同序输入；此处与 oracle 的排序结果对齐）。
        ordered = sorted(channels, key=lambda item: (item["angular_momentum"], item["zeta_index"]))
        radial_table = np.stack([item["radial"] for item in ordered], axis=0)
        angular_momenta = np.array([item["angular_momentum"] for item in ordered], dtype=np.int64)
        radial_indices = np.array([item["zeta_index"] for item in ordered], dtype=np.int64)
        column_count = sum(
            (2 * item["angular_momentum"] + 1) * positions.shape[0] for item in ordered
        )
        if projection.shape != (gk_cart.shape[0], column_count):
            raise RuntimeError(f"{name}: 列数 {projection.shape} != 期望 {column_count}")

        lines.append(f"case {name}")
        lines.append(f"channel_count {angular_momenta.size}")
        lines.append(
            f"angular_momenta {angular_momenta.size} "
            + " ".join(str(int(value)) for value in angular_momenta)
        )
        lines.append(
            f"radial_indices {radial_indices.size} "
            + " ".join(str(int(value)) for value in radial_indices)
        )
        lines.append(f"atom_count {positions.shape[0]}")
        lines.append(f"atom_positions {positions.size} " + format_double(positions))
        lines.append(f"grid_size {mesh_r.size}")
        lines.append(f"grid_radius {mesh_r.size} " + format_double(mesh_r))
        lines.append(f"grid_weights {mesh_rab.size} " + format_double(mesh_rab))
        lines.append(f"radial_table {radial_table.size} " + format_double(radial_table))
        lines.append(f"ng {gk_cart.shape[0]}")
        lines.append(f"g_shifted {gk_cart.size} " + format_double(gk_cart))
        lines.append(f"column_count {column_count}")
        lines.append(f"projection {projection.size} " + format_complex(projection))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "projection.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
