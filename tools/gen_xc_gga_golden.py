"""生成 GGA PBE 的 C++/Python 同源对拍基准（任务卡 BL-gga-02）。

两份基准，覆盖两个不同的契约层：

1. ``pbe_cubic5.txt`` / ``pbe_cubic5_vacuum.txt`` —— **整条管线**（谱梯度 → σ → libxc GGA
   → 通量 → 谱散度 → v_xc）的 Python 参考。被测是 C++ 侧五个 free function 的组合
   （``include/adm/scf/gga.h`` + ``potential.h::calc_exc_vxc_gga``）。判据 1e-12（FFTW 与
   numpy pocketfft 的舍入差，非逐位）。
2. ``pbe_elementwise.txt`` —— **libxc GGA 调用契约**本身：给定 (ρ, σ) 逐点返回 exc=εx+εc、
   vrho、vsigma。两侧调同一个 ``libxc.so.15`` 7.2.1，判据 1e-15（应逐位相同）。

网格与索引序：立方晶胞 a = 2π（Bohr）⇒ 倒格矢 = 整数频率 ``(kz, ky, kx)``（随数组轴序）；
数组形状取 ``(nz, ny, nx)``，使 numpy 的 C 序展平**恰是** C++ 的 ``[iz][iy][ix]`` slab 序，
故基准里的 rho/exc/vxc 是同一套平坦下标，C++ 侧按 z-plane 偏移切片即可（与 rank 数无关）。

用法（仓库根目录）::

    micromamba run -n abk-py python tools/gen_xc_gga_golden.py

输出：``tests/data/xc_gga/*.txt``（``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import numpy as np  # noqa: E402  (须在 sys.path 修正后导入，与其它 golden 脚本同序)

from adm.scf import calc_exc_vxc_gga_libxc, libxc  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data" / "xc_gga"
#: 网格点数（每轴）：5 点 ⇒ 频率 {0,±1,±2}，足以承载三个方向的谐波且小到秒级。
GRID = 5
#: 立方晶胞边长（Bohr）：a = 2π ⇒ 倒格矢 = 整数频率（reciprocal = I）。
CELL_LENGTH = 2.0 * np.pi
#: 真空锚点值（低于 ρ > 1e-14 的占据判据）。
VACUUM = 1e-15


def _grid():
    spacing = CELL_LENGTH / GRID
    axes = [np.arange(GRID) * spacing for _ in range(3)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    frequencies = [np.rint(np.fft.fftfreq(GRID) * GRID).astype(np.int64) for _ in range(3)]
    triples = np.stack(np.meshgrid(*frequencies, indexing="ij"), axis=-1).reshape(-1, 3)
    return coords, triples.astype(np.float64)


def _density(coords):
    """与 pytest（tests/python/test_scf/test_potential_gga.py）逐字一致的光滑正密度。"""
    return (
        1.0
        + 0.4 * np.cos(coords[:, 0])
        + 0.2 * np.cos(coords[:, 1] + coords[:, 2])
        + 0.15 * np.sin(2.0 * coords[:, 2])
    )


def _format(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values).ravel())


def _write_pipeline(name, density, g_cart, shape):
    exc, vxc = calc_exc_vxc_gga_libxc(density, g_cart, shape)
    lines = [
        "version 1",
        f"case {name}",
        "reference python_calc_exc_vxc_gga_libxc",
        f"ngrid {GRID} {GRID} {GRID}",
        # reciprocal 行主序（b_i 是第 i 行）：a = 2π·I ⇒ b = I。
        "reciprocal 1 0 0 0 1 0 0 0 1",
        f"npt {density.size}",
        f"rho {density.size} {_format(density)}",
        f"exc {density.size} {_format(exc)}",
        f"vxc {density.size} {_format(vxc)}",
    ]
    target = DATA_DIR / f"{name}.txt"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"wrote {target.relative_to(REPO_ROOT)}（exc∈[{exc.min():.6f},{exc.max():.6f}] "
        f"vxc∈[{vxc.min():.6f},{vxc.max():.6f}]）",
        flush=True,
    )


def _write_elementwise(density, g_cart, shape):
    """libxc GGA 调用契约：ρ 与合成 σ（覆盖 0 … 大值、含真空点）→ exc/vrho/vsigma 之和。"""
    from adm.scf.planewave import calc_grid_gradient

    gradient = calc_grid_gradient(density, g_cart, shape)
    sigma = np.einsum("ia,ia->i", gradient, gradient)
    # 再叠一组"合成 σ"点，把 PBE 的增强因子扫到更宽的 s 区间（含 σ = 0 与低密度点）。
    selection = np.arange(0, density.size, 4)
    multipliers = np.resize(np.array([0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0]), selection.size)
    sigma = sigma.copy()
    sigma[selection] = multipliers * 1e-2 * density[selection] ** (8.0 / 3.0)
    exchange = libxc.calc_gga_exc_vxc(density, sigma, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc(density, sigma, libxc.GGA_C_PBE)
    occupied = density > 1e-14
    exc = np.where(occupied, exchange[0] + correlation[0], 0.0)
    vrho = np.where(occupied, exchange[1] + correlation[1], 0.0)
    vsigma = np.where(occupied, exchange[2] + correlation[2], 0.0)
    lines = [
        "version 1",
        "case pbe_elementwise",
        "reference python_calc_gga_exc_vxc",
        f"npt {density.size}",
        f"rho {density.size} {_format(density)}",
        f"sigma {density.size} {_format(sigma)}",
        f"exc {density.size} {_format(exc)}",
        f"vrho {density.size} {_format(vrho)}",
        f"vsigma {density.size} {_format(vsigma)}",
    ]
    target = DATA_DIR / "pbe_elementwise.txt"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target.relative_to(REPO_ROOT)}（σ∈[0,{sigma.max():.3e}]）", flush=True)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    coords, g_cart = _grid()
    shape = (GRID, GRID, GRID)
    density = _density(coords)

    _write_pipeline("pbe_cubic5", density, g_cart, shape)

    # 真空案例：5 个格点压到 1e-15（低于掩码），其余保持光滑——检验两侧掩码/通量掩码一致。
    vacuum_density = density.copy()
    vacuum_density[[0, 5, 40, 77, 124]] = VACUUM
    _write_pipeline("pbe_cubic5_vacuum", vacuum_density, g_cart, shape)

    # 元素逐点案例：同一密度再掺入 0/denormal/阈值邻域，覆盖掩码边界。
    elementwise_density = density.copy()
    elementwise_density[[3, 9, 21, 55, 99]] = np.array([0.0, 1e-300, VACUUM, 1.1e-14, 2e-14])
    _write_elementwise(elementwise_density, g_cart, shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
