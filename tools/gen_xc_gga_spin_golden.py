"""生成 GGA PBE 共线自旋极化（nspin=2）的 C++/Python 同源对拍基准（任务卡 BL-spin-02）。

三份基准，覆盖三层契约：

1. ``pbe_spin_cubic5.txt`` / ``pbe_spin_cubic5_vacuum.txt`` —— **整条管线**（每自旋谱梯度
   → σ[3] = (uu, ud, dd) → libxc GGA nspin=2 → 交叉通量 → 每自旋谱散度 → v_up/v_down）的
   Python 参考。被测是 C++ 侧 ``gga.h`` 的三个 spin 变体 + ``potential.h`` 的
   ``calc_exc_vxc_gga``（nspin 重载）。判据 1e-12（FFTW 与 numpy pocketfft 的舍入差）。
2. ``pbe_spin_elementwise.txt`` —— **libxc GGA nspin=2 调用契约**本身：给定
   (ρ_up, ρ_down, σ_uu, σ_ud, σ_dd) 逐点返回 exc、vrho_up/vrho_down、vsigma[3]。两侧调同
   一个 ``libxc.so.15`` 7.2.1，判据 1e-15（应逐位相同）。含真空/阈值边界与全极化点。
3. ζ=0 退化自检：本脚本对 ``ρ_up = ρ_down = ρ/2`` 的网格把 spin 管线结果与非极化
   ``calc_exc_vxc_gga_libxc`` 对拍并打印实测差（硬门在 pytest/ctest 里另立）。

网格与索引序与 BL-gga-02 的生成器一致：立方晶胞 a = 2π（Bohr）⇒ 倒格矢 = 整数频率；数组
形状取 ``(nz, ny, nx)`` 展平，使 numpy 的 C 序展平**恰是** C++ 的 ``[iz][iy][ix]`` slab 序。

用法（仓库根目录）::

    micromamba run -n abk-py python tools/gen_xc_gga_spin_golden.py

输出：``tests/data/xc_gga_spin/*.txt``（``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import numpy as np  # noqa: E402  (须在 sys.path 修正后导入，与其它 golden 脚本同序)

from adm.scf import (  # noqa: E402
    calc_exc_vxc_gga_libxc,
    calc_exc_vxc_gga_spin_libxc,
    calc_grid_gradient,
    libxc,
)

DATA_DIR = REPO_ROOT / "tests" / "data" / "xc_gga_spin"
#: 网格点数（每轴）：频率恰为 {0,±1,±2}，三个方向的谐波都能精确表示。
GRID = 5
#: 立方晶胞边长（Bohr）：a = 2π ⇒ 倒格矢 = 整数频率（reciprocal = I）。
CELL_LENGTH = 2.0 * np.pi
#: 真空锚点值（低于 ρ_up + ρ_down > 1e-14 的占据判据）。
VACUUM = 1e-15


def _grid():
    spacing = CELL_LENGTH / GRID
    axes = [np.arange(GRID) * spacing for _ in range(3)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    frequencies = [np.rint(np.fft.fftfreq(GRID) * GRID).astype(np.int64) for _ in range(3)]
    triples = np.stack(np.meshgrid(*frequencies, indexing="ij"), axis=-1).reshape(-1, 3)
    return coords, triples.astype(np.float64)


def _spin_density(coords):
    """与 pytest（tests/python/test_scf/test_potential_gga_spin.py）逐字一致的 ``(npt, 2)``。"""
    spin_up = 0.5 + 0.2 * np.cos(coords[:, 0]) + 0.1 * np.cos(coords[:, 1] + coords[:, 2])
    spin_down = 0.5 + 0.15 * np.cos(coords[:, 2] + 0.7) - 0.08 * np.sin(2.0 * coords[:, 1])
    return np.stack([spin_up, spin_down], axis=-1)


def _format(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values).ravel())


def _write_spin_lines(target, name, reference, lines):
    lines = [f"version 1", f"case {name}", f"reference {reference}", *lines]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target.relative_to(REPO_ROOT)}", flush=True)


def _write_pipeline(name, density, g_cart, shape):
    exc, vxc = calc_exc_vxc_gga_spin_libxc(density, g_cart, shape)
    npt = density.shape[0]
    _write_spin_lines(
        DATA_DIR / f"{name}.txt",
        name,
        "python_calc_exc_vxc_gga_spin_libxc",
        [
            f"ngrid {GRID} {GRID} {GRID}",
            # reciprocal 行主序（b_i 是第 i 行）：a = 2π·I ⇒ b = I。
            "reciprocal 1 0 0 0 1 0 0 0 1",
            f"npt {npt}",
            f"rho_up {npt} {_format(density[:, 0])}",
            f"rho_down {npt} {_format(density[:, 1])}",
            f"exc {npt} {_format(exc)}",
            f"vxc_up {npt} {_format(vxc[:, 0])}",
            f"vxc_down {npt} {_format(vxc[:, 1])}",
        ],
    )
    print(
        f"    exc∈[{exc.min():.6f},{exc.max():.6f}] v_up∈[{vxc[:, 0].min():.6f},"
        f"{vxc[:, 0].max():.6f}] v_down∈[{vxc[:, 1].min():.6f},{vxc[:, 1].max():.6f}]",
        flush=True,
    )


def _elementwise_sigma(spin_up, spin_down, g_cart, shape):
    """σ 的三分量：真实谱梯度 + 一组"合成 σ"点（扫宽 s 区间，含 σ_ud 交叉项）。"""
    gradient_up = calc_grid_gradient(spin_up, g_cart, shape)
    gradient_down = calc_grid_gradient(spin_down, g_cart, shape)
    sigma = np.stack(
        [
            np.einsum("ia,ia->i", gradient_up, gradient_up),
            np.einsum("ia,ia->i", gradient_up, gradient_down),
            np.einsum("ia,ia->i", gradient_down, gradient_down),
        ],
        axis=-1,
    )
    selection = np.arange(0, spin_up.size, 4)
    multipliers = np.resize(np.array([0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0]), selection.size)
    scale = multipliers * 1e-2
    total = spin_up + spin_down
    sigma[selection, 0] = scale * total[selection] ** (8.0 / 3.0)
    sigma[selection, 1] = 0.5 * scale * total[selection] ** (8.0 / 3.0)
    sigma[selection, 2] = 0.25 * scale * total[selection] ** (8.0 / 3.0)
    return sigma


def _write_elementwise(density, g_cart, shape):
    sigma = _elementwise_sigma(density[:, 0], density[:, 1], g_cart, shape)
    exchange = libxc.calc_gga_exc_vxc_spin(density, sigma, 2, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc_spin(density, sigma, 2, libxc.GGA_C_PBE)
    occupied = density.sum(axis=-1) > 1e-14
    exc = np.where(occupied, exchange[0] + correlation[0], 0.0)
    vrho = np.where(occupied[..., None], exchange[1] + correlation[1], 0.0)
    vsigma = np.where(occupied[..., None], exchange[2] + correlation[2], 0.0)
    npt = density.shape[0]
    _write_spin_lines(
        DATA_DIR / "pbe_spin_elementwise.txt",
        "pbe_spin_elementwise",
        "python_calc_gga_exc_vxc_spin",
        [
            f"npt {npt}",
            f"rho_up {npt} {_format(density[:, 0])}",
            f"rho_down {npt} {_format(density[:, 1])}",
            f"sigma {3 * npt} {_format(sigma)}",
            f"exc {npt} {_format(exc)}",
            f"vrho_up {npt} {_format(vrho[:, 0])}",
            f"vrho_down {npt} {_format(vrho[:, 1])}",
            f"vsigma {3 * npt} {_format(vsigma)}",
        ],
    )
    print(f"    σ_uu∈[0,{sigma[:, 0].max():.3e}] σ_ud∈[0,{sigma[:, 1].max():.3e}]", flush=True)


def _zeta_zero_difference(density, g_cart, shape):
    """ζ=0 退化自检：spin 管线 vs 非极化 ``calc_exc_vxc_gga_libxc`` 的最大绝对差。"""
    total = density[:, 0] + density[:, 1]
    spin_exc, spin_vxc = calc_exc_vxc_gga_spin_libxc(
        np.stack([total / 2.0, total / 2.0], axis=-1), g_cart, shape
    )
    plain_exc, plain_vxc = calc_exc_vxc_gga_libxc(total, g_cart, shape)
    return max(
        float(np.max(np.abs(spin_exc - plain_exc))),
        float(np.max(np.abs(spin_vxc[:, 0] - plain_vxc))),
        float(np.max(np.abs(spin_vxc[:, 1] - plain_vxc))),
    )


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    coords, g_cart = _grid()
    shape = (GRID, GRID, GRID)
    density = _spin_density(coords)

    _write_pipeline("pbe_spin_cubic5", density, g_cart, shape)

    # 真空案例：5 个格点**两个通道**都压到 1e-15（总密度低于掩码）。
    vacuum_density = density.copy()
    vacuum_density[[0, 5, 40, 77, 124], :] = VACUUM
    _write_pipeline("pbe_spin_cubic5_vacuum", vacuum_density, g_cart, shape)

    # 元素逐点案例：掺入 0 / denormal / 阈值邻域 / 全极化（单通道为 0）点。
    elementwise_density = density.copy()
    anchored = [3, 9, 21, 55, 99]
    elementwise_density[anchored, 0] = np.array([0.0, 1e-300, VACUUM, 1.1e-14, 2e-14])
    elementwise_density[anchored, 1] = np.array([0.0, 0.0, VACUUM, 0.0, 0.0])
    _write_elementwise(elementwise_density, g_cart, shape)

    print(f"ζ=0 对非极化 GGA 的最大绝对差 {_zeta_zero_difference(density, g_cart, shape):.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
