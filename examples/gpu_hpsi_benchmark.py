"""矩阵自由 ``hpsi``（GPU/cupy）vs 稠密 ``H@ψ`` 基准：ng × nbands（任务卡 wave-2/21）。

用法（需要 cupy + 设备/CUDA runtime 的环境；abk-py 无 cupy）::

    CUDA_PATH=<cuda-root> LD_LIBRARY_PATH=<cuda-libs> \
        micromamba run -n <gpu-env> python examples/gpu_hpsi_benchmark.py

比的是**同一个物理量** ``Hψ``（Hartree）的三种算法：

- ``matrixfree``：``hamiltonian_gpu.hpsi``——动能对角 + 势 FFT 实空间乘 + KB GEMV，
  **数据常驻设备**（基/势/投影子/系数/输出都不在计时区间里搬），存储 ``O(ng·nbands + ng·rank)``。
- ``matrixfree(xfer)``：``hamiltonian_gpu.hpsi_numpy``——同样的算法但每步 host↔device 搬输入输出
  （对照，量化"数据常驻"到底省了多少；这正是 wave-2/20 FFT 基准里 2–3.5× 天花板的原因）。
- ``dense numpy``：稠密 ``H``（``run_scf._calc_hamiltonian``）的 numpy GEMM（12 核 OpenBLAS）。
- ``dense cupy``：同一稠密 ``H`` 在设备上的 GEMM（cuBLAS）。

体系：Si 金刚石（2 原子）按截断扫描 ``ng ≈ 283 / 1639 / 3287 / 10081``（npt 相应增大）。
能带数 ``nbands ∈ {8, 32, 64, 128}``（批量前导维）。计时：每个变体预热 1 次 + 重复 5 次取中位，
设备侧计时后同步。显存预算 8 GB（AGENTS.md）：估算工作集超过空闲显存 60% 的组合**跳过**而不是
OOM；稠密 ``H`` 需要 ``ng²·16 B``，``ng`` 大到装不下时只有矩阵自由可行（这正是它的意义）。

诚实声明：稠密 GEMM 是高度优化的 BLAS，小到中等 ng、多能带时**往往比矩阵自由快**（矩阵自由每次
调用要多做 2 次 FFT 的 launch + scatter/gather）。本脚本不挑数据、不调参，交叉点照实打印。
"""

import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from abk.scf import hamiltonian_gpu as hg  # noqa: E402
from abk.scf import planewave_gpu as pwg  # noqa: E402
from abk.scf.density import calc_rho_from_atomic  # noqa: E402
from abk.scf.input import BOHR_PER_ANGSTROM  # noqa: E402
from abk.scf.kb import calc_kb_operator  # noqa: E402
from abk.scf.planewave import (  # noqa: E402
    enumerate_planewaves,
    enumerate_planewaves_at_k,
    fft_g_to_grid,
    fft_grid_to_g,
)
from abk.scf.potential import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from abk.scf.run_scf import _calc_hamiltonian  # noqa: E402

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE_ANGSTROM = 5.43
#: 截断扫描（Hartree）→ Si 原胞的 ng ≈ 283 / 1639 / 3287 / 10081（网格 21³/37³/45³/65³）。
CUTOFFS = [8.0, 25.0, 40.0, 85.0]
NBANDS_LIST = [8, 32, 64, 128]
N_REPEAT = 7
N_WARMUP = 3
#: 显存占用上限：按设备空闲显存的这个比例裁剪组合（8 GB 卡的其他占用要留余量）。
MEMORY_HEADROOM = 0.6


def median_seconds(function, n_repeat=N_REPEAT):
    """跑 ``function()`` 预热后重复 ``n_repeat`` 次，返回中位耗时（秒）。"""
    for _ in range(N_WARMUP):
        function()
    samples = []
    for _ in range(n_repeat):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def diamond_cell(length_angstrom):
    """金刚石 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64)


def build_system(cutoff_hartree):
    """建体系：pws、Γ 球、总势 ``V(G)``、稠密 ``H``、KB 的 ``(P, C)`` 分解。

    势用原子赝密度做试探密度（一步 SCF 的量级，不需要自洽——基准只测算符作用成本）。
    返回 dict；稠密 ``H`` 可能因内存不足缺失（``dense_h`` 为 None）。
    """
    cell = diamond_cell(LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    pseudopotential = read_upf(PP_PATH)
    mesh = pseudopotential["mesh"]
    pws = enumerate_planewaves(cell, cutoff_hartree)
    grid_shape = tuple(pws["grid_shape"])
    volume = pws["volume"]
    basis = enumerate_planewaves_at_k(
        pws["integer_triples"], pws["g_cart"], cutoff_hartree, np.zeros(3)
    )

    structure_factor = calc_structure_factor(pws["g_cart"], positions)
    vloc_g = calc_vloc(
        pws["g_cart"],
        structure_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["local"],
        volume,
        float(pseudopotential["header"]["z_valence"]),
    )
    rho_g = calc_rho_from_atomic(
        np.linalg.norm(pws["g_cart"], axis=1),
        structure_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["rhoatom"],
        volume,
    )
    rho_grid = np.real(fft_g_to_grid(rho_g, grid_shape))
    _, vxc_grid = calc_exc_vxc_lda_pz(rho_grid)
    potential_g = vloc_g + calc_vhartree(rho_g, pws["g2"]) + fft_grid_to_g(vxc_grid, grid_shape)

    projectors, coupling = hg.calc_kb_factorization(
        pseudopotential["nonlocal"]["beta"],
        pseudopotential["nonlocal"]["dij"],
        positions,
        basis["gk_cart"],
        mesh["r"],
        mesh["rab"],
    )
    dense_kb = calc_kb_operator(
        pseudopotential["nonlocal"]["beta"],
        pseudopotential["nonlocal"]["dij"],
        positions,
        basis["gk_cart"],
        mesh["r"],
        mesh["rab"],
        volume,
    )
    dense_h = _calc_hamiltonian(basis, dense_kb, potential_g, grid_shape)
    return {
        "cutoff": cutoff_hartree,
        "ng": basis["ng"],
        "npt": pws["npt"],
        "grid_shape": grid_shape,
        "volume": volume,
        "basis": basis,
        "potential_g": potential_g,
        "projectors": projectors,
        "coupling": coupling,
        "dense_h": dense_h,
    }


def make_coefficients(ng, nbands, seed):
    """球内系数 (nbands, ng)：固定种子保证各变体吃同一份输入。"""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(nbands, ng)) + 1j * rng.normal(size=(nbands, ng))


def main():
    if not pwg.gpu_available():
        print("cupy 设备/cuFFT 不可用：本脚本需要 cupy（见 docs/design/python-scf-flow.md 的 GPU hpsi 段）")
        return 1

    import cupy

    device = cupy.cuda.Device(0)
    properties = cupy.cuda.runtime.getDeviceProperties(0)
    free_bytes, total_bytes = device.mem_info
    name = properties["name"]
    name = name.decode() if isinstance(name, bytes) else name
    print(
        f"cupy {cupy.__version__} / {name} / compute capability "
        f"{properties['major']}.{properties['minor']}"
    )
    print(f"device memory total {total_bytes / 1e9:.2f} GB, free {free_bytes / 1e9:.2f} GB")
    print(f"numpy {np.__version__} / repeats {N_REPEAT} (median), warmup {N_WARMUP}")
    print("计时口径：matrixfree = 数据常驻设备（基/势/投影子/系数/输出均预先搬到设备）；"
          "matrixfree(xfer) 每次含传输；dense = 稠密 GEMM\n")

    budget_bytes = free_bytes * MEMORY_HEADROOM
    header = (
        f"{'cutoff':>6} {'ng':>6} {'npt':>7} {'nb':>4} {'rank':>4} "
        f"{'mf ms':>8} {'mf(xfer) ms':>12} {'dense np ms':>12} {'dense cu ms':>12} "
        f"{'mf/dense np':>11} {'mf/dense cu':>11} {'mf store MB':>11} {'dense MB':>9} "
        f"{'peak MB':>8}"
    )
    print(header)
    print("-" * len(header))

    crossover_dense_numpy = []
    crossover_dense_cupy = []
    for cutoff in CUTOFFS:
        system = build_system(cutoff)
        ng = system["ng"]
        npt = system["npt"]
        grid_shape = system["grid_shape"]
        volume = system["volume"]
        rank = system["projectors"].shape[1]
        basis = system["basis"]

        device_basis = {
            "kinetic": cupy.asarray(basis["kinetic"]),
            "sphere_index": cupy.asarray(basis["sphere_index"]),
        }
        device_potential = cupy.asarray(system["potential_g"])
        device_projectors = cupy.asarray(system["projectors"])
        device_coupling = cupy.asarray(system["coupling"])
        dense_h = system["dense_h"]
        device_dense_h = cupy.asarray(dense_h)
        dense_bytes = ng * ng * 16

        for nbands in NBANDS_LIST:
            # 矩阵自由工作集：系数 + 三个 (nbands, npt) FFT 缓冲 + 结果；稠密另加 ng² 的 H
            matrixfree_bytes = 4 * nbands * npt * 16 + 2 * ng * nbands * 16
            working_bytes = matrixfree_bytes + dense_bytes
            if working_bytes > budget_bytes:
                print(
                    f"{cutoff:6.1f} {ng:6d} {npt:7d} {nbands:4d}  跳过：估算工作集 "
                    f"{working_bytes / 1e9:.2f} GB 超过预算 {budget_bytes / 1e9:.2f} GB"
                )
                continue

            coefficients = make_coefficients(ng, nbands, seed=20250621 + nbands)
            device_coefficients = cupy.asarray(coefficients)

            def apply_resident():
                hg.hpsi(
                    device_coefficients,
                    device_basis,
                    device_potential,
                    device_projectors,
                    device_coupling,
                    grid_shape,
                    volume,
                )
                device.synchronize()

            def apply_transfer():
                hg.hpsi_numpy(
                    coefficients,
                    basis,
                    system["potential_g"],
                    system["projectors"],
                    system["coupling"],
                    grid_shape,
                    volume,
                )

            # 先测两个稠密 GEMM（纯 CPU / 纯设备 BLAS），再测矩阵自由——避免设备侧 FFT plan
            # 创建等一次性开销混进 CPU 计时
            dense_numpy_seconds = median_seconds(lambda: dense_h @ coefficients.T)

            def apply_dense_cupy():
                # GEMM 是异步的：计时区间里必须同步，否则测到的只是 launch 开销
                device_dense_h @ device_coefficients.T
                device.synchronize()

            dense_cupy_seconds = median_seconds(apply_dense_cupy)
            matrixfree_seconds = median_seconds(apply_resident)
            transfer_seconds = median_seconds(apply_transfer)
            device.synchronize()
            peak_bytes = cupy.get_default_memory_pool().total_bytes()

            print(
                f"{cutoff:6.1f} {ng:6d} {npt:7d} {nbands:4d} {rank:4d} "
                f"{matrixfree_seconds * 1e3:8.3f} {transfer_seconds * 1e3:12.3f} "
                f"{dense_numpy_seconds * 1e3:12.3f} {dense_cupy_seconds * 1e3:12.3f} "
                f"{dense_numpy_seconds / matrixfree_seconds:11.2f} "
                f"{dense_cupy_seconds / matrixfree_seconds:11.2f} "
                f"{matrixfree_bytes / 1e6:11.1f} {dense_bytes / 1e6:9.1f} "
                f"{peak_bytes / 1e6:8.1f}"
            )
            if matrixfree_seconds < dense_numpy_seconds:
                crossover_dense_numpy.append((system["cutoff"], ng, nbands,
                                              dense_numpy_seconds / matrixfree_seconds))
            if matrixfree_seconds < dense_cupy_seconds:
                crossover_dense_cupy.append((system["cutoff"], ng, nbands,
                                             dense_cupy_seconds / matrixfree_seconds))
            del coefficients, device_coefficients
            cupy.get_default_memory_pool().free_all_blocks()

        # 存储优势：稠密 H 是 O(ng²)，矩阵自由是 O(ng·nbands + ng·rank)
        print(
            f"  → ng={ng}: 稠密 H 需 {dense_bytes / 1e6:.0f} MB（ng²·16 B）；"
            f"矩阵自由需 {(ng * 8 + ng * rank) * 16 / 1e6:.2f} MB（ng·nbands + ng·rank，"
            f"nbands=8, rank={rank}）+ 势/网格缓冲 {2 * npt * 16 / 1e6:.2f} MB"
        )
        del device_basis, device_potential, device_projectors, device_coupling
        del device_dense_h, dense_h, system
        cupy.get_default_memory_pool().free_all_blocks()

    print()
    print("矩阵自由（数据常驻）赢稠密 numpy GEMM 的组合：")
    if crossover_dense_numpy:
        for cutoff, ng, nbands, ratio in crossover_dense_numpy:
            print(f"  cutoff {cutoff} Ha (ng {ng}) × nbands {nbands}: {ratio:.2f}x")
    else:
        print("  无——本次扫描里稠密 numpy GEMM 全程更快（小 ng/多能带时 BLAS 极强）。")
    print("矩阵自由（数据常驻）赢稠密 cupy GEMM 的组合：")
    if crossover_dense_cupy:
        for cutoff, ng, nbands, ratio in crossover_dense_cupy:
            print(f"  cutoff {cutoff} Ha (ng {ng}) × nbands {nbands}: {ratio:.2f}x")
    else:
        print("  无——本次扫描里稠密 cupy GEMM 全程更快。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
