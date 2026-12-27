"""wave-36/N3b：GPU 轨 device GGA（PBE）路径（路线 C：device libxc ＋ device 谱梯度/散度）。

构型：单 Si（``Si_ONCV_PBE-1.0.upf``，PBE、无 NLCC）14 Bohr 正交胞、Γ-only、cutoff 6 Ha；势装配
直接在备料密度上对拍（不跑 SCF，见 ``_prepare_alloc``）。

覆盖硬门（ADR-0082 D4/D5/D10 验收 1/4）：

1. **device libxc 桥 D10 RAII 4 硬约束**：flags 显式 ``ON_DEVICE=262144``（D10①）；求值前
   sync 流（``__init__`` 排空 + ``__exit__`` end 前同步，D10②——本机实测「已释放过 device
   泛函后在流上留飞行内核再建新泛函」会让 ``xc_func_init_flags`` 段错误）；宿主指针拒
   （``TypeError``，D10③）；**单库守**（本进程已载库 == cuda 构建；请求不同路径即 ``OSError``，
   D10④）。
2. **device 谱梯度/散度核 vs numpy 参考**（镜像 ``planewave.py:201-252``）≤1e-12。
3. **PBE device 泛函核（nspin1/nspin2）vs host libxc 同版本 7.2.1** ≤1e-12；ζ=±1 端点登记地板
   （ADR-0082 D9：``GGA_C_PBE vrho`` 实测 4.95e-11，9/144 点 >1e-12；良态区 0 点 >1e-12）；
   ζ=0 精确对称化（D14）；真空掩码按总密度（合同点 5）。
4. **整势 device 支**（判据收 ``pbe``）：nspin1/nspin2 跨轨（device vs threads host 同构建）
   ≤1e-12＋meta ``xc="pbe"``；**D5 搬运计量门**（``_store`` 计数 / host 快照零 / ``asnumpy`` /
   ``asarray`` 尺寸）＋显存口径（驻留槽 O(npt)、瞬态梯度/通量 O(npt·nspin·3)、无 ng×ng）。

导入顺序：``numpy`` 先于 ``adm``（沿 ``gpu_cases`` 约定）；cupy 只在 GPU 真轨函数内导入。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from gpu_cases import Session, gpu_only, gpu_session

from adm.io import read_upf
from adm.scf import enumerate_planewaves, libxc, libxc_device, planewave_gpu, potential, potential_gga_gpu
from adm.session import (
    calc_vh_vloc_vxc,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    init_rho_from_atomic,
    set_positions_charges,
)
from adm.session._gpu.accessors import ViewAccessors
from adm.session._gpu.workspace import GpuWorkspace
from adm.session._layout import density_g_rows, density_rows, gather_rows, scatter_rows

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data"
PP_PBE = DATA / "Si_ONCV_PBE-1.0.upf"
LENGTH = 14.0
CUTOFF = 6.0
POSITIONS = np.array([[5.0, 7.0, 7.2]])
SPECIES_INDEX = np.zeros(1, dtype=np.int32)
TOL = 1e-12
#: D10① 的显式设备标志（本地 xc.h 7.2.1：``XC_FLAGS_ON_DEVICE (1<<18)``）。
ON_DEVICE_FLAG = 262144
#: ζ=±1 端点 ``GGA_C_PBE vrho`` 登记地板（ADR-0082 D9；本仓 CUDA 构建实测 4.95e-11，9/144 点）。
ZETA_ENDPOINT_VRHO_FLOOR = 5e-11


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-300))


def _prepare_alloc(session: Session, upf: dict, positions: np.ndarray) -> np.ndarray:
    """setup + allocate_* + 形状因子/KB/初始价密度（**未调** calc_vh_vloc_vxc）；返回 C-order ρ。"""
    angular = np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    mesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    natom = int(positions.shape[0])
    charges = np.full(natom, float(upf["header"]["z_valence"]), dtype=np.float64)
    session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(natom, [angular], [mesh], presence, SPECIES_INDEX, 4.0 * CUTOFF)
    set_positions_charges(session, positions.copy(), charges)
    init_kbproj_vloc_core_tables(session, [upf])
    init_pwproj_tables(session, [upf])
    init_gplusk_ekin_kb(session, [upf], SPECIES_INDEX, positions, np.zeros((1, 3)))
    init_rho_from_atomic(session, [upf], SPECIES_INDEX, positions)
    return gather_rows(np.asarray(session.rho_grid()), density_rows(session))


def _spin_density(rho: np.ndarray) -> np.ndarray:
    """价密度 → ζ(r) ∈ [0, 0.6] 的自旋分辨 ``(npt, 2)``（两通道处处为正）。"""
    polarization = 0.6 * rho / float(np.max(rho))
    spin_up = 0.5 * rho * (1.0 + polarization)
    return np.stack([spin_up, rho - spin_up], axis=-1)


def _smooth_grid(points: int) -> tuple[np.ndarray, np.ndarray, tuple, np.ndarray]:
    """平滑正密度网格（无真空噪声）＋全网格 G/FFT 形状（sphere 无关的谱算子入参）。"""
    pws = enumerate_planewaves(np.eye(3) * 8.0, 6.0)
    grid_shape = tuple(int(value) for value in pws["grid_shape"])
    g_cart = np.asarray(pws["g_cart"], dtype=np.float64)
    assert int(pws["npt"]) == int(points) or points <= 0
    return g_cart, grid_shape, pws, np.asarray(pws["g_cart"], dtype=np.float64)


# ------------------------------------------------------------------ 1. D10 RAII 契约


def test_device_libxc_bridge_d10_contract(monkeypatch) -> None:
    """D10 四条硬约束：显式 flags / sync / 宿主指针拒 / 单库守（同 SONAME 不双载）。"""
    import cupy  # noqa: PLC0415

    assert libxc_device.XC_FLAGS_ON_DEVICE == ON_DEVICE_FLAG
    assert libxc_device.XC_FLAGS_ON_DEVICE == libxc.XC_FLAGS_ON_DEVICE
    # ④ 单库：本进程当前已载库就是 cuda 构建（GPU 轨进程里 host 路径也选它）
    device_path = os.path.realpath(libxc_device.device_library_path())
    assert libxc.version() == libxc_device.version() == "7.2.1"
    assert libxc.loaded_library_path() == device_path
    assert libxc.library_path() == libxc_device.device_library_path()
    # ④ 再次登记**不同**路径 ⇒ 可读 OSError（而不是后续 device 求值段错误）；登记点不变
    with pytest.raises(OSError, match="双库"):
        libxc.register_loaded_library("/nonexistent/other/libxc.so.15")
    assert libxc.loaded_library_path() == device_path
    # ③ 宿主指针拒（在 libxc init 之前拦成 TypeError，不让库内 abort）
    host = np.zeros((8, 1))
    with pytest.raises(TypeError, match="cupy"):
        libxc_device.calc_gga_exc_vxc_spin(host, host, 1, libxc.GGA_X_PBE)
    with pytest.raises(TypeError, match="cupy"):
        libxc_device.calc_gga_exc_vxc_spin(cupy.zeros((8, 1)), host, 1, libxc.GGA_X_PBE)
    # ② 求值异步 ⇒ 进出 libxc 都同步本流：__init__ 排空一次 + __exit__ end 前一次
    syncs: list[int] = []
    real_stream = cupy.cuda.get_current_stream

    class _SpyStream:
        def __init__(self, stream):
            self._stream = stream

        def synchronize(self):
            syncs.append(1)
            return self._stream.synchronize()

        def __getattr__(self, name):
            return getattr(self._stream, name)

    monkeypatch.setattr(cupy.cuda, "get_current_stream", lambda: _SpyStream(real_stream()))
    rho = cupy.asarray(np.full((16, 1), 0.3))
    sigma = cupy.asarray(np.full((16, 1), 0.01))
    energy, potential_out, sigma_potential = libxc_device.calc_gga_exc_vxc_spin(
        rho, sigma, 1, libxc.GGA_X_PBE
    )
    assert len(syncs) == 2
    monkeypatch.undo()
    values = cupy.asnumpy(energy)
    assert np.all(np.isfinite(values)) and np.all(values < 0.0)
    assert np.all(np.isfinite(cupy.asnumpy(potential_out)))
    assert np.all(np.isfinite(cupy.asnumpy(sigma_potential)))


def test_device_gga_bridge_matches_host_same_version() -> None:
    """device libxc vs host（同版本 7.2.1）PBE 核：良态区 ≤1e-12；ζ=±1 端点按 D9 地板登记。"""
    import cupy  # noqa: PLC0415

    radii = np.logspace(-2.0, 2.0, 60)
    density_unpol = 3.0 / (4.0 * np.pi * radii**3)
    grads = np.linspace(1e-4, 0.5, density_unpol.size)
    sigma = grads**2
    host_x = libxc.calc_gga_exc_vxc(density_unpol, sigma, libxc.GGA_X_PBE)
    host_c = libxc.calc_gga_exc_vxc(density_unpol, sigma, libxc.GGA_C_PBE)
    device_x = libxc_device.calc_gga_exc_vxc_spin(
        cupy.asarray(density_unpol)[:, None], cupy.asarray(sigma)[:, None], 1, libxc.GGA_X_PBE
    )
    device_c = libxc_device.calc_gga_exc_vxc_spin(
        cupy.asarray(density_unpol)[:, None], cupy.asarray(sigma)[:, None], 1, libxc.GGA_C_PBE
    )
    for host, device, label in (
        (host_x, device_x, "x"),
        (host_c, device_c, "c"),
    ):
        for index, name in ((0, "exc"), (1, "vrho"), (2, "vsigma")):
            got = cupy.asnumpy(device[index]).reshape(host[index].shape)
            gap = _relative(got, host[index])
            print(f"DEVICE_PBE_BRIDGE nspin1 {label}_{name} rel={gap:.3e}")
            assert gap <= TOL
    # ζ=±1 端点（某通道恰 0）：well-conditioned 之外唯一例外 = GGA_C_PBE vrho（D9 登记地板）。
    # 网格与 GB-X1 的 ``nspin2_zeta_endpoint`` 同族：rs ∈ [1e-2,1e2]、s ∈ {0,1e-3,0.1,1.0}、
    # |∇ρ_a| = 2·k_F·ρ_a·s（k_F 用总密度）——登记的 4.95e-11 就是这个网格上的实测值。
    for polarization in (1.0, -1.0):
        rows, sigmas = [], []
        for radius in np.logspace(-2.0, 2.0, 9):
            total_density = 3.0 / (4.0 * np.pi * radius**3)
            fermi = (3.0 * np.pi**2 * total_density) ** (1.0 / 3.0)
            up = 0.5 * total_density * (1.0 + polarization)
            down = 0.5 * total_density * (1.0 - polarization)
            for reduced in (0.0, 1e-3, 0.1, 1.0):
                grad_up = 2.0 * fermi * up * reduced
                grad_down = 2.0 * fermi * down * reduced
                rows.append([up, down])
                sigmas.append([grad_up**2, grad_up * grad_down, grad_down**2])
        grid = np.asarray(rows, dtype=np.float64)
        sigma_spin = np.asarray(sigmas, dtype=np.float64)
        host = libxc.calc_gga_exc_vxc_spin(grid, sigma_spin, 2, libxc.GGA_C_PBE)
        device = libxc_device.calc_gga_exc_vxc_spin(
            cupy.asarray(grid), cupy.asarray(sigma_spin), 2, libxc.GGA_C_PBE
        )
        got = cupy.asnumpy(device[1])
        reference = np.asarray(host[1])
        scale = float(np.max(np.abs(reference)))
        mask = np.abs(reference) >= 1e-12 * scale
        point_max = float(np.max(np.abs(got - reference)[mask] / np.abs(reference)[mask]))
        count_over = int(np.sum(np.abs(got - reference)[mask] > TOL * np.abs(reference)[mask]))
        print(
            f"DEVICE_PBE_BRIDGE zeta_endpoint zeta={polarization:+.1f} "
            f"vrho_pt_max_rel={point_max:.3e} (floor {ZETA_ENDPOINT_VRHO_FLOOR:.1e}) "
            f"points_over_1e-12={count_over}/{int(mask.sum())}"
        )
        assert point_max <= ZETA_ENDPOINT_VRHO_FLOOR
        # 同网格 exc / vsigma 不在地板上（≤1e-12）：端点例外只在 vrho
        assert _relative(cupy.asnumpy(device[0]), np.asarray(host[0])) <= TOL
        assert _relative(cupy.asnumpy(device[2]), np.asarray(host[2])) <= TOL


# ------------------------------------------------------------------ 2. device 谱求导核


def test_device_spectral_kernels_match_numpy_reference() -> None:
    """device 谱梯度/散度（``planewave_gpu``）vs numpy 参考（``planewave``）≤1e-12。"""
    import cupy  # noqa: PLC0415

    from adm.scf.planewave import calc_grid_divergence, calc_grid_gradient

    pws = enumerate_planewaves(np.eye(3) * 6.0, 4.0)
    grid_shape = tuple(int(value) for value in pws["grid_shape"])
    g_cart = np.asarray(pws["g_cart"], dtype=np.float64)
    npt = int(pws["npt"])
    field = np.ascontiguousarray(
        0.5 + 0.2 * np.sin(np.linspace(0, 4 * np.pi, npt)) * np.cos(np.linspace(0, 2 * np.pi, npt))
    )
    gradient_ref = calc_grid_gradient(field, g_cart, grid_shape)
    gradient_dev = planewave_gpu.calc_grid_gradient(cupy.asarray(field), cupy.asarray(g_cart), grid_shape)
    assert tuple(gradient_dev.shape) == (npt, 3)
    gradient_gap = _relative(cupy.asnumpy(gradient_dev), gradient_ref)
    vector = np.ascontiguousarray(
        np.stack([field, np.roll(field, 3), np.roll(field, 7)], axis=-1)
    )
    divergence_ref = calc_grid_divergence(vector, g_cart, grid_shape)
    divergence_dev = planewave_gpu.calc_grid_divergence(
        cupy.asarray(vector), cupy.asarray(g_cart), grid_shape
    )
    divergence_gap = _relative(cupy.asnumpy(divergence_dev), divergence_ref)
    print(f"DEVICE_SPECTRAL gradient_rel={gradient_gap:.3e} divergence_rel={divergence_gap:.3e}")
    assert gradient_gap <= TOL and divergence_gap <= TOL
    # numpy 入参 ⇒ 返回 numpy（与 cuFFT 契约 ``fft_grid_to_g`` 同口径），数值与设备入参逐位同值
    numpy_gradient = planewave_gpu.calc_grid_gradient(field, g_cart, grid_shape)
    numpy_divergence = planewave_gpu.calc_grid_divergence(vector, g_cart, grid_shape)
    assert isinstance(numpy_gradient, np.ndarray) and isinstance(numpy_divergence, np.ndarray)
    assert np.array_equal(numpy_gradient, cupy.asnumpy(gradient_dev))
    assert np.array_equal(numpy_divergence, cupy.asnumpy(divergence_dev))
    with pytest.raises(ValueError, match="last dimension must be 3"):
        planewave_gpu.calc_grid_divergence(cupy.asarray(field), cupy.asarray(g_cart), grid_shape)


# ------------------------------------------------------------------ 3. PBE device 泛函核


def test_device_pbe_potential_kernel_matches_host() -> None:
    """PBE device 泛函核（nspin1/nspin2）vs host 同版本核 ≤1e-12；ζ=0 对称化（D14）。"""
    import cupy  # noqa: PLC0415

    pws = enumerate_planewaves(np.eye(3) * 8.0, 6.0)
    grid_shape = tuple(int(value) for value in pws["grid_shape"])
    g_cart = np.asarray(pws["g_cart"], dtype=np.float64)
    npt = int(pws["npt"])
    rho = np.ascontiguousarray(0.5 + 0.2 * np.sin(np.linspace(0, 6 * np.pi, npt)))
    device_g = cupy.asarray(g_cart)

    exc_host, vxc_host = potential.calc_exc_vxc_gga_libxc(rho, g_cart, grid_shape)
    exc_dev, vxc_dev = potential_gga_gpu.calc_exc_vxc_gga_spin(
        cupy.asarray(rho)[:, None], device_g, grid_shape
    )
    gap_exc = _relative(cupy.asnumpy(exc_dev), exc_host)
    gap_vxc = _relative(cupy.asnumpy(vxc_dev)[:, 0], vxc_host)
    print(f"DEVICE_PBE_KERNEL nspin1 exc_rel={gap_exc:.3e} vxc_rel={gap_vxc:.3e}")
    assert gap_exc <= TOL and gap_vxc <= TOL

    spin = np.ascontiguousarray(_spin_density(rho))
    exc_host2, vxc_host2 = potential.calc_exc_vxc_gga_spin_libxc(spin, g_cart, grid_shape)
    exc_dev2, vxc_dev2 = potential_gga_gpu.calc_exc_vxc_gga_spin(
        cupy.asarray(spin), device_g, grid_shape
    )
    gap_exc2 = _relative(cupy.asnumpy(exc_dev2), exc_host2)
    gap_vxc2 = _relative(cupy.asnumpy(vxc_dev2), vxc_host2)
    print(f"DEVICE_PBE_KERNEL nspin2 exc_rel={gap_exc2:.3e} vxc_rel={gap_vxc2:.3e}")
    assert gap_exc2 <= TOL and gap_vxc2 <= TOL
    assert float(np.max(np.abs(cupy.asnumpy(vxc_dev2)[:, 0] - cupy.asnumpy(vxc_dev2)[:, 1]))) > 1e-4

    # ζ=0 精确对称化（D14 同源）：两通道逐位相等的密度 ⇒ 两通道势逐位相等
    closed = np.ascontiguousarray(np.stack([0.5 * rho, 0.5 * rho], axis=-1))
    exc_cs, vxc_cs = potential_gga_gpu.calc_exc_vxc_gga_spin(
        cupy.asarray(closed), device_g, grid_shape
    )
    channel_values = cupy.asnumpy(vxc_cs)
    assert np.array_equal(channel_values[:, 0], channel_values[:, 1])
    host_exc_cs, host_vxc_cs = potential.calc_exc_vxc_gga_spin_libxc(closed, g_cart, grid_shape)
    assert np.array_equal(np.asarray(host_vxc_cs)[:, 0], np.asarray(host_vxc_cs)[:, 1])  # 对称化同源
    assert _relative(cupy.asnumpy(exc_cs), host_exc_cs) <= TOL
    assert _relative(channel_values[:, 0], np.asarray(host_vxc_cs)[:, 0]) <= TOL


def test_device_pbe_rejects_nonfinite_and_host_arrays() -> None:
    """合同点 8：非有限密度显式拒绝（FFT 全局污染）；非设备数组亦拒（D10③）。"""
    import cupy  # noqa: PLC0415

    pws = enumerate_planewaves(np.eye(3) * 6.0, 4.0)
    grid_shape = tuple(int(value) for value in pws["grid_shape"])
    g_cart = cupy.asarray(np.asarray(pws["g_cart"], dtype=np.float64))
    npt = int(pws["npt"])
    bad = np.zeros(npt)
    bad[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        potential_gga_gpu.calc_exc_vxc_gga_spin(
            cupy.asarray(bad)[:, None], g_cart, grid_shape
        )
    with pytest.raises(TypeError, match="cupy"):
        potential_gga_gpu.calc_exc_vxc_gga_spin(np.zeros((npt, 1)), g_cart, grid_shape)


# ------------------------------------------------------------------ 4. 整势 device 支跨轨＋计量门


def test_gpu_pbe_nspin1_calc_vh_vloc_vxc_matches_cpu() -> None:
    """nspin1 PBE 整势 device 支 vs threads host 路 ≤1e-12；meta ``xc="pbe"``。"""
    upf = read_upf(str(PP_PBE))
    cpu = Session()
    rho = _prepare_alloc(cpu, upf, POSITIONS)
    try:
        cpu_total, cpu_exc, cpu_vxc = calc_vh_vloc_vxc(
            cpu, rho, [upf], SPECIES_INDEX, POSITIONS, xc="pbe"
        )
        cpu_total = np.array(cpu_total, copy=True)
        cpu_exc = np.array(cpu_exc, copy=True)
        cpu_vxc = np.array(cpu_vxc, copy=True)
        npt = int(rho.size)
        cpu_g_rows = np.asarray(density_g_rows(cpu), dtype=np.int64)
        cpu_fields = {
            name: scatter_rows(np.asarray(getattr(cpu, name)(), dtype=np.complex128), cpu_g_rows, npt)
            for name in ("rho_g", "vh_g", "vloc_g")
        }
        cpu_slot = gather_rows(np.asarray(cpu.vxc_grid()), density_rows(cpu))
    finally:
        cpu.clean()
    with gpu_session() as gpu:
        _prepare_alloc(gpu, upf, POSITIONS)
        gpu_total, gpu_exc, gpu_vxc = calc_vh_vloc_vxc(
            gpu, rho, [upf], SPECIES_INDEX, POSITIONS, xc="pbe"
        )
        gaps = {
            name: _relative(np.asarray(getattr(gpu, name)()), cpu_fields[name])
            for name in ("rho_g", "vh_g", "vloc_g")
        }
        gap_exc = _relative(np.asarray(gpu_exc), cpu_exc)
        gap_vxc = _relative(np.asarray(gpu_vxc), cpu_vxc)
        print(f"GPU_PBE_NSPIN1 gaps={gaps} exc_rel={gap_exc:.3e} vxc_rel={gap_vxc:.3e}")
        assert all(gap <= TOL for gap in gaps.values())
        assert gap_exc <= TOL and gap_vxc <= TOL
        assert np.array_equal(np.asarray(gpu_total), np.asarray(cpu_total))
        assert _relative(np.asarray(gpu.vxc_grid()), cpu_slot) <= TOL
        meta = dict(gpu._vxc_state["meta"])
        assert meta["xc"] == "pbe" and meta["nspin"] == 1 and meta["spin_index"] is None


def test_gpu_pbe_nspin2_calc_vh_vloc_vxc_matches_cpu() -> None:
    """nspin2 PBE 整势 device 支 vs threads host 路（逐通道）≤1e-12；槽按 ``spin_index`` 选通道。"""
    upf = read_upf(str(PP_PBE))
    cpu = Session()
    rho = _prepare_alloc(cpu, upf, POSITIONS)
    spin_rho = _spin_density(rho)
    try:
        cpu_total, cpu_exc, cpu_vxc = calc_vh_vloc_vxc(
            cpu, spin_rho, [upf], SPECIES_INDEX, POSITIONS, xc="pbe", spin_index=0
        )
        cpu_total = np.array(cpu_total, copy=True)
        cpu_exc = np.array(cpu_exc, copy=True)
        cpu_vxc = np.array(cpu_vxc, copy=True)
        npt = int(rho.size)
        cpu_g_rows = np.asarray(density_g_rows(cpu), dtype=np.int64)
        cpu_fields = {
            name: scatter_rows(np.asarray(getattr(cpu, name)(), dtype=np.complex128), cpu_g_rows, npt)
            for name in ("rho_g", "vh_g", "vloc_g")
        }
    finally:
        cpu.clean()
    with gpu_session() as gpu:
        _prepare_alloc(gpu, upf, POSITIONS)
        gpu_total, gpu_exc, gpu_vxc = calc_vh_vloc_vxc(
            gpu, spin_rho, [upf], SPECIES_INDEX, POSITIONS, xc="pbe", spin_index=0
        )
        gaps = {
            name: _relative(np.asarray(getattr(gpu, name)()), cpu_fields[name])
            for name in ("rho_g", "vh_g", "vloc_g")
        }
        gap_exc = _relative(np.asarray(gpu_exc), cpu_exc)
        gap_vxc = _relative(np.asarray(gpu_vxc), cpu_vxc)
        print(f"GPU_PBE_NSPIN2 gaps={gaps} exc_rel={gap_exc:.3e} vxc_rel={gap_vxc:.3e}")
        assert all(gap <= TOL for gap in gaps.values())
        assert gap_exc <= TOL and gap_vxc <= TOL
        assert np.array_equal(np.asarray(gpu_total), np.asarray(cpu_total))
        for channel in (0, 1):
            assert _relative(
                np.asarray(gpu_vxc)[:, channel], cpu_vxc[:, channel]
            ) <= TOL
        assert _relative(np.asarray(gpu.vxc_grid()), cpu_vxc[:, 0]) <= TOL
        meta = dict(gpu._vxc_state["meta"])
        assert meta["xc"] == "pbe" and meta["nspin"] == 2
        _, _, gpu_vxc_1 = calc_vh_vloc_vxc(
            gpu, spin_rho, [upf], SPECIES_INDEX, POSITIONS, xc="pbe", spin_index=1
        )
        assert _relative(np.asarray(gpu.vxc_grid()), cpu_vxc[:, 1]) <= TOL
        assert _relative(np.asarray(gpu_vxc_1), cpu_vxc) <= TOL
        assert dict(gpu._vxc_state["meta"])["spin_index"] == 1


def test_gpu_pbe_nlcc_core_channel_matches_cpu() -> None:
    """NLCC 芯加通道沿 ``_xc_device`` 口径（``ρ_xc = ρ_val + ρ_core/nspin``）：device vs host ≤1e-12。"""
    upf = read_upf(str(PP_PBE))
    for label, spin in (("nspin1", False), ("nspin2", True)):
        cpu = Session()
        rho = _prepare_alloc(cpu, upf, POSITIONS)
        core = 0.1 + 0.02 * np.cos(np.linspace(0, 4 * np.pi, int(rho.size)))
        density = _spin_density(rho) if spin else rho
        try:
            cpu_total, cpu_exc, cpu_vxc = calc_vh_vloc_vxc(
                cpu, density, [upf], SPECIES_INDEX, POSITIONS, rho_core_grid=core, xc="pbe"
            )
            cpu_total = np.array(cpu_total, copy=True)
            cpu_exc = np.array(cpu_exc, copy=True)
            cpu_vxc = np.array(cpu_vxc, copy=True)
        finally:
            cpu.clean()
        with gpu_session() as gpu:
            _prepare_alloc(gpu, upf, POSITIONS)
            gpu_total, gpu_exc, gpu_vxc = calc_vh_vloc_vxc(
                gpu, density, [upf], SPECIES_INDEX, POSITIONS, rho_core_grid=core, xc="pbe"
            )
            gap_exc = _relative(np.asarray(gpu_exc), cpu_exc)
            gap_vxc = _relative(np.asarray(gpu_vxc), cpu_vxc)
            print(f"GPU_PBE_NLCC {label} exc_rel={gap_exc:.3e} vxc_rel={gap_vxc:.3e}")
            assert gap_exc <= TOL and gap_vxc <= TOL
            assert np.array_equal(np.asarray(gpu_total), cpu_total)
            assert dict(gpu._vxc_state["meta"])["xc"] == "pbe"


def test_gpu_pbe_device_transfer_counts_nspin2(monkeypatch) -> None:
    """D5 搬运计量门（≡ N1 LDA 支模式）：PBE device 支 host 装配/快照/push 归零＋显存预算。"""
    import cupy  # noqa: PLC0415

    upf = read_upf(str(PP_PBE))
    cpu = Session()
    rho = _prepare_alloc(cpu, upf, POSITIONS)
    spin_rho = _spin_density(rho)
    cpu.clean()
    npt = int(rho.size)
    with gpu_session() as gpu:
        _prepare_alloc(gpu, upf, POSITIONS)
        calls: dict[str, list] = {"asnumpy": [], "asarray": [], "store": 0, "slots": []}
        reads = {"rho_g": 0, "vloc_form_factor": 0}
        real_asnumpy = cupy.asnumpy
        real_asarray = cupy.asarray
        real_store = gpu._impl._store
        real_array = GpuWorkspace.array
        real_rho_g = ViewAccessors.rho_g
        real_form = ViewAccessors.vloc_form_factor

        def count_asnumpy(array, *args, **kwargs):
            calls["asnumpy"].append(int(array.size))
            return real_asnumpy(array, *args, **kwargs)

        def count_asarray(obj, *args, **kwargs):
            if not isinstance(obj, cupy.ndarray):
                calls["asarray"].append(int(np.asarray(obj).size))
            return real_asarray(obj, *args, **kwargs)

        def count_store(self, name, index, values):
            calls["store"] += 1
            return real_store(name, index, values)

        def count_array(self, name, index=None):
            calls["slots"].append(str(name))
            return real_array(self, name, index)

        def count_rho_g(self):
            reads["rho_g"] += 1
            return real_rho_g(self)

        def count_form(self, kappa):
            reads["vloc_form_factor"] += 1
            return real_form(self, kappa)

        monkeypatch.setattr(cupy, "asnumpy", count_asnumpy)
        monkeypatch.setattr(cupy, "asarray", count_asarray)
        monkeypatch.setattr(type(gpu._impl), "_store", count_store)
        monkeypatch.setattr(GpuWorkspace, "array", count_array)
        monkeypatch.setattr(ViewAccessors, "rho_g", count_rho_g)
        monkeypatch.setattr(ViewAccessors, "vloc_form_factor", count_form)
        rho_total, exc_grid, vxc_grid = calc_vh_vloc_vxc(
            gpu, spin_rho, [upf], SPECIES_INDEX, POSITIONS, xc="pbe"
        )
        first = {
            key: (list(value) if isinstance(value, list) else value) for key, value in calls.items()
        }
        assert np.asarray(vxc_grid).shape == (npt, 2)
        assert np.asarray(exc_grid).shape == (npt,)
        assert np.asarray(rho_total).shape == (npt, 2)
        store_calls = first["store"]
        asnumpy_sizes = sorted(first["asnumpy"])
        asarray_sizes = sorted(first["asarray"])
        workspace = gpu._impl._open_workspace()
        slots = ("vh_g", "vloc_g", "vxc_grid")
        slot_bytes = {name: int(workspace.array(name).nbytes) for name in slots}
        print(
            f"GPU_PBE_D5 store_calls={store_calls} asnumpy_sizes={asnumpy_sizes} "
            f"asarray_sizes={asarray_sizes} host_snapshots={reads} slot_bytes={slot_bytes} "
            f"residency={int(gpu.residency_bytes)} peak={int(workspace.peak_vram_bytes())}"
        )
        # 只读点：push_rho_complex（既定例外 16·npt）＋ caller 自旋入参 H2D（16·npt），余归零
        # ——与 N1 LDA nspin2 支逐字同形（device PBE 的梯度/σ/通量/散度/泛函全在设备，零 host 往返）
        assert store_calls == 1
        assert asnumpy_sizes == sorted([15, npt, 2 * npt])  # ε_xc(npt)＋v_xc(npt·2)＋15 标量摘要
        assert asarray_sizes == sorted([int(POSITIONS.size), npt, 2 * npt])
        assert reads == {"rho_g": 0, "vloc_form_factor": 0}
        assert "vloc_form_factor" in first["slots"] and "rho_g" in first["slots"]
        # 显存预算（8 GB 约束）：驻留槽 O(npt)，PBE 瞬态梯度/通量 (npt, nspin, 3) = O(npt)
        for name in slots:
            assert int(workspace.array(name).size) == npt
        total_bytes = int(gpu.residency_bytes)
        assert total_bytes >= npt * 16 and total_bytes < npt * npt * 16
        assert int(workspace.peak_vram_bytes()) == total_bytes
        transient_bytes = npt * 2 * 3 * 8  # 梯度/通量 (npt, nspin, 3) 各一份（瞬态、不入驻）
        assert transient_bytes < total_bytes and total_bytes + 8 * transient_bytes < 8 * 2**30


def test_gpu_pbe_device_transfer_counts_nspin1(monkeypatch) -> None:
    """D5 计量门（nspin1）：只剩 ``push_rho_complex``＋positions 小表；与 LDA nspin1 支同形。"""
    import cupy  # noqa: PLC0415

    upf = read_upf(str(PP_PBE))
    cpu = Session()
    rho = _prepare_alloc(cpu, upf, POSITIONS)
    cpu.clean()
    npt = int(rho.size)
    with gpu_session() as gpu:
        _prepare_alloc(gpu, upf, POSITIONS)
        calls: dict[str, list] = {"asnumpy": [], "asarray": [], "store": 0}
        real_asnumpy = cupy.asnumpy
        real_asarray = cupy.asarray
        real_store = gpu._impl._store

        def count_asnumpy(array, *args, **kwargs):
            calls["asnumpy"].append(int(array.size))
            return real_asnumpy(array, *args, **kwargs)

        def count_asarray(obj, *args, **kwargs):
            if not isinstance(obj, cupy.ndarray):
                calls["asarray"].append(int(np.asarray(obj).size))
            return real_asarray(obj, *args, **kwargs)

        def count_store(self, name, index, values):
            calls["store"] += 1
            return real_store(name, index, values)

        monkeypatch.setattr(cupy, "asnumpy", count_asnumpy)
        monkeypatch.setattr(cupy, "asarray", count_asarray)
        monkeypatch.setattr(type(gpu._impl), "_store", count_store)
        rho_total, exc_grid, vxc_grid = calc_vh_vloc_vxc(
            gpu, rho, [upf], SPECIES_INDEX, POSITIONS, xc="pbe"
        )
        first = {
            key: (list(value) if isinstance(value, list) else value) for key, value in calls.items()
        }
        print(
            f"GPU_PBE_D5_NSPIN1 store_calls={first['store']} "
            f"asnumpy_sizes={sorted(first['asnumpy'])} asarray_sizes={sorted(first['asarray'])}"
        )
        assert np.asarray(vxc_grid).shape == (npt,)
        assert first["store"] == 1
        assert sorted(first["asnumpy"]) == sorted([15, npt, npt])
        assert sorted(first["asarray"]) == sorted([int(POSITIONS.size), npt])
        assert np.asarray(rho_total).shape == (npt,)
