"""共线自旋极化 LDA XC（BL-spin-01）：Python ctypes 桥的物理锚点与运行期校验。

被测：``adm.scf.potential.calc_exc_vxc_lda_spin``、``adm.scf.libxc.calc_exc_vxc_spin`` 与
``libxc._evaluate`` 的 nspin/尺寸前置校验。权威参考是**同一个** ``libxc.so.15`` 7.2.1：本文件
只钉物理（自旋标度、ζ 退化/端点、上下势方向、总密度真空掩码）与契约（nspin 校验不 abort、
布局、生命周期、求和顺序）。Python ↔ C++ 的同源对拍见 ``tests/xc_spin_test.cpp`` +
``tests/data/xc_spin``。

判据（任务卡硬门 + 实测）：
  - ζ=0 退化：``nspin=1`` 与 ``nspin=2`` 是 libxc 内不同求值路径，实测 exc 差 8.9e-16（逐位
    只差末位），故用 ``ZERO_POLARIZATION_TOL = 1e-14``（远小于任何布局/归一错误）。
  - 交换自旋标度：``E_x[ρ_up, ρ_down] = ½(E_x[2ρ_up] + E_x[2ρ_down])``，实测 ~1e-16，用
    ``SPIN_SCALING_TOL = 1e-14``；``v_x^σ`` 直接等于非极化 ``v_x(2ρ_σ)``（同一 libxc 求值）。
  - ζ=±1 的 PZ81 全极化闭式：与 libxc ζ 插值端点的实测相对差 <= 1.1e-11（rs=8）/
    <= 6.4e-13（rs<=3），用 ``POLARIZED_CLOSED_FORM_TOL = 1e-10``。
"""

from pathlib import Path

import numpy as np
import pytest

from adm.scf import calc_exc_vxc_lda_libxc, calc_exc_vxc_lda_spin, libxc

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "tests" / "data" / "xc_spin"

#: ζ=0 退化判据（实测 8.9e-16；错布局/错归一/漏掩码会 >= 1e-2）。
ZERO_POLARIZATION_TOL = 1e-14
#: 交换自旋标度判据（实测 ~1e-16）。
SPIN_SCALING_TOL = 1e-14
#: PZ81 全极化闭式判据（libxc ζ 插值端点，实测 <= 6.4e-13 @ rs<=3，1.1e-11 @ rs=8）。
#: 本门只断言**多数自旋通道**（closure 见下）：7.2.1 的 ζ=±1 空通道漂移 ~1e-7（GB-X2，
#: 唯一的显著版本项）落在**少数（空）通道**，多数通道 ≤3.5e-16 不受影响。
POLARIZED_CLOSED_FORM_TOL = 1e-10
#: 真空判据（与内核逐字一致）：总密度 ρ_up + ρ_down > 1e-14 才占据。
VACUUM_THRESHOLD = 1e-14
#: 交换常数独立转写：ε_x = -(3/4)(3/π)^{1/3} ρ^{1/3}。
EXCHANGE_PREFACTOR = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)

# PZ81 对 Ceperley-Alder 均匀电子气相关能的参数化（Hartree），两套常数独立转写。
PZ_A, PZ_B, PZ_C, PZ_D = 0.0311, -0.048, 0.0020, -0.0116
PZ_BETA1, PZ_BETA2, PZ_GAMMA = 1.0529, 0.3334, -0.1423
# 全极化（ζ = ±1）参数集（PZ81 polarized 行）。
PZ_POLARIZED = (0.01555, -0.0269, 0.0007, -0.0048, 1.3981, 0.2611, -0.0843)

try:
    _LIBXC_PATH = libxc.library_path()
except OSError:  # 依赖前缀缺失/未设 ADM_LIBXC_PATH：C++ 侧仍由 ctest 覆盖同一接入
    _LIBXC_PATH = None

pytestmark = pytest.mark.skipif(
    _LIBXC_PATH is None, reason="找不到 C libxc（libxc.so.15）；见 adm.scf.libxc.library_path"
)


def _relative_difference(actual, expect):
    """``max|Δ| / max(1, max|期望|)``——与 C++ golden 判据同一口径。"""
    actual = np.asarray(actual, dtype=np.float64)
    expect = np.asarray(expect, dtype=np.float64)
    return float(np.max(np.abs(actual - expect)) / max(1.0, float(np.max(np.abs(expect)))))


def _densities_from_rs(radii):
    """均匀电子气总密度 ρ = 3/(4π rs³)（Bohr⁻³）。"""
    radii = np.asarray(radii, dtype=np.float64)
    return 3.0 / (4.0 * np.pi * radii**3)


def _spin_grid(density, polarization):
    """按 ζ 把总密度劈成 ``(..., 2)`` 的 ``[ρ_up, ρ_down]``（ρ_down = ρ − ρ_up 保证逐位守恒）。"""
    density = np.asarray(density, dtype=np.float64)
    polarization = np.broadcast_to(np.asarray(polarization, dtype=np.float64), density.shape)
    spin_up = 0.5 * density * (1.0 + polarization)
    return np.stack([spin_up, density - spin_up], axis=-1)


def _correlation_energy(rs, polarized):
    """PZ81 相关能闭式：rs < 1 对数支、rs >= 1 有理支；polarized 选 ζ=±1 参数集。"""
    a, b, c, d, beta1, beta2, gamma = PZ_POLARIZED if polarized else (
        PZ_A, PZ_B, PZ_C, PZ_D, PZ_BETA1, PZ_BETA2, PZ_GAMMA
    )
    rs = np.asarray(rs, dtype=np.float64)
    logarithm = np.where(rs < 1.0, np.log(np.where(rs < 1.0, rs, 1.0)), 0.0)
    below = a * logarithm + b + c * rs * logarithm + d * rs
    above = gamma / (1.0 + beta1 * np.sqrt(np.where(rs < 1.0, 1.0, rs)) + beta2 * rs)
    return np.where(rs < 1.0, below, above)


def _correlation_potential(rs, polarized):
    """PZ81 相关势闭式 v_c = ε_c − (rs/3) dε_c/drs。"""
    a, b, c, d, beta1, beta2, gamma = PZ_POLARIZED if polarized else (
        PZ_A, PZ_B, PZ_C, PZ_D, PZ_BETA1, PZ_BETA2, PZ_GAMMA
    )
    rs = np.asarray(rs, dtype=np.float64)
    logarithm = np.where(rs < 1.0, np.log(np.where(rs < 1.0, rs, 1.0)), 0.0)
    below = (
        a * logarithm
        + (b - a / 3.0)
        + (2.0 / 3.0) * c * rs * logarithm
        + (2.0 * d - c) / 3.0 * rs
    )
    root = np.sqrt(np.where(rs < 1.0, 1.0, rs))
    denominator = 1.0 + beta1 * root + beta2 * rs
    numerator = 1.0 + (7.0 / 6.0) * beta1 * root + (4.0 / 3.0) * beta2 * rs
    return np.where(rs < 1.0, below, (gamma / denominator) * numerator / denominator)


def _read_golden(path):
    """读 ``tests/data/xc_spin`` 的 token 文件，返回 ``{key: ndarray}`` + 网格维度。"""
    arrays = {}
    grid = None
    for line in path.read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if not tokens:
            continue
        key, values = tokens[0], tokens[1:]
        if key == "version":
            assert values == ["1"]
        elif key == "case":
            assert values[0].endswith("_spin")
        elif key == "reference":
            assert values == ["python_calc_exc_vxc_lda_spin"]
        elif key == "ngrid":
            grid = tuple(int(value) for value in values)
        elif key in ("nrank", "nplane", "rank", "npt_loc"):
            continue
        elif key in ("rho_up", "rho_down", "exc", "vxc_up", "vxc_down"):
            count = int(values[0])
            arrays[key] = np.asarray(values[1 : 1 + count], dtype=np.float64)
            assert arrays[key].size == count, f"{key} 长度不符 in {path}"
        else:  # pragma: no cover - 格式漂移必须显式失败
            raise AssertionError(f"未知字段 {key!r} in {path}")
    assert grid is not None and set(arrays) == {"rho_up", "rho_down", "exc", "vxc_up", "vxc_down"}
    return grid, arrays


# --- 契约：nspin 取值与 libxc 语义 --------------------------------------------------------
def test_nspin_contract_is_collinear_only():
    """``SUPPORTED_NSPIN = (1, 2)``：nspin = 密度分量数（ADR-0008），非共线 4 不在此桥开放。"""
    assert libxc.XC_UNPOLARIZED == 1 and libxc.XC_POLARIZED == 2
    assert libxc.SUPPORTED_NSPIN == (libxc.XC_UNPOLARIZED, libxc.XC_POLARIZED)
    assert libxc.version().startswith("7.2."), libxc.version()


# --- 门 3a：ζ = 0 退化到非极化 ----------------------------------------------------------
def test_zero_polarization_degenerates_to_unpolarized_lda():
    """ρ_up = ρ_down = ρ/2 时逐位退化到非极化 ``calc_exc_vxc_lda_libxc``（含真空点）。"""
    radii = np.logspace(np.log10(0.05), np.log10(50.0), 401)
    density = np.concatenate(
        [
            np.asarray([0.0, 5e-324, VACUUM_THRESHOLD, np.nextafter(VACUUM_THRESHOLD, 1.0)]),
            _densities_from_rs(radii),
        ]
    )
    spin_grid = _spin_grid(density, 0.0)
    exc, vxc = calc_exc_vxc_lda_spin(spin_grid)
    reference_exc, reference_vxc = calc_exc_vxc_lda_libxc(density)
    assert _relative_difference(exc, reference_exc) <= ZERO_POLARIZATION_TOL
    assert _relative_difference(vxc[..., 0], reference_vxc) <= ZERO_POLARIZATION_TOL
    assert _relative_difference(vxc[..., 1], reference_vxc) <= ZERO_POLARIZATION_TOL
    # ζ=0 时两通道严格相同（同一 libxc 求值给出相同偏导）。
    occupied = density > VACUUM_THRESHOLD
    assert np.array_equal(vxc[occupied, 0], vxc[occupied, 1])
    assert np.all(exc[~occupied] == 0.0) and np.all(vxc[~occupied] == 0.0)


def test_zero_polarization_matches_unpolarized_pz81_closed_forms():
    """ζ=0 的第二条独立证据：等于非极化 PZ81 闭式（不经过 libxc 非极化路径）。"""
    radii = np.asarray([0.2, 0.5, 0.8, 1.5, 3.0, 8.0])
    density = _densities_from_rs(radii)
    exc, vxc = calc_exc_vxc_lda_spin(_spin_grid(density, 0.0))
    exchange = EXCHANGE_PREFACTOR * np.cbrt(density)
    expected_exc = exchange + _correlation_energy(radii, polarized=False)
    expected_vxc = (4.0 / 3.0) * exchange + _correlation_potential(radii, polarized=False)
    assert _relative_difference(exc, expected_exc) <= ZERO_POLARIZATION_TOL
    assert _relative_difference(vxc[..., 0], expected_vxc) <= ZERO_POLARIZATION_TOL
    assert _relative_difference(vxc[..., 1], expected_vxc) <= ZERO_POLARIZATION_TOL


# --- 门 3b：交换自旋标度（½ / 2）--------------------------------------------------------
def test_exchange_follows_exact_spin_scaling():
    """``E_x[ρ_up,ρ_down] = ½(E_x[2ρ_up] + E_x[2ρ_down])``，且 ``v_x^σ = v_x_unpol(2ρ_σ)``。"""
    rng = np.random.default_rng(20261206)
    total = np.concatenate([_densities_from_rs(np.logspace(-2.0, 2.0, 64))])
    spin_up = rng.uniform(0.0, 1.0, total.size) * total
    spin_down = total - spin_up
    spin_grid = np.stack([spin_up, spin_down], axis=-1)
    exc, vxc = libxc.calc_exc_vxc_spin(spin_grid, libxc.XC_POLARIZED, libxc.LDA_X)

    up_energy, up_potential = libxc.calc_exc_vxc(2.0 * spin_up, libxc.LDA_X)
    down_energy, down_potential = libxc.calc_exc_vxc(2.0 * spin_down, libxc.LDA_X)
    # libxc 的 zk 是**每粒子**能量：E_x[ρ_up,ρ_down] = ½(E_x[2ρ_up] + E_x[2ρ_down]) 是
    # 每体积能量，换成每粒子要按总密度归一（ρ_σ·ε_x(2ρ_σ) 求和 / ρ）。
    expected_exc = (spin_up * up_energy + spin_down * down_energy) / total
    assert _relative_difference(exc, expected_exc) <= SPIN_SCALING_TOL
    assert _relative_difference(vxc[..., 0], up_potential) <= SPIN_SCALING_TOL
    assert _relative_difference(vxc[..., 1], down_potential) <= SPIN_SCALING_TOL
    # 非极化极限（up = down = ρ/2）把 ½ 系数钉死在 1/2 而不是其它值。
    uniform = _spin_grid(total, 0.0)
    uniform_exc, _ = libxc.calc_exc_vxc_spin(uniform, libxc.XC_POLARIZED, libxc.LDA_X)
    unpolarized_exc, _ = libxc.calc_exc_vxc(total, libxc.LDA_X)
    assert _relative_difference(uniform_exc, unpolarized_exc) <= SPIN_SCALING_TOL


# --- 门 3c：ζ = ±1 全极化闭式 + 上下势方向 -----------------------------------------------
def test_full_polarization_matches_pz81_polarized_closed_forms():
    """ζ=±1：交换 = 2^{1/3}·εx_unpol(ρ)（势 ×4/3），相关 = PZ81 polarized 常数闭式。"""
    radii = np.asarray([0.2, 0.5, 0.8, 1.5, 3.0])
    density = _densities_from_rs(radii)
    exchange = EXCHANGE_PREFACTOR * np.cbrt(density)
    for spin_polarization in (1.0, -1.0):
        exc, vxc = calc_exc_vxc_lda_spin(_spin_grid(density, spin_polarization))
        expected_exc = np.cbrt(2.0) * exchange + _correlation_energy(radii, polarized=True)
        expected_majority = np.cbrt(2.0) * (4.0 / 3.0) * exchange + _correlation_potential(
            radii, polarized=True
        )
        assert _relative_difference(exc, expected_exc) <= POLARIZED_CLOSED_FORM_TOL
        majority = 0 if spin_polarization > 0.0 else 1
        minority = 1 - majority
        assert (
            _relative_difference(vxc[..., majority], expected_majority)
            <= POLARIZED_CLOSED_FORM_TOL
        )
        # 少数自旋：交换贡献 → 0（2ρ_σ → 0），相关有限，故势明显高于多数自旋。
        assert np.all(np.isfinite(vxc[..., minority]))
        assert np.all(vxc[..., majority] < vxc[..., minority] - 1e-3)


def test_potential_asymmetry_follows_majority_spin():
    """ρ_up > ρ_down ⇒ v_up < v_down（交换主导），反之亦然；ζ=0 时相等。"""
    cases = np.asarray([[0.1, 0.05], [0.4, 0.1], [0.05, 0.2], [1.0, 1.0]])
    exc, vxc = calc_exc_vxc_lda_spin(cases)
    assert np.all(np.isfinite(exc))
    assert np.all(vxc[0, 0] < vxc[0, 1])
    assert np.all(vxc[1, 0] < vxc[1, 1])
    assert np.all(vxc[2, 0] > vxc[2, 1])
    assert vxc[3, 0] == vxc[3, 1]


def test_energy_increases_with_polarization_at_fixed_total_density():
    """固定总密度：|ζ| 增大 → ε_xc 上升（更不负）；近 ζ=0 的一阶项为 0、二阶项为正。"""
    density = _densities_from_rs([0.5, 1.0, 2.0])
    polarization = np.asarray([0.0, 0.01, 0.02, -0.01, -0.02])
    exc = np.stack(
        [calc_exc_vxc_lda_spin(_spin_grid(density, value))[0] for value in polarization]
    )
    for index in range(density.size):
        column = exc[:, index]
        assert column[0] > column[1] > column[2]  # ε(0) > ε(0.01) > ε(0.02)
        assert column[3] == pytest.approx(column[1], rel=1e-12, abs=1e-15)
        assert column[4] == pytest.approx(column[2], rel=1e-12, abs=1e-15)


# --- 门 3d：总密度真空掩码 --------------------------------------------------------------
def test_vacuum_mask_uses_total_density():
    """总密度 > 1e-14 才占据：单通道低于阈值但总和高于阈值仍须真算。"""
    above = np.nextafter(VACUUM_THRESHOLD, 1.0)
    cases = np.asarray(
        [
            [0.0, 0.0],
            [VACUUM_THRESHOLD / 2.0, VACUUM_THRESHOLD / 2.0],
            [VACUUM_THRESHOLD, 0.0],
            [above, 0.0],
            [0.0, above],
            [above, VACUUM_THRESHOLD],  # 单通道恰在阈值上但总密度远高
            [0.1, 0.0],
            [0.0, 0.1],
            [np.nan, 0.1],
            [0.1, np.nan],
        ]
    )
    exc, vxc = calc_exc_vxc_lda_spin(cases)
    total = np.nansum(cases, axis=-1)
    occupied = np.isfinite(cases).all(axis=-1) & (total > VACUUM_THRESHOLD)
    assert np.all(exc[~occupied] == 0.0)
    assert np.all(vxc[~occupied] == 0.0)
    assert np.all(np.isfinite(exc[occupied])) and np.all(exc[occupied] != 0.0)
    # 单通道大、另一通道小：两个偏导都有限（libxc 对 ρ_σ = 0 的通道自写 0 交换）。
    assert np.all(np.isfinite(vxc[occupied]))
    assert vxc[6, 1] != 0.0 and vxc[7, 0] != 0.0


# --- 门 4：nspin / 尺寸校验（ValueError，不 abort）----------------------------------------
def test_rejects_invalid_nspin_and_sizes_without_aborting():
    """非法 nspin 或尺寸不符必须抛 ValueError；libxc 的 assert/越界不可恢复，故校验在前。"""
    density = _densities_from_rs([0.5, 1.0])
    spin_grid = _spin_grid(density, 0.3)
    for bad_nspin in (0, 3, -1, 4):
        with pytest.raises(ValueError):
            libxc.calc_exc_vxc_spin(spin_grid, bad_nspin, libxc.LDA_X)
        with pytest.raises(ValueError):
            libxc.calc_exc_vxc_spin(spin_grid[..., :1], bad_nspin, libxc.LDA_X)
    # 尺寸**自洽**的非法 nspin：末轴长 == nspin（rho (..., 3)）⇒ 形状/尺寸校验放行，
    # 唯一拦截点是 init 前的 nspin 白名单。移除该白名单后 libxc init 会对 nspin ∉ {1,2}
    # assert 中止进程，故本用例独立钉住白名单（上面的 bad_nspin 用例末轴固定 2 或 1，
    # 若白名单被移除会先被形状校验拦下）。
    with pytest.raises(ValueError, match="nspin"):
        libxc.calc_exc_vxc_spin(np.zeros((density.size, 3)), 3, libxc.LDA_X)
    # nspin=2 但末轴长度不对（1 / 3 / 标量网格）。
    with pytest.raises(ValueError):
        libxc.calc_exc_vxc_spin(spin_grid[..., :1], libxc.XC_POLARIZED, libxc.LDA_X)
    with pytest.raises(ValueError):
        libxc.calc_exc_vxc_spin(np.zeros((density.size, 3)), libxc.XC_POLARIZED, libxc.LDA_X)
    with pytest.raises(ValueError):
        libxc.calc_exc_vxc_spin(np.zeros(density.size), libxc.XC_UNPOLARIZED, libxc.LDA_X)
    # 高层组合：缺自旋轴的裸网格、(..., 3) 通道轴都拒绝。
    with pytest.raises(ValueError):
        calc_exc_vxc_lda_spin(density)
    with pytest.raises(ValueError):
        calc_exc_vxc_lda_spin(np.zeros((density.size, 3)))
    with pytest.raises(ValueError):
        calc_exc_vxc_lda_spin(np.zeros((0, 3)))

    # 边界：直接调用底层 ``_evaluate``（不经过形状包装）也必须先校验，而不是交给 libxc abort。
    energy = np.zeros(density.size)
    with pytest.raises(ValueError):
        libxc._evaluate(libxc.LDA_X, 3, np.zeros(2 * density.size), energy, np.zeros(2 * density.size))
    with pytest.raises(ValueError):
        libxc._evaluate(
            libxc.LDA_X,
            libxc.XC_POLARIZED,
            np.zeros(3),  # nspin·np = 2，3 不符
            np.zeros(1),
            np.zeros(3),
        )
    # 合法尺寸不抛：nspin=1 与 nspin=2 各一条。
    libxc._evaluate(libxc.LDA_X, 1, np.zeros(density.size), np.zeros(density.size),
                    np.zeros(density.size))
    libxc._evaluate(libxc.LDA_X, libxc.XC_POLARIZED, np.zeros(2 * density.size), energy,
                    np.zeros(2 * density.size))


# --- 门 2/5：nspin=1 回归、x+c 求和、生命周期 --------------------------------------------
def test_single_channel_is_bitwise_unpolarized():
    """``nspin=1`` 的超集路径必须与 ``calc_exc_vxc`` 逐位相同（非极化回归不变）。"""
    density = np.concatenate([np.asarray([0.0, np.nan]), _densities_from_rs([0.1, 1.0, 10.0])])
    for functional in (libxc.LDA_X, libxc.LDA_C_PZ):
        spin_energy, spin_potential = libxc.calc_exc_vxc_spin(
            density[..., None], libxc.XC_UNPOLARIZED, functional
        )
        energy, potential = libxc.calc_exc_vxc(density, functional)
        assert np.array_equal(spin_energy, energy, equal_nan=True)
        assert np.array_equal(spin_potential[..., 0], potential, equal_nan=True)


def test_sum_of_single_functionals_reproduces_x_plus_c():
    """高层函数 = 掩码后 ``LDA_X`` + ``LDA_C_PZ`` 逐点求和（x 前 c 后，无额外缩放）。"""
    density = np.concatenate(
        [[0.0, VACUUM_THRESHOLD], _densities_from_rs(np.logspace(-2.0, 2.0, 51))]
    )
    spin_grid = _spin_grid(density, np.linspace(-1.0, 1.0, density.size))
    exchange_energy, exchange_potential = libxc.calc_exc_vxc_spin(
        spin_grid, libxc.XC_POLARIZED, libxc.LDA_X
    )
    correlation_energy, correlation_potential = libxc.calc_exc_vxc_spin(
        spin_grid, libxc.XC_POLARIZED, libxc.LDA_C_PZ
    )
    exc, vxc = calc_exc_vxc_lda_spin(spin_grid)
    occupied = density > VACUUM_THRESHOLD
    assert np.array_equal(exc[occupied], (exchange_energy + correlation_energy)[occupied])
    assert np.array_equal(vxc[occupied], (exchange_potential + correlation_potential)[occupied])
    assert np.all(exc[~occupied] == 0.0) and np.all(vxc[~occupied] == 0.0)


def test_repeated_calls_lifecycle_and_layout_are_stable():
    """``xc_func_init``/``end`` 每次一对：重复调用逐位相同；空/非连续/高维输入都成立。"""
    density = _densities_from_rs([0.1, 0.5, 1.0, 2.0, 10.0])
    spin_grid = _spin_grid(density, np.asarray([0.0, 0.5, -0.5, 1.0, -1.0]))
    first = calc_exc_vxc_lda_spin(spin_grid)
    for _ in range(32):
        repeat = calc_exc_vxc_lda_spin(spin_grid)
        assert np.array_equal(repeat[0], first[0]) and np.array_equal(repeat[1], first[1])

    empty = calc_exc_vxc_lda_spin(np.zeros((0, 2)))
    assert empty[0].size == 0 and empty[1].size == 0

    # 非 C 连续输入：桥内 ascontiguousarray 复制，结果与连续调用逐位相同。
    strided = np.repeat(spin_grid, 2, axis=0)[::2]
    assert not strided.flags["C_CONTIGUOUS"]
    strided_result = calc_exc_vxc_lda_spin(strided)
    assert np.array_equal(strided_result[0], first[0])
    assert np.array_equal(strided_result[1], first[1])

    # 高维网格 (2, 5, 2)：前导轴是任意网格形状，C 序展平即格点交错。
    grid = spin_grid.reshape(1, 5, 2).repeat(2, axis=0)
    grid_exc, grid_vxc = calc_exc_vxc_lda_spin(grid)
    assert np.array_equal(grid_exc, np.broadcast_to(first[0], grid_exc.shape))
    assert np.array_equal(grid_vxc, np.broadcast_to(first[1], grid_vxc.shape))


def test_golden_files_match_python_reference():
    """``tests/data/xc_spin`` 与当前 Python 参考逐位一致（防止 golden 与实现脱钩）。"""
    files = sorted(DATA_DIR.glob("*_spin_p*.txt"))
    assert files, f"缺少基准文件：{DATA_DIR}"
    for path in files:
        _, arrays = _read_golden(path)
        spin_grid = np.stack([arrays["rho_up"], arrays["rho_down"]], axis=-1)
        exc, vxc = calc_exc_vxc_lda_spin(spin_grid)
        assert np.array_equal(exc, arrays["exc"]), path
        assert np.array_equal(vxc[..., 0], arrays["vxc_up"]), path
        assert np.array_equal(vxc[..., 1], arrays["vxc_down"]), path
