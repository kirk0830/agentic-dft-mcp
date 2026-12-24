"""libxc 接入管线：ctypes 直包 C libxc 7.2.1 与现硬编码 LDA PZ 的同源对拍（任务卡 BL-gga-01）。

被测：``adm.scf.potential.calc_exc_vxc_lda_libxc``（ctypes 路径）与 ``adm.scf.libxc`` 桥。
对照基线：``adm.scf.potential.calc_exc_vxc_lda_pz``（wave-3/05 accepted 的闭式硬编码，本卡不改）。

判据（任务卡 + ADR-0031）：
  - **同一泛函对拍** ``TEXTBOOK_TOL = 1e-12``（任务卡硬门）；实测 ~2e-16，另设
    ``SAME_FUNCTIONAL_TOL = 1e-13``（跨 libxc 构建补底，见常量注释）——libxc 的 ``LDA_X``+
    ``LDA_C_PZ`` 与本仓库硬编码是**同一 PZ81 参数化**，只差浮点求值路径。
    用错泛函（如 PZ_MOD=10）会远超这条线。
  - 真空判据与 reference 逐字一致（``ρ > 1e-14``），且**以本侧掩码为准**（libxc 的
    ``dens_threshold`` 只是安全网，见 ``test_vacuum_mask_is_authoritative_over_libxc``）。

C++ 侧的同一接入（``calc_exc_vxc_libxc``）与 pytest 路径共用同一个 ``libxc.so.15`` 二进制，
故三方（Python libxc / Python 硬编码 / C++ libxc）互比见 ``tests/xc_test.cpp``。
"""

import numpy as np
import pytest

from adm.scf import calc_exc_vxc_lda_libxc, calc_exc_vxc_lda_pz, libxc

#: 任务卡硬门：与硬编码 reference 的判据（相对差，口径同 C++ golden）。
TEXTBOOK_TOL = 1e-12
#: 同一 PZ81 参数化的判据（相对 ``max|Δ|/max(1, max|期望|)``，分母已含 1 的绝对地板）。
#: A1.7② 实测定档 + 跨构建补底：本机 abk-py + libxc 5.2.3 实测 ``~2e-16``（模块 docstring 记录），
#: libxc 7.2.1 上 nspin1 X/PZ 跨版本零漂移（GB-X2 实测逐点 ≤6e-16）⇒ 同一档仍成立；
#: 旧 1e-14 仅 ~45 ulp，跨 libxc 构建（CI conda 源码 vs 本机）余量薄 ⇒ 选定 **1e-13**，
#: 与卡 A ``xc`` 族跨构建定档同值（禁重复校准），裕度本机 **500×**（≥3×）。
#: 跨构建差异与 rank 无关（非归约量）⇒ 两档同值，不接 MPI 分档；错泛函/错单位仍远超这条线。
SAME_FUNCTIONAL_TOL = 1e-13
#: 真空判据（与 ``calc_exc_vxc_lda_pz`` 逐字一致）。
VACUUM_THRESHOLD = 1e-14
#: ``rs = 1`` 对应密度：PZ81 两支分界（对数支 / 有理支）。
RS_ONE_DENSITY = 3.0 / (4.0 * np.pi)

try:
    _LIBXC_PATH = libxc.library_path()
except OSError:  # 依赖前缀缺失/未设 ADM_LIBXC_PATH：C++ 侧仍由 ctest 覆盖同一接入
    _LIBXC_PATH = None

pytestmark = pytest.mark.skipif(
    _LIBXC_PATH is None, reason="找不到 C libxc（libxc.so.15）；见 adm.scf.libxc.library_path"
)


def _relative_difference(actual, expect):
    """``max|Δ| / max(1, max|期望|)``——与 C++ golden 判据同一口径（标量）。"""
    actual = np.asarray(actual, dtype=np.float64)
    expect = np.asarray(expect, dtype=np.float64)
    return float(np.max(np.abs(actual - expect)) / max(1.0, float(np.max(np.abs(expect)))))


def _densities_from_rs(radii):
    """均匀电子气密度 ρ = 3/(4π rs³)（Bohr⁻³）。"""
    radii = np.asarray(radii, dtype=np.float64)
    return 3.0 / (4.0 * np.pi * radii**3)


def test_library_version_is_the_pinned_7_2_1():
    """C++ 与 Python 必须落在同一 7.2.1（ADR-0031 决策 1；版本锚由 ADR-0082 D8 定）。"""
    assert libxc.version().startswith("7.2."), libxc.version()
    assert _LIBXC_PATH and "libxc" in _LIBXC_PATH


def test_matches_hardcoded_pz_on_rs_scan():
    """合成 rs 扫描（0.05 … 50，覆盖两支 + 真空点）对拍硬编码 PZ。"""
    radii = np.logspace(np.log10(0.05), np.log10(50.0), 2001)
    density = np.concatenate(
        [
            np.asarray([0.0, 1e-30, VACUUM_THRESHOLD, np.nextafter(VACUUM_THRESHOLD, 1.0)]),
            _densities_from_rs(radii),
        ]
    )
    libxc_exc, libxc_vxc = calc_exc_vxc_lda_libxc(density)
    pz_exc, pz_vxc = calc_exc_vxc_lda_pz(density)
    assert _relative_difference(libxc_exc, pz_exc) <= SAME_FUNCTIONAL_TOL
    assert _relative_difference(libxc_vxc, pz_vxc) <= SAME_FUNCTIONAL_TOL
    # 任务卡硬门的显式断言（同一事实的松口径；两条都留着以标明来源）。
    assert _relative_difference(libxc_exc, pz_exc) <= TEXTBOOK_TOL


def test_matches_hardcoded_pz_on_si_valence_density(si_scf):
    """真实 Si 价密度（收敛的 rho_grid）对拍硬编码 PZ。"""
    density = np.asarray(si_scf["rho_grid"], dtype=np.float64)
    assert np.all(np.isfinite(density)) and np.all(density > VACUUM_THRESHOLD)
    libxc_exc, libxc_vxc = calc_exc_vxc_lda_libxc(density)
    pz_exc, pz_vxc = calc_exc_vxc_lda_pz(density)
    assert _relative_difference(libxc_exc, pz_exc) <= SAME_FUNCTIONAL_TOL
    assert _relative_difference(libxc_vxc, pz_vxc) <= SAME_FUNCTIONAL_TOL


def test_vacuum_threshold_is_exclusive():
    """``ρ > 1e-14`` 才占据：0/denormal/负值/阈值本身/``NaN`` 取 0，阈值上侧有限非 0。"""
    above = np.nextafter(VACUUM_THRESHOLD, 1.0)
    density = np.asarray([0.0, 5e-324, 1e-300, -1.0, VACUUM_THRESHOLD, np.nan, above])
    exc, vxc = calc_exc_vxc_lda_libxc(density)
    assert np.all(exc[:6] == 0.0) and np.all(vxc[:6] == 0.0)
    # 阈值上侧 rs ≈ 2.9e4（远超 PZ81 拟合范围但必须有定义、有限、非 0）。
    assert exc[6] != 0.0 and vxc[6] != 0.0
    assert np.isfinite(exc[6]) and np.isfinite(vxc[6])
    assert exc[6] < 0.0 and vxc[6] < 0.0


def test_vacuum_mask_is_authoritative_over_libxc():
    """掩码是本侧语义：libxc 自带阈值按 ρ/2 作用（会误杀 (1e-14, 2e-14] 的交换），故关掉。

    这条同时钉住「阈值不能照抄 1e-14 给 libxc」这一实测结论：关掉 libxc 掩码后
    ``ρ == 1e-14`` 的原值非 0（由本侧掩码归零），ρ 略高于阈值的交换能因此不被 libxc 吞掉。
    """
    density = np.asarray([VACUUM_THRESHOLD, np.nextafter(VACUUM_THRESHOLD, 1.0), 1.5e-14, 2e-14])
    raw_exchange, _ = libxc.calc_exc_vxc(density, libxc.LDA_X)
    assert np.all(raw_exchange != 0.0)  # libxc 掩码已关：阈值邻域的交换能必须真算出来
    exc, vxc = calc_exc_vxc_lda_libxc(density)
    assert exc[0] == 0.0 and vxc[0] == 0.0  # 阈值本身（ρ > 1e-14 为假）仍归零
    assert np.all(exc[1:] != 0.0)  # 阈值上侧：本侧掩码放行，且交换没被 libxc 吞掉
    # 同一批点与硬编码 reference 一致（若 libxc 阈值仍为 1e-14，这里会差 ~1.6e-5）。
    pz_exc, pz_vxc = calc_exc_vxc_lda_pz(density)
    assert _relative_difference(exc, pz_exc) <= SAME_FUNCTIONAL_TOL
    assert _relative_difference(vxc, pz_vxc) <= SAME_FUNCTIONAL_TOL


def test_rs_one_branch_jump_is_the_same_fit():
    """``rs = 1`` 处两支的 ~3e-5 跳变两条路径一致 ⇒ libxc 用的是同一 PZ81 拟合（非 PZ_MOD）。"""
    density = RS_ONE_DENSITY * np.asarray([1.0 + 3e-12, 1.0, 1.0 - 3e-12])
    libxc_exc, libxc_vxc = calc_exc_vxc_lda_libxc(density)
    pz_exc, pz_vxc = calc_exc_vxc_lda_pz(density)
    jump_exc, jump_vxc = libxc_exc[0] - libxc_exc[2], libxc_vxc[0] - libxc_vxc[2]
    assert jump_exc == pytest.approx(pz_exc[0] - pz_exc[2], abs=TEXTBOOK_TOL)
    assert jump_vxc == pytest.approx(pz_vxc[0] - pz_vxc[2], abs=TEXTBOOK_TOL)
    # 拟合本身的跳变量级（~3e-5）：不是实现差异，不得用放宽容差掩盖。
    assert 1e-6 < abs(jump_exc) < 1e-4


def test_uniform_gas_anchors():
    """解析锚点：``rs → 0`` 交换主导、``rs → ∞`` 相关 → 0、交换闭式与 ``vx = (4/3)εx``。"""
    # 交换（单泛函桥）：εx = -(3/4)(3/π)^{1/3} ρ^{1/3}，vx = (4/3)εx。
    density = _densities_from_rs([0.01, 0.1, 0.5, 1.0, 5.0, 50.0])
    exchange_energy, exchange_potential = libxc.calc_exc_vxc(density, libxc.LDA_X)
    analytic = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * density ** (1.0 / 3.0)
    assert _relative_difference(exchange_energy, analytic) <= SAME_FUNCTIONAL_TOL
    assert _relative_difference(exchange_potential, (4.0 / 3.0) * analytic) <= SAME_FUNCTIONAL_TOL

    # 相关（单泛函桥）：rs → 0 远小于交换（交换主导）；rs → ∞ 单调趋 0⁻。
    correlation_energy, _ = libxc.calc_exc_vxc(density, libxc.LDA_C_PZ)
    assert abs(correlation_energy[0]) < 0.1 * abs(exchange_energy[0])
    assert correlation_energy[-1] < 0.0 and abs(correlation_energy[-1]) < 1e-2
    assert np.all(np.diff(correlation_energy) > 0.0)  # 随 rs 增大而上升（趋 0⁻）

    # 均匀气 rs = 1：相关能与 PZ81 有理支闭式一致（同参数量级，不是"接近 0"）。
    at_one = libxc.calc_exc_vxc(np.asarray([RS_ONE_DENSITY]), libxc.LDA_C_PZ)[0]
    assert at_one[0] == pytest.approx(-0.1423 / (1.0 + 1.0529 + 0.3334), abs=TEXTBOOK_TOL)


def test_single_functional_sum_reproduces_x_plus_c():
    """本函数 = 掩码后 ``LDA_X`` + ``LDA_C_PZ`` 逐点求和（x + c 求和顺序固定，无额外缩放）。"""
    density = np.concatenate(
        [[0.0, 1e-14], _densities_from_rs(np.logspace(-2.0, 2.0, 101))]
    )
    exchange_energy, exchange_potential = libxc.calc_exc_vxc(density, libxc.LDA_X)
    correlation_energy, correlation_potential = libxc.calc_exc_vxc(density, libxc.LDA_C_PZ)
    exc, vxc = calc_exc_vxc_lda_libxc(density)
    occupied = density > VACUUM_THRESHOLD
    assert np.array_equal(exc[occupied], (exchange_energy + correlation_energy)[occupied])
    assert np.array_equal(vxc[occupied], (exchange_potential + correlation_potential)[occupied])
    assert np.all(exc[~occupied] == 0.0)


def test_repeated_calls_and_lifecycle_are_stable():
    """``xc_func_init``/``end`` 每次一对：重复调用逐位相同，空数组/非连续输入都不崩。"""
    density = _densities_from_rs([0.1, 0.5, 1.0, 2.0, 10.0])
    first = calc_exc_vxc_lda_libxc(density)
    for _ in range(32):
        repeat = calc_exc_vxc_lda_libxc(density)
        assert np.array_equal(repeat[0], first[0]) and np.array_equal(repeat[1], first[1])

    empty = calc_exc_vxc_lda_libxc(np.asarray([]))
    assert empty[0].size == 0 and empty[1].size == 0

    # 非 C 连续输入（跨步切片）：桥内 ascontiguousarray 复制一次，结果与连续调用逐位相同。
    strided = np.repeat(density, 2)[::2]
    assert not strided.flags["C_CONTIGUOUS"]
    strided_result = calc_exc_vxc_lda_libxc(strided)
    assert np.array_equal(strided_result[0], first[0])
    assert np.array_equal(strided_result[1], first[1])
