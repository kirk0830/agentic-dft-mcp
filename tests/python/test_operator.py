"""统一算符抽象补全（wave-18/E1-completion，ADR-0059）验收。

三块覆盖（全部数值对照，不只看形状）：

1. **单元测试**（三个 :class:`adm.scf.operator.Operator` 子类，各含构造校验与数值等价）：

   - :class:`KineticOperator`：``T(G) = ½|G|²`` 与既有 :func:`adm.scf.hamiltonian.hpsi_kinetic`
     逐值一致（容差 1e-12，实测逐位相同）；单格点解析钉 ``½|G|²``（挡漏 1/2 / 漏 k）；
     G 空间对角不读 ``boxes``/``session``（空盒 + ``session=None`` 仍逐值相同）；k≠0 时
     输入 ``|G+k|²`` 球内切片与 ``basis["kinetic"]`` 一致。
   - :class:`LocalOperator`：倒空间路径（``is_localized=False``）与
     :func:`adm.scf.hamiltonian.hpsi_potential` 一致（容差 1e-10）；小盒路径
     （``is_localized=True``）在势支撑落在小盒并集内时与 ``hpsi_potential`` 一致；
     两盒重叠时共享格点只计一次（挡重复累加）；``from_range_separated`` 委托 D1
     ``hpsi_vloc_range_separated`` 逐值一致。
   - :class:`NonlocalOperator`：G 空间投影子路径与 :func:`adm.scf.hamiltonian.hpsi_kb`
     一致（容差 1e-10）；实空间投影子路径与测试内**独立**求积参考（scatter→逆 FFT→
     ``ΔV`` 加权投影→耦合→反投影→FFT）一致，两盒重叠同样只计一次；复实空间投影子 /
     长度既非 ``npt`` 也非 ``ng`` 立即报错。

2. **集成测试**：``K + Vloc + KB`` 组合算子之和与既有 :func:`adm.scf.hamiltonian.hpsi`
   数值等价（容差 1e-10）——倒空间 vloc 路径、小盒 vloc 路径、实空间非局域路径各一条，
   单带与批量形状（一维 squeeze）都覆盖。

3. **回归**：既有 hpsi 函数零修改（本卡纯加法），``tests/python/test_hpsi.py`` 等不受影响。

**合成体系**：正交立方胞 ``L = 10 Bohr``、``Ecut = 5 Ha``（padded 网格 25³、``ng = 515``）、
单/双原子位置、高斯局域势 ``v_r(r) = −exp(−r²)``、径向表 ``mesh = 0.02·arange(1, 351)``、
``rc = 4 Bohr``、``η = 15``；KB 用固定种子随机复投影子 + 厄米耦合矩阵（G 空间路径）与
支撑落在小盒并集内的高斯实投影子（实空间路径）。容差按卡面（动能 1e-12 / 局域与非局域
1e-10）；FFT 往返与既有实现对照的实测误差量级 ~1e-14，留足余量。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

# CubicSpline1D / atom_box 走 C++ 扩展 adm._core：未构建时整模块 skip（同 test_range_separation.py）。
pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.scf.atom_box import build_atom_boxes  # noqa: E402
from adm.scf.hamiltonian import (  # noqa: E402
    hpsi,
    hpsi_kb,
    hpsi_kinetic,
    hpsi_potential,
)
from adm.scf.operator import (  # noqa: E402
    KineticOperator,
    LocalOperator,
    NonlocalOperator,
    Operator,
)
from adm.scf.planewave import (  # noqa: E402
    enumerate_planewaves,
    enumerate_planewaves_at_k,
    fft_g_to_grid,
    fft_grid_to_g,
)
from adm.scf.range_separation import (  # noqa: E402
    build_vloc_short_operator,
    calc_vloc_long_g,
    hpsi_vloc_range_separated,
    separate_potential_range,
)

LENGTH = 10.0
CUTOFF_HA = 5.0
RC = 4.0
ETA = 15.0
DR = 0.02
RMAX = 7.0
MESH = np.arange(1, int(round(RMAX / DR)) + 1) * DR
VLOC_RADIAL = -np.exp(-MESH**2)
POSITIONS = np.array([[4.13, 5.27, 4.81]])
TWO_ATOM_POSITIONS = np.array([[4.13, 5.27, 4.81], [6.20, 5.27, 4.81]])
SPECIES = np.array([0], dtype=np.int32)
TWO_ATOM_SPECIES = np.array([0, 0], dtype=np.int32)
NBANDS = 3
RANK = 4
COUPLING_REAL_SPACE = np.array([[0.7, 0.25], [0.25, -0.4]])


class _StubSession:
    """最小 session 替身：只提供 Operator 实际读取的面（网格形状 + Γ 球行序 + 晶格）。"""

    def __init__(self, lengths, shape, rows) -> None:
        self._lengths = np.asarray(lengths, dtype=np.float64)
        self.ngrid_x, self.ngrid_y, self.ngrid_z = (int(value) for value in shape)
        self._rows = np.asarray(rows, dtype=np.int64)

    def lattice(self):
        return np.diag(self._lengths).reshape(-1)

    def map_wave(self, ik):
        assert int(ik) == 0, "阶段 A 只支持 Γ 点"
        return SimpleNamespace(g_index_glb=self._rows)


def _grid_coordinates(shape, spacing):
    """全网格格点坐标 ``(npt, 3)``（C-order 展平，与 ``sphere_index`` 同口径）。"""
    axes = [np.arange(count) * step for count, step in zip(shape, spacing, strict=True)]
    return np.stack([axis.ravel() for axis in np.meshgrid(*axes, indexing="ij")], axis=1)


def _min_image_distance(coordinates, position, lengths):
    """全网格点到 ``position`` 的最近周期镜像距离（正交胞）。"""
    cell = np.asarray(lengths, dtype=np.float64)
    delta = coordinates - np.asarray(position, dtype=np.float64)
    delta -= cell * np.round(delta / cell)
    return np.linalg.norm(delta, axis=1)


def _potential_reference(psi, v_r, system):
    """既有 ``hpsi_potential`` 参考路径：``V(r)`` 取 FFT 后交既有倒空间 FFT 实空间乘。"""
    return hpsi_potential(psi, fft_grid_to_g(v_r, system.shape), system.sphere, system.shape)


def _manual_nonlocal_real_space(psi, projectors, coupling, boxes, shape, sphere, volume):
    """独立求积参考：``ΔV·Σ_r p_i(r)u(r)`` → 耦合 → 反投影 → FFT 取球内（不调 Operator 内部）。"""
    batch = np.asarray(psi)
    single = batch.ndim == 1
    batch = batch[np.newaxis, :] if single else batch
    npt = int(np.prod(shape))
    full = np.zeros((batch.shape[0], npt), dtype=np.complex128)
    full[:, sphere] = batch
    field = fft_g_to_grid(full, shape)
    owned = np.zeros(npt, dtype=bool)
    for box in boxes:
        owned[np.asarray(box.grid_indices, dtype=np.int64)] = True
    matrix = np.stack([np.asarray(projector) for projector in projectors], axis=0)
    overlaps = (volume / npt) * (matrix[:, owned] @ field[:, owned].T)  # (rank, nband)
    coupled = np.asarray(coupling) @ overlaps  # (rank, nband)
    result_field = np.zeros((batch.shape[0], npt), dtype=np.complex128)
    result_field[:, owned] = coupled.T @ matrix[:, owned]
    result = fft_grid_to_g(result_field, shape)[:, sphere]
    return result[0] if single else result


@pytest.fixture(scope="module")
def system() -> SimpleNamespace:
    """合成体系全集：平面波球 + 小盒 + 局域势 + KB 投影子 + 范围分离算子。"""
    cell = np.eye(3) * LENGTH
    pw = enumerate_planewaves(cell, CUTOFF_HA)
    shape = tuple(int(value) for value in pw["grid_shape"])
    spacing = tuple(LENGTH / float(count) for count in shape)
    lengths = (LENGTH, LENGTH, LENGTH)
    volume = float(pw["volume"])
    npt = int(pw["npt"])
    sphere = pw["sphere_index"]
    basis = enumerate_planewaves_at_k(
        pw["integer_triples"], pw["g_cart"], CUTOFF_HA, np.zeros(3)
    )
    assert np.array_equal(basis["sphere_index"], sphere)
    boxes = build_atom_boxes(POSITIONS, np.array([RC]), SPECIES, shape, spacing, lengths)
    two_boxes = build_atom_boxes(
        TWO_ATOM_POSITIONS, np.array([RC]), TWO_ATOM_SPECIES, shape, spacing, lengths
    )
    coords = _grid_coordinates(shape, spacing)
    distance = _min_image_distance(coords, POSITIONS[0], lengths)
    v_r = -np.exp(-distance**2)
    union = np.unique(np.concatenate([box.grid_indices for box in boxes]))
    two_union = np.unique(np.concatenate([box.grid_indices for box in two_boxes]))
    v_local = np.zeros(npt, dtype=np.float64)
    v_local[union] = v_r[union]
    v_local_two = np.zeros(npt, dtype=np.float64)
    v_local_two[two_union] = v_r[two_union]
    projectors_r = []
    for exponent in (1.0, 2.0):
        values = np.zeros(npt, dtype=np.float64)
        values[two_union] = np.exp(-exponent * distance[two_union] ** 2)
        projectors_r.append(values)
    rng = np.random.default_rng(20261218)
    projectors_g = rng.normal(size=(pw["ng"], RANK)) + 1j * rng.normal(
        size=(pw["ng"], RANK)
    )
    projectors_g /= np.sqrt(volume)
    raw_coupling = rng.normal(size=(RANK, RANK)) + 1j * rng.normal(size=(RANK, RANK))
    coupling = 0.5 * (raw_coupling + raw_coupling.conj().T)
    wavefunctions = rng.normal(size=(NBANDS, pw["ng"])) + 1j * rng.normal(
        size=(NBANDS, pw["ng"])
    )
    wavefunctions /= np.linalg.norm(wavefunctions, axis=1, keepdims=True)
    basis_k = enumerate_planewaves_at_k(
        pw["integer_triples"], pw["g_cart"], CUTOFF_HA, np.array([0.13, -0.07, 0.11])
    )
    wavefunctions_k = rng.normal(size=basis_k["ng"]) + 1j * rng.normal(size=basis_k["ng"])
    wavefunctions_k /= np.linalg.norm(wavefunctions_k)
    vloc_short, vloc_long = separate_potential_range(VLOC_RADIAL, MESH, RC, eta=ETA)
    short_op = build_vloc_short_operator(vloc_short, MESH, boxes, shape, spacing, lengths)
    long_g = calc_vloc_long_g(
        vloc_long,
        MESH,
        np.linalg.norm(pw["g_cart"], axis=1),
        POSITIONS,
        SPECIES,
        volume,
        pw["g_cart"],
    )
    return SimpleNamespace(
        pw=pw,
        shape=shape,
        spacing=spacing,
        lengths=lengths,
        volume=volume,
        npt=npt,
        ng=pw["ng"],
        sphere=sphere,
        g2_sphere=pw["g2"][sphere],
        basis=basis,
        basis_k=basis_k,
        wavefunctions=wavefunctions,
        wavefunctions_k=wavefunctions_k,
        boxes=boxes,
        two_boxes=two_boxes,
        session=_StubSession(lengths, shape, sphere),
        v_r=v_r,
        v_local=v_local,
        v_local_two=v_local_two,
        projectors_g=projectors_g,
        coupling=coupling,
        projectors_r=projectors_r,
        short_op=short_op,
        long_g=long_g,
    )


def _combined_operators(system, v_r, localized: bool):
    """``K + Vloc + KB`` 三算子实例列表（组合与既有 ``hpsi`` 对照用）。"""
    return [
        KineticOperator(system.g2_sphere),
        LocalOperator(v_r, is_localized=localized),
        NonlocalOperator(
            [system.projectors_g[:, column] for column in range(RANK)], system.coupling
        ),
    ]


def _apply_sum(operators, psi, boxes, session):
    """逐算子作用并相加（ADR-0059 驱动口径：只遍历算符列表，不关心类型）。"""
    total = operators[0].apply(psi, boxes, session)
    for operator in operators[1:]:
        total = total + operator.apply(psi, boxes, session)
    return total


# --------------------------------------------------------------------------- 接口

def test_operator_base_is_abstract():
    """``Operator`` 不能直接实例化；未实现 ``apply`` 的子类也不能实例化。"""
    with pytest.raises(TypeError):
        Operator()

    class Incomplete(Operator):
        pass

    with pytest.raises(TypeError):
        Incomplete()


# --------------------------------------------------------------------------- KineticOperator

def test_kinetic_operator_construction(system):
    """构造保存 ``(ng,)`` float64 ``|G|²`` 副本语义；整数输入升 float64。"""
    operator = KineticOperator(system.g2_sphere)
    assert isinstance(operator, Operator)
    assert operator.g_magnitude_sq.shape == (system.ng,)
    assert operator.g_magnitude_sq.dtype == np.float64
    np.testing.assert_array_equal(operator.g_magnitude_sq, system.g2_sphere)
    assert np.max(operator.g_magnitude_sq) > 0.0
    assert np.min(operator.g_magnitude_sq) == 0.0  # Γ 点含 G = 0
    integers = KineticOperator(np.arange(system.ng, dtype=np.int64))
    assert integers.g_magnitude_sq.dtype == np.float64


def test_kinetic_operator_rejects_bad_g_magnitude_sq(system):
    """非一维 / 非有限 / 负值 ``ValueError``，复 dtype ``TypeError``。"""
    good = system.g2_sphere
    for bad in (
        good[np.newaxis, :],
        good[:, np.newaxis],
        np.array([1.0, np.nan]),
        np.array([1.0, -0.5]),
    ):
        with pytest.raises(ValueError):
            KineticOperator(bad)
    with pytest.raises(TypeError):
        KineticOperator(good.astype(np.complex128))


def test_kinetic_operator_matches_hpsi_kinetic(system):
    """与既有 ``hpsi_kinetic`` 逐值一致（卡面容差 1e-12；实测逐位相同）；一维 squeeze。"""
    operator = KineticOperator(system.g2_sphere)
    expected = hpsi_kinetic(system.wavefunctions, system.basis["kinetic"])
    computed = operator.apply(system.wavefunctions, system.boxes, system.session)
    assert computed.shape == system.wavefunctions.shape
    assert np.max(np.abs(expected)) > 1e-2
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-12)
    assert np.max(np.abs(computed - expected)) < 1e-13
    single = operator.apply(system.wavefunctions[0], system.boxes, system.session)
    assert single.shape == (system.ng,)
    np.testing.assert_allclose(single, expected[0], rtol=0.0, atol=1e-12)


def test_kinetic_operator_pins_half_g_squared_and_ignores_boxes(system):
    """解析钉：单格点本征值 ``½|G|²``；空盒 + ``session=None`` 仍逐值相同（无 FFT/小盒依赖）。"""
    operator = KineticOperator(system.g2_sphere)
    index = int(np.argmax(system.g2_sphere))
    unit = np.zeros(system.ng, dtype=np.complex128)
    unit[index] = 1.0
    result = operator.apply(unit, [], None)
    np.testing.assert_allclose(
        result[index], 0.5 * system.g2_sphere[index], rtol=0.0, atol=1e-12
    )
    off_diagonal = np.arange(system.ng) != index
    assert np.all(result[off_diagonal] == 0.0)
    baseline = operator.apply(system.wavefunctions, [], None)
    reference = hpsi_kinetic(system.wavefunctions, system.basis["kinetic"])
    np.testing.assert_allclose(baseline, reference, rtol=0.0, atol=1e-12)


def test_kinetic_operator_kpoint_uses_shifted_square(system):
    """k≠0：传 ``|G+k|²`` 球内切片（``basis_k["gk2"]``）与 ``basis_k["kinetic"]`` 一致。"""
    basis_k = system.basis_k
    operator = KineticOperator(basis_k["gk2"])
    expected = hpsi_kinetic(system.wavefunctions_k, basis_k["kinetic"])
    computed = operator.apply(system.wavefunctions_k, [], None)
    assert computed.shape == expected.shape == (basis_k["ng"],)
    assert np.max(np.abs(expected)) > 1e-2
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-12)


def test_kinetic_operator_rejects_bad_psi(system):
    """psi 球内分量数不符 / 维度非法立即 ``ValueError``。"""
    operator = KineticOperator(system.g2_sphere)
    with pytest.raises(ValueError):
        operator.apply(system.wavefunctions[:, :-1], system.boxes, system.session)
    with pytest.raises(ValueError):
        operator.apply(system.wavefunctions[np.newaxis, :, :], system.boxes, system.session)


# --------------------------------------------------------------------------- LocalOperator

def test_local_operator_construction_validation(system):
    """非一维 / 非有限 ``ValueError``，复势 ``TypeError``；``is_localized`` 原样保存。"""
    good = system.v_r
    with pytest.raises(ValueError):
        LocalOperator(good[np.newaxis, :])
    with pytest.raises(ValueError):
        LocalOperator(np.where(np.arange(good.size) == 0, np.nan, good))
    with pytest.raises(TypeError):
        LocalOperator(good.astype(np.complex128))
    localized = LocalOperator(good)
    assert isinstance(localized, Operator)
    assert localized.is_localized is True
    np.testing.assert_array_equal(localized.v_r, good)
    assert LocalOperator(good, is_localized=False).is_localized is False


def test_local_operator_reciprocal_matches_hpsi_potential(system):
    """倒空间路径与既有 ``hpsi_potential`` 逐值一致（卡面容差 1e-10）；一维 squeeze。"""
    operator = LocalOperator(system.v_r, is_localized=False)
    expected = _potential_reference(system.wavefunctions, system.v_r, system)
    computed = operator.apply(system.wavefunctions, system.boxes, system.session)
    assert computed.shape == system.wavefunctions.shape
    assert np.max(np.abs(expected)) > 1e-3
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-10)
    single = operator.apply(system.wavefunctions[0], system.boxes, system.session)
    assert single.shape == (system.ng,)
    np.testing.assert_allclose(single, expected[0], rtol=0.0, atol=1e-10)


def test_local_operator_small_box_matches_hpsi_potential(system):
    """小盒路径（势支撑落在盒内）与既有 ``hpsi_potential`` 逐值一致（1e-10）。"""
    operator = LocalOperator(system.v_local, is_localized=True)
    expected = _potential_reference(system.wavefunctions, system.v_local, system)
    computed = operator.apply(system.wavefunctions, system.boxes, system.session)
    assert computed.shape == system.wavefunctions.shape
    assert np.max(np.abs(expected)) > 1e-3
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-10)
    assert np.max(np.abs(computed - expected)) < 1e-12
    single = operator.apply(system.wavefunctions[0], system.boxes, system.session)
    assert single.shape == (system.ng,)
    np.testing.assert_allclose(single, expected[0], rtol=0.0, atol=1e-10)


def test_local_operator_overlapping_boxes_counts_shared_grid_once(system):
    """两盒重叠：共享格点按盒序只归属首个盒（挡小盒路径重复累加）。"""
    shared = np.intersect1d(
        system.two_boxes[0].grid_indices, system.two_boxes[1].grid_indices
    )
    assert shared.size > 0  # 前提：两盒确有共享格点（否则本用例空转）
    operator = LocalOperator(system.v_local_two, is_localized=True)
    expected = _potential_reference(system.wavefunctions, system.v_local_two, system)
    computed = operator.apply(system.wavefunctions, system.two_boxes, system.session)
    assert np.max(np.abs(expected)) > 1e-3
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-10)


def test_local_operator_from_range_separated_matches_d1(system):
    """``from_range_separated`` 委托 D1 ``hpsi_vloc_range_separated`` 逐值一致（1e-12）。"""
    operator = LocalOperator.from_range_separated(system.short_op, system.long_g)
    assert isinstance(operator, LocalOperator)
    assert operator.is_localized is True
    assert operator.v_r is None
    expected = hpsi_vloc_range_separated(
        system.wavefunctions, system.short_op, system.long_g, system.boxes, system.session
    )
    computed = operator.apply(system.wavefunctions, system.boxes, system.session)
    assert computed.shape == system.wavefunctions.shape
    assert np.max(np.abs(expected)) > 1e-3
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-12)
    single = operator.apply(system.wavefunctions[0], system.boxes, system.session)
    assert single.shape == (system.ng,)
    np.testing.assert_allclose(single, expected[0], rtol=0.0, atol=1e-12)


def test_local_operator_rejects_bad_psi(system):
    """两条路径的 psi 球内分量数不符都立即 ``ValueError``。"""
    for is_localized in (True, False):
        operator = LocalOperator(system.v_r, is_localized=is_localized)
        with pytest.raises(ValueError):
            operator.apply(system.wavefunctions[:, :-1], system.boxes, system.session)


# --------------------------------------------------------------------------- NonlocalOperator

def test_nonlocal_operator_construction_validation(system):
    """空投影子 / 非一维 / 长度不一致 / ``D_ij`` 形状不符立即 ``ValueError``。"""
    projectors = system.projectors_r
    with pytest.raises(ValueError):
        NonlocalOperator([], np.zeros((0, 0)))
    with pytest.raises(ValueError):
        NonlocalOperator([projectors[0][np.newaxis, :]], np.eye(1))
    with pytest.raises(ValueError):
        NonlocalOperator([projectors[0], projectors[0][:-1]], np.eye(2))
    with pytest.raises(ValueError):
        NonlocalOperator(projectors, np.eye(3))
    operator = NonlocalOperator(projectors, COUPLING_REAL_SPACE)
    assert isinstance(operator, Operator)
    assert len(operator.projectors) == len(projectors)
    assert operator.D_ij.shape == (len(projectors), len(projectors))


def test_nonlocal_operator_g_space_matches_hpsi_kb(system):
    """G 空间投影子路径与既有 ``hpsi_kb`` 逐值一致（卡面容差 1e-10）；一维 squeeze。"""
    operators = [system.projectors_g[:, column] for column in range(RANK)]
    operator = NonlocalOperator(operators, system.coupling)
    expected = hpsi_kb(system.wavefunctions, system.projectors_g, system.coupling, system.volume)
    computed = operator.apply(system.wavefunctions, system.boxes, system.session)
    assert computed.shape == system.wavefunctions.shape
    assert np.max(np.abs(expected)) > 1e-5
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-10)
    single = operator.apply(system.wavefunctions[0], system.boxes, system.session)
    assert single.shape == (system.ng,)
    np.testing.assert_allclose(single, expected[0], rtol=0.0, atol=1e-10)
    with pytest.raises(ValueError):
        operator.apply(system.wavefunctions[:, :-1], system.boxes, system.session)


def test_nonlocal_operator_real_space_matches_manual_projection(system):
    """实空间投影子路径 = 独立求积参考（1e-10）；两盒重叠共享格点只计一次；一维 squeeze。"""
    operator = NonlocalOperator(system.projectors_r, COUPLING_REAL_SPACE)
    expected = _manual_nonlocal_real_space(
        system.wavefunctions,
        system.projectors_r,
        COUPLING_REAL_SPACE,
        system.two_boxes,
        system.shape,
        system.sphere,
        system.volume,
    )
    computed = operator.apply(system.wavefunctions, system.two_boxes, system.session)
    assert computed.shape == system.wavefunctions.shape
    assert np.max(np.abs(expected)) > 1e-2
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-10)
    assert np.max(np.abs(computed - expected)) < 1e-12
    single = operator.apply(system.wavefunctions[0], system.two_boxes, system.session)
    assert single.shape == (system.ng,)
    np.testing.assert_allclose(single, expected[0], rtol=0.0, atol=1e-10)


def test_nonlocal_operator_real_space_rejects_bad_projectors(system):
    """复实空间投影子（非零虚部）/ 长度既非 npt 也非 ng 在 ``apply`` 阶段立即报错。"""
    complex_values = system.projectors_r[0] * (1.0 + 1.0j)
    operator = NonlocalOperator([complex_values], np.eye(1))
    with pytest.raises(ValueError):
        operator.apply(system.wavefunctions, system.boxes, system.session)
    wrong_length = NonlocalOperator([np.ones(system.ng - 1)], np.eye(1))
    with pytest.raises(ValueError):
        wrong_length.apply(system.wavefunctions, system.boxes, system.session)


# --------------------------------------------------------------------------- 集成

def test_combined_operators_match_hpsi_reciprocal(system):
    """``K + Vloc(倒空间) + KB(G 空间)`` 之和与既有 ``hpsi`` 数值等价（1e-10）；含单带 squeeze。"""
    operators = _combined_operators(system, system.v_r, localized=False)
    potential_g = fft_grid_to_g(system.v_r, system.shape)
    expected = hpsi(
        system.wavefunctions,
        system.basis,
        potential_g,
        system.projectors_g,
        system.coupling,
        system.shape,
        system.volume,
    )
    computed = _apply_sum(operators, system.wavefunctions, system.boxes, system.session)
    assert computed.shape == expected.shape
    assert np.max(np.abs(expected)) > 1e-2
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-10)
    assert np.max(np.abs(computed - expected)) < 1e-11
    single = _apply_sum(operators, system.wavefunctions[0], system.boxes, system.session)
    assert single.shape == (system.ng,)
    np.testing.assert_allclose(single, expected[0], rtol=0.0, atol=1e-10)


def test_combined_operators_match_hpsi_small_box(system):
    """``K + Vloc(小盒) + KB(G 空间)`` 之和与既有 ``hpsi``（同势场）数值等价（1e-10）。"""
    operators = _combined_operators(system, system.v_local, localized=True)
    potential_g = fft_grid_to_g(system.v_local, system.shape)
    expected = hpsi(
        system.wavefunctions,
        system.basis,
        potential_g,
        system.projectors_g,
        system.coupling,
        system.shape,
        system.volume,
    )
    computed = _apply_sum(operators, system.wavefunctions, system.boxes, system.session)
    assert np.max(np.abs(expected)) > 1e-2
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-10)


def test_combined_operators_real_space_nonlocal_matches_manual(system):
    """``K + Vloc(倒空间) + KB(实空间投影子)`` 与既有 ``hpsi_kinetic``/``hpsi_potential`` + 独立投影参考一致。"""
    kinetic = KineticOperator(system.g2_sphere)
    local = LocalOperator(system.v_r, is_localized=False)
    nonlocal_real = NonlocalOperator(system.projectors_r, COUPLING_REAL_SPACE)
    psi, boxes = system.wavefunctions, system.two_boxes
    computed = (
        kinetic.apply(psi, boxes, system.session)
        + local.apply(psi, boxes, system.session)
        + nonlocal_real.apply(psi, boxes, system.session)
    )
    expected = (
        hpsi_kinetic(psi, system.basis["kinetic"])
        + hpsi_potential(
            psi,
            fft_grid_to_g(system.v_r, system.shape),
            system.sphere,
            system.shape,
        )
        + _manual_nonlocal_real_space(
            psi,
            system.projectors_r,
            COUPLING_REAL_SPACE,
            boxes,
            system.shape,
            system.sphere,
            system.volume,
        )
    )
    assert computed.shape == expected.shape
    assert np.max(np.abs(expected)) > 1e-2
    np.testing.assert_allclose(computed, expected, rtol=0.0, atol=1e-10)
