"""局域势范围分离算符框架（wave-18/D1，ADR-0058 D1 Layer 4c）验收。

四块覆盖（全部数值对照，不只看形状）：

1. **分离**（``separate_potential_range``）：``v_short + v_long = v_loc`` 逐点一致（1e-12）；
   ``v_short(r > rc)`` 严格为 0（卡面容差 1e-6 的强形式）；与 ``build_mask`` 独立重算一致；
   ``eta`` 改变分离但不破坏恒等；非法入参立即 ``ValueError``。
2. **短程算子**（``build_vloc_short_operator``）：``l_channels = [0]``、``apply_mask = False``、
   逐盒 ``box_values[0]`` 与 scipy ``CubicSpline(..., bc_type="not-a-knot")`` 在盒格点的采样
   逐点一致（1e-12）；经 ``atom_box_apply`` 的 l=0 路径作用等于 ``V_short·ψ``（盒外 0）。
3. **长程 G 空间**（``calc_vloc_long_g``）：与「实空间采样 → 直接 FFT」（双原子，含结构因子
   相位）在球内逐值一致（1e-10）；``(ng,)`` 调用与 ``(npt,)`` 全网格调用的球内切片一致；
   非法入参立即 ``ValueError``。
4. **范围分离 Hψ 与端到端 SCF**（``hpsi_vloc_range_separated``）：与**原始 vloc 路径**
   （``calc_vloc`` 的 G 空间表示 + ``hpsi_potential``）逐值一致（卡面 1e-8）；一维单带
   squeeze；``(ng,)`` 长程分支等价于手工 scatter；非法入参 ``ValueError``；Γ-only 自写
   SCF 循环的能量/本征值与原始路径对照（卡面 1e-8）。

**合成体系与容差口径**（实测边界，后人改用例前先读）：

- 正交立方胞 ``L = 10 Bohr``、``Ecut = 6 Ha``（padded 网格 25³、``ng = 739``）、单原子
  ``(4.13, 5.27, 4.81)``；径向势取光滑高斯 ``v_loc(r) = −exp(−r²)``（α=1，r=7 处 ~5e-22，
  足以让「单镜像采样」与「无限空间径向积分」在 1e-10 内一致；且 G 空间宽度窄，球外
  高 G 尾巴 ~exp(−G²/4) 在网格上被充分解析——α=2 时实测短程/样条高 G 尾巴把 ``hpsi``
  对照误差抬到 ~6e-9，逼近卡面容差）。
- 径向表 ``mesh = 0.02·arange(1, 351)``（覆盖到 7 Bohr；≤ rc 的 200 点是 ``build_mask``
  本征问题的规模）、``rc = 4 Bohr``、``η = 15``。
- 「原始 vloc 路径」取生产口径：``calc_vloc``（球贝塞尔变换 × 结构因子 × 4π/Ω）→
  ``hpsi_potential``（倒空间 FFT 实空间乘）。卡面没有名为 ``hpsi_vloc`` 的函数，仓库里
  局域势的原始作用路径就是 ``hpsi_potential``（``hpsi_vloc_vh_vxc`` 是它的三势入口）。
- 卡面签名缺口（实现已按 ``calc_mask_values`` / ``calc_vloc`` 的既有口径补齐，详见
  ``adm/scf/range_separation.py`` 模块文档）：``build_vloc_short_operator`` 追加
  ``mesh_shape/mesh_spacing/cell_lengths``（``AtomBox`` 只存展平下标，无法反解几何）；
  ``calc_vloc_long_g`` 追加 ``g_cart``（结构因子需要三维 ``G``）；``hpsi_vloc_range_separated``
  的长程路走 ``hpsi_potential``（倒空间 FFT）而非卡面步骤 2 的 G 空间逐元素乘——后者是
  对角截断，无法满足「与原始 hpsi_vloc 逐值一致」的验收硬门。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

# 三次样条走 C++ 扩展 adm._core：未构建时整模块 skip（同 test_hpsi_small_box_vkb.py 口径）。
pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from scipy.interpolate import CubicSpline  # noqa: E402

from adm.math.spline import CubicSpline1D  # noqa: E402
from adm.scf.atom_box import (  # noqa: E402
    OperatorDescription,
    atom_box_apply,
    build_atom_boxes,
    build_mask,
    calc_box_radii,
)
from adm.scf.davidson import davidson  # noqa: E402
from adm.scf.density import calc_rho_from_wfc  # noqa: E402
from adm.scf.ewald import calc_ewald_energy  # noqa: E402
from adm.scf.hamiltonian import hpsi_kinetic, hpsi_potential  # noqa: E402
from adm.scf.mixing import mix_rho  # noqa: E402
from adm.scf.planewave import (  # noqa: E402
    enumerate_planewaves,
    fft_g_to_grid,
    fft_grid_to_g,
)
from adm.scf.potential import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from adm.scf.range_separation import (  # noqa: E402
    build_vloc_short_operator,
    calc_vloc_long_g,
    hpsi_vloc_range_separated,
    separate_potential_range,
)

LENGTH = 10.0
CUTOFF = 6.0
RC = 4.0
ALPHA = 1.0
DR = 0.02
RMAX = 7.0
ETA = 15.0
POSITIONS = np.array([[4.13, 5.27, 4.81]])
SPECIES = np.array([0], dtype=np.int32)
TWO_ATOM_POSITIONS = np.array([[3.1, 4.2, 5.3], [6.7, 5.1, 4.4]])
TWO_ATOM_SPECIES = np.array([0, 0], dtype=np.int32)


class _StubSession:
    """最小 session 替身：只提供核心实际读取的面（网格形状 + Γ 球行序 + 晶格）。"""

    def __init__(self, lengths, shape, rows):
        self._lengths = np.asarray(lengths, dtype=np.float64)
        self.ngrid_x, self.ngrid_y, self.ngrid_z = (int(value) for value in shape)
        self._rows = np.asarray(rows, dtype=np.int64)

    def lattice(self):
        return np.diag(self._lengths).reshape(-1)

    def map_wave(self, ik):
        assert int(ik) == 0, "阶段 A 只支持 Γ 点"
        return SimpleNamespace(g_index_glb=self._rows)


def _trapezoid_weights(mesh):
    """``[0, mesh]`` 上复合梯形权重（去掉 ``r = 0`` 端点；与 ``calc_vloc_long_g`` 同口径）。"""
    steps = np.diff(np.concatenate(([0.0], mesh)))
    weights = 0.5 * steps
    weights[:-1] += 0.5 * steps[1:]
    return weights


def _grid_distances(shape, spacing, lengths, position):
    """全网格点到 ``position`` 的最近周期镜像距离（正交胞）。"""
    index_x, index_y, index_z = np.meshgrid(
        np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij"
    )
    coordinates = np.stack(
        [
            index_x.ravel() * spacing[0],
            index_y.ravel() * spacing[1],
            index_z.ravel() * spacing[2],
        ],
        axis=1,
    )
    delta = coordinates - np.asarray(position, dtype=np.float64)
    delta -= np.asarray(lengths, dtype=np.float64) * np.round(
        delta / np.asarray(lengths, dtype=np.float64)
    )
    return np.linalg.norm(delta, axis=1)


@pytest.fixture(scope="module")
def case():
    """合成体系全集：平面波球 + 分离结果 + 小盒/短程算子 + 长程 G 空间势 + 原始 vloc 参考。"""
    cell = np.eye(3) * LENGTH
    pw = enumerate_planewaves(cell, CUTOFF)
    shape = tuple(int(value) for value in pw["grid_shape"])
    spacing = tuple(LENGTH / float(count) for count in shape)
    lengths = (LENGTH, LENGTH, LENGTH)
    volume = float(pw["volume"])
    mesh = np.arange(1, int(round(RMAX / DR)) + 1) * DR
    vloc = -np.exp(-ALPHA * mesh**2)
    vloc_short, vloc_long = separate_potential_range(vloc, mesh, RC, eta=ETA)
    boxes = build_atom_boxes(POSITIONS, np.array([RC]), SPECIES, shape, spacing, lengths)
    short_op = build_vloc_short_operator(
        vloc_short, mesh, boxes, shape, spacing, lengths
    )
    sphere = pw["sphere_index"]
    g_cart = pw["g_cart"]
    g_magnitude = np.linalg.norm(g_cart, axis=1)
    long_g_full = calc_vloc_long_g(
        vloc_long, mesh, g_magnitude, POSITIONS, SPECIES, volume, g_cart
    )
    long_g_sphere = calc_vloc_long_g(
        vloc_long, mesh, g_magnitude[sphere], POSITIONS, SPECIES, volume, g_cart[sphere]
    )
    structure = calc_structure_factor(g_cart, POSITIONS)
    vloc_g_reference = calc_vloc(
        g_cart, structure, mesh, _trapezoid_weights(mesh), vloc, volume, 0.0
    )
    session = _StubSession(lengths, shape, sphere)
    generator = np.random.default_rng(20261218)
    wavefunctions = generator.normal(size=(3, pw["ng"])) + 1j * generator.normal(
        size=(3, pw["ng"])
    )
    wavefunctions /= np.linalg.norm(wavefunctions, axis=1, keepdims=True)
    return SimpleNamespace(
        cell=cell, pw=pw, shape=shape, spacing=spacing, lengths=lengths, volume=volume,
        mesh=mesh, vloc=vloc, vloc_short=vloc_short, vloc_long=vloc_long, boxes=boxes,
        short_op=short_op, sphere=sphere, g_cart=g_cart, g_magnitude=g_magnitude,
        long_g_full=long_g_full, long_g_sphere=long_g_sphere,
        vloc_g_reference=vloc_g_reference, session=session, wavefunctions=wavefunctions,
    )


# --------------------------------------------------------------------------- 1. 分离

def test_separate_potential_range_partition_is_exact(case):
    """``v_short + v_long = v_loc`` 逐点一致（1e-12）；分离值就是 ``v_loc·m`` 与 ``v_loc·(1−m)``。"""
    mesh = case.mesh
    total = case.vloc_short + case.vloc_long
    np.testing.assert_allclose(total, case.vloc, rtol=0.0, atol=1e-12)
    assert np.max(np.abs(total - case.vloc)) < 1e-15  # 实测 1.1e-16
    mask = build_mask(ETA, RC, mesh)
    np.testing.assert_allclose(case.vloc_short, case.vloc * mask, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        case.vloc_long, case.vloc * (1.0 - mask), rtol=0.0, atol=1e-15
    )


def test_separate_potential_range_is_localized(case):
    """``r > rc`` 处短程严格为 0（卡面容差 1e-6 的强形式）；长程等于原势；支撑确实跨 rc。"""
    mesh = case.mesh
    assert np.any(mesh <= RC) and np.any(mesh > RC)
    beyond = mesh > RC
    assert np.all(case.vloc_short[beyond] == 0.0)
    assert np.max(np.abs(case.vloc_short[beyond])) <= 1e-6
    np.testing.assert_allclose(case.vloc_long[beyond], case.vloc[beyond], rtol=0.0, atol=1e-15)
    assert np.max(np.abs(case.vloc_short)) > 1e-3  # 短程部分确实非平凡（mask 归一化下 ~0.05）


def test_separate_potential_range_respects_eta(case):
    """``eta`` 改变 mask 形状（短程不同），但互补恒等始终成立（``v_short + v_long = v_loc``）。"""
    coarse = separate_potential_range(case.vloc, case.mesh, RC, eta=7.5)
    np.testing.assert_allclose(coarse[0] + coarse[1], case.vloc, rtol=0.0, atol=1e-12)
    assert not np.allclose(coarse[0], case.vloc_short)
    np.testing.assert_allclose(
        separate_potential_range(case.vloc, case.mesh, RC, eta=ETA)[0],
        case.vloc_short, rtol=0.0, atol=1e-15,
    )


def test_separate_potential_range_rejects_bad_inputs(case):
    """形状不符/非一维、非递增网格都立即 ``ValueError``。"""
    with pytest.raises(ValueError):
        separate_potential_range(case.vloc[:-1], case.mesh, RC)
    with pytest.raises(ValueError):
        separate_potential_range(case.vloc[:, np.newaxis], case.mesh, RC)
    with pytest.raises(ValueError):
        separate_potential_range(case.vloc, case.mesh[::-1], RC)


# --------------------------------------------------------------------------- 2. 短程算子

def test_build_vloc_short_operator_matches_spline_samples(case):
    """``box_values[0]`` 与 scipy ``CubicSpline(not-a-knot)`` 在盒格点的采样逐点一致（1e-12）。"""
    description = case.short_op
    assert isinstance(description, OperatorDescription)
    assert description.l_channels == [0]
    assert description.apply_mask is False and description.mask is None
    assert set(description.box_values) == {0}
    blocks = description.box_values[0]
    assert isinstance(blocks, tuple) and len(blocks) == len(case.boxes)
    radii = calc_box_radii(case.boxes[0], case.shape, case.spacing, case.lengths)
    reference = CubicSpline(case.mesh, case.vloc_short, bc_type="not-a-knot")(radii)
    assert blocks[0].shape == (radii.size,)
    np.testing.assert_allclose(blocks[0], reference, rtol=0.0, atol=1e-12)
    assert np.all(radii < case.boxes[0].rc)


def test_build_vloc_short_operator_multi_box_order(case):
    """两原子：逐盒采样按 ``boxes`` 序、各自半径求值；长度随盒格点数。"""
    boxes = build_atom_boxes(
        TWO_ATOM_POSITIONS, np.array([RC]), TWO_ATOM_SPECIES, case.shape, case.spacing,
        case.lengths,
    )
    description = build_vloc_short_operator(
        case.vloc_short, case.mesh, boxes, case.shape, case.spacing, case.lengths
    )
    spline = CubicSpline(case.mesh, case.vloc_short, bc_type="not-a-knot")
    assert len(description.box_values[0]) == 2
    for box, block in zip(boxes, description.box_values[0], strict=True):
        radii = calc_box_radii(box, case.shape, case.spacing, case.lengths)
        np.testing.assert_allclose(block, spline(radii), rtol=0.0, atol=1e-12)


def test_vloc_short_operator_applies_through_atom_box_apply(case):
    """经 ``atom_box_apply`` 的 l=0 路径：输出 = ``V_short(r)·ψ(r)`` 在盒格点、盒外严格 0。"""
    result = atom_box_apply(
        case.short_op, case.boxes, case.wavefunctions, case.session
    )["local_field"]
    npt = int(np.prod(case.shape))
    full = np.zeros((case.wavefunctions.shape[0], npt), dtype=np.complex128)
    full[:, case.sphere] = case.wavefunctions
    field = fft_g_to_grid(full, case.shape)
    expected = np.zeros_like(field)
    for box, block in zip(
        case.boxes, case.short_op.box_values[0], strict=True
    ):
        expected[:, box.grid_indices] += block * field[:, box.grid_indices]
    np.testing.assert_allclose(result, expected, rtol=0.0, atol=1e-10)
    outside = np.ones(npt, dtype=bool)
    for box in case.boxes:
        outside[box.grid_indices] = False
    assert np.all(result[:, outside] == 0.0)


def test_build_vloc_short_operator_rejects_bad_table(case):
    """表长与网格不符/网格长度 < 4 立即 ``ValueError``（来自 ``calc_mask_values``）。"""
    with pytest.raises(ValueError):
        build_vloc_short_operator(
            case.vloc_short[:-1], case.mesh, case.boxes, case.shape, case.spacing, case.lengths
        )
    with pytest.raises(ValueError):
        build_vloc_short_operator(
            case.vloc_short[:3], case.mesh[:3], case.boxes, case.shape, case.spacing,
            case.lengths,
        )


# --------------------------------------------------------------------------- 3. 长程 G 空间

def test_calc_vloc_long_g_matches_direct_fft(case):
    """长程势球内 ``V(G)`` vs 实空间采样 → 直接 FFT（双原子，含结构因子相位），容差 1e-10。"""
    spline = CubicSpline1D(case.mesh, case.vloc_long, boundary="not_a_knot")
    real_space = sum(
        spline.evaluate(
            _grid_distances(case.shape, case.spacing, case.lengths, position)
        )
        for position in TWO_ATOM_POSITIONS
    )
    direct_g = fft_grid_to_g(real_space, case.shape)[case.sphere]
    computed = calc_vloc_long_g(
        case.vloc_long, case.mesh, case.g_magnitude[case.sphere], TWO_ATOM_POSITIONS,
        TWO_ATOM_SPECIES, case.volume, case.g_cart[case.sphere],
    )
    assert computed.shape == direct_g.shape and computed.dtype == np.complex128
    assert np.max(np.abs(direct_g)) > 1e-4  # 非平凡（anti-vacuous）
    np.testing.assert_allclose(computed, direct_g, rtol=0.0, atol=1e-10)


def test_calc_vloc_long_g_sphere_slice_matches_full_grid_call(case):
    """``(ng,)`` 球内调用与 ``(npt,)`` 全网格调用的球内切片逐值一致（1e-13）。"""
    np.testing.assert_allclose(
        case.long_g_sphere, case.long_g_full[case.sphere], rtol=0.0, atol=1e-13
    )


def test_calc_vloc_long_g_scales_with_volume_and_g0(case):
    """``Ω`` 翻倍势减半（``4π/Ω`` 因子）；``G = 0`` 处 ``S(0) = natom`` 为实数。"""
    doubled = calc_vloc_long_g(
        case.vloc_long, case.mesh, case.g_magnitude[case.sphere], POSITIONS, SPECIES,
        2.0 * case.volume, case.g_cart[case.sphere],
    )
    np.testing.assert_allclose(doubled, 0.5 * case.long_g_sphere, rtol=0.0, atol=1e-14)
    zero_index = int(np.flatnonzero(case.g_magnitude[case.sphere] == 0.0)[0])
    assert abs(float(np.imag(case.long_g_sphere[zero_index]))) < 1e-18
    with pytest.raises(ValueError):
        calc_vloc_long_g(
            case.vloc_long, case.mesh, case.g_magnitude, POSITIONS, SPECIES, 0.0,
            case.g_cart,
        )


def test_calc_vloc_long_g_rejects_bad_inputs(case):
    """形状不符 / 网格非法 / 物种表不合法都立即 ``ValueError``。"""
    magnitude = case.g_magnitude
    vectors = case.g_cart
    with pytest.raises(ValueError):
        calc_vloc_long_g(case.vloc_long[:-1], case.mesh, magnitude, POSITIONS, SPECIES,
                         case.volume, vectors)
    with pytest.raises(ValueError):
        calc_vloc_long_g(case.vloc_long, case.mesh[::-1], magnitude, POSITIONS, SPECIES,
                         case.volume, vectors)
    with pytest.raises(ValueError):
        calc_vloc_long_g(case.vloc_long, case.mesh, magnitude[:-1], POSITIONS, SPECIES,
                         case.volume, vectors)  # g_magnitude 与 g_cart 行数不符
    with pytest.raises(ValueError):
        calc_vloc_long_g(case.vloc_long, case.mesh, magnitude, POSITIONS, np.array([0, 1]),
                         case.volume, vectors)  # species_index 长度不符
    with pytest.raises(ValueError):
        calc_vloc_long_g(case.vloc_long, case.mesh, magnitude, POSITIONS, np.array([-1]),
                         case.volume, vectors)
    with pytest.raises(ValueError):
        calc_vloc_long_g(case.vloc_long, case.mesh, -magnitude, POSITIONS, SPECIES,
                         case.volume, vectors)
    with pytest.raises(ValueError):
        calc_vloc_long_g(case.vloc_long, case.mesh, magnitude, POSITIONS[:, :2], SPECIES,
                         case.volume, vectors)


# --------------------------------------------------------------------------- 4. Hψ 与 SCF

def test_hpsi_vloc_range_separated_matches_original(case):
    """范围分离 Hψ vs 原始路径（``calc_vloc`` + ``hpsi_potential``）逐值一致（卡面容差 1e-8）。"""
    reference = hpsi_potential(
        case.wavefunctions, case.vloc_g_reference, case.sphere, case.shape
    )
    computed = hpsi_vloc_range_separated(
        case.wavefunctions, case.short_op, case.long_g_full, case.boxes, case.session
    )
    assert computed.shape == case.wavefunctions.shape
    assert np.max(np.abs(reference)) > 1e-4  # 非平凡
    np.testing.assert_allclose(computed, reference, rtol=0.0, atol=1e-8)
    assert np.max(np.abs(computed - reference)) < 1e-9  # 实测 ~1.1e-11（留足余量）


def test_hpsi_vloc_range_separated_forces_short_and_long_parts(case):
    """两项都真实参与：``total = short_only + long_only``；短程/长程缺一都可见差异。"""
    total = hpsi_vloc_range_separated(
        case.wavefunctions, case.short_op, case.long_g_full, case.boxes, case.session
    )
    long_only = hpsi_vloc_range_separated(
        case.wavefunctions,
        OperatorDescription(
            l_channels=[0],
            box_values={0: tuple(np.zeros_like(block) for block in case.short_op.box_values[0])},
        ),
        case.long_g_full, case.boxes, case.session,
    )
    short_only = hpsi_vloc_range_separated(
        case.wavefunctions, case.short_op,
        np.zeros(case.long_g_full.size, dtype=np.complex128), case.boxes, case.session,
    )
    np.testing.assert_allclose(total, short_only + long_only, rtol=0.0, atol=1e-12)
    assert np.max(np.abs(short_only)) > 1e-6  # 短程项确实有非零贡献
    assert np.max(np.abs(long_only)) > 1e-6  # 长程项确实有非零贡献
    assert np.max(np.abs(total - long_only)) > 1e-6


def test_hpsi_vloc_range_separated_single_band_and_sphere_branch(case):
    """一维单带 squeeze；``(ng,)`` 球内长程势分支 = 手工 scatter 后的 ``hpsi_potential``。"""
    batched = hpsi_vloc_range_separated(
        case.wavefunctions, case.short_op, case.long_g_sphere, case.boxes, case.session
    )
    single = hpsi_vloc_range_separated(
        case.wavefunctions[0], case.short_op, case.long_g_sphere, case.boxes, case.session
    )
    assert single.shape == case.wavefunctions.shape[1:]
    np.testing.assert_allclose(single, batched[0], rtol=0.0, atol=1e-14)

    short_field = atom_box_apply(
        case.short_op, case.boxes, case.wavefunctions, case.session
    )["local_field"]
    short_g = fft_grid_to_g(short_field, case.shape)[:, case.sphere]
    scattered = np.zeros(int(np.prod(case.shape)), dtype=np.complex128)
    scattered[case.sphere] = case.long_g_sphere
    manual = short_g + hpsi_potential(case.wavefunctions, scattered, case.sphere, case.shape)
    np.testing.assert_allclose(batched, manual, rtol=0.0, atol=1e-12)


def test_hpsi_vloc_range_separated_rejects_bad_inputs(case):
    """算子通道非 ``[0]`` / 长程长度不符 / 波函数球内分量数不符立即 ``ValueError``。"""
    with pytest.raises(ValueError):
        hpsi_vloc_range_separated(
            case.wavefunctions, OperatorDescription([1], {1: case.short_op.box_values[0]}),
            case.long_g_full, case.boxes, case.session,
        )
    with pytest.raises(ValueError):
        hpsi_vloc_range_separated(
            case.wavefunctions, case.short_op, case.long_g_full[:-1], case.boxes, case.session
        )
    with pytest.raises(ValueError):
        hpsi_vloc_range_separated(
            case.wavefunctions[:, :-1], case.short_op, case.long_g_full, case.boxes,
            case.session,
        )


def _run_scf_loop(case, vloc_term, vloc_g):
    """Γ-only 定点 SCF（闭壳层 2 电子，1 占据带）：只换 vloc 项，其余原语全共享。"""
    pw = case.pw
    shape, npt = case.shape, int(np.prod(case.shape))
    sphere, volume = case.sphere, case.volume
    kinetic = pw["kinetic"][sphere]
    occupation = np.array([2.0, 0.0, 0.0])
    nband = occupation.size
    ewald = calc_ewald_energy(case.cell, POSITIONS, np.full(1, 2.0), 4.0 * CUTOFF)
    rho = np.full(npt, 2.0 / volume)
    history, guess = [], None
    for iteration in range(1, 300):
        rho_g = fft_grid_to_g(rho, shape)
        vh_g = calc_vhartree(rho_g, pw["g2"])
        exc, vxc = calc_exc_vxc_lda_pz(rho)
        background_g = vh_g + fft_grid_to_g(vxc, shape)

        def apply_h(coefficients):
            applied = np.asarray(hpsi_kinetic(coefficients, kinetic), dtype=np.complex128)
            applied += hpsi_potential(coefficients, background_g, sphere, shape)
            applied += vloc_term(coefficients)
            return applied

        if guess is None:
            order = np.argsort(kinetic, kind="stable")[:nband]
            guess = np.zeros((nband, pw["ng"]), dtype=np.complex128)
            guess[np.arange(nband), order] = 1.0
        evals, psi, _hpsi, _niter, converged = davidson(
            apply_h, guess, nband, kinetic, max_subspace=pw["ng"]
        )
        assert np.all(converged)
        guess = psi
        full = np.zeros((nband, npt), dtype=np.complex128)
        full[:, sphere] = psi
        rho_new = calc_rho_from_wfc(full, occupation, volume, shape)
        energy = (
            float(occupation @ (np.abs(psi) ** 2 @ kinetic))
            + float(volume * np.real(np.vdot(rho_g, vloc_g)))
            + float(0.5 * volume * np.real(np.vdot(rho_g, vh_g)))
            + float(volume / npt * np.sum(rho * exc))
            + ewald
        )
        difference = rho_new - rho
        drho = float(np.sqrt(volume / npt * np.sum(difference**2)) / 2.0)
        mixed = mix_rho(rho_new, rho, history, method="pulay", alpha=0.4)
        history = (history + [(rho_new, difference)])[-8:]
        rho = np.real(mixed)
        if drho < 1e-10:
            break
    return {"energy": energy, "evals": evals, "drho": drho, "iterations": iteration}


def _short_potential_grid(case):
    """短程势的实空间网格值（盒格点累加、盒外 0；能量项与长程 ``V(G)`` 同口径）。"""
    grid = np.zeros(int(np.prod(case.shape)), dtype=np.float64)
    for box, block in zip(case.boxes, case.short_op.box_values[0], strict=True):
        grid[box.grid_indices] += block
    return grid


def test_scf_energy_matches_original_path(case):
    """端到端 SCF：范围分离 vloc 路径与原始路径的能量/本征值一致（卡面容差 1e-8）。"""
    original = _run_scf_loop(
        case,
        lambda psi: hpsi_potential(psi, case.vloc_g_reference, case.sphere, case.shape),
        case.vloc_g_reference,
    )
    vloc_g_range = fft_grid_to_g(_short_potential_grid(case), case.shape) + case.long_g_full
    separated = _run_scf_loop(
        case,
        lambda psi: hpsi_vloc_range_separated(
            psi, case.short_op, case.long_g_full, case.boxes, case.session
        ),
        vloc_g_range,
    )
    assert original["drho"] < 1e-10 and separated["drho"] < 1e-10
    assert abs(separated["energy"] - original["energy"]) < 1e-8
    assert np.max(np.abs(separated["evals"] - original["evals"])) < 1e-8
    # 两条路径走同一 SCF 步数（差异只在 vloc 的离散表示，不改变收敛轨迹）
    assert abs(separated["iterations"] - original["iterations"]) <= 1
    np.testing.assert_allclose(
        separated["evals"], original["evals"], rtol=0.0, atol=1e-8
    )
