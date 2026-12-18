"""原子小盒核心（ADR-0058 D1 Layer 1-3，wave-18/A2）验收：mask 构造 / 小盒几何 / 计算核心。

四块覆盖（全部数值对照，不只看形状）：

1. **Wang mask**（文献锚点 PRB 64, 201107(R), 2001）：η = 7.5/10/15/20 的 q 空间抑制量级
   （论文正文给的量级：η=7.5 约 1e-3、η=20 约 1e-8；本文 ∫m d³r = 1 归一化下实测见断言）、
   ``m(r > rc) = 0`` 严格成立、3D 归一化 ``∫m d³r = 1``（独立加密求积判 1e-6）、正/单调。
2. **小盒几何**：单原子盒格点数 vs 球体积 ``(4/3)π rc³/ΔV``（10%）；边界原子的周期镜像与
   去重，对「最小镜像约定」的暴力枚举逐点一致（独立算法）；ΔV 权重；非法入参。
3. **计算核心**：l=0 路径逐点对全局实空间路径（1e-10）；l>0 路径逐值对倒空间
   ``calc_pwproj``（1e-10）；dispatcher 分支；mask 开关；一维入参 squeeze；非法入参。
4. **真 Session 集成**（Si UPF + 立方胞）：``map_wave(0).g_index_glb`` 与
   ``enumerate_planewaves`` 的 ``sphere_index`` 同口径；``calc_beta_values`` 读 pwproj 驻留表
   + 三次样条（对 scipy ``CubicSpline`` 独立对照，1e-12）。

**合成投影子与容差口径**（实测边界，后人改用例前先读这三条）：l>0 的 1e-10 判据要求投影子的
实空间/倒空间表示都被网格充分解析，否则差的是混叠/截断误差而不是 bug：

- **原点正则**：必须 ``β(r) ∝ r^l``（真实 UPF 表如此），否则 ``β·Y_lm`` 在原点带折点、倒空间
  衰减慢。实测 ``β(r) ∝ r²`` 配 ``l = 1`` ⇒ 偏差 5e-6。
- **q 空间足够宽（不混叠）**：``β ∝ r·e^{-4r²}``（比 e^{-2r²} 窄一半）⇒ 偏差 2.8e-7；
  ``β ∝ r·e^{-2r²}`` ⇒ 2.3e-12。
- **实空间足够短（rc 截断得住）**：``β ∝ r·e^{-r²}`` 在 rc=4 处仍有 1e-7 尾巴 ⇒ 4.2e-7。

故本文件统一用同宽高斯 ``β(r) = e^{-2r²}·r^l``（rc=4 处 1e-14）、径向表 dr=0.002、网格 29³：
l=1/l=2 实测最大偏差 2.3e-11（l=2 的 m=±2 列最大，其余列 ~1e-12）；两个 ζ 通道同为 l=1 时
2.5e-11。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.math.spline import CubicSpline1D  # noqa: E402
from adm.scf.atom_box import (  # noqa: E402
    AtomBox,
    OperatorDescription,
    atom_box_apply,
    build_atom_boxes,
    build_mask,
    calc_beta_values,
    calc_box_radii,
    calc_mask_values,
)
from adm.scf.planewave import enumerate_planewaves, fft_g_to_grid  # noqa: E402
from adm.scf.pwproj import calc_pwproj  # noqa: E402
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic  # noqa: E402

TOL = 1e-10
LENGTH = 10.0
CUTOFF = 8.0
RC = 4.0
TAU = np.array([1.3, 2.7, 3.1])
DR = 0.002
RMAX = 5.0

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"


# --------------------------------------------------------------------------- 公用夹具


def _planewaves(length=LENGTH, cutoff=CUTOFF):
    return enumerate_planewaves(np.diag([length, length, length]), cutoff)


def _geometry(pw, length=LENGTH):
    """(mesh_shape, mesh_spacing, cell_lengths) 三元组（正交胞 + 网格覆盖整胞）。"""
    shape = tuple(int(v) for v in pw["grid_shape"])
    lengths = (length, length, length)
    spacing = tuple(length / float(count) for count in shape)
    return shape, spacing, lengths


def _radial_nodes(dr=DR, rmax=RMAX):
    return np.arange(1, int(rmax / dr) + 1) * dr


def _beta_table(angular, nodes):
    """r·β(r)（r× 约定，与 UPF `PP_BETA` 同口径）：β(r) = e^{-2r²}·r^l。"""
    return nodes * (np.exp(-2.0 * nodes**2) * nodes**angular)


def _wavefunctions(pw, nbands=3, seed=0):
    generator = np.random.default_rng(seed)
    values = generator.normal(size=(nbands, pw["ng"])) + 1j * generator.normal(
        size=(nbands, pw["ng"])
    )
    return values / np.linalg.norm(values, axis=1, keepdims=True)


class _StubSession:
    """最小 session 替身：只提供核心实际读取的面（网格形状 + Γ 球行序 + pwproj 径向表）。"""

    def __init__(self, lengths, shape, rows, tables):
        self._lengths = np.asarray(lengths, dtype=np.float64)
        self.ngrid_x, self.ngrid_y, self.ngrid_z = (int(value) for value in shape)
        self._rows = np.asarray(rows, dtype=np.int64)
        self._tables = tables

    def lattice(self):
        return np.diag(self._lengths).reshape(-1)

    def map_wave(self, ik):
        assert int(ik) == 0, "阶段 A 只支持 Γ 点"
        return SimpleNamespace(g_index_glb=self._rows)

    def pwproj_grid_radius(self, kappa=0):
        return self._tables[int(kappa)][0]

    def pwproj_angular_momenta(self, kappa=0):
        return np.asarray(self._tables[int(kappa)][1], dtype=np.int32)

    def pwproj_radial(self, kappa=0):
        return np.asarray(self._tables[int(kappa)][2], dtype=np.float64)


def _tables_from_species(species_tables):
    """``{kappa: [(l, table), ...]}`` → 替身 session 的径向表面（表已按 r·β 约定）。"""
    nodes = _radial_nodes()
    tables = {}
    for kappa, channels in species_tables.items():
        momenta = [int(angular) for angular, _table in channels]
        flat = np.concatenate([table for _angular, table in channels])
        tables[int(kappa)] = (nodes, momenta, flat)
    return tables


def _single_atom_case():
    """单原子合成体系：29³ 网格、原子 (1.3, 2.7, 3.1)（跨三个边界 ⇒ 8 个周期镜像）。"""
    pw = _planewaves()
    shape, spacing, lengths = _geometry(pw)
    positions = TAU[np.newaxis, :]
    boxes = build_atom_boxes(positions, np.array([RC]), np.array([0]), shape, spacing, lengths)
    tables = _tables_from_species(
        {0: [(0, _beta_table(0, _radial_nodes())), (1, _beta_table(1, _radial_nodes())),
             (2, _beta_table(2, _radial_nodes()))]}
    )
    session = _StubSession(lengths, shape, pw["sphere_index"], tables)
    return pw, boxes, session, shape, spacing, lengths


# --------------------------------------------------------------------------- 1. Wang mask


@pytest.mark.parametrize(("eta", "literature"), [(7.5, 1e-3), (20.0, 1e-8)])
def test_mask_reciprocal_suppression_matches_literature(eta, literature):
    """``|m_n(q' > η)|`` 与文献正文量级对照（η=7.5 ~1e-3 → η=20 ~1e-8，因子 10 内一致）。

    本实现归一化约定 ``∫m d³r = 1``（rc=3 ⇒ ``m_n(q'→0) = 0.59``）；实测峰值 5.6e-3（η=7.5）
    与 3.0e-8（η=20），相对 ``m_n(0)`` 为 9.5e-3 与 5.0e-8。η=10/15 的单调下降见下一用例。
    """
    rc, count = 3.0, 200
    mesh = rc * np.arange(1, count + 1) / count
    mask = build_mask(eta, rc, mesh)
    scaled = mesh / rc
    queries = np.linspace(eta * 1.001, eta * 4.0, 401)
    transform = (mask * scaled**2) @ np.sinc(np.outer(queries, scaled) / np.pi).T
    assert 0.1 * literature < float(np.max(np.abs(transform))) < 10.0 * literature
    assert float((mask * scaled**2).sum()) > 0.3  # m_n(q'→0) 量级锚点（0.59）


def test_mask_q_space_suppression_improves_with_eta():
    """η 增大 ⇒ 抑制单调变好（文献 Fig. 1b 的趋势）。"""
    rc, count = 3.0, 200
    mesh = rc * np.arange(1, count + 1) / count
    scaled = mesh / rc
    queries = np.linspace(20.0, 60.0, 401)  # 所有 η 共用的「高频段」（均 ≥ η）
    peaks = []
    for eta in (7.5, 10.0, 15.0, 20.0):
        mask = build_mask(eta, rc, mesh)
        transform = (mask * scaled**2) @ np.sinc(np.outer(queries, scaled) / np.pi).T
        peaks.append(float(np.max(np.abs(transform))))
    assert all(later < earlier for earlier, later in zip(peaks, peaks[1:])), peaks
    assert peaks[-1] < 1e-7


def test_mask_vanishes_beyond_rc_strictly():
    """``r > rc`` 的点**严格**为 0（Wang 的核心要求：格点进出截断球时作用从零连续起步）。"""
    rc, count = 3.0, 200
    mesh = np.concatenate([rc * np.arange(1, count + 1) / count, [3.0001, 4.0, 9.0]])
    mask = build_mask(15.0, rc, mesh)
    assert np.all(mask[mesh > rc] == 0.0)
    assert np.all(mask[mesh <= rc] > 0.0)


def test_mask_three_dimensional_normalization_is_one():
    """``∫ m(r) d³r = 1``（容差 1e-6）：用 20× 加密的独立求积（与 build_mask 内 16× 不同）。"""
    rc, count = 3.0, 200
    mesh = rc * np.arange(1, count + 1) / count
    mask = build_mask(15.0, rc, mesh)
    spline = CubicSpline1D(mesh, mask, boundary="not_a_knot")
    dense = np.linspace(0.0, rc, 40001)
    integral = np.trapezoid(4.0 * np.pi * spline.evaluate(dense) * dense**2, dense)
    assert abs(integral - 1.0) < 1e-6


def test_mask_is_positive_and_monotone_decreasing():
    """mask 形状：正的、单调不增、峰值在原点附近（文献 Fig. 1a 的形态特征）。"""
    rc, count = 3.0, 200
    mesh = rc * np.arange(1, count + 1) / count
    mask = build_mask(15.0, rc, mesh)
    assert np.all(mask > 0.0)
    assert np.all(np.diff(mask) <= 0.0)
    assert int(np.argmax(mask)) == 0
    assert mask[-1] < 1e-4 * mask[0]  # r→rc 处衰减 4 个量级以上


def test_mask_depends_on_rc_only_through_scale():
    """``m(r; rc) = m(r/rc; 1)/rc³``：形状只与 η 有关（文献 Eq. 5 的无量纲化）。

    容差 1e-6 而非 1e-12：``x_i = r_i/rc`` 的浮点舍入差 ~1e-16 经本征问题
    （λ_min/λ_次小 ≈ 8e-8/1.5e-4）放大到 ~8e-8 相对（实测最大绝对差 1.8e-8）。
    """
    count = 200
    mesh = np.arange(1, count + 1) / count
    unit = build_mask(15.0, 1.0, mesh)
    other = build_mask(15.0, 2.5, 2.5 * mesh)
    np.testing.assert_allclose(other * 2.5**3, unit, rtol=0, atol=1e-6)


def test_mask_rejects_invalid_inputs():
    """非法 mesh/rc/eta 立即报 ValueError（不静默产出垃圾）。"""
    mesh = np.linspace(0.1, 3.0, 30)
    with pytest.raises(ValueError):
        build_mask(15.0, 3.0, np.array([0.0, 1.0, 2.0, 3.0]))  # r=0 非法
    with pytest.raises(ValueError):
        build_mask(15.0, 3.0, mesh[::-1])  # 非递增
    with pytest.raises(ValueError):
        build_mask(15.0, 3.0, np.linspace(3.1, 4.0, 60))  # 全在 rc 之外
    with pytest.raises(ValueError):
        build_mask(0.0, 3.0, mesh)  # eta 非正
    with pytest.raises(ValueError):
        build_mask(15.0, -1.0, mesh)  # rc 非正
    with pytest.raises(ValueError):
        build_mask(15.0, 3.0, np.linspace(0.1, 3.0, 3))  # 节点 < 4


# --------------------------------------------------------------------------- 2. 小盒几何


def test_box_grid_point_count_matches_sphere_volume():
    """盒格点数 ≈ ``(4/3)π rc³/ΔV``（10%）：rc=4、ΔV=dx·dy·dz。"""
    pw = _planewaves()
    shape, spacing, lengths = _geometry(pw)
    boxes = build_atom_boxes(
        TAU[np.newaxis, :], np.array([RC]), np.array([0]), shape, spacing, lengths
    )
    box = boxes[0]
    expected = 4.0 / 3.0 * np.pi * RC**3 / float(np.prod(spacing))
    assert abs(box.grid_indices.size - expected) / expected < 0.10
    assert np.all(box.quadrature_weights == float(np.prod(spacing)))
    assert np.array_equal(box.grid_indices, np.unique(box.grid_indices))  # 升序去重


def test_box_matches_minimum_image_bruteforce():
    """盒格点集合逐点对「最小镜像约定」暴力枚举（独立算法：不做镜像枚举）。"""
    pw = _planewaves()
    shape, spacing, lengths = _geometry(pw)
    boxes = build_atom_boxes(
        TAU[np.newaxis, :], np.array([RC]), np.array([0]), shape, spacing, lengths
    )
    box = boxes[0]
    nx, ny, nz = shape
    index_x, index_y, index_z = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
    )
    coords = np.stack(
        [index_x.ravel() * spacing[0], index_y.ravel() * spacing[1], index_z.ravel() * spacing[2]],
        axis=1,
    )
    delta = coords - TAU
    delta -= np.asarray(lengths) * np.round(delta / np.asarray(lengths))
    distances = np.linalg.norm(delta, axis=1)
    assert np.array_equal(box.grid_indices, np.flatnonzero(distances < RC))
    # 盒半径表与同一暴力距离逐点一致
    np.testing.assert_allclose(
        calc_box_radii(box, shape, spacing, lengths), distances[box.grid_indices], rtol=0,
        atol=1e-13,
    )


def test_box_periodic_images_are_minimal_and_deduplicated():
    """跨边界的原子：镜像偏移集合与「球∩胞非空」一致；同一格点不被多个镜像重复计数。"""
    pw = _planewaves()
    shape, spacing, lengths = _geometry(pw)
    center = np.array([0.05, 9.95, 5.0])  # 贴 x/y 边界（rc=4 ⇒ 需要 ±1 的镜像）
    box = build_atom_boxes(center[np.newaxis, :], np.array([RC]), np.array([0]), shape, spacing,
                           lengths)[0]
    images = {tuple(int(v) for v in shift) for shift in box.periodic_images}
    # 贴 x=0 侧：跨界部分由 +L 的镜像补；贴 y=L 侧：跨界部分由 −L 的镜像补（偏移符号随胞向）
    assert {(1, 0, 0), (0, -1, 0)} <= images
    assert len(box.grid_indices) == np.unique(box.grid_indices).size
    expected = 4.0 / 3.0 * np.pi * RC**3 / float(np.prod(spacing))
    assert abs(box.grid_indices.size - expected) / expected < 0.10
    # 原子正好落在格点上 ⇒ 半径表含 0
    on_site = np.array([4.0 * spacing[0], 0.0, 0.0])
    box_on_site = build_atom_boxes(on_site[np.newaxis, :], np.array([RC]), np.array([0]), shape,
                                   spacing, lengths)[0]
    assert float(np.min(calc_box_radii(box_on_site, shape, spacing, lengths))) == 0.0


def test_box_two_atoms_share_geometry_and_overlap():
    """两原子盒各自独立计数（重叠区的格点在两个盒里各出现一次，累加由核心负责）。"""
    pw = _planewaves()
    shape, spacing, lengths = _geometry(pw)
    positions = np.array([[1.3, 2.7, 3.1], [8.0, 2.0, 5.0]])
    boxes = build_atom_boxes(positions, np.array([RC, 3.0]), np.array([0, 1]), shape, spacing,
                             lengths)
    assert [box.atom_index for box in boxes] == [0, 1]
    assert boxes[0].rc == RC and boxes[1].rc == 3.0
    assert np.intersect1d(boxes[0].grid_indices, boxes[1].grid_indices).size > 0  # 确实重叠


def test_build_atom_boxes_rejects_inconsistent_geometry():
    """胞长与网格不自洽 / 物种号越界 / 非正 rc 均报 ValueError。"""
    pw = _planewaves()
    shape, spacing, _lengths = _geometry(pw)
    with pytest.raises(ValueError):
        build_atom_boxes(TAU[np.newaxis, :], np.array([RC]), np.array([0]), shape, spacing,
                         (10.0, 10.0, 11.0))  # 胞长 ≠ 网格覆盖长度
    with pytest.raises(ValueError):
        build_atom_boxes(TAU[np.newaxis, :], np.array([RC]), np.array([1]), shape, spacing,
                         (LENGTH,) * 3)  # 物种号越界
    with pytest.raises(ValueError):
        build_atom_boxes(TAU[np.newaxis, :], np.array([0.0]), np.array([0]), shape, spacing,
                         (LENGTH,) * 3)  # rc 非正
    with pytest.raises(ValueError):
        build_atom_boxes(TAU[np.newaxis, :], np.array([RC]), np.array([0]), shape, spacing,
                         (LENGTH,) * 2)  # cell_lengths 长度不对


def test_mask_values_are_sampled_at_box_grid_points():
    """``calc_mask_values`` = mask 径向表在盒格点的样条采样（零点/越界/长度校验）。"""
    pw = _planewaves()
    shape, spacing, lengths = _geometry(pw)
    boxes = build_atom_boxes(TAU[np.newaxis, :], np.array([RC]), np.array([0]), shape, spacing,
                             lengths)
    count = 200
    mesh = RC * np.arange(1, count + 1) / count
    mask = build_mask(15.0, RC, mesh)
    sampled = calc_mask_values(mask, mesh, boxes, shape, spacing, lengths)
    assert len(sampled) == 1 and sampled[0].size == boxes[0].grid_indices.size
    radii = calc_box_radii(boxes[0], shape, spacing, lengths)
    reference = CubicSpline(mesh, mask, bc_type="not-a-knot")(radii)
    np.testing.assert_allclose(sampled[0], reference, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        calc_mask_values(mask, mesh[::2], boxes, shape, spacing, lengths)  # 长度不符


# --------------------------------------------------------------------------- 3. 计算核心


def test_local_multiply_matches_global_real_space():
    """l=0 路径 vs 全局实空间路径（逐点 1e-10）：两盒、含重叠累加，盒外严格为 0。"""
    pw = _planewaves()
    shape, spacing, lengths = _geometry(pw)
    positions = np.array([[1.3, 2.7, 3.1], [8.0, 2.0, 5.0]])
    boxes = build_atom_boxes(positions, np.array([RC]), np.array([0, 0]), shape, spacing, lengths)
    session = _StubSession(lengths, shape, pw["sphere_index"], {})
    wfn = _wavefunctions(pw)
    npt = pw["npt"]
    full = np.zeros((wfn.shape[0], npt), dtype=np.complex128)
    full[:, pw["sphere_index"]] = wfn
    field = fft_g_to_grid(full, shape)  # 全局实空间路径：u(r) 整张网格
    index_x, index_y, index_z = np.meshgrid(
        np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij"
    )
    vsr = (np.cos(0.31 * index_x.ravel()) + 0.2 * np.sin(0.17 * index_y.ravel())).astype(np.float64)
    description = OperatorDescription(
        l_channels=[0], box_values={0: tuple(vsr[box.grid_indices] for box in boxes)}
    )
    result = atom_box_apply(description, boxes, wfn, session)["local_field"]
    expected = np.zeros_like(field)
    for box in boxes:
        expected[:, box.grid_indices] += vsr[box.grid_indices] * field[:, box.grid_indices]
    np.testing.assert_allclose(result, expected, rtol=0, atol=TOL)
    outside = np.ones(npt, dtype=bool)
    for box in boxes:
        outside[box.grid_indices] = False
    assert np.all(result[:, outside] == 0.0)  # 盒外不改写全局场


def test_local_multiply_applies_mask_sample():
    """``apply_mask=True`` 逐点乘 mask 采样；mask 已折进 box_values 时不再开开关（等价）。"""
    pw = _planewaves()
    shape, spacing, lengths = _geometry(pw)
    boxes = build_atom_boxes(TAU[np.newaxis, :], np.array([RC]), np.array([0]), shape, spacing,
                             lengths)
    session = _StubSession(lengths, shape, pw["sphere_index"], {})
    wfn = _wavefunctions(pw)
    mesh = RC * np.arange(1, 201) / 200
    mask = build_mask(15.0, RC, mesh)
    sampled = calc_mask_values(mask, mesh, boxes, shape, spacing, lengths)
    values = np.ones(boxes[0].grid_indices.size)
    masked = atom_box_apply(
        OperatorDescription([0], {0: (values,)}, apply_mask=True, mask=sampled),
        boxes, wfn, session,
    )["local_field"]
    folded = atom_box_apply(
        OperatorDescription([0], {0: (values * sampled[0],)}), boxes, wfn, session
    )["local_field"]
    np.testing.assert_allclose(masked, folded, rtol=0, atol=1e-13)
    assert not np.allclose(masked, atom_box_apply(
        OperatorDescription([0], {0: (values,)}), boxes, wfn, session)["local_field"])


def test_project_channels_matches_reciprocal_pwproj():
    """l>0 路径 vs 倒空间 ``calc_pwproj``（逐值 1e-10）：l=1（3 列）+ l=2（5 列）。"""
    pw, boxes, session, shape, spacing, lengths = _single_atom_case()
    wfn = _wavefunctions(pw)
    nodes = _radial_nodes()
    description = OperatorDescription(
        l_channels=[1, 2],
        box_values=calc_beta_values(session, boxes, np.array([0]), [1, 2]),
    )
    projections = atom_box_apply(description, boxes, wfn, session)["projections"]
    channels = [
        {"radial": _beta_table(angular, nodes), "angular_momentum": angular, "zeta_index": 0}
        for angular in (0, 1, 2)
    ]
    reference = wfn @ calc_pwproj(
        channels, TAU[np.newaxis, :], pw["g_cart"][pw["sphere_index"]], nodes,
        np.full(nodes.size, DR),
    ).conj()
    # calc_pwproj 列序 ((l,ζ) 升序 → m 升序 → atom 升序)：l=0 占 1 列 ⇒ l=1 是 1:4、l=2 是 4:9
    assert projections[1].shape == (wfn.shape[0], 3)
    assert projections[2].shape == (wfn.shape[0], 5)
    np.testing.assert_allclose(projections[1], reference[:, 1:4], rtol=0, atol=TOL)
    np.testing.assert_allclose(projections[2], reference[:, 4:9], rtol=0, atol=TOL)


def test_project_channels_multi_atom_column_order():
    """两物种（ζ 数不同 ⇒ 逐盒列数不齐）：逐盒对倒空间路径 + 拼接序 = box 升序。"""
    pw = _planewaves()
    shape, spacing, lengths = _geometry(pw)
    positions = np.array([[1.3, 2.7, 3.1], [8.0, 2.0, 5.0]])
    boxes = build_atom_boxes(positions, np.array([RC, RC]), np.array([0, 1]), shape, spacing,
                             lengths)
    nodes = _radial_nodes()
    tables = _tables_from_species({
        0: [(1, _beta_table(1, nodes))],
        # 第二 ζ 通道与第一同名 l 但函数不同，且仍是「β(r) ∝ r^l（原点正则）+ 同一高斯宽度」：
        # β(r) = r(1+0.5r²)e^{-2r²}。反例见模块 docstring（变窄 ⇒ 混叠、变宽 ⇒ rc 截断）。
        1: [(1, _beta_table(1, nodes)),
            (1, _beta_table(1, nodes) * (1.0 + 0.5 * nodes**2))],
    })
    session = _StubSession(lengths, shape, pw["sphere_index"], tables)
    wfn = _wavefunctions(pw)
    description = OperatorDescription(
        l_channels=[1], box_values=calc_beta_values(session, boxes, np.array([0, 1]), [1])
    )
    projections = atom_box_apply(description, boxes, wfn, session)["projections"][1]
    assert projections.shape == (wfn.shape[0], 3 + 6)  # 盒 0：1 通道·3 列；盒 1：2 通道·3 列
    gk = pw["g_cart"][pw["sphere_index"]]
    for box, angular_table, begin in ((boxes[0], nodes, 0), (boxes[1], nodes, 3)):
        species = int(np.array([0, 1])[box.atom_index])
        own = tables[species][2].reshape(-1, nodes.size)
        channels = [
            {"radial": own[index], "angular_momentum": 1, "zeta_index": index}
            for index in range(own.shape[0])
        ]
        reference = wfn @ calc_pwproj(
            channels, positions[box.atom_index][np.newaxis, :], gk, nodes, np.full(nodes.size, DR)
        ).conj()
        width = reference.shape[1]
        np.testing.assert_allclose(
            projections[:, begin : begin + width], reference, rtol=0, atol=TOL
        )


def test_dispatcher_routes_and_merges_channels():
    """dispatcher 分支：``[0]`` → local_field；全 l>0 → projections；混合 → 两者合并。"""
    pw, boxes, session, _shape, _spacing, _lengths = _single_atom_case()
    wfn = _wavefunctions(pw)
    size = boxes[0].grid_indices.size
    values = calc_beta_values(session, boxes, np.array([0]), [0, 1])
    local = atom_box_apply(
        OperatorDescription([0], {0: values[0]}), boxes, wfn, session
    )
    assert set(local) == {"local_field"}
    projected = atom_box_apply(
        OperatorDescription([1], {1: values[1]}), boxes, wfn, session
    )
    assert set(projected) == {"projections"} and set(projected["projections"]) == {1}
    mixed = atom_box_apply(
        OperatorDescription([0, 1], {0: values[0], 1: values[1]}), boxes, wfn, session
    )
    assert set(mixed) == {"local_field", "projections"}
    np.testing.assert_allclose(mixed["local_field"], local["local_field"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        mixed["projections"][1], projected["projections"][1], rtol=0, atol=1e-13
    )
    assert size > 0
    with pytest.raises(ValueError):
        atom_box_apply(OperatorDescription([], {}), boxes, wfn, session)


def test_single_band_input_is_squeezed():
    """一维 ``wfn_g`` 入参 → 输出少一维（与 ``hpsi_potential`` 同口径）。"""
    pw, boxes, session, _shape, _spacing, _lengths = _single_atom_case()
    wfn = _wavefunctions(pw, nbands=1)[0]
    values = calc_beta_values(session, boxes, np.array([0]), [0, 1])
    local = atom_box_apply(OperatorDescription([0], {0: values[0]}), boxes, wfn, session)
    assert local["local_field"].shape == (pw["npt"],)
    projected = atom_box_apply(
        OperatorDescription([1], {1: values[1]}), boxes, wfn, session
    )["projections"][1]
    assert projected.shape == (3,)


def test_rejects_bad_operator_description():
    """缺通道 / 形状不符 / 球内分量数不符 / apply_mask 缺 mask 都报 ValueError。"""
    pw, boxes, session, _shape, _spacing, _lengths = _single_atom_case()
    wfn = _wavefunctions(pw)
    size = boxes[0].grid_indices.size
    with pytest.raises(ValueError):
        atom_box_apply(OperatorDescription([1], {0: (np.ones(size),)}), boxes, wfn, session)
    with pytest.raises(ValueError):
        atom_box_apply(OperatorDescription([0], {0: (np.ones(size - 1),)}), boxes, wfn, session)
    with pytest.raises(ValueError):
        atom_box_apply(
            OperatorDescription([0], {0: (np.ones((2, size)),)}), boxes, wfn, session
        )  # 局域乘路径要求 1 列
    with pytest.raises(ValueError):
        atom_box_apply(
            OperatorDescription([0], {0: (np.ones(size),)}, apply_mask=True), boxes, wfn, session
        )
    with pytest.raises(ValueError):
        atom_box_apply(OperatorDescription([0], {0: (np.ones(size),)}), boxes, wfn[:, :-1], session)


# --------------------------------------------------------------------------- 4. 真 Session 集成


@pytest.fixture(scope="module")
def si_session():
    """立方胞单 Si 原子（正交胞）+ pwproj 驻留表（A 路线原样 UPF 表）。"""
    from adm.io import read_upf
    from adm.session import Session, init_pwproj_tables

    upf = read_upf(PP_PATH)
    session = Session()
    session.setup(np.ravel(np.eye(3) * 12.0), 4.0, np.zeros((1, 3)))
    session.allocate_eigensolve(4, 2)
    session.allocate_kb(np.array([0, 1], dtype=np.int32), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        1, [np.array([0, 1], dtype=np.int32)], [int(np.asarray(upf["mesh"]["r"]).size)],
        np.zeros(1, dtype=np.uint8), np.zeros(1, dtype=np.int32), 16.0,
    )
    session.push_positions(np.array([[6.0, 6.0, 6.0]]))
    init_pwproj_tables(session, [upf])
    try:
        yield session, upf
    finally:
        session.clean()


def test_session_layout_matches_enumerate_planewaves(si_session):
    """``map_wave(0).g_index_glb`` 与 ``sphere_index`` 同口径（盒下标复用哪个都行）。"""
    session, _upf = si_session
    basis = enumerate_planewaves(np.eye(3) * 12.0, 4.0)
    assert np.array_equal(
        np.asarray(session.map_wave(0).g_index_glb), basis["sphere_index"]
    )
    assert (session.ngrid_x, session.ngrid_y, session.ngrid_z) == basis["grid_shape"]


def test_beta_values_from_session_tables(si_session):
    """``calc_beta_values`` 用 session 的 pwproj 表 + 三次样条（对 scipy 独立对照 1e-12）。"""
    session, _upf = si_session
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    spacing = tuple(12.0 / float(count) for count in shape)
    lengths = (12.0, 12.0, 12.0)
    boxes = build_atom_boxes(
        np.array([[6.0, 6.0, 6.0]]), np.array([2.5]), np.array([0]), shape, spacing, lengths
    )
    values = calc_beta_values(session, boxes, np.array([0]), [0, 1])
    nodes = np.asarray(session.pwproj_grid_radius(0), dtype=np.float64)
    flat = np.asarray(session.pwproj_radial(0), dtype=np.float64).reshape(-1, nodes.size)
    momenta = np.asarray(session.pwproj_angular_momenta(0))
    radii = calc_box_radii(boxes[0], shape, spacing, lengths)
    for angular in (0, 1):
        block = values[angular][0]
        assert block.shape == ((2 * angular + 1), radii.size)
        for channel in np.flatnonzero(momenta == angular):
            beta = CubicSpline(nodes, flat[channel] / nodes, bc_type="not-a-knot")(radii)
            for magnetic in range(-angular, angular + 1):
                row = magnetic + angular
                reference = beta * calc_real_spherical_harmonic(
                    angular, magnetic, _unit_vectors(boxes[0], shape, spacing, lengths, radii)
                )
                np.testing.assert_allclose(block[row], reference, rtol=0, atol=1e-12)


def test_apply_end_to_end_on_session(si_session):
    """整链（真 session + 真几何）：盒子数/列数正确、输出有限、盒外场为 0。"""
    session, _upf = si_session
    basis = enumerate_planewaves(np.eye(3) * 12.0, 4.0)
    shape, spacing, lengths = _geometry(basis, length=12.0)
    boxes = build_atom_boxes(
        np.array([[6.0, 6.0, 6.0]]), np.array([2.5]), np.array([0]), shape, spacing, lengths
    )
    wfn = _wavefunctions(basis)
    values = calc_beta_values(session, boxes, np.array([0]), [0, 1])
    result = atom_box_apply(
        OperatorDescription([0, 1], values), boxes, wfn, session
    )
    assert result["local_field"].shape == (wfn.shape[0], basis["npt"])
    # 每盒 l=0 通道 1 列（β 的 s 通道）、l=1 通道 3 列（m=−1,0,1）
    assert result["projections"][1].shape == (wfn.shape[0], 3)
    assert np.all(np.isfinite(result["local_field"]))
    outside = np.ones(basis["npt"], dtype=bool)
    outside[boxes[0].grid_indices] = False
    assert np.all(result["local_field"][:, outside] == 0.0)
    expected_points = 4.0 / 3.0 * np.pi * 2.5**3 / float(np.prod(spacing))
    assert abs(boxes[0].grid_indices.size - expected_points) / expected_points < 0.10
    assert isinstance(boxes[0], AtomBox)


def _unit_vectors(box, shape, spacing, lengths, radii):
    """盒格点相对最近镜像原子的单位方向（集成测试的独立重算）。"""
    nx, ny, nz = shape
    indices = box.grid_indices
    coords = np.stack(
        [
            (indices // (ny * nz)) * spacing[0],
            ((indices // nz) % ny) * spacing[1],
            (indices % nz) * spacing[2],
        ],
        axis=1,
    )
    deltas = np.stack(
        [coords - (box.center + shift * np.asarray(lengths)) for shift in box.periodic_images]
    )
    distances = np.linalg.norm(deltas, axis=2)
    nearest = np.argmin(distances, axis=0)
    delta = deltas[nearest, np.arange(indices.size)]
    safe = np.where(radii > 0.0, radii, 1.0)
    return delta / safe[:, np.newaxis]
