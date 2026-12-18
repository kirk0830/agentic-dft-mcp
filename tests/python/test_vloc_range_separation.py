"""范围分离 vloc 集成与数值等价验证（wave-18/D2）验收。

四块覆盖（全部数值对照，不只看形状）：

1. **准备契约**（``calc_vloc_range_separated``）：返回 dict 恰含 ``'vloc_short_op'`` 与
   ``'vloc_long_g'``；短程算子是 D1 ``build_vloc_short_operator``（``l_channels = [0]``、
   ``apply_mask = False``）的**同一输出**（逐盒盒格点值与 scipy ``CubicSpline(not-a-knot)``
   一致，1e-12），长程 ``V_long(G)`` 是 D1 ``calc_vloc_long_g`` 的同一输出（(npt,) 全网格）；
   短程（盒格点实空间采样 → FFT）+ 长程（倒空间）在波函数球内还原原始 ``calc_vloc`` 的
   ``V_loc(G)``（1e-9；实测 ~1.0e-11，与 hpsi 对照同量级）。
2. **作用契约**（``hpsi_vloc_with_range_separation``）：与原始路径（``calc_vloc`` + 原始
   ``hpsi_potential``，**未修改**）逐值一致（卡面容差 1e-7；实测 ~1e-11）；一维单带 squeeze；
   dict 缺键/非 dict/坏波函数/坏通道立即报错。
3. **数值等价**（``test_vloc_range_separation_numerical_equivalence``）：单原子、Γ 点、立方胞
   10 Bohr、零尾巴合成势 ``v_loc(r) = −exp(−r²)``，``Ecut ∈ {10, 15, 20, 30} Ryd``（卡面单位，
   内部 Hartree = Ryd/2，RULES §5）；每个 Ecut 上向量差与 vloc 能量差都 < 1e-7（实测
   ~4e-12…1e-11），且差异**不随 Ecut 漂移**（max/min < 10）。**不声称 Ecut 降低**：两条路径
   共享同一 Ecut 基组截断误差（ψ 都被截断到同一球）。
4. **端到端 SCF**（单原子，Ecut = 20 Ryd）：Γ-only 定点 SCF 只换 vloc 项（其余原语全共享），
   范围分离 vs 原始路径能量差与本征值 ε_nk 差 < 1e-7（实测 6.6e-11 / 1.7e-10）。

**实现口径与卡片注记的差异（依据：验收硬门；详见 ``adm/scf/hamiltonian.py`` 各函数 docstring）**：

- 卡片 ``calc_vloc_range_separated`` 签名缺 ``boxes``/``species_index``：零尾巴合成势是单物种
  统一 ``rc`` 口径，小盒由 ``positions + rc + 网格几何`` 内部构造（本测试用同一参数独立
  ``build_atom_boxes`` 并断言短程算子逐值相同）；``vloc_long_g`` 的物种号传全 0。
- 卡片注记「``vloc_long_g`` 为 (npt,) 全网格（球外补零）」按验收硬门修正为**完整网格值**：
  实测长程势只留球内并球外补零时，hpsi 相对原始路径误差在 10/15/20/30 Ryd 为
  ``3.1e-4 / 8.4e-5 / 2.3e-5 / 1.1e-6``（破 1e-7 且随 Ecut 漂移两个量级），因为倒空间矩阵元
  ``V(G_i−G_j)`` 的差矢可达 ``2G_max``、落在波函数球外。故这里 ``g_cart`` 取完整 FFT 网格
  ``pw["g_cart"]``（球内切片会被明确拒绝，见坏输入用例）。

**合成体系**：径向表 ``mesh = 0.02·arange(1, 351)``（0.02…7 Bohr）、``rc = 4``、``η = 15``；
高斯势 ``v_loc(r) = −exp(−r²)``（r=7 处 ~5e-22，单镜像采样与无限空间径向积分在 1e-10 内一致）。
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

# 三次样条走 C++ 扩展 adm._core：未构建时整模块 skip（同 test_range_separation.py 口径）。
pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from scipy.interpolate import CubicSpline  # noqa: E402

from adm.scf.atom_box import (  # noqa: E402
    OperatorDescription,
    build_atom_boxes,
    calc_box_radii,
)
from adm.scf.davidson import davidson  # noqa: E402
from adm.scf.density import calc_rho_from_wfc  # noqa: E402
from adm.scf.ewald import calc_ewald_energy  # noqa: E402
from adm.scf.hamiltonian import (  # noqa: E402
    calc_vloc_range_separated,
    hpsi_kinetic,
    hpsi_potential,
    hpsi_vloc_with_range_separation,
)
from adm.scf.mixing import mix_rho  # noqa: E402
from adm.scf.planewave import enumerate_planewaves, fft_grid_to_g  # noqa: E402
from adm.scf.potential import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from adm.scf.range_separation import (  # noqa: E402
    build_vloc_short_operator,
    calc_vloc_long_g,
    separate_potential_range,
)

LENGTH = 10.0
RC = 4.0
ETA = 15.0
DR = 0.02
RMAX = 7.0
ECUT_RY = (10.0, 15.0, 20.0, 30.0)
TARGET_RY = 20.0
POSITIONS = np.array([[4.13, 5.27, 4.81]])
SPECIES = np.array([0], dtype=np.int32)
MESH = np.arange(1, int(round(RMAX / DR)) + 1) * DR
VLOC = -np.exp(-MESH**2)


class _StubSession:
    """最小 session 替身：只提供核心实际读取的面（网格形状 + Γ 球行序 + 晶格）。"""

    def __init__(self, lengths, shape, rows) -> None:
        self._lengths = np.asarray(lengths, dtype=np.float64)
        self.ngrid_x, self.ngrid_y, self.ngrid_z = (int(value) for value in shape)
        self._rows = np.asarray(rows, dtype=np.int64)

    def lattice(self):
        return np.diag(self._lengths).reshape(-1)

    def map_wave(self, ik):
        assert int(ik) == 0, "阶段 A 只支持 Γ 点"
        return SimpleNamespace(g_index_glb=self._rows)


def _trapezoid_weights(mesh: np.ndarray) -> np.ndarray:
    """``[0, mesh]`` 上复合梯形权重（去掉 ``r = 0`` 端点；``calc_vloc`` 的 mesh_rab 口径）。"""
    steps = np.diff(np.concatenate(([0.0], mesh)))
    weights = 0.5 * steps
    weights[:-1] += 0.5 * steps[1:]
    return weights


_CASES: dict[float, SimpleNamespace] = {}


def _get_case(ecut_ry: float) -> SimpleNamespace:
    """按 Ecut（Ryd，内部 Hartree = Ryd/2）构建并缓存合成体系全集。"""
    cached = _CASES.get(ecut_ry)
    if cached is not None:
        return cached
    pw = enumerate_planewaves(np.eye(3) * LENGTH, ecut_ry / 2.0)
    shape = tuple(int(value) for value in pw["grid_shape"])
    spacing = tuple(LENGTH / float(count) for count in shape)
    lengths = (LENGTH, LENGTH, LENGTH)
    volume = float(pw["volume"])
    boxes = build_atom_boxes(POSITIONS, np.array([RC]), SPECIES, shape, spacing, lengths)
    separated = calc_vloc_range_separated(
        vloc_radial=VLOC,
        mesh=MESH,
        rc=RC,
        positions=POSITIONS,
        g_cart=pw["g_cart"],
        volume=volume,
        mesh_shape=shape,
        mesh_spacing=spacing,
        cell_lengths=lengths,
        eta=ETA,
    )
    vloc_g = calc_vloc(
        pw["g_cart"],
        calc_structure_factor(pw["g_cart"], POSITIONS),
        MESH,
        _trapezoid_weights(MESH),
        VLOC,
        volume,
        0.0,
    )
    generator = np.random.default_rng(20261218)
    wavefunctions = generator.normal(size=(3, pw["ng"])) + 1j * generator.normal(
        size=(3, pw["ng"])
    )
    wavefunctions /= np.linalg.norm(wavefunctions, axis=1, keepdims=True)
    case = SimpleNamespace(
        ecut_ry=ecut_ry,
        pw=pw,
        shape=shape,
        spacing=spacing,
        lengths=lengths,
        volume=volume,
        npt=int(np.prod(shape)),
        boxes=boxes,
        separated=separated,
        short_op=separated["vloc_short_op"],
        long_g=separated["vloc_long_g"],
        vloc_g=vloc_g,
        session=_StubSession(lengths, shape, pw["sphere_index"]),
        wavefunctions=wavefunctions,
    )
    _CASES[ecut_ry] = case
    return case


@pytest.fixture(scope="module")
def case() -> SimpleNamespace:
    """卡面集成测试口径的合成体系（Ecut = 20 Ryd）。"""
    return _get_case(TARGET_RY)


def _short_potential_grid(case: SimpleNamespace) -> np.ndarray:
    """短程势的实空间网格值（盒格点累加、盒外 0；与 ``vloc_long_g`` 同为能量项口径）。"""
    grid = np.zeros(case.npt, dtype=np.float64)
    for box, block in zip(case.boxes, case.short_op.box_values[0], strict=True):
        grid[box.grid_indices] += block
    return grid


# --------------------------------------------------------------------------- 1. 准备契约

def test_calc_vloc_range_separated_returns_contract_dict(case):
    """返回 dict 恰含两个契约键；短程算子 = D1 同一输出（样条采样 1e-12），长程 = D1 同一输出。"""
    separated = case.separated
    assert isinstance(separated, dict)
    assert set(separated) == {"vloc_short_op", "vloc_long_g"}

    description = case.short_op
    assert isinstance(description, OperatorDescription)
    assert description.l_channels == [0]
    assert description.apply_mask is False and description.mask is None
    assert set(description.box_values) == {0}
    blocks = description.box_values[0]
    assert isinstance(blocks, tuple) and len(blocks) == len(case.boxes)
    radii = calc_box_radii(case.boxes[0], case.shape, case.spacing, case.lengths)
    assert blocks[0].shape == (radii.size,)

    vloc_short, vloc_long = separate_potential_range(VLOC, MESH, RC, eta=ETA)
    spline = CubicSpline(MESH, vloc_short, bc_type="not-a-knot")
    np.testing.assert_allclose(blocks[0], spline(radii), rtol=0.0, atol=1e-12)
    # 内部构造的小盒与调用方独立 build_atom_boxes 的几何完全一致 → 算子逐值相同。
    expected_op = build_vloc_short_operator(
        vloc_short, MESH, case.boxes, case.shape, case.spacing, case.lengths
    )
    for actual, expected in zip(blocks, expected_op.box_values[0], strict=True):
        np.testing.assert_array_equal(actual, expected)

    long_g = case.long_g
    assert long_g.shape == (case.npt,) and long_g.dtype == np.complex128
    assert np.max(np.abs(long_g)) > 1e-4  # 非平凡（anti-vacuous）
    expected_long = calc_vloc_long_g(
        vloc_long,
        MESH,
        np.linalg.norm(case.pw["g_cart"], axis=1),
        POSITIONS,
        np.zeros(POSITIONS.shape[0], dtype=np.int32),
        case.volume,
        case.pw["g_cart"],
    )
    np.testing.assert_allclose(long_g, expected_long, rtol=0.0, atol=1e-15)


def test_calc_vloc_range_separated_decomposition_matches_original(case):
    """短程（盒格点实空间 → FFT）+ 长程（倒空间）在球内还原原始 ``calc_vloc`` 的 V(G)（1e-9）。"""
    summed = fft_grid_to_g(_short_potential_grid(case), case.shape) + case.long_g
    sphere = case.pw["sphere_index"]
    reference = case.vloc_g[sphere]
    assert np.max(np.abs(reference)) > 1e-3
    np.testing.assert_allclose(summed[sphere], reference, rtol=0.0, atol=1e-9)
    assert np.max(np.abs(summed[sphere] - reference)) < 1e-10  # 实测 ~1.0e-11


def test_calc_vloc_range_separated_rejects_bad_inputs(case):
    """球内截断 g_cart / 形状非法 / 表长不符 / 网格倒序 / 体积非正 / 几何不自洽都立即报错。"""
    good = dict(
        vloc_radial=VLOC,
        mesh=MESH,
        rc=RC,
        positions=POSITIONS,
        g_cart=case.pw["g_cart"],
        volume=case.volume,
        mesh_shape=case.shape,
        mesh_spacing=case.spacing,
        cell_lengths=case.lengths,
        eta=ETA,
    )
    bad_variants = [
        {"g_cart": case.pw["g_cart"][case.pw["sphere_index"]]},  # 球内截断（破 1e-7 硬门）
        {"g_cart": case.pw["g_cart"][:, :2]},
        {"mesh_shape": (0, 3, 3)},
        {"vloc_radial": VLOC[:-1]},
        {"mesh": MESH[::-1]},
        {"volume": 0.0},
        {"positions": POSITIONS[:, :2]},
        {"mesh_spacing": (1.0, 1.0, 1.0)},  # 与 cell_lengths 不自洽
        {"rc": -1.0},
    ]
    for variant in bad_variants:
        with pytest.raises(ValueError):
            calc_vloc_range_separated(**{**good, **variant})


# --------------------------------------------------------------------------- 2. 作用契约

@pytest.mark.slow
def test_hpsi_vloc_with_range_separation_matches_original(case):
    """范围分离 Hψ vs 原始路径（``calc_vloc`` + 原始 ``hpsi_potential``）逐值一致（卡面 1e-7）。"""
    sphere = case.pw["sphere_index"]
    reference = hpsi_potential(case.wavefunctions, case.vloc_g, sphere, case.shape)
    computed = hpsi_vloc_with_range_separation(
        case.wavefunctions, case.separated, case.boxes, case.session
    )
    assert computed.shape == case.wavefunctions.shape
    assert np.max(np.abs(reference)) > 1e-4  # 非平凡
    np.testing.assert_allclose(computed, reference, rtol=0.0, atol=1e-7)
    assert np.max(np.abs(computed - reference)) < 1e-9  # 实测 ~7.4e-12（留足余量）


def test_hpsi_vloc_with_range_separation_single_band_squeeze(case):
    """一维单带入参 squeeze 回 ``(ng,)``，与批量的第 0 行一致（1e-14）。"""
    batched = hpsi_vloc_with_range_separation(
        case.wavefunctions, case.separated, case.boxes, case.session
    )
    single = hpsi_vloc_with_range_separation(
        case.wavefunctions[0], case.separated, case.boxes, case.session
    )
    assert single.shape == case.wavefunctions.shape[1:]
    np.testing.assert_allclose(single, batched[0], rtol=0.0, atol=1e-14)


def test_hpsi_vloc_with_range_separation_rejects_bad_inputs(case):
    """dict 缺键 / 非 dict / 波函数球内分量数不符 / 算子通道非 ``[0]`` 都立即报错。"""
    with pytest.raises(ValueError):
        hpsi_vloc_with_range_separation(
            case.wavefunctions, {"vloc_short_op": case.short_op}, case.boxes, case.session
        )
    with pytest.raises(ValueError):
        hpsi_vloc_with_range_separation(
            case.wavefunctions, {"vloc_long_g": case.long_g}, case.boxes, case.session
        )
    with pytest.raises(TypeError):
        hpsi_vloc_with_range_separation(
            case.wavefunctions, [case.short_op, case.long_g], case.boxes, case.session
        )
    with pytest.raises(ValueError):
        hpsi_vloc_with_range_separation(
            case.wavefunctions[:, :-1], case.separated, case.boxes, case.session
        )
    bad_channels = {
        "vloc_short_op": OperatorDescription([1], {1: case.short_op.box_values[0]}),
        "vloc_long_g": case.long_g,
    }
    with pytest.raises(ValueError):
        hpsi_vloc_with_range_separation(
            case.wavefunctions, bad_channels, case.boxes, case.session
        )


# --------------------------------------------------------------------------- 3. 数值等价

@pytest.mark.slow
def test_vloc_range_separation_numerical_equivalence():
    """两条路径在 Ecut ∈ {10,15,20,30} Ryd 上数值等价（<1e-7）且差异不随 Ecut 漂移。"""
    vector_differences: list[float] = []
    energy_differences: list[float] = []
    for ecut_ry in ECUT_RY:
        current = _get_case(ecut_ry)
        sphere = current.pw["sphere_index"]
        reference = hpsi_potential(current.wavefunctions, current.vloc_g, sphere, current.shape)
        separated = hpsi_vloc_with_range_separation(
            current.wavefunctions, current.separated, current.boxes, current.session
        )
        assert np.max(np.abs(reference)) > 1e-4  # 非平凡
        vector_differences.append(float(np.max(np.abs(separated - reference))))
        original_energy = np.real(np.sum(np.conj(current.wavefunctions) * reference, axis=1))
        separated_energy = np.real(np.sum(np.conj(current.wavefunctions) * separated, axis=1))
        energy_differences.append(float(np.max(np.abs(separated_energy - original_energy))))

    for difference in vector_differences:
        assert 0.0 < difference < 1e-7  # 卡面硬门；实测 7.4e-12…1.1e-11
    for difference in energy_differences:
        assert 0.0 < difference < 1e-7  # 卡面硬门；实测 2.8e-12…8.5e-12
    # 等价性不随 Ecut 漂移：差异同量级（实测 max/min：向量 1.5、能量 3.1）
    assert max(vector_differences) < 10.0 * min(vector_differences)
    assert max(energy_differences) < 10.0 * min(energy_differences)
    assert max(vector_differences) < 1e-9  # 实测 ~1e-11，收紧两个量级防回归


# --------------------------------------------------------------------------- 4. 端到端 SCF

def _run_scf_loop(
    case: SimpleNamespace,
    vloc_term: Callable[[np.ndarray], np.ndarray],
    vloc_g: np.ndarray,
) -> dict[str, object]:
    """Γ-only 定点 SCF（闭壳层 2 电子，1 占据带）：只换 vloc 项，其余原语全共享。"""
    pw = case.pw
    shape, npt = case.shape, case.npt
    sphere, volume = pw["sphere_index"], case.volume
    kinetic = pw["kinetic"][sphere]
    occupation = np.array([2.0, 0.0, 0.0])
    nband = occupation.size
    ewald = calc_ewald_energy(
        np.eye(3) * LENGTH, POSITIONS, np.full(1, 2.0), 4.0 * (case.ecut_ry / 2.0)
    )
    rho = np.full(npt, 2.0 / volume)
    history: list[tuple[np.ndarray, np.ndarray]] = []
    guess = None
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


@pytest.mark.slow
def test_scf_energy_and_eigenvalues_match_original(case):
    """端到端 SCF（单原子，Ecut = 20 Ryd）：范围分离 vs 原始路径能量与 ε_nk 一致（卡面 1e-7）。"""
    separated_vloc_g = (
        fft_grid_to_g(_short_potential_grid(case), case.shape) + case.long_g
    )
    original = _run_scf_loop(
        case,
        lambda psi: hpsi_potential(psi, case.vloc_g, case.pw["sphere_index"], case.shape),
        case.vloc_g,
    )
    separated = _run_scf_loop(
        case,
        lambda psi: hpsi_vloc_with_range_separation(
            psi, case.separated, case.boxes, case.session
        ),
        separated_vloc_g,
    )
    assert original["drho"] < 1e-10 and separated["drho"] < 1e-10
    assert abs(separated["energy"] - original["energy"]) < 1e-7  # 实测 6.6e-11
    assert np.max(np.abs(separated["evals"] - original["evals"])) < 1e-7  # 实测 1.7e-10
    # 两条路径只在 vloc 的离散表示上有差异，不改变 SCF 收敛轨迹
    assert abs(separated["iterations"] - original["iterations"]) <= 1
