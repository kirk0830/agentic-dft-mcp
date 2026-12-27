"""备料原语自测（任务卡 wave-5/16c-2；ADR-0042 D1/D2/D3）。

被测：``python/adm/session/_prep.py`` 的五个 session 级备料原语——
``read_upf`` / ``make_mp_kmesh`` / ``generate_gbas_k`` / ``estimate_nbands`` / ``calc_vnn``，
以及它们回传的 metadata 简表（schema 五要素：物理语义 / 格式单位 / 溯源 / affordances / 句柄）。

期望值来源（**不是实现自证**）：五个原语都是既有核的**薄包装**（禁复制公式，ADR-0019），故
逐位对照的锚点是各自被包装的核，且这些核已有独立物理锚点的既有测试：

- ``read_upf`` ↔ :func:`adm.io.upf.read_upf`（单位事实见 ``tests/python/test_upf.py``）；
- ``make_mp_kmesh`` ↔ :func:`adm.scf.kpoints.enumerate_kpoints`（MP 移位定义见
  ``tests/python/test_kpoints.py``），倒格矢取自 :func:`enumerate_planewaves` 的 ``reciprocal``；
- ``generate_gbas_k`` ↔ ``enumerate_planewaves`` + ``enumerate_planewaves_at_k``，并交叉核对
  **C++ 驻留布局**（``session.map_wave(ik).ngmax``）——同一球的独立实现侧；
- ``estimate_nbands`` ↔ ``driver._setup`` 的三个私有带数函数（只读 import，run 零改）；
- ``calc_vnn`` ↔ :func:`adm.scf.ewald.calc_ewald_energy`（Madelung 常数锚点见
  ``tests/python/test_ewald.py``）。

运行（abk-py 环境）：
    LD_LIBRARY_PATH=~/data/micromamba/envs/abk-mpi/lib \
      ~/data/micromamba/envs/abk-py/bin/python -m pytest tests/python/test_session/test_prep.py
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from adm.io import read_upf as read_upf_kernel
from adm.scf import enumerate_kpoints, enumerate_planewaves, enumerate_planewaves_at_k
from adm.scf.ewald import _select_alpha, calc_ewald_energy
from adm.scf.driver._setup import (
    DEFAULT_NBAND_SMEARING_FACTOR,
    _calc_number_of_bands,
    _check_number_of_bands,
    _check_occupied_bands,
)
from adm.scf.stress_analytic import ewald_reference
from adm.session import (
    calc_vnn,
    estimate_nbands,
    generate_gbas_k,
    make_mp_kmesh,
    read_upf,
)
from si_fixtures import (
    PP_PATH,
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_K_CART,
    SI_POSITIONS_BOHR,
    make_session,
)

#: Si 金刚石 2×2×2 MP 网格（与 ``tests/python/test_kpoints.py`` 的 E(V) 用例同网格）。
MP_DIVISIONS = (2, 2, 2)

#: 电荷密度截断：模守恒赝势 ``ecutrho = 4×ecutwfc``（与 ``driver._setup._setup_ewald`` 同口径）。
SI_CUTOFF_RHO_HARTREE = 4.0 * SI_CUTOFF_HARTREE


def _meta_keys(metadata: dict) -> None:
    """metadata 简表必须带齐五要素键（schema 契约，16c-3 接统一 builder 时键名不变）。"""
    for key in (
        "schema_version",
        "quantity",
        "symbol",
        "physical_description",
        "units",
        "format",
        "provenance",
        "diagnostics",
        "affordances",
    ):
        assert key in metadata, key
    for item in metadata["affordances"]:
        assert set(item) == {"action", "rationale"}


def test_read_upf_wraps_io_kernel_bitwise() -> None:
    species, metadata = read_upf(PP_PATH)
    reference = read_upf_kernel(PP_PATH)
    assert set(species) == set(reference)
    for key in ("local", "nlcc", "rhoatom"):
        assert (species[key] is None) == (reference[key] is None)
        if species[key] is not None:
            assert np.array_equal(species[key], reference[key])
    for key in ("r", "rab"):
        assert np.array_equal(species["mesh"][key], reference["mesh"][key])
    assert np.array_equal(species["nonlocal"]["dij"], reference["nonlocal"]["dij"])
    for ours, theirs in zip(species["nonlocal"]["beta"], reference["nonlocal"]["beta"]):
        assert np.array_equal(ours["radial"], theirs["radial"])
    assert species["header"] == reference["header"]

    _meta_keys(metadata)
    diagnostics = metadata["diagnostics"]
    assert diagnostics["element"] == "Si"
    assert diagnostics["z_valence"] == pytest.approx(4.0)
    assert diagnostics["mesh_size"] == int(reference["header"]["mesh_size"])
    assert diagnostics["has_nlcc"] is (reference["nlcc"] is not None)
    assert metadata["provenance"]["file"] == reference["path"]


def test_make_mp_kmesh_matches_kernel_bitwise() -> None:
    basis = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    reference = enumerate_kpoints(MP_DIVISIONS, basis["reciprocal"])
    kmesh, metadata = make_mp_kmesh(SI_CELL_BOHR, MP_DIVISIONS)

    assert kmesh["kmesh"] == reference["kmesh"]
    assert kmesh["nk"] == reference["nk"] == 8
    for key in ("k_fractional", "k_cart", "weights"):
        assert np.array_equal(kmesh[key], reference[key]), key
    assert float(np.sum(kmesh["weights"])) == pytest.approx(1.0, rel=0.0, abs=1e-15)

    _meta_keys(metadata)
    assert metadata["diagnostics"]["kmesh"] == list(MP_DIVISIONS)
    assert metadata["diagnostics"]["symmetry_reduction"] is False
    assert metadata["units"].startswith("k_fractional")


def test_make_mp_kmesh_odd_grid_contains_gamma() -> None:
    kmesh, _ = make_mp_kmesh(SI_CELL_BOHR, (3, 1, 1))
    gamma_rows = np.all(kmesh["k_fractional"] == 0.0, axis=1)
    assert int(np.count_nonzero(gamma_rows)) == 1  # 奇数 n 含 Γ（标准 MP 移位）
    assert np.array_equal(kmesh["k_cart"][gamma_rows][0], np.zeros(3))


def _legacy_mp_grid(divisions) -> np.ndarray:
    """旧标准 MP 网格的**独立重算**：``k_i = (2m + 1 − n_i)/(2n_i)``（不调用被测实现）。"""
    axes = [
        (2.0 * np.arange(int(count)) + 1.0 - float(count)) / (2.0 * float(count))
        for count in divisions
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def test_make_mp_kmesh_default_shift_is_bitwise_legacy_grid() -> None:
    """缺省移位 ``None`` / ``(0,0,0)`` 逐位等于旧公式网格（ADR-0042 增补 A1 缺省条款）。"""
    basis = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    expected = _legacy_mp_grid(MP_DIVISIONS)
    expected_weights = np.full(expected.shape[0], 1.0 / float(np.prod(MP_DIVISIONS)))
    for shift in (None, (0.0, 0.0, 0.0), [0, 0, 0]):
        kmesh, metadata = make_mp_kmesh(SI_CELL_BOHR, MP_DIVISIONS, shift)
        assert np.array_equal(kmesh["k_fractional"], expected), shift
        assert np.array_equal(kmesh["k_cart"], expected @ basis["reciprocal"]), shift
        assert np.array_equal(kmesh["weights"], expected_weights), shift
        assert metadata["diagnostics"]["shift"] == [0.0, 0.0, 0.0]
    # 内核层同一缺省等价：显式零移位 == 不传 shift
    explicit = enumerate_kpoints(MP_DIVISIONS, basis["reciprocal"], (0.0, 0.0, 0.0))
    implicit = enumerate_kpoints(MP_DIVISIONS, basis["reciprocal"])
    assert np.array_equal(explicit["k_fractional"], implicit["k_fractional"])
    assert np.array_equal(explicit["k_fractional"], expected)


def test_make_mp_kmesh_general_shift_matches_analytic_grid() -> None:
    """手算小网格：n=(2,2,2)、s=(1,0,0) ⇒ x ∋ {0, 0.5}，y/z = {−0.25, 0.25}。"""
    kmesh, metadata = make_mp_kmesh(SI_CELL_BOHR, (2, 2, 2), (1.0, 0.0, 0.0))
    expected = np.array(
        [
            [kx, ky, kz]
            for kx in (0.0, 0.5)
            for ky in (-0.25, 0.25)
            for kz in (-0.25, 0.25)
        ]
    )
    assert np.array_equal(kmesh["k_fractional"], expected)
    assert np.array_equal(np.unique(kmesh["k_fractional"][:, 0]), np.array([0.0, 0.5]))
    assert int(kmesh["nk"]) == 8
    assert float(np.sum(kmesh["weights"])) == pytest.approx(1.0, rel=0.0, abs=1e-15)
    assert metadata["diagnostics"]["shift"] == [1.0, 0.0, 0.0]
    # 移位只动该轴：另两轴与缺省网格逐位相同
    default, _ = make_mp_kmesh(SI_CELL_BOHR, (2, 2, 2))
    assert np.array_equal(kmesh["k_fractional"][:, 1:], default["k_fractional"][:, 1:])


def test_make_mp_kmesh_all_axes_shift_contains_gamma_on_even_grid() -> None:
    """s=(1,1,1) 偶数 n=2 ⇒ 每轴 {0, 0.5}，网格含 Γ（标准 MP 的偶数网格不含）。"""
    default, _ = make_mp_kmesh(SI_CELL_BOHR, (2, 2, 2))
    assert not np.any(np.all(default["k_fractional"] == 0.0, axis=1))
    kmesh, _ = make_mp_kmesh(SI_CELL_BOHR, (2, 2, 2), shift=(1, 1, 1))
    gamma_rows = np.all(kmesh["k_fractional"] == 0.0, axis=1)
    assert int(np.count_nonzero(gamma_rows)) == 1
    assert np.array_equal(kmesh["k_cart"][gamma_rows][0], np.zeros(3))
    assert np.array_equal(np.unique(kmesh["k_fractional"][:, 0]), np.array([0.0, 0.5]))


def test_make_mp_kmesh_validates_cell_and_shift() -> None:
    """合法 shift 被接受；非法 shift（长度非 3 / 非数值）与坏晶胞一律 ``ValueError``。"""
    kmesh, metadata = make_mp_kmesh(SI_CELL_BOHR, MP_DIVISIONS, shift=(0.5, 0.0, 0.0))
    assert int(kmesh["nk"]) == 8
    assert metadata["diagnostics"]["shift"] == [0.5, 0.0, 0.0]
    for bad in ((0.5, 0.0), (0.5, 0.0, 0.0, 0.0), ("left", 0.0, 0.0)):
        with pytest.raises(ValueError):
            make_mp_kmesh(SI_CELL_BOHR, MP_DIVISIONS, shift=bad)
    with pytest.raises(ValueError):
        make_mp_kmesh(np.eye(2), MP_DIVISIONS)
    with pytest.raises(ValueError):
        make_mp_kmesh(np.zeros((3, 3)), MP_DIVISIONS)


def test_make_mp_kmesh_symmetry_reduction_default_false_and_true_ir_k() -> None:
    """D6：``symmetry_reduction`` 缺省 False 逐位保完整 MP 5 键；True 出 ir-k 9 键（消费 calc_ir_kpoints）。"""
    pytest.importorskip("spglib")
    from adm.scf.symmetry import calc_ir_kpoints as ir_k_points, calc_symmetry_ops

    full, metadata = make_mp_kmesh(SI_CELL_BOHR, (3, 3, 3))
    assert set(full) == {"kmesh", "nk", "k_fractional", "k_cart", "weights"}
    assert metadata["diagnostics"]["symmetry_reduction"] is False
    explicit_off, off_metadata = make_mp_kmesh(SI_CELL_BOHR, (3, 3, 3), symmetry_reduction=False)
    assert off_metadata == metadata
    reciprocal = 2.0 * np.pi * np.linalg.inv(SI_CELL_BOHR).T
    kernel = enumerate_kpoints((3, 3, 3), reciprocal)
    for key in ("k_fractional", "k_cart", "weights"):
        assert np.array_equal(full[key], kernel[key]), key
        assert np.array_equal(explicit_off[key], kernel[key]), key

    ops = calc_symmetry_ops(SI_CELL_BOHR, SI_POSITIONS_BOHR, ["Si", "Si"])
    ir, ir_metadata = make_mp_kmesh(
        SI_CELL_BOHR, (3, 3, 3), symmetry_reduction=True, symmetry_ops=ops
    )
    expected = ir_k_points((3, 3, 3), reciprocal, ops)
    assert set(ir) == {
        "kmesh",
        "nk",
        "nk_full",
        "k_fractional",
        "k_cart",
        "weights",
        "orbit_sizes",
        "mapping",
        "n_ops_used",
    }
    assert ir["nk"] == 4 and ir["nk_full"] == 27
    for key in ("k_fractional", "k_cart", "weights", "orbit_sizes", "mapping"):
        assert np.array_equal(ir[key], expected[key]), key
    assert float(np.sum(ir["weights"])) == pytest.approx(1.0, abs=1e-14)
    _meta_keys(ir_metadata)
    assert set(ir_metadata["format"]) == set(ir), "9 键逐键自描述（D9）"
    diagnostics = ir_metadata["diagnostics"]
    assert diagnostics["symmetry_reduction"] is True
    assert diagnostics["nk"] == 4 and diagnostics["nk_full"] == 27
    assert diagnostics["n_ops_used"] == int(expected["n_ops_used"])
    assert diagnostics["reduction_factor"] == 6
    assert "非逐位" in diagnostics["trajectory_note"]

    # 分支闭合：True 缺 ops / False 给 ops / True 非零 shift 一律显式 ValueError（不静默忽略）。
    with pytest.raises(ValueError):
        make_mp_kmesh(SI_CELL_BOHR, (3, 3, 3), symmetry_reduction=True)
    with pytest.raises(ValueError):
        make_mp_kmesh(SI_CELL_BOHR, (3, 3, 3), symmetry_ops=ops)
    with pytest.raises(ValueError):
        make_mp_kmesh(
            SI_CELL_BOHR,
            (3, 3, 3),
            shift=(1.0, 0.0, 0.0),
            symmetry_reduction=True,
            symmetry_ops=ops,
        )
    zero_shift, _ = make_mp_kmesh(
        SI_CELL_BOHR, (3, 3, 3), shift=(0.0, 0.0, 0.0), symmetry_reduction=True, symmetry_ops=ops
    )
    for key in ("k_fractional", "k_cart", "weights", "mapping"):
        assert np.array_equal(zero_shift[key], ir[key]), key


def test_generate_gbas_k_matches_kernel_bitwise() -> None:
    kmesh, _ = make_mp_kmesh(SI_CELL_BOHR, MP_DIVISIONS)
    gbas, metadata = generate_gbas_k(SI_CELL_BOHR, SI_CUTOFF_HARTREE, kmesh["k_cart"])
    pws = gbas["pws"]
    reference = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    for key in ("cell", "reciprocal", "g_cart", "g2", "kinetic", "integer_triples"):
        assert np.array_equal(pws[key], reference[key]), key
    assert pws["grid_shape"] == reference["grid_shape"]
    assert pws["ng"] == reference["ng"]
    assert np.array_equal(pws["sphere_index"], reference["sphere_index"])

    for point, basis in zip(kmesh["k_cart"], gbas["k_bases"]):
        expected = enumerate_planewaves_at_k(
            reference["integer_triples"], reference["g_cart"], SI_CUTOFF_HARTREE, point
        )
        assert np.array_equal(basis["gk_cart"], expected["gk_cart"])
        assert np.array_equal(basis["kinetic"], expected["kinetic"])
        assert np.array_equal(basis["sphere_index"], expected["sphere_index"])
        # 成员判据 0.5|G+k|² ≤ Ecut（物理定义，独立于实现）
        assert float(np.max(basis["kinetic"])) <= SI_CUTOFF_HARTREE * (1.0 + 1e-12)

    _meta_keys(metadata)
    assert metadata["diagnostics"]["nk"] == kmesh["nk"]
    assert metadata["diagnostics"]["ng"] == [int(basis["ng"]) for basis in gbas["k_bases"]]
    assert metadata["diagnostics"]["npt"] == reference["npt"]


def test_generate_gbas_k_cross_checks_resident_layout() -> None:
    """G 基组球长与 **C++ 驻留布局**同源（同一球的另一方实现）：``map_wave(ik).ngmax``。"""
    kmesh, _ = make_mp_kmesh(SI_CELL_BOHR, MP_DIVISIONS)
    gbas, _ = generate_gbas_k(SI_CELL_BOHR, SI_CUTOFF_HARTREE, kmesh["k_cart"])
    session = make_session(k_cart=kmesh["k_cart"])
    try:
        resident = [int(session.map_wave(ik).ngmax) for ik in range(int(session.nk))]
    finally:
        session.clean()
    assert resident == [int(basis["ng"]) for basis in gbas["k_bases"]]


def test_generate_gbas_k_gamma_matches_gamma_sphere() -> None:
    gbas, _ = generate_gbas_k(SI_CELL_BOHR, SI_CUTOFF_HARTREE, SI_K_CART)
    pws = gbas["pws"]
    assert np.array_equal(gbas["k_bases"][0]["sphere_index"], pws["sphere_index"])
    assert np.array_equal(gbas["k_bases"][0]["gk_cart"], pws["g_cart"][pws["sphere_index"]])


def test_generate_gbas_k_rejects_empty_k_list() -> None:
    with pytest.raises(ValueError):
        generate_gbas_k(SI_CELL_BOHR, SI_CUTOFF_HARTREE, np.zeros((0, 3)))


def test_estimate_nbands_matches_run_policy_bitwise() -> None:
    kmesh, _ = make_mp_kmesh(SI_CELL_BOHR, MP_DIVISIONS)
    gbas, _ = generate_gbas_k(SI_CELL_BOHR, SI_CUTOFF_HARTREE, kmesh["k_cart"])
    spheres = [{"ng": int(basis["ng"])} for basis in gbas["k_bases"]]
    electrons = 8.0  # Si 金刚石 2 原子 × 4 价电子（闭壳层）

    for sigma, nband in ((0.0, None), (0.1, None), (0.0, 6)):
        plan, metadata = estimate_nbands(
            electrons,
            smearing_sigma=sigma,
            nband=nband,
            k_bases=spheres,
            k_cart=kmesh["k_cart"],
        )
        occupied = _check_occupied_bands(electrons, spheres, kmesh, 1, sigma)
        expected = _calc_number_of_bands(
            electrons, sigma, nband, DEFAULT_NBAND_SMEARING_FACTOR, 1
        )
        _check_number_of_bands(expected, spheres, occupied, kmesh)
        assert plan["number_of_occupied"] == occupied
        assert plan["nband"] == expected
        _meta_keys(metadata)
        if nband is not None:
            assert metadata["diagnostics"]["decision"] == "explicit_nband"
        elif sigma > 0.0:
            assert metadata["diagnostics"]["decision"] == "smearing_margin"
        else:
            assert metadata["diagnostics"]["decision"] == "occupied_only"


def test_estimate_nbands_spin_channel_occupation() -> None:
    """``nspin=2`` 每通道 ``ceil(N_e/2)``（H 单电子：σ>0 才合法）。"""
    plan, metadata = estimate_nbands(1.0, nspin=2, smearing_sigma=0.01)
    assert plan["number_of_occupied"] == 1
    assert plan["nband"] == int(np.ceil(DEFAULT_NBAND_SMEARING_FACTOR * 1.0))
    assert metadata["diagnostics"]["nspin"] == 2
    assert metadata["diagnostics"]["capacity_checked"] is False


def test_estimate_nbands_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        estimate_nbands(7.0)  # nspin=1 闭壳层要求偶数价电子
    with pytest.raises(ValueError):
        estimate_nbands(7.0, nspin=2, smearing_sigma=0.0)  # 奇数 + 固定整数占据无解
    with pytest.raises(ValueError):
        estimate_nbands(8.0, nband=2)  # 少于占据带数
    with pytest.raises(ValueError):
        estimate_nbands(8.0, k_bases=[{"ng": 4}])  # 容量守卫须能回指 k 点 → 缺 k_cart


def test_estimate_nbands_capacity_guard_uses_ng() -> None:
    kmesh, _ = make_mp_kmesh(SI_CELL_BOHR, MP_DIVISIONS)
    gbas, _ = generate_gbas_k(SI_CELL_BOHR, SI_CUTOFF_HARTREE, kmesh["k_cart"])
    spheres = [{"ng": int(basis["ng"])} for basis in gbas["k_bases"]]
    min_ng = min(item["ng"] for item in spheres)
    with pytest.raises(ValueError):
        estimate_nbands(
            8.0,
            nband=min_ng + 1,
            k_bases=spheres,
            k_cart=kmesh["k_cart"],
        )


def test_calc_vnn_matches_ewald_kernel_bitwise() -> None:
    charges = np.full(len(SI_POSITIONS_BOHR), 4.0)
    energy, metadata = calc_vnn(SI_CELL_BOHR, SI_POSITIONS_BOHR, charges, SI_CUTOFF_RHO_HARTREE)
    expected = calc_ewald_energy(
        SI_CELL_BOHR, SI_POSITIONS_BOHR, charges, SI_CUTOFF_RHO_HARTREE
    )
    assert energy == expected  # 逐位同一个核
    assert isinstance(energy, float)
    _meta_keys(metadata)
    assert metadata["units"] == "hartree"
    assert metadata["diagnostics"]["natom"] == len(charges)
    assert metadata["diagnostics"]["charge_total"] == pytest.approx(8.0)
    assert metadata["diagnostics"]["alpha_source"] == "kernel_auto"
    # kernel_auto 路回显解析实值（非 None）：规则值 = _select_alpha(ΣZ, √(2·cutoff_rho))；
    # 与核内 ewald.py 的实参同式，不是装配层另起一套规则。
    expected_alpha = _select_alpha(
        float(np.sum(charges)), math.sqrt(2.0 * float(SI_CUTOFF_RHO_HARTREE))
    )
    assert metadata["diagnostics"]["alpha"] == expected_alpha
    # 独立交叉钉：应力侧独立装配（ewald_reference 的 alpha=None 自动路）须给出同一实值，
    # 防止装配层复算与核内规则漂移。
    volume = float(abs(np.linalg.det(np.asarray(SI_CELL_BOHR, dtype=np.float64))))
    cross = ewald_reference(
        SI_CELL_BOHR,
        SI_POSITIONS_BOHR,
        charges,
        SI_CUTOFF_RHO_HARTREE,
        volume,
        alpha=None,
    )
    assert metadata["diagnostics"]["alpha"] == cross["alpha"]

    explicit, explicit_meta = calc_vnn(
        SI_CELL_BOHR, SI_POSITIONS_BOHR, charges, SI_CUTOFF_RHO_HARTREE, alpha=1.0
    )
    assert explicit == calc_ewald_energy(
        SI_CELL_BOHR, SI_POSITIONS_BOHR, charges, SI_CUTOFF_RHO_HARTREE, 1.0
    )
    assert explicit_meta["diagnostics"]["alpha"] == pytest.approx(1.0)
    assert explicit_meta["diagnostics"]["alpha_source"] == "explicit"


def test_calc_vnn_tracks_ionic_displacement() -> None:
    """离子步语义：几何一变即重调即得新值（纯函数、不持状态）。"""
    charges = np.full(len(SI_POSITIONS_BOHR), 4.0)
    reference, _ = calc_vnn(SI_CELL_BOHR, SI_POSITIONS_BOHR, charges, SI_CUTOFF_RHO_HARTREE)
    moved = np.array(SI_POSITIONS_BOHR, dtype=np.float64, copy=True)
    moved[1] += np.array([0.05, 0.0, 0.0])
    shifted, _ = calc_vnn(SI_CELL_BOHR, moved, charges, SI_CUTOFF_RHO_HARTREE)
    assert shifted != reference
    again, _ = calc_vnn(SI_CELL_BOHR, SI_POSITIONS_BOHR, charges, SI_CUTOFF_RHO_HARTREE)
    assert again == reference  # 纯函数：同一输入逐位同值
