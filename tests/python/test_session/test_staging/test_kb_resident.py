"""25d-2 + 25e-3b：threads 轨 staging 切驻留算 P（旧 Python 算 P 通道已删）+ e2e。

钉住四件事（ADR-0053 D3 / ADR-0055 D3 / 机制 G 取代闭合）：

1. threads 轨 ``init_gplusk_ekin_kb`` 后 ``kb_p(ik)`` 对 Python oracle
   ``adm.scf.hamiltonian.calc_kb_factorization`` 逐元素 ≤ 1e-12（Si 真 β natom≥2 多 k 含 Γ、
   H 多投影子、Si+H 多物种袋）；
2. **旧 push 通道已删**（``push_kb_p`` / ``push_kb_c`` / ``kb_c()`` 在 facade 与 threads 实现上
   均不存在）—— G 规模 P / 全矩阵 C 不再跨 Python↔C++ 边界；``pwproj_ready`` 就绪，证明 P 走
   25d-1 驻留原语；
3. 逐物种耦合块 ``kb_c_block(kappa)`` 与 oracle 物种对角块逐位一致（块是单一权威存储）；
4. 下游 ``hpsi`` 消费不变（既有 session 测试覆盖，不在本文件重造）。

不依赖 mcp SDK；直接调会话/暂存原语（25c-2 e2e 先例）。需 build-py 已构建 ``adm._core``。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np  # noqa: I001  (先于 adm，与仓库既有 BLAS 逐位口径一致)

if TYPE_CHECKING:
    from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[4]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.scf.hamiltonian import calc_kb_factorization  # noqa: E402
from adm.scf.stress_analytic import ewald_reference  # noqa: E402
from adm.session import Session, fill_forces_staging, init_gplusk_ekin_kb  # noqa: E402
from adm.session._reference import _flat_angular  # noqa: E402
from adm.session._staging import _species_mapping  # noqa: E402
from adm.session._stress import allocate_stress, init_stress_staging  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data"
SI_PATH = DATA_DIR / "Si.pz-n-nc.UPF"
H_PATH = DATA_DIR / "H.LDA.UPF"


def _channels(pseudopotential: dict) -> NDArray[np.int32]:
    """UPF β → 逐通道角动量 l（按 (l,ζ) 升序；ζ 排列与备料同规则）。"""
    zeta_by_l: dict[int, int] = {}
    parsed: list[tuple[int, int]] = []
    for beta in pseudopotential["nonlocal"]["beta"]:
        angular = int(beta["angular_momentum"])
        zeta = int(zeta_by_l.get(angular, 0))
        zeta_by_l[angular] = zeta + 1
        parsed.append((angular, zeta))
    parsed.sort()
    return np.asarray([angular for angular, _ in parsed], dtype=np.int32)


def _build_session(
    species_bag: list[dict],
    labels: NDArray[np.int32],
    positions: NDArray[np.float64],
    k_cart: NDArray[np.float64],
    *,
    cell_size: float,
    cutoff: float,
) -> Session:
    """setup + 全 allocate + 位置/表备料（驻留算 P 的绑定守卫由 allocate_forces 满足）。"""
    natom = int(positions.shape[0])
    angular_by_species = [_channels(pseudopotential) for pseudopotential in species_bag]
    radial_sizes = [int(np.asarray(pp["mesh"]["r"]).size) for pp in species_bag]
    presence = np.zeros(len(species_bag), dtype=np.uint8)
    session = Session()
    session.setup(np.ravel(cell_size * np.eye(3), order="C"), cutoff, k_cart)
    session.allocate_eigensolve(6, 2)
    session.allocate_kb(_flat_angular(_species_mapping(species_bag, labels)), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        natom, angular_by_species, radial_sizes, presence, labels, 4.0 * cutoff
    )
    fill_forces_staging(session, species_bag, labels, positions)
    return session


def _kb_oracle(
    species_bag: list[dict],
    labels: NDArray[np.int32],
    positions: NDArray[np.float64],
    shifted: NDArray[np.float64],
    mapping,
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Python oracle：逐物种直调 ``calc_kb_factorization`` 再按 mapping 列偏移拼块对角（测试侧组装）。"""
    offsets = mapping.type_column_offsets
    blocks: list[tuple[NDArray[np.complex128], NDArray[np.float64]]] = []
    for ityp, pseudopotential in enumerate(species_bag):
        projectors, coupling = calc_kb_factorization(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            positions[labels == ityp],
            shifted,
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
        )
        blocks.append((projectors, coupling))
    coupling_all = np.zeros((int(mapping.rank), int(mapping.rank)), dtype=np.float64)
    for ityp, (_, coupling) in enumerate(blocks):
        span = slice(int(offsets[ityp]), int(offsets[ityp + 1]))
        coupling_all[span, span] = coupling
    return np.hstack([projectors for projectors, _ in blocks]), coupling_all


def _assert_matches_oracle(
    session: Session,
    species_bag: list[dict],
    labels: NDArray[np.int32],
    positions: NDArray[np.float64],
) -> float:
    """逐 k 比 kb_p 对 oracle（返回最大误差）+ 逐物种块 ``kb_c_block`` 逐位一致。"""
    errors: list[float] = []
    mapping = _species_mapping(species_bag, labels)
    for ik in range(int(session.nk)):
        shifted = np.asarray(session.g_shifted(ik))
        expected, _ = _kb_oracle(species_bag, labels, positions, shifted, mapping)
        actual = np.asarray(session.kb_p(ik))
        assert actual.shape == expected.shape
        errors.append(float(np.max(np.abs(actual - expected))))
    expected_c = _kb_oracle(species_bag, labels, positions, np.zeros((1, 3)), mapping)[1]
    offsets = mapping.type_column_offsets
    for kappa in range(mapping.ntyp):
        span = slice(int(offsets[kappa]), int(offsets[kappa + 1]))
        np.testing.assert_array_equal(
            np.asarray(session.kb_c_block(kappa)), expected_c[span, span]
        )
    return max(errors)


def _run_resident_case(
    species_bag: list[dict],
    labels: list[int],
    positions: list[list[float]] | NDArray[np.float64],
    k_cart: list[list[float]] | NDArray[np.float64],
    *,
    cell_size: float = 16.0,
    cutoff: float = 8.0,
) -> float:
    """threads 轨 staging → 旧 push 通道已删断言 + 驻留就绪 + oracle 误差。"""
    labels_arr = np.asarray(labels, dtype=np.int32)
    positions_arr = np.asarray(positions, dtype=np.float64)
    k_cart_arr = np.asarray(k_cart, dtype=np.float64)
    session = _build_session(
        species_bag, labels_arr, positions_arr, k_cart_arr, cell_size=cell_size, cutoff=cutoff
    )
    init_gplusk_ekin_kb(session, species_bag, labels_arr, positions_arr, k_cart_arr)
    assert not hasattr(session, "push_kb_p") and not hasattr(session._impl, "push_kb_p")
    assert session.pwproj_ready, "驻留算 P 须先备料 pwproj F 组"
    error = _assert_matches_oracle(session, species_bag, labels_arr, positions_arr)
    print(f"kb_resident: kb_p 对 oracle 最大绝对误差 {error:.3e}（判据 1e-12）")
    session.clean()
    return error


def test_si_multik_resident_matches_oracle() -> None:
    """Si 真 β（natom=3、l=0/1）+ 多 k 含 Γ：kb_p 误差 ≤ 1e-12、旧 push 通道已删。"""
    silicon = read_upf(str(SI_PATH))
    error = _run_resident_case(
        [silicon],
        [0, 0, 0],
        [[0.2, 0.3, 0.4], [3.1, 2.7, 1.9], [5.4, 1.2, 6.3]],
        [[0.0, 0.0, 0.0], [0.11, -0.07, 0.05], [0.23, 0.13, -0.09]],
    )
    assert error <= 1e-12


def test_h_multiprojector_resident_matches_oracle() -> None:
    """H.LDA 三投影子（l=0 ζ=0/1 + l=1）natom=2 多 k：误差 ≤ 1e-12。"""
    hydrogen = read_upf(str(H_PATH))
    error = _run_resident_case(
        [hydrogen],
        [0, 0],
        [[0.3, 0.4, 0.5], [5.1, 4.7, 3.9]],
        [[0.07, -0.03, 0.11], [-0.13, 0.09, -0.05]],
        cutoff=10.0,
    )
    assert error <= 1e-12


def test_multispecies_si_h_resident_matches_oracle() -> None:
    """Si+H 多物种袋（3 原子、物种块对角）：逐物种块误差 ≤ 1e-12。"""
    silicon = read_upf(str(SI_PATH))
    hydrogen = read_upf(str(H_PATH))
    error = _run_resident_case(
        [silicon, hydrogen],
        [0, 0, 1],
        [[0.0, 0.0, 0.0], [2.7, 2.7, 2.7], [1.3, -0.7, 2.1]],
        [[0.0, 0.0, 0.0], [0.31, -0.47, 0.23]],
    )
    assert error <= 1e-12

def test_threads_resident_pushes_dij_blocks_without_full_c() -> None:
    """25f-4 / 25e-3b：threads 驻留路从 UPF dij + mapping 直推逐物种块（无全矩阵面、块与 oracle 逐位）。"""
    silicon = read_upf(str(SI_PATH))
    hydrogen = read_upf(str(H_PATH))
    species_bag = [silicon, hydrogen]
    labels = np.asarray([0, 0, 1], dtype=np.int32)
    positions = np.asarray([[0.0, 0.0, 0.0], [2.7, 2.7, 2.7], [1.3, -0.7, 2.1]])
    k_cart = np.asarray([[0.0, 0.0, 0.0], [0.31, -0.47, 0.23]])
    session = _build_session(species_bag, labels, positions, k_cart, cell_size=16.0, cutoff=8.0)
    try:
        init_gplusk_ekin_kb(session, species_bag, labels, positions, k_cart)
        assert not hasattr(session, "push_kb_c") and not hasattr(session, "kb_c")
        mapping = _species_mapping(species_bag, labels)
        expected_c = _kb_oracle(species_bag, labels, positions, np.zeros((1, 3)), mapping)[1]
        context = session._impl._context
        assert int(context.kb_c_block_count) == len(species_bag)
        offsets = mapping.type_column_offsets
        for kappa in range(mapping.ntyp):
            rank = int(offsets[kappa + 1] - offsets[kappa])
            block = np.asarray(context.kb_c_block(kappa)).reshape(rank, -1)
            span = slice(int(offsets[kappa]), int(offsets[kappa + 1]))
            np.testing.assert_array_equal(block, expected_c[span, span])
    finally:
        session.clean()


def test_block_push_validation() -> None:
    """块 push 面：逐物种块写入恒等回读 + 长度/序号守卫（全矩阵适配器 25e-3b 已删）。"""
    silicon = read_upf(str(SI_PATH))
    hydrogen = read_upf(str(H_PATH))
    species_bag = [silicon, hydrogen]
    labels = np.asarray([0, 0, 1], dtype=np.int32)
    positions = np.asarray([[0.0, 0.0, 0.0], [2.7, 2.7, 2.7], [1.3, -0.7, 2.1]])
    k_cart = np.zeros((1, 3), dtype=np.float64)
    session = _build_session(species_bag, labels, positions, k_cart, cell_size=16.0, cutoff=8.0)
    try:
        mapping = _species_mapping(species_bag, labels)
        offsets = mapping.type_column_offsets
        context = session._impl._context
        for kappa in range(mapping.ntyp):
            width = int(offsets[kappa + 1] - offsets[kappa])
            probe = np.arange(width * width, dtype=np.float64) + 0.5 + kappa
            context.push_kb_c_block(kappa, probe)
            np.testing.assert_array_equal(
                np.asarray(context.kb_c_block(kappa)), probe.reshape(width, width)
            )
        width = int(offsets[1] - offsets[0])
        context.push_kb_c_block(0, np.full(width * width, 3.5, dtype=np.float64))
        assert np.all(np.asarray(context.kb_c_block(0)) == 3.5)
        with pytest.raises(ValueError):
            context.push_kb_c_block(0, np.zeros(width * width - 1, dtype=np.float64))
        with pytest.raises(ValueError):
            context.push_kb_c_block(mapping.ntyp, np.zeros(width * width, dtype=np.float64))
    finally:
        session.clean()


# --------------------------------------------------------------------------------------------
# 25f-4a 回归钉：KB 耦合块存储生命周期（prepare_forces 同偏移保内容 / 异偏移清零；prepare_kb 清零）
# --------------------------------------------------------------------------------------------
def _atom_charges(species_bag: list[dict], labels: NDArray[np.int32]) -> NDArray[np.float64]:
    return np.asarray(
        [float(species_bag[int(kappa)]["header"]["z_valence"]) for kappa in labels],
        dtype=np.float64,
    )


def _stage_stress(session: Session, species_bag: list[dict], labels: NDArray[np.int32],
                  positions: NDArray[np.float64], *, cell_size: float, cutoff: float) -> dict:
    """threads 应力备料（含逐物种 staging）；返回 Ewald 表（``alpha`` 供力复用）。"""
    cell = np.eye(3) * cell_size
    charges = _atom_charges(species_bag, labels)
    ewald = ewald_reference(
        cell, positions, charges, cutoff, float(cell_size**3)
    )
    allocate_stress(session, float(ewald["alpha"]))
    init_stress_staging(
        session, species_bag, positions, charges, ewald, species_index=labels
    )
    return ewald


def _push_probe_bands(session: Session) -> NDArray[np.complex128]:
    """写确定性非对称占据带探针（只测耦合块消费，不依赖 SCF 收敛态）。"""
    ng_w = int(session.map_wave(0).ngmax)
    nband = int(session.nband)
    index = np.arange(nband * ng_w, dtype=np.float64)
    wfc = (np.sin(0.37 * index + 0.11) + 1j * np.cos(0.23 * index - 0.07)).reshape(
        nband, ng_w
    )
    session.push_wfc(0, wfc)
    return np.asarray(wfc, dtype=np.complex128)


def _nonlocal_stress_sum(
    session: Session, species_bag: list[dict], mapping, occupation: NDArray[np.float64]
) -> NDArray[np.float64]:
    """逐物种非局域应力 ⑤（threads 核消费驻留块）求和，返回 Voigt 6 分量。"""
    impl = session._impl
    kb_p = np.asarray(session.kb_p(0), dtype=np.complex128)
    occupied = np.asarray(session.wfc(0), dtype=np.complex128)[: occupation.size]
    offsets = mapping.type_column_offsets
    total = np.zeros(6, dtype=np.float64)
    for kappa, pseudopotential in enumerate(species_bag):
        begin, end = int(offsets[kappa]), int(offsets[kappa + 1])
        overlap = occupied @ np.conj(kb_p[:, begin:end])
        status, stress_6 = impl.stress_nonlocal(
            0, occupation, [_channels(pseudopotential)], overlap, int(kappa)
        )
        assert int(status) == 0
        total += np.asarray(stress_6, dtype=np.float64)
    return total


def _forces(
    session: Session,
    labels: NDArray[np.int32],
    angular_by_species: list[NDArray[np.int32]],
    presence: NDArray[np.uint8],
    occupation: NDArray[np.float64],
    alpha: float,
) -> NDArray[np.float64]:
    status, forces = session.forces(
        labels, angular_by_species, presence, [occupation], np.array([1.0]), float(alpha)
    )
    assert int(status) == 0
    return np.asarray(forces, dtype=np.float64)


def test_prepare_forces_reentry_same_offsets_preserves_kb_blocks_and_consumers() -> None:
    """25f-4a：threads 重入 allocate_forces（同偏移）保块内容；应力/力非局域项逐位一致且非零。"""
    silicon = read_upf(str(SI_PATH))
    hydrogen = read_upf(str(H_PATH))
    species_bag = [silicon, hydrogen]
    labels = np.asarray([0, 0, 1], dtype=np.int32)
    positions = np.asarray([[0.0, 0.0, 0.0], [2.7, 2.7, 2.7], [1.3, -0.7, 2.1]])
    k_cart = np.zeros((1, 3), dtype=np.float64)
    cell_size, cutoff = 16.0, 8.0
    session = _build_session(
        species_bag, labels, positions, k_cart, cell_size=cell_size, cutoff=cutoff
    )
    try:
        init_gplusk_ekin_kb(session, species_bag, labels, positions, k_cart)
        mapping = _species_mapping(species_bag, labels)
        context = session._impl._context
        blocks_before = [
            np.asarray(context.kb_c_block(kappa), dtype=np.float64).copy()
            for kappa in range(mapping.ntyp)
        ]
        assert any(np.any(block) for block in blocks_before), "耦合块须非零（否则无区分度）"
        ewald = _stage_stress(
            session, species_bag, labels, positions, cell_size=cell_size, cutoff=cutoff
        )
        occupation = np.asarray([1.0, 0.7, 0.4], dtype=np.float64)
        _push_probe_bands(session)
        angular_by_species = [_channels(pseudopotential) for pseudopotential in species_bag]
        radial_sizes = [int(np.asarray(pp["mesh"]["r"]).size) for pp in species_bag]
        presence = np.zeros(len(species_bag), dtype=np.uint8)
        stress_before = _nonlocal_stress_sum(session, species_bag, mapping, occupation)
        assert float(np.max(np.abs(stress_before))) > 1e-10, "应力非局域项须非零"
        force_before = _forces(
            session, labels, angular_by_species, presence, occupation, float(ewald["alpha"])
        )

        # nspin=2 _push_concatenated_bands 同形重入：同偏移 allocate_forces（不重推块）。
        session.allocate_forces(
            positions.shape[0],
            angular_by_species,
            radial_sizes,
            presence,
            labels,
            4.0 * cutoff,
        )
        for kappa in range(mapping.ntyp):
            np.testing.assert_array_equal(
                np.asarray(context.kb_c_block(kappa), dtype=np.float64), blocks_before[kappa]
            )
        stress_after = _nonlocal_stress_sum(session, species_bag, mapping, occupation)
        np.testing.assert_array_equal(stress_after, stress_before)
        assert float(np.max(np.abs(stress_after))) > 1e-10
        fill_forces_staging(session, species_bag, labels, positions)
        force_after = _forces(
            session, labels, angular_by_species, presence, occupation, float(ewald["alpha"])
        )
        np.testing.assert_array_equal(force_after, force_before)

        # coupling 被力核真实消费：清空驻留块后力必须改变（非局域 KB 项非零）。
        for kappa in range(mapping.ntyp):
            context.push_kb_c_block(kappa, np.zeros_like(blocks_before[kappa]))
        force_uncoupled = _forces(
            session, labels, angular_by_species, presence, occupation, float(ewald["alpha"])
        )
        delta = float(np.max(np.abs(force_uncoupled - force_before)))
        assert delta > 1e-10, f"零耦合力与基线差 {delta:.3e}（力核未消费驻留块）"
    finally:
        session.clean()


def test_prepare_forces_reentry_changed_offsets_clears_kb_blocks() -> None:
    """25f-4a：异偏移重入 allocate_forces（物种列秩变）⇒ 清零重划（须重 push 语义）。"""
    silicon = read_upf(str(SI_PATH))
    hydrogen = read_upf(str(H_PATH))
    species_bag = [silicon, hydrogen]
    labels = np.asarray([0, 0, 1], dtype=np.int32)
    positions = np.asarray([[0.0, 0.0, 0.0], [2.7, 2.7, 2.7], [1.3, -0.7, 2.1]])
    k_cart = np.zeros((1, 3), dtype=np.float64)
    cell_size, cutoff = 16.0, 8.0
    session = _build_session(
        species_bag, labels, positions, k_cart, cell_size=cell_size, cutoff=cutoff
    )
    try:
        init_gplusk_ekin_kb(session, species_bag, labels, positions, k_cart)
        mapping = _species_mapping(species_bag, labels)
        context = session._impl._context
        blocks_before = [
            np.asarray(context.kb_c_block(kappa), dtype=np.float64).copy()
            for kappa in range(mapping.ntyp)
        ]
        assert any(np.any(block) for block in blocks_before)
        # 物种 0（2 原子）/物种 1（1 原子）各改为单一 l=0 投影子 ⇒ 块秩 2 与 1（偏移变更）。
        changed_angular = [
            np.asarray([0], dtype=np.int32),
            np.asarray([0], dtype=np.int32),
        ]
        radial_sizes = [int(np.asarray(pp["mesh"]["r"]).size) for pp in species_bag]
        presence = np.zeros(len(species_bag), dtype=np.uint8)
        session.allocate_forces(
            positions.shape[0],
            changed_angular,
            radial_sizes,
            presence,
            labels,
            4.0 * cutoff,
        )
        assert int(context.kb_c_block_count) == 2
        shapes = [np.asarray(context.kb_c_block(kappa)).shape for kappa in range(2)]
        assert shapes == [(2, 2), (1, 1)], f"异偏移重划形状不符：{shapes}"
        for kappa in range(2):
            assert not np.any(np.asarray(context.kb_c_block(kappa))), "异偏移重入须清零"
    finally:
        session.clean()


def test_prepare_kb_reentry_clears_kb_blocks() -> None:
    """25f-4a：prepare_kb 重入仍清零重划（旧语义对齐：新 KB 分配 = 新上下文须重推）。"""
    silicon = read_upf(str(SI_PATH))
    hydrogen = read_upf(str(H_PATH))
    species_bag = [silicon, hydrogen]
    labels = np.asarray([0, 0, 1], dtype=np.int32)
    positions = np.asarray([[0.0, 0.0, 0.0], [2.7, 2.7, 2.7], [1.3, -0.7, 2.1]])
    k_cart = np.zeros((1, 3), dtype=np.float64)
    session = _build_session(
        species_bag, labels, positions, k_cart, cell_size=16.0, cutoff=8.0
    )
    try:
        init_gplusk_ekin_kb(session, species_bag, labels, positions, k_cart)
        mapping = _species_mapping(species_bag, labels)
        context = session._impl._context
        shapes_before = [
            np.asarray(context.kb_c_block(kappa)).shape for kappa in range(mapping.ntyp)
        ]
        assert all(np.any(np.asarray(context.kb_c_block(k))) for k in range(mapping.ntyp))
        session.allocate_kb(_flat_angular(mapping), 1)
        assert int(context.kb_c_block_count) == len(species_bag)
        shapes_after = [
            np.asarray(context.kb_c_block(kappa)).shape for kappa in range(mapping.ntyp)
        ]
        assert shapes_after == shapes_before, "prepare_kb 重入保留逐物种划分（仅内容清零）"
        for kappa in range(mapping.ntyp):
            assert not np.any(np.asarray(context.kb_c_block(kappa))), "prepare_kb 重入须清零"
        for kappa in range(mapping.ntyp):
            assert not np.any(np.asarray(context.kb_c_block(kappa))), "prepare_kb 重入须清零"
    finally:
        session.clean()
