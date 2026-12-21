"""25e-3a：KB 耦合逐物种块观测面（``kb_c_block``）+ 分块消费（能量 / 表达式组合 / 操作数契约）。

被钉的四件事（ADR-0055 D2/D3 用户裁决「观测也删，全迁分块」）：

1. **公开块观测面**：threads facade ``kb_c_block(kappa)`` 只读块视图 / ``kb_c_block_count`` /
   ``kb_c_block_offsets`` 与 25f-4 块契约一致（多物种：块非零且偏移首尾相接至 ``kb_rank``）；
2. **能量装配分块收缩**：``adm.session._reduce._band_energies`` 逐物种块
   ``becp_κ† D_κ becp_κ`` vs 全矩阵一次收缩 ≤1e-12（禁全矩阵重建）；
3. **表达式参考组合分块施加**：``compose_hpsi`` 的 KB 项消费逐物种块 vs 全矩阵 ``hpsi_kb``
   ≤1e-12；numpy 分块核 ``hpsi_kb_blocks`` 单块逐位等于全矩阵核、多块数学等价；
4. **自定义项操作数契约**：``CUSTOM_OPERANDS`` 的 ``kb_c`` → ``kb_c_block``（物种索引块操作数）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001  (先于 adm，与既有 session 测试同一导入顺序)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.scf.hamiltonian import hpsi_kb, hpsi_kb_blocks  # noqa: E402
from adm.scf.run_scf._eigensolve import EigensolverStrategy  # noqa: E402
from adm.scf.run_scf._energy import _calc_nonlocal_energy  # noqa: E402
from adm.session import Session, fill_forces_staging, init_gplusk_ekin_kb  # noqa: E402
from adm.session._expression_compose import compose_hpsi  # noqa: E402
from adm.session._expression_custom import (  # noqa: E402
    CUSTOM_OPERANDS,
    GROUP_OF_OPERAND,
    operand_value,
)
from adm.session._kb_blocks import kb_c_block_layout  # noqa: E402
from adm.session._reduce import _band_energies  # noqa: E402
from adm.session._reference import _flat_angular  # noqa: E402
from adm.session._staging import _species_mapping  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data"
SI_PATH = DATA_DIR / "Si.pz-n-nc.UPF"
H_PATH = DATA_DIR / "H.LDA.UPF"

#: 块收缩 vs 全矩阵对照的相对容差门（硬门；数学等价，仅归约序差）。
BLOCK_TOL = 1e-12


def _channels(pseudopotential: dict) -> np.ndarray:
    """UPF β → 逐通道角动量 l（按 (l, ζ) 升序；与 staging 备料同规则）。"""
    zeta_by_l: dict[int, int] = {}
    parsed: list[tuple[int, int]] = []
    for beta in pseudopotential["nonlocal"]["beta"]:
        angular = int(beta["angular_momentum"])
        zeta = int(zeta_by_l.get(angular, 0))
        zeta_by_l[angular] = zeta + 1
        parsed.append((angular, zeta))
    parsed.sort()
    return np.asarray([angular for angular, _ in parsed], dtype=np.int32)


def _multi_species_session() -> Session:
    """Si + H 多物种 threads 会话（驻留块就绪：2 个 ``D_κ`` 块，块宽不同）。"""
    species_bag = [read_upf(str(SI_PATH)), read_upf(str(H_PATH))]
    labels = np.asarray([0, 0, 1], dtype=np.int32)
    positions = np.asarray([[0.0, 0.0, 0.0], [2.7, 2.7, 2.7], [1.3, -0.7, 2.1]])
    k_cart = np.asarray([[0.0, 0.0, 0.0], [0.31, -0.47, 0.23]], dtype=np.float64)
    cell_size = 16.0
    cutoff = 8.0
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
        positions.shape[0], angular_by_species, radial_sizes, presence, labels, 4.0 * cutoff
    )
    fill_forces_staging(session, species_bag, labels, positions)
    init_gplusk_ekin_kb(session, species_bag, labels, positions, k_cart)
    return session


def _deviation(actual: object, reference: object) -> float:
    """相对偏差 ``max|Δ| / max|reference|``（参考非零由用例保证）。"""
    left = np.asarray(actual)
    right = np.asarray(reference)
    scale = float(np.max(np.abs(right)))
    assert scale > 0.0, "参考为零 ⇒ 对照没有区分度"
    return float(np.max(np.abs(left - right))) / scale


@pytest.fixture()
def multi_session():
    session = _multi_species_session()
    try:
        yield session
    finally:
        session.clean()
        session.close()


def test_threads_kb_c_block_accessor_matches_observation_and_layout(multi_session) -> None:
    """公开块观测面：只读块视图 + count + offsets = 25f-4 块契约；块 = 观测的物种对角块。"""
    session = multi_session
    mapping = _species_mapping([read_upf(str(SI_PATH)), read_upf(str(H_PATH))], np.asarray([0, 0, 1]))
    expected_offsets = [int(value) for value in mapping.type_column_offsets]
    assert int(session.kb_c_block_count) == len(expected_offsets) - 1 == 2
    offsets = [int(value) for value in session.kb_c_block_offsets()]
    assert offsets == expected_offsets
    assert offsets[-1] == int(session.kb_rank)
    blocks, layout_offsets = kb_c_block_layout(session)
    assert layout_offsets == offsets
    for kappa, block in enumerate(blocks):
        width = offsets[kappa + 1] - offsets[kappa]
        assert block.shape == (width, width)
        assert np.any(block), "块内容须非零（否则对照没有区分度）"
        view = session.kb_c_block(kappa)
        assert view.flags.writeable is False, "kb_c_block 是只读观测 accessor"
        np.testing.assert_array_equal(np.asarray(view), block)
    # 线程实现对象同名访问器同形（facade 与线程实现同源）。
    np.testing.assert_array_equal(
        np.asarray(session._impl.kb_c_block(1)), blocks[1]
    )


def test_blockwise_nonlocal_energy_matches_full_matrix(multi_session) -> None:
    """能量装配逐物种块收缩 vs 全矩阵一次收缩 ≤1e-12（块外零项不物化）。"""
    session = multi_session
    nk = int(session.nk)
    rng = np.random.default_rng(20261216)
    for ik in range(nk):
        shape = np.asarray(session.wfc(ik)).shape
        session.push_wfc(ik, rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        session.push_evals(ik, rng.random(np.asarray(session.evals(ik)).shape))
    occupations = [np.full(6, 2.0) for _ in range(nk)]
    counts = [3 for _ in range(nk)]
    kweights = np.ones(nk, dtype=np.float64)
    _kinetic, block_energy, _band = _band_energies(
        session, occupations, counts, kweights
    )
    evecs_all = [session.wfc(ik).T for ik in range(nk)]
    # 25e-3b：全矩阵观测已删 ⇒ 测试侧从公开块 + 偏移拼全矩阵作全矩阵核参照（对照组）。
    blocks, offsets = kb_c_block_layout(session)
    full_coupling = np.zeros((int(session.kb_rank), int(session.kb_rank)), dtype=np.float64)
    for kappa, block in enumerate(blocks):
        span = slice(offsets[kappa], offsets[kappa + 1])
        full_coupling[span, span] = block
    full_energy = _calc_nonlocal_energy(
        [(session.kb_p(ik), full_coupling) for ik in range(nk)],
        evecs_all,
        occupations,
        counts,
        kweights,
        float(session.volume),
        EigensolverStrategy.MATRIX_FREE,
    )
    deviation = _deviation(block_energy, full_energy)
    print(f"[block-energy] full={full_energy!r} block={block_energy!r} rel={deviation:.3e}")
    assert abs(full_energy) > 1e-6, "参考能量过零 ⇒ 对照没有区分度"
    assert deviation <= BLOCK_TOL, f"块收缩 vs 全矩阵偏差 {deviation:.3e}"


def test_compose_hpsi_kb_blocks_matches_full_matrix_kernel(multi_session) -> None:
    """表达式参考组合的 KB 项逐物种分块施加 vs 全矩阵 ``hpsi_kb`` ≤1e-12。"""
    session = multi_session
    rng = np.random.default_rng(20261217)
    ng = int(np.asarray(session.kinetic(0)).size)
    batch = rng.standard_normal((3, ng)) + 1j * rng.standard_normal((3, ng))
    blocks, offsets = kb_c_block_layout(session)
    full_coupling = np.zeros((int(session.kb_rank), int(session.kb_rank)), dtype=np.float64)
    for kappa, block in enumerate(blocks):
        span = slice(offsets[kappa], offsets[kappa + 1])
        full_coupling[span, span] = block
    blockwise = compose_hpsi(session, 0, batch, ["kb"])
    reference = hpsi_kb(batch, session.kb_p(0), full_coupling, float(session.volume))
    deviation = _deviation(blockwise, reference)
    print(f"[compose-kb] max|Δ|={float(np.max(np.abs(blockwise - reference))):.3e} rel={deviation:.3e}")
    assert float(np.max(np.abs(reference))) > 1e-6
    assert deviation <= BLOCK_TOL
    single = hpsi_kb_blocks(batch, session.kb_p(0), blocks, offsets, float(session.volume))
    np.testing.assert_array_equal(single, blockwise)


def test_hpsi_kb_blocks_kernel_single_block_bitwise_and_guards() -> None:
    """numpy 分块核：单块逐位等于全矩阵核；多块相对全矩阵 ≤1e-12；块形状/偏移守卫。"""
    rng = np.random.default_rng(20261218)
    ng, nbands = 40, 4
    offsets = [0, 5, 12]
    blocks = [rng.standard_normal((width, width)) for width in (5, 7)]
    projectors = rng.standard_normal((ng, offsets[-1])) + 1j * rng.standard_normal((ng, offsets[-1]))
    batch = rng.standard_normal((nbands, ng)) + 1j * rng.standard_normal((nbands, ng))
    volume = 123.0
    full = np.zeros((offsets[-1], offsets[-1]), dtype=np.float64)
    for kappa, block in enumerate(blocks):
        span = slice(offsets[kappa], offsets[kappa + 1])
        full[span, span] = block
    blockwise = hpsi_kb_blocks(batch, projectors, blocks, offsets, volume)
    reference = hpsi_kb(batch, projectors, full, volume)
    deviation = _deviation(blockwise, reference)
    assert deviation <= BLOCK_TOL
    # 单块（整秩）逐位等于全矩阵核。
    single = hpsi_kb_blocks(batch, projectors, [full], [0, int(full.shape[0])], volume)
    np.testing.assert_array_equal(single, reference)
    # 扁平块（rank_κ² 行主序）与二维块同值。
    flat = hpsi_kb_blocks(batch, projectors, [b.reshape(-1) for b in blocks], offsets, volume)
    np.testing.assert_array_equal(flat, blockwise)
    # 权重/偏移守卫：块长/块数/末项不符即 ValueError（禁静默错位）。
    with pytest.raises(ValueError):
        hpsi_kb_blocks(batch, projectors, blocks, [0, 5], volume)
    with pytest.raises(ValueError):
        hpsi_kb_blocks(batch, projectors, [blocks[0]], [0, offsets[-1]], volume)
    with pytest.raises(ValueError):
        hpsi_kb_blocks(batch, projectors, blocks, [0, 5, 11], volume)


def test_kb_c_block_is_the_custom_operand_instead_of_full_matrix() -> None:
    """表达式操作数契约：``kb_c`` 全矩阵操作数 → 逐物种块操作数 ``kb_c_block``（物种索引）。"""
    assert "kb_c_block" in CUSTOM_OPERANDS and "kb_c" not in CUSTOM_OPERANDS
    spec = CUSTOM_OPERANDS["kb_c_block"]
    assert spec.get("species") is True and spec["kpoint"] is False
    assert spec["dtype"] == "float64" and spec["units"] == "Hartree"
    assert GROUP_OF_OPERAND["kb_c_block"] == "kb"
    assert "kb_c" not in GROUP_OF_OPERAND

    class _BlockHost:
        kb_rank = 7
        kb_c_block_count = 2

        @staticmethod
        def kb_c_block(kappa: int = 0) -> np.ndarray:
            return np.eye(5 if int(kappa) == 0 else 2) * (int(kappa) + 1)

        @staticmethod
        def kb_c_block_offsets() -> list[int]:
            return [0, 5, 7]

    exported = operand_value(_BlockHost(), "kb_c_block", 0, None)
    expected = np.concatenate(
        [np.eye(5).reshape(-1), (2.0 * np.eye(2)).reshape(-1)]
    )
    np.testing.assert_array_equal(np.asarray(exported), expected)
