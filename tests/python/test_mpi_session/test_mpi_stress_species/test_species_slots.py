"""解析应力多物种 MPI 轨：腿 4（逐物种槽位语义与 wire 守卫，接口先行，无 SCF）。

原 ``tests/python/test_mpi_session/test_mpi_stress_species.py`` 的腿 4 段（ADR-0028 §3 包化拆分，
纯搬移：断言 / 容差 / 参数化 / 参考数据一字未改）。期望值来源与共享常量 / helper 见包级
:mod:`conftest`。

运行（先导出伪根前缀，见 ``conftest.py`` 模块文档）：
    P=$HOME/data/micromamba/envs/adm-deps
    PATH=$P/bin:$PATH \\
    LD_LIBRARY_PATH=$P/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu/openblas-pthread \\
    OPAL_PREFIX=$P micromamba run -n abk-py python -m pytest \\
        tests/python/test_mpi_session/test_mpi_stress_species/test_species_slots.py
"""

from __future__ import annotations

import numpy as np
import pytest
from mpi_scf_cases import (
    SI_ANGULAR,
    SI_CUTOFF_HARTREE,
    mpi_session,
    prepare_si_session,
)

from test_scf.conftest import H_PP_PATH
from test_session.si_fixtures import PP_PATH, SI_EXPANSION, SI_NBAND, read_upf

from adm.rpc import ops
from adm.scf import calc_structure_factor
from adm.scf.stress_analytic import ewald_reference
from adm.session import (
    Session,
    allocate_stress,
    init_pwproj_tables,
    init_stress_staging,
)
from adm.session._layout import mesh_point_count
from adm.session._mpi.transport import RpcStatusError
from adm.session._reference import _angular_by_species, _flat_angular
from adm.session._staging import _species_mapping
from adm.session._stress import stress_g_cart_rows
from adm.session._stress_species import _species_columns


# --------------------------------------------- 腿 4：逐物种槽位语义（接口先行，无 SCF）
SHAPE_CELL = np.array([[8.0, 0.0, 0.0], [1.0, 9.0, 0.0], [0.3, 0.7, 10.0]])
SHAPE_CUTOFF = 20.0


def _shape_case():
    """3 原子 2 物种（H 2 原子 + Si 1 原子）：逐物种宽度不同且一个物种多原子。"""
    fractional = np.array([[0.05, 0.07, 0.09], [0.55, 0.42, 0.31], [0.28, 0.66, 0.75]])
    bags = [read_upf(str(H_PP_PATH)), read_upf(str(PP_PATH))]
    return fractional @ SHAPE_CELL, bags, np.array([0, 0, 1], dtype=np.int32)


def _shape_charges(bags, index) -> np.ndarray:
    return np.array([float(bags[int(kappa)]["header"]["z_valence"]) for kappa in index])


def _shape_ewald(positions, bags, index) -> dict:
    volume = float(abs(np.linalg.det(SHAPE_CELL)))
    return ewald_reference(
        SHAPE_CELL, positions, _shape_charges(bags, index), SHAPE_CUTOFF, volume
    )


def _prepare_shape(session: Session, positions, bags, index) -> None:
    """setup + 五组备料（含 forces 的逐物种槽位）+ pwproj F 组，但**不**跑 SCF（纯 staging 形状测）。

    25e-1b：server ``PREPARE_STRESS`` 增 pwproj_ready wire 时序门（应力径向表消费 F 组），
    故 allocate_stress 前须先备 pwproj A 路线表。
    """
    angular = _angular_by_species(bags)
    session.setup(SHAPE_CELL.ravel(), SHAPE_CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(_flat_angular(_species_mapping(bags, index)), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        positions.shape[0],
        angular,
        [bag["mesh"]["r"].size for bag in bags],
        np.array([bag["nlcc"] is not None for bag in bags], dtype=np.uint8),
        index,
        4.0 * SHAPE_CUTOFF,
    )
    init_pwproj_tables(session, bags)


def _stage_shape(session, bags, positions, index, *, use_nlcc=False, rho_core_grid=None) -> None:
    """形状测统一从**公开分派**进（``species_index`` 关键字）：与生产调用同一条路。"""
    init_stress_staging(
        session,
        bags,
        positions,
        _shape_charges(bags, index),
        _shape_ewald(positions, bags, index),
        use_nlcc=use_nlcc,
        rho_core_grid=rho_core_grid,
        species_index=index,
    )


@pytest.mark.parametrize("ranks", (1, 2))
def test_staging_slots_pin_per_species_semantics(ranks) -> None:
    """逐物种槽位（wire 索引槽 = 物种序号）：标量定尺 + 逐物种表落点一一对应。

    用**非平凡**的逐物种 ``D_κ`` 探针（25e-3b 起经 ``push_kb_c_block`` 直推）与
    ``positions_κ``/``Z_κ``/``S_κ`` 的形状同时钉住"索引槽没串位"：``PUSH_FIELD``/``FETCH_FIELD``
    任一处把 ``kappa`` 当 ``-1`` 或错序都会红。
    """
    positions, bags, index = _shape_case()
    with mpi_session(ranks) as session:
        _prepare_shape(session, positions, bags, index)
        impl = session._impl
        widths = [
            sum(2 * int(beta["angular_momentum"]) + 1 for beta in bag["nonlocal"]["beta"])
            for bag in bags
        ]
        ranks_k = [
            int(positions[index == kappa].shape[0]) * widths[kappa] for kappa in range(len(bags))
        ]
        probes = [
            (np.arange(rank * rank, dtype=np.float64) + 0.5 + kappa).reshape(rank, rank)
            for kappa, rank in enumerate(ranks_k)
        ]
        for kappa, probe in enumerate(probes):
            impl.push_kb_c_block(kappa, probe.reshape(-1))
        allocate_stress(session, float(_shape_ewald(positions, bags, index)["alpha"]))
        assert int(impl.stress_nspecies) == len(bags)
        _stage_shape(
            session,
            bags,
            positions,
            index,
            use_nlcc=True,
            rho_core_grid=np.zeros(mesh_point_count(session)),
        )
        g_rows = stress_g_cart_rows(session)
        offsets = np.concatenate(([0], np.cumsum(ranks_k)))
        for kappa, bag in enumerate(bags):
            subset = positions[index == kappa]
            width = sum(2 * int(beta["angular_momentum"]) + 1 for beta in bag["nonlocal"]["beta"])
            slot_rank = int(ranks_k[kappa])
            assert int(impl.stress_species_projector_count(kappa)) == len(
                bag["nonlocal"]["beta"]
            )
            assert int(impl.stress_species_radial_size(kappa)) == bag["mesh"]["r"].size
            assert slot_rank == subset.shape[0] * width
            structure = np.asarray(impl.stress_structure_factor(kappa))
            assert np.array_equal(structure, calc_structure_factor(g_rows, subset))
            assert structure[0].real == float(subset.shape[0])  # 逐物种求和 ⇒ G=0 处 = 该物种原子数
            assert np.array_equal(np.asarray(impl.stress_positions(kappa)).reshape(-1, 3), subset)
            assert float(np.asarray(impl.stress_valence_charge(kappa)).ravel()[0]) == float(
                bag["header"]["z_valence"]
            )
            assert np.array_equal(
                np.asarray(impl.stress_local_radial(kappa)), np.asarray(bag["local"])
            )
            block = np.asarray(impl.kb_c_block(kappa), dtype=np.float64).reshape(slot_rank, slot_rank)
            # 25e-3b：E 组 coupling 槽已删；驻留块落点须与逐物种探针逐位一致。
            assert np.array_equal(block, probes[kappa]), (
                f"物种 {kappa} 的驻留耦合块落点与探针不符（索引槽串位？）"
            )
            assert np.any(block)  # 探针非平凡 ⇒ D_κ 的落点真的有区分度
            assert np.any(np.asarray(impl.stress_core_radial(kappa))) == (bag["nlcc"] is not None)
        assert int(offsets[-1]) == np.asarray(session.kb_p(0)).shape[1]
        assert [(block.start, block.stop) for block in _species_columns(impl, len(bags))] == [
            (int(offsets[kappa]), int(offsets[kappa + 1])) for kappa in range(len(bags))
        ]
        # 跨物种隔离：重写物种 1 的三张结构表 + 驻留耦合块，物种 0 的槽必须逐位不变。
        keep = {
            name: np.asarray(getattr(impl, name)(0)).copy()
            for name in ("stress_positions", "stress_valence_charge", "kb_c_block")
        }
        session.push_stress_positions(1, np.full(3, 7.0))
        session.push_stress_valence_charge(1, 11.0)
        impl.push_kb_c_block(1, np.full(int(ranks_k[1]) ** 2, 13.0))
        for name, expected in keep.items():
            assert np.array_equal(np.asarray(getattr(impl, name)(0)), expected), name
        assert np.allclose(np.asarray(impl.stress_positions(1)), 7.0)
        assert float(np.asarray(impl.stress_valence_charge(1)).ravel()[0]) == 11.0
        assert np.allclose(np.asarray(impl.kb_c_block(1)), 13.0)


def test_wire_nspecies_guard_and_kappa_bounds() -> None:
    """wire 的两个新守卫（都可恢复，杀不死 server）：

    (a) ``PREPARE_STRESS`` 的 ``nspecies`` 须 ≥ 1 且等于 ``PREPARE_FORCES`` 的物种数（槽位定尺同域）；
    (b) 逐物种应力原语的 ``kappa`` 越界 ⇒ ``BAD_REQUEST``（不许静默读写别的物种的槽）。
    """
    with mpi_session(1) as session:
        prepare_si_session(session)
        impl = session._impl
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        alpha = float(
            ewald_reference(
                cell, positions, charges, SI_CUTOFF_HARTREE, float(session.volume)
            )["alpha"]
        )
        with pytest.raises(RpcStatusError, match="至少为 1"):
            impl._open(ops.OP_PREPARE_STRESS, [alpha, 0])
        with pytest.raises(RpcStatusError, match="须等于 PREPARE_FORCES 的物种数"):
            impl._open(ops.OP_PREPARE_STRESS, [alpha, 2])
        impl.allocate_stress(alpha)  # 两次 BAD_REQUEST 之后仍可用（可恢复，不是致命协议错）
        with pytest.raises(RpcStatusError, match="物种序号越界"):
            impl.stress_local(0.0, 1)
        with pytest.raises(RpcStatusError, match="物种序号越界"):
            impl.stress_nonlocal(
                0,
                np.zeros(SI_NBAND, dtype=np.float64),
                [SI_ANGULAR],
                np.zeros(1, dtype=np.complex128),
                1,
            )
        _status, stress_6 = impl.stress_local(0.0, 0)
        assert np.asarray(stress_6).shape == (6,)
