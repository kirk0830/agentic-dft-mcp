"""25d-3b + 25f-2：径向槽族统一 / mapping 供序的正确性兼容门（threads 轨消费 pwproj F 组）。

被测四件事：

1. **β 升序门（mapping 构建期校验）**：UPF 解析器只保证 index 升序、不保证 l 非降；
   ``init_pwproj_tables`` / ``init_gplusk_ekin_kb``（KB 驻留链）把生成参数交给
   ``AtomicRadialFlattenedMapping``，l 下降或被不连续重复即 ``ValueError``（禁静默重排）；
2. **resample 消费拒绝门**（裁决④ pin A 路线）：``init_pwproj_tables(resample_q_max≠None)`` 后
   threads 的 kb_from_pwproj / forces / stress 消费入口明确拒绝（错误文案自描述重建 A 路线入口）；
3. **A 路线默认不被拒**：``resample_q_max=None`` 的表来源 = A 路线，同入口正常放行；
4. **threads 应力 pwproj_ready 守卫**：消费 F 组径向表的三个应力原语（local/nonlocal/nlcc）
   在未 ``allocate_pwproj`` 时明确报错（点明 ``allocate_pwproj``，不露 C++ prepare 原文）；
   另加 **应力行序门**：``angular_by_species`` 行序须等于 mapping 通道序（F 组通道表），乱序被拒。
"""

from __future__ import annotations

import numpy as np
import pytest

from si_fixtures import (
    PP_PATH,
    SI_ANGULAR,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_KWEIGHTS,
    SI_NBAND,
    SI_SPECIES_INDEX,
    make_session,
    read_upf,
)

from adm.session import Session, init_gplusk_ekin_kb, init_pwproj_tables
from adm.session._staging import _species_mapping
from adm.session._stress import allocate_stress, calc_stress


def _session_with_forces(upf: dict) -> Session:
    """setup + eigensolve/kb/rho/potential/forces（未 allocate_pwproj 的 threads session）。"""
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        2,
        [SI_ANGULAR],
        [int(np.asarray(upf["mesh"]["r"]).size)],
        np.zeros(1, dtype=np.uint8),
        SI_SPECIES_INDEX,
        SI_CUTOFF_RHO,
    )
    return session


def _descending_bag() -> dict:
    """构造解析器原序 l 下降的 β 袋（l=1 排到 l=0 之前）；UPF 解析器按 index 排序可产生。"""
    upf = read_upf(PP_PATH)
    betas = list(upf["nonlocal"]["beta"])
    descending = [beta for beta in betas if int(beta["angular_momentum"]) > 0] + [
        beta for beta in betas if int(beta["angular_momentum"]) == 0
    ]
    assert int(descending[0]["angular_momentum"]) > int(descending[-1]["angular_momentum"])
    bag = dict(upf)
    bag["nonlocal"] = dict(upf["nonlocal"], beta=descending)
    return bag


def test_beta_l_order_must_be_non_descending() -> None:
    """l 下降的 β 袋被 mapping 构建期拒绝（ValueError 指明物种/通道），禁静默排序掩盖行序差异。"""
    session = Session()
    try:
        session.setup(
            np.ravel(np.eye(3) * 12.0, order="C"), 4.0, np.zeros((1, 3), dtype=np.float64)
        )
        session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
        session.allocate_kb(SI_ANGULAR, 2)
        session.allocate_rho()
        session.allocate_potential()
        bag = _descending_bag()
        session.allocate_forces(
            2,
            [SI_ANGULAR],
            [int(np.asarray(bag["mesh"]["r"]).size)],
            np.zeros(1, dtype=np.uint8),
            SI_SPECIES_INDEX,
            4.0 * 4.0,
        )
        with pytest.raises(ValueError, match=r"物种 0 的 l 列表 .*非严格升序"):
            init_pwproj_tables(session, [bag])
    finally:
        session.clean()


def test_species_mapping_builder_rejects_descending_bag() -> None:
    """参考环/装配层轨无关构建入口同门：l 下降的 β 袋直接 ``ValueError``（三轨同形）。"""
    bag = _descending_bag()
    with pytest.raises(ValueError, match=r"物种 0 的 l 列表 .*非严格升序"):
        _species_mapping([bag], SI_SPECIES_INDEX)


def test_kb_resident_chain_hits_beta_order_gate() -> None:
    """KB 驻留初始化同链（init_gplusk_ekin_kb → init_pwproj_tables）同样命中 mapping l 升序门。"""
    session = Session()
    try:
        session.setup(
            np.ravel(np.eye(3) * 12.0, order="C"), 4.0, np.zeros((1, 3), dtype=np.float64)
        )
        session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
        session.allocate_kb(SI_ANGULAR, 2)
        session.allocate_rho()
        session.allocate_potential()
        bag = _descending_bag()
        session.allocate_forces(
            2,
            [SI_ANGULAR],
            [int(np.asarray(bag["mesh"]["r"]).size)],
            np.zeros(1, dtype=np.uint8),
            SI_SPECIES_INDEX,
            4.0 * 4.0,
        )
        positions = np.array([[0.0, 0.0, 0.0], [2.7, 2.7, 2.7]], dtype=np.float64)
        with pytest.raises(ValueError, match="非严格升序"):
            init_gplusk_ekin_kb(
                session, [bag], SI_SPECIES_INDEX, positions, np.zeros((1, 3), dtype=np.float64)
            )
    finally:
        session.clean()


def test_non_adjacent_repeated_beta_l_is_rejected() -> None:
    """同 l 不连续重复（l=[0,1,0]）被拒：mapping 构建期不排序，禁静默归并/重排。"""
    upf = read_upf(PP_PATH)
    betas = list(upf["nonlocal"]["beta"])
    s_betas = [beta for beta in betas if int(beta["angular_momentum"]) == 0]
    p_betas = [beta for beta in betas if int(beta["angular_momentum"]) == 1]
    assert s_betas and p_betas
    repeated = [s_betas[0], p_betas[0], s_betas[0]]
    assert [int(beta["angular_momentum"]) for beta in repeated] == [0, 1, 0]
    bag = dict(upf)
    bag["nonlocal"] = dict(upf["nonlocal"], beta=repeated)
    session = Session()
    try:
        session.setup(
            np.ravel(np.eye(3) * 12.0, order="C"), 4.0, np.zeros((1, 3), dtype=np.float64)
        )
        session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
        session.allocate_kb(SI_ANGULAR, 2)
        session.allocate_rho()
        session.allocate_potential()
        session.allocate_forces(
            2,
            [SI_ANGULAR],
            [int(np.asarray(bag["mesh"]["r"]).size)],
            np.zeros(1, dtype=np.uint8),
            SI_SPECIES_INDEX,
            4.0 * 4.0,
        )
        with pytest.raises(ValueError, match=r"物种 0 的 l 列表 .*非严格升序"):
            init_pwproj_tables(session, [bag])
    finally:
        session.clean()


def test_resampled_tables_rejected_by_threads_consumers() -> None:
    """resample_q_max≠None 后：kb_from_pwproj / forces / stress 消费入口都明确拒绝。"""
    upf = read_upf(PP_PATH)
    session = _session_with_forces(upf)
    try:
        init_pwproj_tables(session, [upf], resample_q_max=6.0)
        allocate_stress(session, 0.2)
        impl = session._impl
        with pytest.raises(RuntimeError, match="resample_q_max"):
            impl.forces(
                SI_SPECIES_INDEX,
                [SI_ANGULAR],
                np.zeros(1, dtype=np.uint8),
                [np.full(SI_NBAND, 2.0)],
                SI_KWEIGHTS,
                0.2,
            )
        with pytest.raises(RuntimeError, match="resample_q_max"):
            impl.stress_kinetic(0, np.zeros(SI_NBAND))
        with pytest.raises(RuntimeError, match="resample_q_max"):
            impl.stress_nonlocal(
                0,
                np.zeros(SI_NBAND),
                [SI_ANGULAR],
                np.zeros((SI_NBAND, 8), dtype=np.complex128),
            )
        with pytest.raises(RuntimeError, match="resample_q_max"):
            impl.stress_local(0.0)
        with pytest.raises(RuntimeError, match="resample_q_max"):
            impl.stress_nlcc(0.0)
        with pytest.raises(RuntimeError, match="resample_q_max"):
            calc_stress(
                session,
                [np.zeros(SI_NBAND)],
                SI_KWEIGHTS,
                {"hartree": 0.0, "xc": 0.0, "vloc": 0.0},
                [SI_ANGULAR],
                ewald={},
            )
        positions = np.array([[0.0, 0.0, 0.0], [2.7, 2.7, 2.7]], dtype=np.float64)
        with pytest.raises(RuntimeError, match="resample_q_max"):
            init_gplusk_ekin_kb(
                session, [upf], SI_SPECIES_INDEX, positions, np.zeros((1, 3), dtype=np.float64)
            )
        # 拒绝文案自描述：点名回 A 路线重建表的入口。
        with pytest.raises(RuntimeError, match=r"init_pwproj_tables\(\.\.\., resample_q_max=None\)"):
            impl.forces(
                SI_SPECIES_INDEX,
                [SI_ANGULAR],
                np.zeros(1, dtype=np.uint8),
                [np.full(SI_NBAND, 2.0)],
                SI_KWEIGHTS,
                0.2,
            )
    finally:
        session.clean()


def test_a_route_tables_pass_the_gate() -> None:
    """resample_q_max=None（A 路线）不被 resample 门拒；重调 A 路线表可解除拒绝。"""
    upf = read_upf(PP_PATH)
    session = _session_with_forces(upf)
    try:
        init_pwproj_tables(session, [upf], resample_q_max=6.0)
        allocate_stress(session, 0.2)
        with pytest.raises(RuntimeError, match="resample_q_max"):
            session._impl.stress_kinetic(0, np.zeros(SI_NBAND))
        init_pwproj_tables(session, [upf], resample_q_max=None)
        allocate_stress(session, 0.2)
        status, stress_6 = session._impl.stress_kinetic(0, np.zeros(SI_NBAND))
        assert int(status) == 0, f"stress_kinetic 返回非 OK：{status}"
        assert np.asarray(stress_6).shape == (6,)
    finally:
        session.clean()


def test_radial_stress_primitives_require_allocate_pwproj() -> None:
    """未 allocate_pwproj：消费 F 组径向表的三个应力原语报错点明 allocate_pwproj。"""
    upf = read_upf(PP_PATH)
    session = _session_with_forces(upf)
    try:
        allocate_stress(session, 0.2)
        impl = session._impl
        for name, call in {
            "stress_nonlocal": lambda: impl.stress_nonlocal(
                0, np.zeros(SI_NBAND), [SI_ANGULAR], np.zeros((SI_NBAND, 1), dtype=np.complex128)
            ),
            "stress_local": lambda: impl.stress_local(0.0),
            "stress_nlcc": lambda: impl.stress_nlcc(0.0),
        }.items():
            with pytest.raises(RuntimeError) as caught:
                call()
            message = str(caught.value)
            assert name in message and "allocate_pwproj" in message, message
            assert "prepare_stress" not in message, message
    finally:
        session.clean()


def test_stress_nonlocal_rejects_row_order_mismatch() -> None:
    """应力 angular_by_species 行序须等于 mapping 通道序（F 组通道表）；同长度乱序 ValueError。"""
    upf = read_upf(PP_PATH)
    session = _session_with_forces(upf)
    try:
        init_pwproj_tables(session, [upf])
        allocate_stress(session, 0.2)
        reversed_angular = np.asarray(list(reversed(SI_ANGULAR)), dtype=np.int32)
        assert not np.array_equal(reversed_angular, SI_ANGULAR)
        with pytest.raises(ValueError, match="mapping 通道序"):
            session._impl.stress_nonlocal(
                0,
                np.zeros(SI_NBAND),
                [reversed_angular],
                np.zeros((SI_NBAND, 8), dtype=np.complex128),
            )
    finally:
        session.clean()
