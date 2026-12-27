"""U1 收尾：干净非盒 ``init_vloc_lr_g`` 原语自足门（threads 轨；ADR-0087 A2 / ADR-0056）。

覆盖：
  - 不调用 ``allocate_boxes``/``init_box_cache``/``allocate_kb``/``init_pwproj_tables``，
    仅最小前置即跑通 ``mask`` / ``erf`` / ``erfc``；
  - 非盒 ``mask``（同 eta/rc）与盒 S1 复用路径逐值一致；
  - ``erfc`` 别名归一（同 key / 同 ``build_count`` / 逐位一致）、改 ``beta_er`` / ``method`` 重算；
  - ``vloc_sr_radial_tables`` / ``eval_vloc_sr_on_points`` 与纯函数逐位一致；
  - ``inspect_field`` / ``push_field`` 显式读写；盒消费路径禁止混用非盒 ``vloc_lr_g``；
  - 缺真实前置时错误明确列出缺失步骤（可恢复，不崩进程）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm.io import read_upf  # noqa: E402
from adm.mcp import SessionRegistry, inspect_field, push_field  # noqa: E402
from adm.scf import eval_vloc_sr_on_points  # noqa: E402
from adm.ao.vloc import eval_vloc_on_points  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_pwproj_tables,
    init_vloc_lr_g,
    set_positions_charges,
    vloc_lr_g_descriptor,
)
from adm.session._vloc_lr import require_vloc_lr_g  # noqa: E402
from adm.session._vloc_params import normalize_vloc_method  # noqa: E402
from resident_blocks_cases import (  # noqa: E402
    CUTOFF,
    ETA,
    LATTICE,
    POSITIONS,
    RC,
    SI_UPF,
    prepare,
    vloc_g_c,
)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(SI_UPF)


def _nobox_session(upf: dict) -> Session:
    """最小非盒前置：setup + allocate_eigensolve + allocate_forces + set_positions_charges
    + allocate_potential + vloc_g push；**不建盒、不 KB、不 pwproj**。
    """
    session = Session()
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    species = np.zeros(POSITIONS.shape[0], dtype=np.int32)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_forces(
        POSITIONS.shape[0], [angular], [nmesh], np.array([0], dtype=np.uint8), species, 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0], dtype=np.float64))
    session.allocate_potential()
    session.push_vloc_g(vloc_g_c(session, [upf], POSITIONS, species))
    return session


def test_clean_nobox_three_methods_and_erfc_alias(si_upf: dict) -> None:
    """干净非盒会话三 method 全通；mask 与盒 S1 同源逐值一致；erfc 别名同 key。"""
    session = _nobox_session(si_upf)
    try:
        assert session.box_cache_ready is False
        mask_rc = 4.0
        mask_desc = init_vloc_lr_g(
            session, "mask", eta=ETA, mask_rc=mask_rc, species_bag=[si_upf]
        )
        assert mask_desc["v_sr_source"] == "unified"
        assert mask_desc["method"] == "mask"
        assert mask_desc["build_count"] == 1
        # 与盒路径同 eta/rc 对拍（盒 S1 复用路径）
        boxed = Session()
        prepare(
            boxed, [si_upf], POSITIONS, np.zeros(1, dtype=np.int32),
            rc=np.array([mask_rc], dtype=np.float64),
        )
        try:
            boxed.init_vloc_lr_g("mask")
            worst = float(np.max(np.abs(session.vloc_lr_g() - boxed.vloc_lr_g())))
            print(f"NOBOX_MASK_VS_BOX_WORST {worst:.6e}")
            assert worst < 1e-11
        finally:
            boxed.close()
        # 非法 method 可恢复
        with pytest.raises(ValueError, match="method"):
            init_vloc_lr_g(session, "bogus")
        # erfc 别名归一 ⇒ 同 key / 同 build_count / 逐位相等
        erf_desc = init_vloc_lr_g(session, "erf", species_bag=[si_upf])
        assert erf_desc["method"] == "erf"
        assert erf_desc["build_count"] == 2
        erf_table = session.vloc_lr_g().copy()
        erfc_desc = init_vloc_lr_g(session, "erfc", species_bag=[si_upf])
        assert erfc_desc["method"] == "erf"
        assert erfc_desc["requested_method"] == "erfc"
        assert erfc_desc["build_count"] == 2
        assert erfc_desc["key"] == erf_desc["key"]
        assert session.vloc_lr_g().tobytes() == erf_table.tobytes()
        # 改 beta_er ⇒ key 变并重算
        beta_desc = init_vloc_lr_g(session, "erf", beta_er=0.8, species_bag=[si_upf])
        assert beta_desc["build_count"] == 3 and beta_desc["key"] != erf_desc["key"]
        assert np.max(np.abs(session.vloc_lr_g() - erf_table)) > 1e-6
        # 改 method 回 mask ⇒ 重算
        back_desc = init_vloc_lr_g(
            session, "mask", eta=ETA, mask_rc=mask_rc, species_bag=[si_upf]
        )
        assert back_desc["build_count"] == 4 and back_desc["method"] == "mask"
        assert vloc_lr_g_descriptor(session)["build_count"] == 4
    finally:
        session.close()


def test_nobox_radial_tables_data_plane_and_box_guard(si_upf: dict) -> None:
    """显式读回/点值/纯函数逐位一致；inspect_field/push_field 正常；盒消费拒绝混用。"""
    session = _nobox_session(si_upf)
    try:
        init_vloc_lr_g(session, "erf", species_bag=[si_upf])
        tables = session.vloc_sr_radial_tables()
        points = np.array([[0.7, 0.9, 1.1], [3.2, 2.1, 0.4]], dtype=np.float64)
        pure = eval_vloc_sr_on_points(
            points, POSITIONS, np.zeros(1, dtype=np.int64),
            np.eye(3) * LATTICE, tables["values"], tables["nodes"], tables["cutoff_radii"],
        )
        assert session.eval_vloc_sr_on_points(points).tobytes() == pure.tobytes()
        # 修改表喂回纯函数 ⇒ 输出按比例变（显式数据面）
        modified = dict(tables)
        modified["values"] = [item * 1.1 for item in tables["values"]]
        changed = eval_vloc_sr_on_points(
            points, POSITIONS, np.zeros(1, dtype=np.int64),
            np.eye(3) * LATTICE, modified["values"], modified["nodes"], modified["cutoff_radii"],
        )
        assert np.allclose(changed, pure * 1.1, rtol=1e-12, atol=1e-12)
        registry = SessionRegistry()
        session_id = registry.adopt(session)
        meta = inspect_field(session_id, "vloc_lr_g", registry=registry)
        assert "error" not in meta
        observed = np.asarray(meta["data"]["real"], dtype=np.float64) + 1j * np.asarray(
            meta["data"]["imag"], dtype=np.float64
        )
        assert observed.tobytes() == session.vloc_lr_g().tobytes()
        original = session.vloc_lr_g().copy()
        pushed = push_field(
            session_id, "vloc_lr_g", (original * 0.5).tolist(), registry=registry
        )
        assert "error" not in pushed
        assert np.allclose(session.vloc_lr_g(), original * 0.5, rtol=1e-12, atol=1e-12)
        # 盒消费守卫：非盒 vloc_lr_g 不得喂盒 hpsi / 盒能量
        angular = np.asarray(
            [int(beta["angular_momentum"]) for beta in si_upf["nonlocal"]["beta"]], dtype=np.int32
        )
        session.allocate_kb(angular, POSITIONS.shape[0])
        init_pwproj_tables(session, [si_upf])
        session.allocate_boxes(np.array([RC]), eta=ETA)
        init_box_cache(session, [si_upf])
        # 盒 S1 就绪后单独用 erf 重建 vloc_lr_g（v_sr_source="unified"）⇒ 盒消费拒绝混用
        init_vloc_lr_g(session, "erf", species_bag=[si_upf])
        with pytest.raises(RuntimeError, match="v_sr_source"):
            require_vloc_lr_g(session, box_consumption=True)
    finally:
        session.close()


def test_nobox_missing_prerequisite_error(si_upf: dict) -> None:
    """缺 potential / species_bag 时错误消息明确列缺失步骤（可恢复）。"""
    session = _nobox_session(si_upf)
    try:
        with pytest.raises(RuntimeError, match="species_bag"):
            init_vloc_lr_g(session, "mask")
        session.allocate_boxes(np.array([RC]), eta=ETA)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            init_vloc_lr_g(session, "mask", species_bag=[si_upf])
    finally:
        session.close()


def test_default_method_normalization_and_erfc_alias() -> None:
    """最终默认（ADR-0087 A4）：None ⇒ ("erf", None)，"erfc" ⇒ ("erf", "erfc")。"""
    assert normalize_vloc_method(None) == ("erf", None)
    assert normalize_vloc_method("erfc") == ("erf", "erfc")
    assert normalize_vloc_method("erf") == ("erf", None)
    assert normalize_vloc_method("mask") == ("mask", None)


def test_default_no_arg_init_matches_explicit_erf(si_upf: dict) -> None:
    """干净非盒无参 init_vloc_lr_g(session) 默认 "erf"，与显式 method="erf" 逐位一致。"""
    bare_default = _nobox_session(si_upf)
    bare_explicit = _nobox_session(si_upf)
    try:
        default = init_vloc_lr_g(bare_default, species_bag=[si_upf])
        explicit = init_vloc_lr_g(bare_explicit, "erf", species_bag=[si_upf])
        assert default["method"] == "erf"
        assert default["key"] == explicit["key"]
        assert default["build_count"] == explicit["build_count"] == 1
        assert bare_default.vloc_lr_g().tobytes() == bare_explicit.vloc_lr_g().tobytes()
    finally:
        bare_default.close()
        bare_explicit.close()


def test_default_ao_eval_vloc_on_points(si_upf: dict) -> None:
    """AO-P04 无参默认返回 method="erf" 且与显式 erf 逐位一致；显式 mask 仍可用。"""
    session = _nobox_session(si_upf)
    try:
        points = np.array([[0.7, 0.9, 1.1], [3.2, 2.1, 0.4]], dtype=np.float64)
        default = eval_vloc_on_points(session, points, species_bag=[si_upf])
        assert default["method"] == "erf"
        explicit = eval_vloc_on_points(session, points, method="erf", species_bag=[si_upf])
        assert float(np.max(np.abs(default["v_total"] - explicit["v_total"]))) < 1e-14
        masked = eval_vloc_on_points(session, points, method="mask", species_bag=[si_upf])
        assert masked["method"] == "mask"
    finally:
        session.close()
