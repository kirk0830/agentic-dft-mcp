"""wave-23/C5：驻留只读出口闭合 + 内部写句柄分离（threads 轨注入门）。

ADR-0072 D5（视图统一只读）：对外递出的驻留零拷贝 alias 一律 ``flags.writeable=False``
（就地写物理上抛 ``ValueError``，写必须经显式 ``push_*`` / 显式原语）；push 返回的驻留视图
同样只读（写入已在 push 内完成）；caller-owned 副本（布局 miss 重算、MPI/GPU 快照）保持可写；
内部合法写句柄（push 接线、核覆写、accept 换槽、staging）仍生效。
"""

from __future__ import annotations

import numpy as np
import pytest

import resident_blocks_cases as cases
from adm.io import read_upf
from adm.session import init_vloc_lr_g
from adm.session._layout import clear_layout_caches, density_g_rows, density_rows

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")


@pytest.fixture()
def full_session():
    """全组就绪 threads 会话（boxes/cache/pwproj/stress/vloc_lr/psinkr 均可读）。"""
    upf = read_upf(cases.SI_UPF)
    session = cases.dense_session(upf)
    try:
        init_vloc_lr_g(session, "mask")
        session.allocate_stress(0.2)
        cases.seed_wfc(session)
        session.ensure_psinkr(0, 0)
        yield session
    finally:
        session.close()


#: (名, 访问器) —— 覆盖 threads 全部对外驻留视图出口（alias 只读）。
_RESIDENT_EXITS = [
    ("reciprocal", lambda s: s.reciprocal()),
    ("lattice", lambda s: s.lattice()),
    ("stick_columns_wave", lambda s: s.stick_columns_wave()),
    ("stick_columns_density", lambda s: s.stick_columns_density()),
    ("wfc", lambda s: s.wfc(0)),
    ("wfc_back", lambda s: s.wfc_back(0)),
    ("evals", lambda s: s.evals(0)),
    ("hpsi_apply", lambda s: s.hpsi_apply(0)),
    ("kinetic", lambda s: s.kinetic(0)),
    ("g_shifted", lambda s: s.g_shifted(0)),
    ("kb_p", lambda s: s.kb_p(0)),
    ("kb_c_block", lambda s: s.kb_c_block(0)),
    ("rho_grid", lambda s: s.rho_grid()),
    ("rho_complex", lambda s: s.rho_complex()),
    ("rho_g", lambda s: s.rho_g()),
    ("potential_grid_field", lambda s: s.potential_grid_field()),
    ("vh_g", lambda s: s.vh_g()),
    ("vloc_g", lambda s: s.vloc_g()),
    ("vxc_grid", lambda s: s.vxc_grid()),
    ("vxc_complex", lambda s: s.vxc_complex()),
    ("vxc_g", lambda s: s.vxc_g()),
    ("positions", lambda s: s.positions()),
    ("charges", lambda s: s.charges()),
    ("vloc_form_factor", lambda s: s.vloc_form_factor(0)),
    ("core_form_factor", lambda s: s.core_form_factor(0)),
    ("pwproj_radial", lambda s: s.pwproj_radial(0)),
    ("pwproj_angular_momenta", lambda s: s.pwproj_angular_momenta(0)),
    ("pwproj_radial_indices", lambda s: s.pwproj_radial_indices(0)),
    ("pwproj_grid_radius", lambda s: s.pwproj_grid_radius(0)),
    ("pwproj_grid_weights", lambda s: s.pwproj_grid_weights(0)),
    ("pwproj_p", lambda s: s.pwproj_p(0)),
    ("box_grid_origin", lambda s: s.box_grid_origin()),
    ("box_grid_spacing", lambda s: s.box_grid_spacing()),
    ("box_grid_shape", lambda s: s.box_grid_shape()),
    ("box_grid_weights", lambda s: s.box_grid_weights()),
    ("box_grid_mask", lambda s: s.box_grid_mask()),
    ("box_beta_y_uniform", lambda s: s.box_beta_y_uniform()),
    ("box_beta_y_spherical", lambda s: s.box_beta_y_spherical()),
    ("box_short_values", lambda s: s.box_short_values()),
    ("box_upload_weights", lambda s: s.box_upload_weights()),
    ("box_upload_offsets", lambda s: s.box_upload_offsets()),
    ("spherical_upload_weights", lambda s: s.spherical_upload_weights()),
    ("spherical_upload_offsets", lambda s: s.spherical_upload_offsets()),
    ("stress_g_cart", lambda s: s.stress_g_cart()),
    ("stress_g_squared", lambda s: s.stress_g_squared()),
    ("stress_structure_factor", lambda s: s.stress_structure_factor(0)),
    ("stress_vxc_g", lambda s: s.stress_vxc_g()),
    ("stress_ewald_g_cart", lambda s: s.stress_ewald_g_cart()),
    ("stress_ewald_g_squared", lambda s: s.stress_ewald_g_squared()),
    ("stress_ewald_structure_factor", lambda s: s.stress_ewald_structure_factor()),
    ("stress_pair_vectors", lambda s: s.stress_pair_vectors()),
    ("stress_pair_distances", lambda s: s.stress_pair_distances()),
    ("stress_pair_charge_products", lambda s: s.stress_pair_charge_products()),
    ("stress_local_radial", lambda s: s.stress_local_radial(0)),
    ("stress_core_radial", lambda s: s.stress_core_radial(0)),
    ("stress_positions", lambda s: s.stress_positions(0)),
    ("stress_valence_charge", lambda s: s.stress_valence_charge(0)),
    ("vloc_lr_g", lambda s: s.vloc_lr_g()),
    ("psinkr", lambda s: s.psinkr()),
]


@pytest.mark.parametrize(("name", "accessor"), _RESIDENT_EXITS, ids=[n for n, _ in _RESIDENT_EXITS])
def test_resident_alias_exits_are_read_only(full_session, name, accessor) -> None:
    """对外驻留 alias 视图只读：就地写物理上抛 ValueError（ADR-0072 D5）。"""
    view = accessor(full_session)
    assert view.flags.writeable is False, f"{name} 应递出只读驻留视图"
    with pytest.raises(ValueError):
        view.flat[0] = 0.0


def test_resident_views_are_zero_copy_aliases_of_context(full_session) -> None:
    """只读化只改递出标志：base 仍指向驻留 owner（零拷贝 alias，非副本）。"""
    context = full_session._impl._context
    for accessor in (
        lambda: full_session.wfc(0),
        lambda: full_session.rho_grid(),
        lambda: full_session.positions(),
        lambda: full_session.vloc_g(),
        lambda: full_session.stress_g_cart(),
        lambda: full_session.pwproj_radial(0),
    ):
        assert accessor().base is context


def test_push_returns_read_only_resident_views(full_session) -> None:
    """push 返回的驻留视图同样只读（写入已在 push 内完成，返回不可再就地改）。"""
    session = full_session
    returned = [
        session.push_kinetic(0, np.asarray(session.kinetic(0))),
        session.push_vloc_g(np.asarray(session.vloc_g())),
        session.push_positions(np.asarray(session.positions())),
        session.push_box_grid_weights(np.asarray(session.box_grid_weights())),
        session.push_vloc_lr_g(np.asarray(session.vloc_lr_g())),
        session.push_psinkr(np.asarray(session.psinkr())),
    ]
    for view in returned:
        assert view.flags.writeable is False
    assert np.shares_memory(returned[0], session.kinetic(0))


def test_caller_owned_miss_branch_copy_remains_writable() -> None:
    """布局 miss 回退：新算的副本可写（非驻留 alias）；布局表 alias（miss 分支）仍只读。"""
    session = cases.dense_session(read_upf(cases.SI_UPF))
    try:
        session._layout_cache = None
        clear_layout_caches(session._impl)
        computed = density_g_rows(session)  # Miller 三元组重算 ⇒ 新副本
        assert computed.flags.writeable is True
        computed[0] = computed[0]  # 可写（caller-owned）
        alias = density_rows(session)  # g_index_grid 驻留布局表 alias
        assert alias.flags.writeable is False
        with pytest.raises(ValueError):
            alias[0] = 0
    finally:
        session.close()


def test_internal_write_paths_still_effect_resident_state(full_session) -> None:
    """内部合法写仍生效：push 写驻留、核覆写 V(r)、显式写回经只读视图可读。"""
    session = full_session
    kinetic = np.linspace(1.0, 2.0, np.asarray(session.kinetic(0)).size)
    session.push_kinetic(0, kinetic)
    assert np.array_equal(np.asarray(session.kinetic(0)), kinetic)

    session.push_vh_g(np.ones_like(np.asarray(session.vh_g())))
    before = np.asarray(session.potential_grid_field()).copy()
    session.potential_grid()  # 核覆写 V(r)（C++ 内部 span 写）
    after = np.asarray(session.potential_grid_field()).copy()
    assert not np.array_equal(before, after)

    written = np.asarray(session.vloc_lr_g(), dtype=np.complex128) * 0.5 + 1e-3
    session.push_vloc_lr_g(written)  # agent 显式写回
    assert session.vloc_lr_g().tobytes() == np.asarray(written, dtype=np.complex128).tobytes()
