"""权威 field registry 的完整性与**三轨一致性**（16c-1 卡验收标准 1 的 field 部分）。

对照基准有三处，都是既有的权威：

- ``adm.session._gpu.fields.FIELDS``（36 项：GPU 轨的 **device** prepare 组映射，25e-2b 含
  ``kb_c_block`` + pwproj 径向三场，25e-2c 含 forces/stress 五个 device 中间量槽，25e-2e
  含自旋/GGA 五个 per-channel 驻留场）；
- ``adm.session._mpi.fields.FIELDS``（40 项：= registry 去掉 gpu-only ``potential_g`` 与无 wire
  载体的 pwproj 元数据/读视图三项，另加 wire-only 的 ``mask_radial``（wave-18/B1）；25e-3a 起
  逐物种 ``kb_c_block`` 已登记入 registry；25e-3b 删 kb_c/D 四/E 组后总数 39）；
- ``adm.session.Session`` 的公开面（读访问器 + 31 个 ``push_*`` 写入口）。

**stress 组豁免**：14 项 E 组 staging 在 GPU 轨的载体是 host staging
（``_gpu/workspace.StressStaging``）而不是 device prepare 组，故它不在 ``_gpu/fields.py`` 的设备
表里——比较 GPU 表时按 :func:`_stress_names` 显式排除，并在下面单独断言"三轨都有访问器"。

registry 是**新增的单一权威**，故这些对照是"新表不得与既有表漂移"的机械门。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.mcp import (
    AFFORDANCES,
    FIELDS,
    GROUPS,
    Sizing,
    element_count,
    exposed_fields,
    internal_names,
    reachable,
    spec_of_field,
)
from adm.mcp._fields import (
    KPOINT,
    NONE,
    SPACE_RECIPROCAL,
    SPACE_REAL,
    SPACE_TABLE,
    SPECIES,
    describe_shape,
)
from adm.session import Session
from adm.session._gpu import fields as gpu_fields
from adm.session._gpu.fields import FIELDS as GPU_FIELDS

#: mpi 传输表的索引槽 token（``k`` 是 wire 口径）→ registry 的语义 token。
_MPI_INDEX = {"none": NONE, "k": KPOINT, "species": SPECIES}

#: 一项两套尺寸的估算上下文（纯数据，不依赖任何 session）。
_SIZING = Sizing(npt=8, nband=3, kb_rank=4, natom=2, nspecies=1, ng_w=(5,))


def _stress_names() -> set[str]:
    """stress 组（E 组 staging 14 项）的名字集：GPU 轨载体是 host staging，不在设备组表里。"""
    return {spec.name for spec in FIELDS.values() if spec.group == "stress"}


def _boxes_names() -> set[str]:
    """boxes 组（wave-21/E3 四场 + wave-22/B1 盒自有格点五场 + E4 球格点两场 + B2a/B5a-sph
    盒缓存七表）：GPU 轨带 device 场条目的见 :func:`_gpu_box_device_names`。"""
    return {spec.name for spec in FIELDS.values() if spec.group == "boxes"}


def _gpu_box_device_names() -> set[str]:
    """GPU 轨 boxes 组 registry 场（G1 盒几何五场 + G2 球格点两表 + 盒缓存七表；
    ``box_grid_offsets`` / S1 样条槽 / ``box_beta_y_gradient`` 为 GPU-only 内部槽）。"""
    return {
        "box_grid_origin",
        "box_grid_spacing",
        "box_grid_shape",
        "box_grid_weights",
        "box_grid_mask",
        "box_spherical_points",
        "box_spherical_weights",
        "box_beta_y_uniform",
        "box_beta_y_uniform_gradient",
        "box_beta_y_spherical",
        "box_short_values",
        "box_short_gradient",
        "box_points",
        "box_upload_weights",
        "box_upload_offsets",
        "spherical_upload_weights",
        "spherical_upload_offsets",
    }


def _resident_blocks_names() -> set[str]:
    """wave-22/B2b 两新场（``psinkr`` 惰性驻留块 + ``vloc_lr_g`` 长程局域势 G 表）：
    ``vloc_lr_g`` 于 wave-25/G6a 起 GPU device 可达（三轨，见 ``_gpu_only_names`` 之外的
    正常条目）；``psinkr`` 于 wave-26/N2 起 GPU device 惰性块可达（``_gpu/psinkr.py``，
    读取面三轨实装），但 device prepare 组表无独立槽条目（accessor 直读 device 块）。
    〔superseded by wave-26/N2，2026-12-23：旧「psinkr 仍 threads/mpi 两轨（GPU 桩留 G6c）」
    作废。〕"""
    return {"psinkr"}


def _pwproj_names() -> set[str]:
    """pwproj 组（F 组 6 项）的名字集：三轨可达（25e-1b 扩 mpi、25e-2b 扩 gpu）。"""
    return {spec.name for spec in FIELDS.values() if spec.group == "pwproj"}


def _gpu_no_pwproj_names() -> set[str]:
    """pwproj 组里 GPU 无 device 场条目的三项：元数据两场（workspace 属性）+ 读视图 pwproj_p。"""
    return {"pwproj_angular_momenta", "pwproj_radial_indices", "pwproj_p"}


def _gpu_only_names() -> set[str]:
    """GPU device 表独有（MCP registry 未登记的 device 槽）：forces/stress 中间量五槽
    （25e-2c G7：``g_cart`` / ``density_g`` / ``vxc_g_forces`` / ``stress_g_norm`` /
    ``stress_weights``）+ 自旋/GGA per-channel 驻留场五槽（25e-2e：``rho_spin_grid`` /
    ``vxc_spin`` / ``flux_spin`` / ``gradient_spin`` / ``grid_g_cart``，同上 device 内部
    scratch、无 wire 无公开访问器，故不进 MCP 传输面）+ setup 期私有逐 k 索引槽
    ``sphere_index``（int32；默认 Hψ/密度共享的设备快照，无公开 reader/wire，不进 MCP
    传输面）。``kb_c_block``（25e-2b）已由 25e-3a 登记进 registry（公开块观测面），不再是
    GPU-only 未登记槽。U1 新增 ``box_short_nodes``（统一 C++ ``v_sr`` 均匀 sr 节点，
    与 ``box_beta_spline`` / ``box_short_spline`` 同属 S1 盒径向样条 device 槽，
    见 ``python/adm/session/_gpu/fields.py`` 的 ``BOX_SPLINE_FIELDS``；无 MCP registry
    条目、无 wire 载体、无公开访问器，仅 GPU box cache 内用）。"""
    return {
        "box_grid_offsets",
        "box_beta_spline",
        "box_short_spline",
        "box_short_nodes",
        "box_beta_y_gradient",
        "g_cart",
        "density_g",
        "vxc_g_forces",
        "stress_g_norm",
        "stress_weights",
        "rho_spin_grid",
        "vxc_spin",
        "flux_spin",
        "gradient_spin",
        "grid_g_cart",
        "sphere_index",
    }


def _no_wire_pwproj_names() -> set[str]:
    """pwproj 组里没有独立 wire 场条目的三项：元数据两场（客户端缓存供值）+ 读视图 pwproj_p。"""
    return {"pwproj_angular_momenta", "pwproj_radial_indices", "pwproj_p"}


def _wire_only_mpi_names() -> set[str]:
    """wire 有场但 MCP registry 未登记的 MPI-only 场。

    25e-3a 起 ``kb_c_block`` 已登记（空集）；wave-18/B1 加 ``mask_radial``（Wang mask 径向表，
    ``FIELD_MASK_RADIAL`` 0x0030；只有 MPI 轨下行——threads 轨 mask 表留 Python、GPU 轨未接，
    三轨可达性/公开访问器/MCP metadata 面留后续卡，故不登记进 ``adm.mcp.FIELDS``）；
    """
    return {"mask_radial"}


def _mpi_fields() -> dict[str, object]:
    """mpi 轨的传输表：``adm.session._mpi`` 包会拉 ``adm.rpc`` → msgpack codec，故惰性 import；
    无 msgpack 的 env（如 abk-gpu）里这三条对齐用例 skip，而不是整个模块收集失败。"""
    pytest.importorskip("msgpack")
    from adm.session._mpi.fields import FIELDS as mpi_fields  # noqa: PLC0415 - 见 docstring

    return mpi_fields


def test_registry_registers_63_fields() -> None:
    """61 项（25e-3b：43 + wave-21/E4 球格点两表 + wave-22/B1 盒自有格点五场 + wave-22/B2a
    S1/S2 盒缓存表五场 + wave-22/B2b psinkr / vloc_lr_g 两场 + wave-22/B5a-sph 球格点 stencil
    表两场 + wave-22/B6a-1a 盒→rank 划分计划两场）。
    〔wave-22/B5-del：旧全局子集几何四场退役，-4〕。"""
    assert len(FIELDS) == 64


def test_authoritative_names_equal_gpu_transport_table() -> None:
    """gpu **device** 传输表 = 权威表去掉 stress 组、boxes 组、无 device prepare 组槽条目的
    B2b ``psinkr``（wave-26/N2 起读取面走 ``_gpu/psinkr.py`` accessor，不入 device 表）
    与 GPU 无 device 条目的 pwproj 三项，另含
    GPU-only device 槽（forces/stress 中间量五槽（25e-2c）+ 自旋/GGA per-channel 五槽（25e-2e）；
    ``kb_c_block``（25e-2b）已由 25e-3a 登记入权威表，不再是 GPU-only 未登记槽）。
    ``vloc_lr_g`` 于 wave-25/G6a 起已在 device 表内。"""
    expected = (
        set(FIELDS)
        - _stress_names()
        - (_boxes_names() - _gpu_box_device_names())
        - _resident_blocks_names()
        - _gpu_no_pwproj_names()
    ) | _gpu_only_names()
    assert expected == set(GPU_FIELDS)


def test_mpi_transport_table_is_registry_minus_gpu_only_field() -> None:
    """mpi 传输表 = 权威表去掉 gpu-only ``potential_g`` 与无 wire 载体的 pwproj 三项（25e-1b：
    pwproj 径向三场扩 mpi 后有 wire 场条目；25e-3a 起 ``kb_c_block`` 登记入权威表；25e-3b 总
    数 39）。"""
    expected = (
        set(FIELDS) - {"potential_g"} - _no_wire_pwproj_names()
    ) | _wire_only_mpi_names()
    assert set(_mpi_fields()) == expected


def test_dtypes_match_both_transport_tables() -> None:
    """同一场在三处的 dtype 逐项相同（dtype 是 metadata 的格式要素来源，绝不可分歧）。"""
    mpi_fields = _mpi_fields()
    for name, spec in FIELDS.items():
        if name in GPU_FIELDS:
            assert np.dtype(spec.dtype) == np.dtype(GPU_FIELDS[name].dtype), name
        if name in mpi_fields:
            assert np.dtype(spec.dtype) == np.dtype(mpi_fields[name].dtype), name
        if name not in mpi_fields:
            allowed = _no_wire_pwproj_names() | {"potential_g"}
            assert name in allowed, name
            if name == "potential_g":
                assert spec.backends == frozenset({"gpu"}), name
            else:
                assert spec.backends == frozenset({"threads", "mpi", "gpu"}), name


def test_index_kinds_match_both_transport_tables() -> None:
    """索引槽语义（无索引/逐 k/逐物种）三处一致——不一致会让 kappa/ik 传错槽。"""
    mpi_fields = _mpi_fields()
    for name, spec in FIELDS.items():
        if name in GPU_FIELDS:
            assert spec.index == GPU_FIELDS[name].kind, name
        if name in mpi_fields:
            assert spec.index == _MPI_INDEX[mpi_fields[name].index_kind], name


def test_groups_match_gpu_prepare_groups() -> None:
    """device 组的组归属与 GPU 轨的 prepare 组逐项相同（就绪位/生命周期靠它对齐）。"""
    for name, spec in FIELDS.items():
        assert spec.group in GROUPS, name
        if name in GPU_FIELDS:
            assert spec.group == GPU_FIELDS[name].group, name


def test_potential_g_is_gpu_only_with_hint() -> None:
    """已知不一致处置之一：``potential_g`` 登记为 gpu-only，且带替代字段提示。"""
    spec = spec_of_field("potential_g")
    assert spec.backends == frozenset({"gpu"})
    assert not spec.internal
    assert "potential_grid_field" in spec.hint
    assert not reachable(spec, "threads") and not reachable(spec, "mpi")


def test_hpsi_rotated_is_internal_only() -> None:
    """已知不一致处置之二：``hpsi_rotated`` 有驻留场无公开访问器 ⇒ internal-only。"""
    assert internal_names() == ("hpsi_rotated",)
    assert spec_of_field("hpsi_rotated").internal is True
    assert not hasattr(Session, "hpsi_rotated")


def test_all_other_fields_reachable_on_three_tracks() -> None:
    """非三轨可达例外：``potential_g``（gpu-only）、盒→rank 两场（B6a GPU 退休登记）；
    ``psinkr`` 于 wave-26/N2 起三轨可达（此前「GPU 桩留 G6c」已作废）；
    ``vloc_lr_g`` 于 wave-25/G6a 起三轨可达。"""
    narrow = {name for name, spec in FIELDS.items() if spec.backends != frozenset(
        {"threads", "mpi", "gpu"}
    )}
    assert narrow == {
        "potential_g",
        "box_rank_ranges",
        "box_rank_route",
    }


def test_stress_group_has_accessors_on_three_tracks() -> None:
    """stress 组 14 项在三轨 facade 上都有读访问器（GPU 侧载体是 host staging，仍同形）。"""
    missing = {name for name in _stress_names() if not hasattr(Session, name)}
    assert missing == set()
    assert len(_stress_names()) == 14


def test_exposed_fields_have_facade_readers_except_potential_g() -> None:
    """可暴露场都有 facade 读访问器；唯一例外是 gpu-only 的 ``potential_g``（无公开访问器）。

    这条例外是"已知不一致"的诚实记录：``potential_g`` 在三轨都只是内部槽，故数据平面对它也
    报 ``no_reader``（见 ``test_mcp_data.test_read_field_reports_missing_reader``）。
    """
    missing = {spec.name for spec in exposed_fields() if not hasattr(Session, spec.name)}
    assert missing == {"potential_g"}


def test_pushable_matches_facade_write_points() -> None:
    """``pushable`` 标记与 facade 上真实存在的 ``push_*`` 写入口**逐项相等**（48 个；
    wave-22/B5-del 旧全局子集几何四场退役，-4；wave-22/B5a-sph 球格点 stencil 两场，+2；
    W1 遗漏的 ``box_short_gradient`` 元数据补齐，+1）。"""
    declared = {spec.name for spec in FIELDS.values() if spec.pushable}
    with_writer = {name for name in FIELDS if hasattr(Session, "push_" + name)}
    assert declared == with_writer
    assert len(declared) == 49
    assert "kb_p" not in declared, "kb_p 生产 push 通道 25e-3b 已删（只读观测）"


def test_field_affordance_actions_have_rationale() -> None:
    """场登记行只写 action 名；每个 action 在唯一理由表里都必须有条目（否则 metadata 缺理由）。"""
    unknown = sorted({action for spec in FIELDS.values() for action in spec.affordances} - set(AFFORDANCES))
    assert unknown == []


def test_every_field_declares_physical_and_format_contract() -> None:
    """五要素的静态部分（符号/描述/单位/空间/索引/形状规则）没有空洞。"""
    for spec in FIELDS.values():
        assert spec.symbol and spec.description and spec.units, spec.name
        assert spec.space in (SPACE_REAL, SPACE_RECIPROCAL, SPACE_TABLE), spec.name
        assert spec.index in (NONE, KPOINT, SPECIES), spec.name
        assert describe_shape(spec), spec.name


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("rho_grid", 8),
        ("evals", 3),
        ("positions", 6),
        ("charges", 2),
        ("kb_c_block", 0),
        ("wfc", 15),
        ("g_shifted", 15),
        ("kb_p", 20),
        ("core_form_factor", 8),
        ("stress_g_cart", 24),
        ("stress_g_squared", 8),
        ("stress_ewald_g_cart", 0),
    ],
)
def test_element_count_follows_shape_rule(name: str, expected: int) -> None:
    """shape 规则 → 元素数（逐物种 ragged 表本地不可知 ⇒ 0，调用方须文档化下界）。"""
    assert element_count(spec_of_field(name), _SIZING, 0) == expected


@pytest.mark.parametrize(
    ("name", "normalization"),
    [
        ("rho_g", "ρ(G)=(1/Ω)∫ρ(r)e^{-iG·r}dr，与 grid_to_g 的 1/npt 约定配对"),
        ("core_form_factor", "同 rho_g 的系数口径（ρ_core 的 G 空间系数）"),
    ],
)
def test_inverse_density_fields_units_are_bohr_minus_three(
    name: str, normalization: str
) -> None:
    """倒空间密度形状因子是体密度系数（Bohr^-3）：单位标签不改变空间/类型/归一化/可达性。"""
    spec = spec_of_field(name)
    assert spec.units == "Bohr^-3", name
    assert spec.space == SPACE_RECIPROCAL, name
    assert np.dtype(spec.dtype) == np.dtype(np.complex128), name
    assert spec.normalization == normalization, name
    assert spec.backends == frozenset({"threads", "mpi", "gpu"}), name
    assert reachable(spec, "threads") and reachable(spec, "mpi") and reachable(spec, "gpu")


def test_unknown_field_name_raises_lookup_error() -> None:
    with pytest.raises(LookupError, match="未登记的驻留场"):
        spec_of_field("not_a_field")


def test_gpu_index_tokens_are_the_same_words() -> None:
    """gpu 传输表的 kind token 与 registry 语义 token 逐字相同（无需映射表，少一层漂移面）。"""
    assert (gpu_fields.NONE, gpu_fields.KPOINT, gpu_fields.SPECIES) == (NONE, KPOINT, SPECIES)


def test_pwproj_group_registration() -> None:
    """F 组 6 项登记：dtype/索引/pushable 契约（P 只读，禁 Python 算完 push；ADR-0053 D3）；
    25e-1b 扩 mpi、25e-2b 扩 gpu（三轨可达；pwproj_p 读视图单物种逆列序）。"""
    assert len(_pwproj_names()) == 6
    expected = {
        "pwproj_radial": (np.dtype(np.float64), SPECIES, True),
        "pwproj_grid_radius": (np.dtype(np.float64), SPECIES, True),
        "pwproj_grid_weights": (np.dtype(np.float64), SPECIES, True),
        "pwproj_angular_momenta": (np.dtype(np.int32), SPECIES, False),
        "pwproj_radial_indices": (np.dtype(np.int32), SPECIES, False),
        "pwproj_p": (np.dtype(np.complex128), KPOINT, False),
    }
    for name, (dtype, index, pushable) in expected.items():
        spec = spec_of_field(name)
        assert spec.group == "pwproj", name
        assert np.dtype(spec.dtype) == dtype and spec.index == index, name
        assert spec.pushable is pushable, name
        assert spec.backends == frozenset({"threads", "mpi", "gpu"}), name
        assert reachable(spec, "gpu"), name
    assert spec_of_field("pwproj_p").space == SPACE_RECIPROCAL
    assert _no_wire_pwproj_names() <= _pwproj_names()
    assert _wire_only_mpi_names() <= set(_mpi_fields())


def test_kb_c_block_registration() -> None:
    """25e-3a 公开块观测面：``kb_c_block`` 只读登记（物种索引 / kb 组 / 三轨可达 / 无公开 push）。

    物理：逐物种 KB 耦合块 ``D_κ``（25f-4 块契约，单一权威驻留存储）；只读访问器按
    ``(rank_κ, rank_κ)`` 给出。25e-3b：全矩阵观测 ``kb_c`` 已删。
    """
    assert "kb_c_block" in FIELDS and "kb_c" not in FIELDS
    spec = spec_of_field("kb_c_block")
    assert np.dtype(spec.dtype) == np.dtype(np.float64)
    assert spec.index == SPECIES and spec.group == "kb"
    assert spec.pushable is False and spec.internal is False
    assert spec.backends == frozenset({"threads", "mpi", "gpu"})
    assert spec.shape == "species_kb_rank_sq"
    assert not hasattr(Session, "push_kb_c_block")
    assert hasattr(Session, "kb_c_block")


def test_pwproj_element_count_is_locally_unknowable() -> None:
    """F 组尺寸都依赖驻留侧通道/列数，客户端估算一律取 0 下界（同 ragged 表口径）。"""
    for name in _pwproj_names():
        assert element_count(spec_of_field(name), _SIZING, 0) == 0, name
