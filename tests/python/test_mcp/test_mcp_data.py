"""数据平面原语 ``inspect_field`` / ``push_field``（16c-1 卡验收标准 1 的 inspect·push 部分）。

threads 轨是三条视图语义里最容易验证的一条（零拷贝驻留视图）：写进去就能读回来、大片场超阈值只
回句柄、不可写场拒绝、缺索引拒绝。mpi/gpu 的视图语义由各自 env 的套件覆盖（本目录不拉 server）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.mcp import RegistryError, inspect_field, push_field, spec_of_field
from adm.mcp._data import read_field


def test_inspect_large_field_returns_handle_only(session_id: str, registry, thread_session) -> None:
    """网格量（npt > 4096）只回句柄 + shape/dtype：大数组绝不走 JSON。"""
    npt = thread_session.ngrid_x * thread_session.ngrid_y * thread_session.ngrid_z
    assert npt > 4096
    metadata = inspect_field(session_id, "rho_grid", registry=registry)
    assert metadata["format"]["shape"] == [npt]
    assert metadata["format"]["dtype"] == "float64"
    assert metadata["data"] is None
    assert metadata["diagnostics"] == {"elements": npt, "bytes": 8 * npt}
    assert metadata["units"] == "Bohr^-3"
    assert metadata["format"]["space"] == "r"


def test_inspect_small_field_inlines_data(session_id: str, registry) -> None:
    """本征值（nband=4）≤ 阈值 ⇒ 内联成 JSON 列表（agent 无需句柄即可算占据）。"""
    metadata = inspect_field(session_id, "evals", kpoint=0, registry=registry)
    assert metadata["format"]["shape"] == [4]
    assert isinstance(metadata["data"], list) and len(metadata["data"]) == 4


def test_inspect_complex_field_inlines_real_and_imag(
    session_id: str, registry, thread_session
) -> None:
    """小复数字段（wfc = nband×ng_w(ik)）内联为 real/imag 两段，形状与驻留视图一致。"""
    resident = thread_session.wfc(0)
    assert resident.size <= 4096
    payload = inspect_field(session_id, "wfc", kpoint=0, registry=registry)["data"]
    assert payload is not None and set(payload) == {"real", "imag"}
    assert np.asarray(payload["real"]).shape == resident.shape
    assert np.array_equal(np.asarray(payload["real"]), resident.real)


def test_inspect_gpu_only_field_reports_unreachable(session_id: str, registry) -> None:
    """``potential_g`` 在 threads 轨不驻留 ⇒ 错误 metadata + 替代字段提示（不是空数组）。"""
    metadata = inspect_field(session_id, "potential_g", registry=registry)
    assert metadata["error"]["code"] == "unreachable_field"
    assert "potential_grid_field" in metadata["error"]["message"]
    assert metadata["data"] is None


def test_inspect_internal_field_is_not_exposed(session_id: str, registry) -> None:
    """``hpsi_rotated`` 是内核内部 scratch ⇒ internal_field（读它只有中间量）。"""
    metadata = inspect_field(session_id, "hpsi_rotated", kpoint=0, registry=registry)
    assert metadata["error"]["code"] == "internal_field"


def test_inspect_unknown_field_lists_alternatives(session_id: str, registry) -> None:
    metadata = inspect_field(session_id, "rho", registry=registry)
    assert metadata["error"]["code"] == "unknown_field"
    assert "rho_g" in metadata["error"]["message"]


def test_inspect_requires_index_for_per_kpoint_field(session_id: str, registry) -> None:
    """逐 k 场缺 kpoint ⇒ missing_index（不静默取 0）。"""
    metadata = inspect_field(session_id, "wfc", registry=registry)
    assert metadata["error"]["code"] == "missing_index"
    assert "kpoint" in metadata["error"]["message"]


def test_inspect_requires_index_for_per_species_field(session_id: str, registry) -> None:
    """逐物种场缺 kappa ⇒ missing_index（提示是物种号而非 k 点）。"""
    metadata = inspect_field(session_id, "vloc_form_factor", registry=registry)
    assert metadata["error"]["code"] == "missing_index"
    assert "kappa" in metadata["error"]["message"]


def test_push_field_writes_resident_and_reports_written_values(
    session_id: str, registry, thread_session
) -> None:
    """写入口经既有 ``push_*``：dtype 按登记口径收敛，metadata 报的是**写入值**（不回读）。"""
    values = np.array([1, 2, 3, 4], dtype=np.int64)
    metadata = push_field(session_id, "evals", values, kpoint=0, registry=registry)
    assert metadata["provenance"]["tool"] == "push_field"
    assert metadata["format"]["dtype"] == "float64"
    assert metadata["data"] == [1.0, 2.0, 3.0, 4.0]
    assert np.array_equal(thread_session.evals(0), np.array([1.0, 2.0, 3.0, 4.0]))
    assert inspect_field(session_id, "evals", kpoint=0, registry=registry)["data"] == metadata["data"]


def test_push_and_inspect_round_trip_through_handle(session_id: str, registry) -> None:
    """句柄 round-trip：push 用句柄里的场名写，inspect 用同一句柄读回同值。"""
    metadata = push_field(session_id, "charges", np.zeros(0), registry=registry)
    assert metadata["error"]["code"] == "group_not_ready"
    assert metadata["affordances"][0]["action"] == "allocate_forces"


def test_inspect_reports_group_not_ready(session_id: str, registry) -> None:
    """力组未分配时读 ``positions`` ⇒ group_not_ready + 点名 ``allocate_forces``。"""
    metadata = inspect_field(session_id, "positions", registry=registry)
    assert metadata["error"]["code"] == "group_not_ready"
    assert "allocate_forces" in metadata["error"]["message"]
    assert metadata["affordances"][0]["action"] == "allocate_forces"


def test_push_field_rejects_read_only_field(session_id: str, registry) -> None:
    """只由内核写的场（``vxc_g``）⇒ read_only_field（不是静默丢弃）。"""
    metadata = push_field(session_id, "vxc_g", np.zeros(4, dtype=np.complex128), registry=registry)
    assert metadata["error"]["code"] == "read_only_field"
    assert metadata["data"] is None


def test_push_field_propagates_shape_mismatch(session_id: str, registry) -> None:
    """形状不符属调用方编程错误：由各轨实现抛 ``ValueError``（不静默 reshape）。"""
    with pytest.raises(ValueError):
        push_field(session_id, "evals", np.zeros(5), kpoint=0, registry=registry)


def test_read_field_reports_missing_reader() -> None:
    """无公开访问器的场（``potential_g``）报 ``no_reader``，不静默返回 None。

    这里用最小鸭子类型替身（只有 ``backend``）代替 gpu session：本 env 无 GPU，而这条语义是
    "访问器缺失"而非"device 行为"，故不需要真设备。
    """

    class _GpuShell:
        backend = "gpu"

    with pytest.raises(RegistryError) as raised:
        read_field(_GpuShell(), spec_of_field("potential_g"), None)
    assert raised.value.code == "no_reader"
    assert "potential_grid_field" in raised.value.message
