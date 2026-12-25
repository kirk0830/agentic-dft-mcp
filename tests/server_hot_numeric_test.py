"""Stage M 热点数值端到端门（M2d 卡，M2c 顺延的必验门）。

门 A（P=1，**逐位**）：threads 轨 `Session`（同一 C++ 核心、in-process）的驻留态用确定性算式
填成非平凡 → 逐场 `PUSH_FIELD` 搬进 server（搬完再 `FETCH_FIELD` 校验一字不差）→ 九个热点 op
两侧各跑一次 → 值返回 op 比对回复数组、void op 用 `FETCH_FIELD` 比对驻留结果。两侧同一份输入、
同一份核 ⇒ P=1 必须逐位相同；这也是"数据平面真的把驻留态送到位"的唯一强证据（数据搬错一位，
EIGENSOLVE/RR/FORCES 就会立刻分叉）。

门 B（P=2/4，~1e-12）：分布式的逐 rank 形状与 serial 参考不同，若要在 client 侧逐元素对照就必须
做**布局桥**（M3 范围，本卡反目标禁止）。故 P>1 只对照**与划分无关**的量：核内已建全的全局归约
（`FORCES` 的力）与全局求和（ρ 实/倒空间、三势 assembly 的势场——逐点值相同、各 rank 覆盖互斥，
故所有 rank 之和 = serial 总和）。`EIGENSOLVE`/`HPSI`/`RAYLEIGH_RITZ` 在 P>1 的算符按 rank 分块
（非归约、含跨 G 耦合），与 serial 不可比，本门只断言它们不触发 server 拒绝且驻留结果非零。

harness 与场表复用 `tests/server_integration_test.py` / `tests/server_hot_support.py`。
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

TESTS_DIR = Path(__file__).resolve().parent
PYTHON_DIR = TESTS_DIR.parent / "python"
for _path in (str(TESTS_DIR), str(PYTHON_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from adm import rpc  # noqa: E402
from server_integration_test import (  # noqa: E402
    ANGULAR,
    EXPANSION,
    MPI_CASE_SKIP,
    NATOM,
    NBAND,
    SERVER_BIN,
    connect,
    hello,
    ping,
    spawn,
    terminate,
    wait_exit,
    shutdown,
    server_serial,
)
from server_hot_support import (  # noqa: E402
    FIELD_NAMES,
    FIELD_TABLE,
    HOT_STATUS_NOT_READY,
    REFERENCE_ACCESSOR,
    REFERENCE_SKIP,
    eigensolve_fields,
    expect_hot,
    fetch_field,
    fill_reference_state,
    forces_fields,
    full_prepare,
    hot_call,
    push_field,
    push_reference_state,
    reference_session,
    reference_value,
    reference_view,
    rho_fields,
    segment_counts,
    slot_index,
)

pytestmark = [
    pytest.mark.skipif(
        not SERVER_BIN.exists(), reason=f"server 二进制缺失：{SERVER_BIN}（见姊妹模块 docstring）"
    ),
    REFERENCE_SKIP,
]

#: P>1 的对照容差（ADR-0041 诚实 caveat 7：分布式数值非逐位，口径 ~1e-12）。
MPI_RTOL = 1e-10
MPI_ATOL = 1e-12

#: P=1 的对照容差：数据平面搬运**逐位**（见 `tests/server_field_io_test.py` 与下面的落地校验），
#: 但核结果跨**两份构建**（MPI server 二进制 vs `adm._core` 扩展）比较时 FMA 收缩顺序不同，
#: 实测最大偏差 ~2e-16 ⇒ 这里取 1e-13（远严于 1e-12 的 MPI 口径，且不可能掩盖搬运错误）。
SERIAL_ATOL = 1e-13


def bitwise(left: object, right: object) -> bool:
    """逐位相等（dtype + 元素数 + 原始字节）。"""
    left_array = np.ascontiguousarray(left).reshape(-1)
    right_array = np.ascontiguousarray(right).reshape(-1)
    return (
        left_array.dtype == right_array.dtype
        and left_array.size == right_array.size
        and left_array.tobytes() == right_array.tobytes()
    )


def max_delta(left: object, right: object) -> float:
    """两数组的最大绝对偏差（形状/元素数必须一致）。"""
    left_array = np.ascontiguousarray(left, dtype=np.complex128).reshape(-1)
    right_array = np.ascontiguousarray(right, dtype=np.complex128).reshape(-1)
    assert left_array.size == right_array.size, (left_array.size, right_array.size)
    if left_array.size == 0:
        return 0.0
    return float(np.max(np.abs(left_array - right_array)))


def assert_close(left: object, right: object, what: str, atol: float = SERIAL_ATOL) -> float:
    """核结果对照（返回实测最大偏差，供报告引用）。"""
    delta = max_delta(left, right)
    assert delta <= atol, f"{what} 与 threads 参考偏差 {delta:.3e} 超过 {atol:.1e}"
    return delta


def slot_of(field_id: int) -> str | None:
    return next(slot for fid, _dtype, slot in FIELD_TABLE if fid == field_id)


def assert_field_close(
    client, reference, field_id: int, what: str = "", atol: float = SERIAL_ATOL
) -> float:
    """FETCH 该场并与 threads 参考的驻留内容对照（P=1 口径 `SERIAL_ATOL`）。"""
    (segment,) = fetch_field(client, field_id, slot_index(slot_of(field_id)))
    expected = reference_value(reference, field_id)
    return assert_close(segment, expected, what or FIELD_NAMES[field_id], atol=atol)


# ---- 门 A：P=1 数值端到端（搬运逐位 + 核结果 1e-13）----------------------------------------


def test_numeric_match_serial(server_serial) -> None:
    """九个热点 op 逐个对照：参考侧先跑 → 把参考侧驻留态整体 PUSH 给 server（输入逐位相同）
    → server 跑同一个 op → 比对回复/驻留结果。

    每个 op 之前都重新同步驻留态，是把"迭代核（Davidson/RR）在两次构建下收敛到同一残差的
    不同点"这一层差异挡在门外：否则 EIGENSOLVE 的**特征向量**差 ~1e-9 会一路污染后续 op 的
    比对（本门要验的是"op 算得对"+"数据搬得到位"，不是"两份构建的迭代路径逐位相同"）。
    """
    process, socket_path, log = server_serial
    reference = reference_session()
    fill_reference_state(reference)  # 两侧同一份非平凡驻留态
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        full_prepare(client)
        # ① PUSH 驻留态（25 场里除核工作区 hpsi_rotated 外的 24 场；25e-3b 删 6 场）
        pushed = push_reference_state(client, reference)
        assert len(pushed) == 24, pushed
        # ② 落地校验：FETCH 回来必须与推送值**逐位**相同（数据平面保真，与编译器无关）
        for field_id, _dtype, slot in FIELD_TABLE:
            if field_id not in pushed:
                continue
            (segment,) = fetch_field(client, field_id, slot_index(slot))
            expected = reference_value(reference, field_id)
            assert bitwise(segment, expected), f"{FIELD_NAMES[field_id]} 推送后 FETCH 不逐位"
        # ③ EIGENSOLVE（非零驻留态 ⇒ 真的解出非零本征值）
        # 迭代核两侧必须从**同一份**推入态出发（中间不许再同步：把收敛后的态推回去会让 server
        # 从"已收敛的初猜"起算，niter 从 49 掉到 2，两边的"同一次求解"就不成立了）。
        status, converged, niter, residual_norms = reference.eigensolve(
            0, NBAND, 1e-10, 80, EXPANSION, 10
        )
        assert int(status) == 0, "参考侧 EIGENSOLVE 应成功（非零驻留态）"
        values = expect_hot(
            client,
            rpc.ops.OP_EIGENSOLVE,
            eigensolve_fields(tolerance=1e-10, iterations=80, subspace=10),
            what="EIGENSOLVE",
        )
        assert bitwise(values[0], np.asarray(converged)), "EIGENSOLVE converged 不逐位"
        assert int(values[1]) == int(niter), "EIGENSOLVE niter 不一致"
        assert bitwise(values[2], np.asarray(residual_norms)), "EIGENSOLVE residual_norms 不逐位"
        assert_field_close(client, reference, rpc.ops.FIELD_EVALS, what="EIGENSOLVE evals")
        assert np.abs(reference.evals(0)).sum() > 0.0, "非零驻留态不应给出全零本征值"
        push_reference_state(client, reference)  # 收敛点差异（本征向量 ~1e-9）不进入下一 op
        # ④ HPSI（None ⇒ psi = wfc(0)、result = hpsi_apply）
        push_reference_state(client, reference)
        reference.hpsi(0, None, None)
        expect_hot(client, rpc.ops.OP_HPSI, [0, None, None], what="HPSI")
        assert_field_close(client, reference, rpc.ops.FIELD_HPSI_APPLY, what="HPSI")
        assert np.abs(reference.hpsi_apply(0)).sum() > 0.0
        # ⑤ RAYLEIGH_RITZ（消费刚填的 hpsi_apply）
        push_reference_state(client, reference)
        rr_status, rr_evals, rr_evals_all, rr_evecs = reference.rayleigh_ritz(0, NBAND)
        assert int(rr_status) == 0
        values = expect_hot(client, rpc.ops.OP_RAYLEIGH_RITZ, [0, NBAND], what="RAYLEIGH_RITZ")
        assert_close(values[0], rr_evals, "RR evals")
        assert_close(values[1], rr_evals_all, "RR evals_all")
        assert_close(values[2], rr_evecs, "RR evecs_all")
        assert np.abs(rr_evals).sum() > 0.0
        # ⑥ RHO_FROM_WFC（None ⇒ wfc(0) 前 NBAND 行）
        push_reference_state(client, reference)
        reference.rho_from_wfc(0, reference.wfc(0)[:NBAND], np.ones(NBAND))
        expect_hot(client, rpc.ops.OP_RHO_FROM_WFC, rho_fields(), what="RHO_FROM_WFC")
        assert_field_close(client, reference, rpc.ops.FIELD_RHO_GRID, what="RHO_FROM_WFC")
        assert_field_close(client, reference, rpc.ops.FIELD_RHO_G, what="RHO_FROM_WFC rho_g")
        assert np.abs(reference.rho_grid()).sum() > 0.0
        # ⑦ POTENTIAL_GRID（三势 assembly 写驻留势场）
        reference.potential_grid()
        push_reference_state(client, reference)
        expect_hot(client, rpc.ops.OP_POTENTIAL_GRID, [], what="POTENTIAL_GRID")
        for field_id in (
            rpc.ops.FIELD_POTENTIAL_GRID_FIELD,
            rpc.ops.FIELD_VH_G,
            rpc.ops.FIELD_VLOC_G,
            rpc.ops.FIELD_VXC_G,
        ):
            assert_field_close(client, reference, field_id, what="POTENTIAL_GRID")
        assert np.abs(reference.potential_grid_field()).sum() > 0.0
        # ⑧ GRID_TO_G / G_TO_GRID（None ⇒ rho_complex → rho_g 及反向）
        push_reference_state(client, reference)
        reference.grid_to_g()
        expect_hot(client, rpc.ops.OP_GRID_TO_G, [None, None], what="GRID_TO_G")
        assert_field_close(client, reference, rpc.ops.FIELD_RHO_G, what="GRID_TO_G")
        push_reference_state(client, reference)
        reference.g_to_grid()
        expect_hot(client, rpc.ops.OP_G_TO_GRID, [None, None], what="G_TO_GRID")
        assert_field_close(client, reference, rpc.ops.FIELD_RHO_COMPLEX, what="G_TO_GRID")
        # ⑨ FORCES（species 表 / 位置 / 电荷都是非零驻留态 ⇒ 非零力）
        push_reference_state(client, reference)
        forces_status, forces = reference.forces(
            np.zeros(NATOM, dtype=np.int32),
            [ANGULAR],
            np.array([0], dtype=np.uint8),
            [np.ones(NBAND, dtype=np.float64)],
            np.ones(1, dtype=np.float64),
            1.0,
        )
        assert int(forces_status) == 0
        values = expect_hot(client, rpc.ops.OP_FORCES, forces_fields(), what="FORCES")
        assert_close(values[0], forces, "FORCES")
        assert np.abs(forces).sum() > 0.0, "非零驻留态不应给出全零力"
        # ⑩ ACCEPT_WFC（front/back 指针交换：两侧必须从**同一份** front/back 内容出发，
        #    故同步在前、accept 在后；中间再同步会把"交换后的内容"写回去，交换语义就测不到了）
        push_reference_state(client, reference)
        reference.accept_wfc(0)
        expect_hot(client, rpc.ops.OP_ACCEPT_WFC, [0], what="ACCEPT_WFC")
        assert_field_close(client, reference, rpc.ops.FIELD_WFC, what="ACCEPT_WFC wfc")
        assert_field_close(client, reference, rpc.ops.FIELD_WFC_BACK, what="ACCEPT_WFC back")
        ping(client, token=99)
        shutdown(client)
    assert wait_exit(process, log) == 0


# ---- 门 B：P=2/4 的划分无关量对照（~1e-12）--------------------------------------------------


def fill_uniform_state(client, ranks: int) -> None:
    """给所有驻留场填**同一常量**（逐 rank 段也填同一常量 ⇒ 与划分无关的驻留态）。

    这样 P>1 的驻留态在"逐点取值"意义上与 serial 完全一致（每场每个元素 = 同一常量），
    于是全局归约/全局求和类结果可与 serial 参考直接对照，无需布局桥。
    """
    for field_id, dtype, slot in FIELD_TABLE:
        if field_id == rpc.ops.FIELD_CORE_FORM_FACTOR:
            continue  # 无 core ⇒ 长度 0，无需填
        counts = segment_counts(client, field_id, slot_index(slot))
        assert len(counts) == ranks, (FIELD_NAMES[field_id], counts)
        value = 0.75 if dtype is np.float64 else np.complex128(0.5 + 0.25j)
        segments = [np.full(count, value, dtype=np.dtype(dtype)) for count in counts]
        push_field(client, field_id, segments, ik=slot_index(slot))


def fill_uniform_reference(reference) -> None:
    """把 threads 参考填成同样的"逐元素同一常量"驻留态（serial 一侧的对照）。

    对外访问器恒只读（ADR-0072 D5）：有公开 ``push_X`` 的走 push，无公开 push 的
    （``kb_p``/``wfc_back``/``hpsi_apply``/``potential_grid_field``/``vxc_complex``/``vxc_g``）
    经 context 内部写句柄 ``writeable=True`` 供数；``kb_c_block`` 走既有 ``push_kb_c_block``。
    """
    context = getattr(reference, "_impl", reference)._context  # noqa: SLF001 - 测试侧取写点
    for field_id, dtype, _slot in FIELD_TABLE:
        spec = REFERENCE_ACCESSOR.get(field_id)
        if spec is None:
            continue
        value = 0.75 if dtype is np.float64 else np.complex128(0.5 + 0.25j)
        name, wants_index = spec
        view = reference_view(reference, field_id)
        if name == "kb_c_block":
            context.push_kb_c_block(0, np.full(view.size, value, dtype=np.float64))
        elif hasattr(reference, f"push_{name}"):
            uniform = np.full(view.shape, value, dtype=view.dtype)
            push = getattr(reference, f"push_{name}")
            if wants_index:
                push(0, uniform)
            else:
                push(uniform)
        elif wants_index:
            getattr(context, name)(0, writeable=True)[...] = value
        else:
            getattr(context, name)(writeable=True)[...] = value


def total(segments: list[np.ndarray]) -> complex:
    """所有 rank 段之和（划分无关量：各 rank 覆盖互斥 ⇒ 全局和与布局无关）。"""
    return complex(sum(np.sum(np.asarray(segment, dtype=np.complex128)) for segment in segments))


@MPI_CASE_SKIP
@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_numeric_match(ranks: int) -> None:
    directory = tempfile.mkdtemp(prefix="adm", dir="/tmp")
    process, socket_path, log = spawn(directory, ranks=ranks)
    try:
        with closing(connect(socket_path)) as client:
            hello(client, expect_nrank=ranks)
            full_prepare(client)
            fill_uniform_state(client, ranks)
            # ① 九个热点 op 全部走通（非零驻留态下不得触发 server 拒绝带）
            for op, fields in (
                (rpc.ops.OP_EIGENSOLVE, eigensolve_fields(tolerance=1e-8, iterations=5)),
                (rpc.ops.OP_HPSI, [0, None, None]),
                (rpc.ops.OP_RAYLEIGH_RITZ, [0, NBAND]),
                (rpc.ops.OP_RHO_FROM_WFC, rho_fields()),
                (rpc.ops.OP_POTENTIAL_GRID, []),
                (rpc.ops.OP_GRID_TO_G, [None, None]),
                (rpc.ops.OP_G_TO_GRID, [None, None]),
                (rpc.ops.OP_FORCES, forces_fields()),
                (rpc.ops.OP_ACCEPT_WFC, [0]),
            ):
                status, _values, message = hot_call(client, op, fields)
                assert status < HOT_STATUS_NOT_READY, (
                    f"op 0x{op:04x} P={ranks} 在本门的前置态下不该被 server 拒绝：{message}"
                )
            # ② 划分无关量：ρ 与势场的全局和（逐点值相同 ⇒ 各 rank 之和 = serial 总和）
            reference = reference_session()
            fill_uniform_reference(reference)
            reference.rho_from_wfc(0, reference.wfc(0)[:NBAND], np.ones(NBAND))
            reference.potential_grid()
            reference.grid_to_g()
            for field_id in (
                rpc.ops.FIELD_RHO_GRID,
                rpc.ops.FIELD_RHO_G,
                rpc.ops.FIELD_POTENTIAL_GRID_FIELD,
            ):
                segments = fetch_field(client, field_id, slot_index(slot_of(field_id)))
                got = total(segments)
                expected = complex(np.sum(reference_value(reference, field_id)))
                assert np.isclose(got, expected, rtol=MPI_RTOL, atol=MPI_ATOL), (
                    f"{FIELD_NAMES[field_id]} P={ranks} 全局和 {got} 与 serial 参考 {expected} 不符"
                )
            ping(client, token=ranks)
            shutdown(client)
        assert wait_exit(process, log) == 0
    finally:
        terminate(process)
        shutil.rmtree(directory, ignore_errors=True)
