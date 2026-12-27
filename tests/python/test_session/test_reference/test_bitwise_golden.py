"""threads 轨**逐位**回归门：参考 SCF 环终态数组的 sha256 基线（ADR-0041 D7 seam 重构）。

为什么需要：seam 机械重构（``session.X(ik)[:] = v`` → ``session.push_X(ik, v)``、热点输出操作数
``None`` 化、Session 拆成 facade + ThreadsSession）按契约是**公式零改**，故正确性判据不是"容差内
一致"而是**逐位相同**——设计里唯一允许的差异来源是"写形态"，任何求和序/布局/切片一变，sha256
立刻变红。容差门（``test_oracle_match``）抓不到"仍然对但位不同"的回归，本模块补这一层。

哈希口径：终态数组按 C-order float64 的原始字节求 sha256（标量用精确 ==）。基线录制于
2026-12-09 的 M3c 重构**之前**（现役 abk-py 构建：numpy 参考 + C++ ``_core`` 绑定）。
跨构建/跨 CPU dispatch 的 bitwise 相同不在此门承诺范围（那是 golden 表的职责），故基线只钉
"同构建前后必须一致"。

**基线变更记录**：
- 2026-12-13（ADR-0030 A2 Ewald 截断接口修：caller alpha 由 2.9 对齐能量侧 0.8）
只再生成三个体系的 ``forces`` 哈希——力数组的两个求和（实/倒空间）中间量随 alpha 变，对消后
仍与旧值差最后几 ulp（对称几何力恒 ~1e-16，故仅位变、量不变）。其余 key（能量/自由能/熵/电子数/
能量与 drho 历史/密度网格/谱/占据/迭代数）逐字未动：alpha 只进 ``session.forces``，不进 SCF 能量路径。
- 2026-12-15：单 OpenBLAS 0.3.26 环境统一（2026-12-14；``abk-py`` 与 ``adm-deps`` 同一 inode、
单映射 12 线程；inode 证据见 ``env-repair-python-openblas-align.md`` 回传）后重录三个体系全部字段：
si_gamma ``energy`` -9.05281890715253 → -9.05281890706374（``n_iterations`` 18 不变）；
si_multik ``energy`` -9.684254184889184 → -9.684254184889179（19 不变）；
sic ``n_iterations`` 55 → 52、``energy`` -10.197659957285113 → -10.197659957286549；
三体系的 6 个 sha256 中仅 ``occupation`` 未变，其余 5 个（``energy_history`` / ``drho_history`` /
``rho_grid`` / ``forces`` / ``evals``）均变。跨构建/跨 CPU dispatch 的 bitwise 相同仍不在本门承诺范围。
- 2026-12-15（25d-3a 力链迁消费驻留 kb_p，合法末 ulp 重排；用户裁决重录）：只再生成三个体系的
``forces`` 哈希——力链从旧 ``calc_kb_factorization``（实球谐 + ``std::polar`` + 旧乘法序）切到
消费驻留 ``kb_p``（``calc_pwproj``：复球谐 + cos/sin + 新乘法序），归约序变化致 max|Δ|≈2.0e-16
（纯末 ulp 重排，容差/FD 门全绿）；其余 key 与标量逐字未动（SCF 能量路径早在基线重录前已用
驻留新 P）。锚点 commit ``6fdfd1a``（main），依据 ``25d-3b-bitwise-drift-investigate.md``。
- 2026-12-16（25e-3a 能量装配迁逐物种块收缩；用户批准 2026-12-16 重录）：只再生成 ``sic``
``energy_history`` 哈希——非局域能从全矩阵一次收缩改为逐物种块 ``becp_κ† D_κ becp_κ`` 求和，
多物种归约序变化致 52 元素中 4 个差 ≤2 ulp（max|Δ| 1.776e-15）；终态能量/自由能/熵/电子数/
力/密度/本征值逐位不变，``si_gamma``/``si_multik`` 全字段逐位绿。其余 key 与标量逐字未动；
参考环切驻留 P 的其余钉值重录归 25e-3b（已批准届时执行）。
- 2026-12-16（25e-3b 参考环切驻留算 P，旧 Python 算 P 路径删除；用户批准面 = 本表
≈21 钉值）：三个体系重录——``si_gamma`` ``energy`` -9.05281890706374 → -9.052818906974403
（Δ=8.9e-11，``n_iterations`` 18 不变）；``si_multik`` ``energy`` → -9.684254184889193
（Δ=-1.4e-14，19 不变）；``sic`` ``n_iterations`` 52 → 54、``energy`` → -10.197659957297047
（Δ=-1.05e-11）。三体系的 6 个 sha256 中仅 ``occupation`` 未变，其余 5 个
（``energy_history`` / ``drho_history`` / ``rho_grid`` / ``forces`` / ``evals``）均变；
``entropy`` / ``n_electrons`` 不变。漂移为收敛门（``tol_energy`` 1e-8 / ``tol_drho`` 1e-8；
sic 1e-10）内的停机点差（P 末 ulp 变化经 SCF 迭代放大，终态落点不同），容差级门
（``test_oracle_match`` / MPI oracle ≤1e-8 / MCP e2e）全绿；对照表见任务卡 25e-3b 回传。
- 2026-12-25（ADR-0083 D1/D10/D13 Davidson 收敛判据改残差双门＋首轮只接受残差 ~0；用户批准面
＝本表 ≈21 钉值，卡 DB-C1-R2 S4）：判据是**故意**收敛行为变更（非 seam 回归）。旧「|Δε|-only」
＋「首轮残差 < tolR=1e-5 即收敛」下参考环每代 warm-start 猜 1 轮 lazy 收敛（残差 ~8e-6），
D13 后首轮只接受残差 ~0（精确本征基）⇒ 必须进迭代、精度由 |Δε| 门（1e-10）自第二轮驱动：
``si_gamma`` ``n_iterations`` 18 → 22、``energy`` -9.052818906974403 → -9.05281889383874；
``sic`` 54 → 53、``energy`` -10.197659957297047 → -10.197659957297535；两体系 5 个数组 sha256
（``energy_history`` / ``drho_history`` / ``rho_grid`` / ``forces`` / ``evals``）随轨迹重录，
``occupation`` 未变；``si_multik`` 全字段**逐位不变**（其 warm-start 首轮残差本已在 1e-12 以下）。
- 2026-12-25（ADR-0083 D11 两 oracle 集成 QE ethr 自适应阈值调度；用户批准面＝本表 ≈21 钉值，
  卡 DB-C3 S3）：reference_scf 每代由 ``dr2`` 经 ``get_davidson_conv_thr`` 调度 ``solve_warm``
  的 ``|Δε|`` 门（首轮锚值 = ``energy_tolerance``，单调收紧，SCF 环下限
  ``SCF_SCHEDULE_FLOOR = 5e-12`` Ha——避开冻结 Davidson 秩亏护栏并保 GPU 精度，见
  ``adm.scf.schedule``），收敛行为**故意**变更（非 seam 回归）。``si_gamma`` 全字段**逐位不变**
  （22 代、-9.05281889383874；C++ 暖启动旁路使末态不变）；``si_multik`` 19 → 17、``energy`` →
  -9.684254443490982；``sic`` 53 代不变、``energy`` → -10.197659957220889。``si_multik``/``sic``
  5 个数组 sha256（``energy_history`` / ``drho_history`` / ``rho_grid`` / ``forces`` /
  ``evals``）随轨迹重录，``occupation`` 未变。
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

#: 三个体系的基线指纹：``n_iterations`` + 终态数组 sha256 + 精确标量。
BASELINE = {
    "si_gamma": {
        "n_iterations": 22,
        "energy": -9.05281889383874,
        "free_energy": -9.05281889383874,
        "entropy": 0.0,
        "n_electrons": 8.0,
        "energy_history": "c55a5aac81602a6da8eeb158dfba751763f732b97b708a19123f91dee94eb39c",
        "drho_history": "5d0f9f5ff142e5b9c8553cee9c18b2c30df5031e059ed0ab819d4d097aec48c5",
        "rho_grid": "1512d6d3291db8582e7c9cecfb7b84049a962d69839cabe17d07e12b51547bf2",
        "forces": "ff7705aa87b61e6a7f5bf6eca0033043189099b4b3e3707dc1f0a59fb59d838d",
        "evals": "a037b3da8a7dc21a3008ea7305af514346e24677e55eaeaf8c369d7927761059",
        "occupation": "cd34cc32a2fbe9220600b249a3fe6562dc85f45cad9f1ddd32b535591fb78415",
    },
    "si_multik": {
        "n_iterations": 17,
        "energy": -9.684254443490982,
        "free_energy": -9.684254443490982,
        "entropy": 0.0,
        "n_electrons": 8.0,
        "energy_history": "2a28aec32bc076ada8c61953e33adfd1e88d0cb23014dad027521e2e0ec8124d",
        "drho_history": "10b7130ccbecf1b7bd1ffc4153dbc278a2b191b39c14114c69e739ecd024b23a",
        "rho_grid": "d85eac07a6ec389d20ae5e65e98a2557ba3ec94833261a0c339d3d65cac45609",
        "forces": "ffe6afcb3fbd4fefb0fbeb842e35c06ba22fad9cd2f0c4e71f7aae65b618f06c",
        "evals": "eeac249693503b177160c7140b86c721295a4b603bd162a83bdeb86a33cfe9b4",
        "occupation": "b17f803f8827b5906e19d56acdf8cb58eb2ddf299ea73ae6b51b6a3df175c79b",
    },
    "sic": {
        "n_iterations": 53,
        "energy": -10.197659957220889,
        "free_energy": -10.197659957220889,
        "entropy": 0.0,
        "n_electrons": 8.0,
        "energy_history": "0136575371be5af9c0238deb529cdfb4202aaa6e7a93d968280f98e65976147d",
        "drho_history": "b64229c671cb52d748d1e8fe5759a97862e131b0e3fff3a67a7b6bce6ad9442b",
        "rho_grid": "09b8fa83c3c66ab18c0f3806d20de16d377aea430c8db464797a87b3d409e7a8",
        "forces": "e7deee5fc573e588cb96e0bb774dc694b2a2216ccb4bbd2f400ec5aaa1058776",
        "evals": "586b05f76f5da41774eaa0b24b8df9358f63ef0c7df9cf60162b16131e4196d1",
        "occupation": "cd34cc32a2fbe9220600b249a3fe6562dc85f45cad9f1ddd32b535591fb78415",
    },
}


def _sha(array) -> str:
    """C-order 原始字节的 sha256（逐位口径，不看容差；复数保留虚部）。"""
    data = np.ascontiguousarray(np.asarray(array))
    if data.dtype not in (np.float64, np.complex128):
        data = data.astype(np.complex128 if np.iscomplexobj(array) else np.float64)
    return hashlib.sha256(data.tobytes()).hexdigest()


def _assert_bitwise(result: dict, expected: dict, label: str) -> None:
    assert int(result["n_iterations"]) == expected["n_iterations"], f"{label}: 迭代数变了"
    for key in ("energy", "free_energy", "entropy", "n_electrons"):
        assert float(result[key]) == expected[key], f"{label}: {key} 不再逐位相同"
    for key in ("energy_history", "drho_history", "rho_grid", "forces", "evals", "occupation"):
        assert _sha(result[key]) == expected[key], f"{label}: {key} sha256 变了（写形态改动了数值）"


@pytest.mark.bitwise
@pytest.mark.parametrize(
    ("label", "fixture_name"),
    [
        ("si_gamma", "si_reference"),
        ("si_multik", "multik_reference"),
        ("sic", "sic_reference"),
    ],
)
def test_reference_terminal_arrays_are_bitwise_stable(
    label: str, fixture_name: str, request: pytest.FixtureRequest
) -> None:
    """终态数组 sha256 == seam 重构前基线（公式零改的可执行证据）。"""
    _assert_bitwise(request.getfixturevalue(fixture_name), BASELINE[label], label)


def test_push_write_equals_view_write(si_resident) -> None:
    """``push_X`` 与 ``view[:] = v`` 逐位等价（seam 的语义承诺，threads 轨直接可测）。"""
    session = si_resident["session"]
    target = np.full(np.asarray(session.kinetic(0)).shape, -1.0)
    target[0] = 2.0
    pushed = session.push_kinetic(0, target)
    assert _sha(pushed) == _sha(target)
    assert _sha(session.kinetic(0)) == _sha(target)


def test_none_sentinel_uses_resident_views(si_resident) -> None:
    """热点输出操作数的 ``None`` 哨兵 == 显式传驻留视图（M2c 语义在 threads 轨的镜像）。"""
    session = si_resident["session"]
    psi = np.asarray(session.wfc(0)).copy()
    session.hpsi(0, psi, None)
    implicit = np.asarray(session.hpsi_apply(0)).copy()
    explicit_target = np.zeros_like(implicit)
    session.hpsi(0, psi, explicit_target)
    assert _sha(implicit) == _sha(explicit_target)

    session.grid_to_g(None, None)
    implicit_g = np.asarray(session.rho_g()).copy()
    explicit_g = np.zeros_like(implicit_g)
    session.grid_to_g(session.rho_complex(), explicit_g)
    assert _sha(implicit_g) == _sha(explicit_g)
