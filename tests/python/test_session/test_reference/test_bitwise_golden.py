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
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

#: 三个体系的基线指纹：``n_iterations`` + 终态数组 sha256 + 精确标量。
BASELINE = {
    "si_gamma": {
        "n_iterations": 18,
        "energy": -9.05281890706374,
        "free_energy": -9.05281890706374,
        "entropy": 0.0,
        "n_electrons": 8.0,
        "energy_history": "547042393d993b926a95c6a9b398fe265e05579d3702836138177fe1b5fef83b",
        "drho_history": "2c3bacf8b5420c5d7fc212ddf44a35ccc8b221209a8151bd6ab1cd8f51f8d167",
        "rho_grid": "07008e50c61aa303f09605d04c7a9e8f94eeb71ef4ae7f736266bb949b8c1dcc",
        "forces": "6ca9ee5b04930f86033589291afec7136898da897855c38bf58912ad8fa25b0b",
        "evals": "652d854e4ab4e1ce5b12551a3e4229ed4cd699e54006cef4d26437756ab81fe7",
        "occupation": "cd34cc32a2fbe9220600b249a3fe6562dc85f45cad9f1ddd32b535591fb78415",
    },
    "si_multik": {
        "n_iterations": 19,
        "energy": -9.684254184889179,
        "free_energy": -9.684254184889179,
        "entropy": 0.0,
        "n_electrons": 8.0,
        "energy_history": "5b23eb32aae33ae3d31906e6060bfd4f8245e71a1c70543504af09c451d87fdd",
        "drho_history": "927e4453f11c14fbecf54f0e77a60004e981041619582a19dec802c3e23dd710",
        "rho_grid": "73d098e1551842f66ded330cc27f8a047c2bfa085aa6c1cf832a05ad3df31f81",
        "forces": "afdb4a7dbd15c490c554dd0bd3e5e329fb2165d6b9796b55f8d77f51d495031c",
        "evals": "15ab3e938456266aede396e1adc032f1a04d82fd6bad7fdf494d2e655c3ecd64",
        "occupation": "b17f803f8827b5906e19d56acdf8cb58eb2ddf299ea73ae6b51b6a3df175c79b",
    },
    "sic": {
        "n_iterations": 52,
        "energy": -10.197659957286549,
        "free_energy": -10.197659957286549,
        "entropy": 0.0,
        "n_electrons": 8.0,
        "energy_history": "299194fe189e483b2cab7b14f819a97b16bbea038bb950d5b5625bd1b40f22aa",
        "drho_history": "c41cf0f6cfe1528aaeb54db0eb322235905724e146ba46b5c0ef4be2786ddad4",
        "rho_grid": "5541bbe97b64c5231299a2c87be3fc59bfeba477782844ad126de3a6a0a2d442",
        "forces": "806ebeb631f1caee85c4aa3f825c4d34742b8c408ec277bfd287218c81acd33e",
        "evals": "fef30238f6011ba3c649eeedb07952983df9959c868c42ab96f058f8eff44c94",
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
