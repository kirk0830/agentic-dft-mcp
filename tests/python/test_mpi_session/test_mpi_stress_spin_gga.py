"""18f：自旋 / GGA 的 XC 应力三项在 **MPI 轨**的端到端自测（P=1 与 P=2 真跑）。

被测（只测接线，公式零改）：
``MpiSession.stress_xc_spin`` / ``stress_gga_flux`` / ``stress_flux_spin``
（``python/adm/session/_mpi/hotops.py`` → ``OP_STRESS_XC_SPIN`` ``0x0210`` /
``OP_STRESS_GGA_FLUX`` ``0x0211`` / ``OP_STRESS_FLUX_SPIN`` ``0x0212`` →
``server/dispatch_hot.cpp`` 的 ``stress_slab_field``（scatterv 取本 rank slab）→
``src/binding/context_kernels.cpp`` → ``include/adm/scf/stress.h:152-262``），
以及 ``adm.session._stress.spin_xc_terms`` 的**加法编排**（对角 + 通量，不 fusion）。

**期望值口径**：同批次 numpy 参考 = ``adm.scf.stress_xc_spin`` 的三个参考核（wave-7/18e）。
该模块自身已被 golden 钉到 ``1e-12``（``tests/python/test_stress_spin_gga.py``），C++ 绑定侧
与同一参考的 ``1e-12`` 一致性已由 threads 轨 ``tests/python/test_session/test_stress_binding_spin_gga.py``
钉住；本文件额外覆盖 **wire 打包序（逐 rank 分段）+ 跨 rank 归约 + 全局 npt 测度**：
P=2 时每个 rank 只送本 rank 的 ``width·slab`` 段（``_stress_operand`` 的 rank 序拼接），
server 侧 scatterv 解包回 slab 借用序，核内 ``allreduce`` 部分和后再除**全局** ``npt``。
故 P=2 与参考（整张网格一次算完）一致到 ``1e-12`` 本身就是归约指纹：多算/少算一层、
测度按局部 npt 除、或分段拼接错位都会以局部量级（``O(1e-2)`` 相对）暴露。

**为什么要 ``allocate_stress`` 全套前置**：``context_stress_*`` 的守卫（``require_stress``）
要求 setup + eigensolve + kb + forces + stress 五级就绪，且 25e-1b 起 server ``PREPARE_STRESS``
另有 pwproj_ready wire 时序门（故 fixture 先 ``init_pwproj_tables``）；三个原语本身**不消费**
任何驻留场（场由调用方逐次下发），故本文件不跑 SCF。

构型：Si 夹具胞（``SI_CELL_BOHR``）+ ``SI_CUTOFF_HARTREE`` ⇒ 网格 ``21³``、``npt = 9261``；
场是**非对称**的解析平滑场（两通道、三分量互不相同，通道/分量换序或漏项以 ``O(1e-2)`` 暴露）。

运行（先导出伪根前缀，见 ``conftest.py`` 模块文档）：
    P=$HOME/data/micromamba/envs/adm-deps
    PATH=$P/bin:$PATH \\
    LD_LIBRARY_PATH=$P/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu/openblas-pthread \\
    OPAL_PREFIX=$P micromamba run -n abk-py python -m pytest \\
        tests/python/test_mpi_session/test_mpi_stress_spin_gga.py -s
"""

from __future__ import annotations

import numpy as np
import pytest
from mpi_scf_cases import (
    PP_PATH,
    SI_ANGULAR,
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    mpi_session,
    read_upf,
    si_setup_args,
)

from adm.scf.stress_analytic import voigt
from adm.scf.stress_xc_spin import (
    calc_stress_flux_spin,
    calc_stress_gga_flux,
    calc_stress_xc_diagonal,
    calc_stress_xc_spin,
)
from adm.session import init_pwproj_tables
from adm.session._stress import spin_xc_terms, voigt_to_matrix

#: 绑定 vs 同批次 18e 参考核（参考自身已对 golden 钉到 1e-12；threads 轨同容差）。
TOL = 1e-12
#: 参考 XC 能量标量（Hartree；本测试只验代数，不与 SCF 能量项挂钩）。
XC_ENERGY = 0.37


def _fields(session, points: int) -> dict:
    """``(npt, …)`` 非对称解析场：以网格线性坐标作探针（纯代数，与物理归一无关）。"""
    nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
    axes = [np.arange(n) / n for n in (nx, ny, nz)]
    fractions = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    assert fractions.shape[0] == points
    # 沿三个网格轴的解析波（相位与系数逐分量不同）
    def wave(axis: int, phase: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        angle = 2.0 * np.pi * fractions[:, axis] + phase
        gradient = np.zeros_like(fractions)
        gradient[:, axis] = 2.0 * np.pi * np.cos(angle)
        return np.sin(angle), gradient

    c0, g0 = wave(0)
    c1, g1 = wave(1, 0.7)
    c2, g2 = wave(2, 1.3)
    density = np.stack([1.0 + 0.40 * c0 + 0.15 * c1, 0.90 + 0.25 * c2 + 0.10 * c0], axis=-1)
    gradient = np.stack([0.40 * g0 + 0.15 * g1, 0.25 * g2 + 0.10 * g0], axis=1)
    potential = np.stack([-1.20 + 0.20 * c0 + 0.05 * c2, -0.90 + 0.10 * c1 + 0.08 * c2], axis=-1)
    vsigma = np.stack([0.30 + 0.05 * c0, 0.02 + 0.01 * c1, 0.25 + 0.04 * c2], axis=-1)
    up, down = gradient[:, 0], gradient[:, 1]
    uu, ud, dd = vsigma[..., 0], vsigma[..., 1], vsigma[..., 2]
    flux = np.stack(
        [2.0 * uu[:, None] * up + ud[:, None] * down, ud[:, None] * up + 2.0 * dd[:, None] * down],
        axis=1,
    )
    return {"density": density, "potential": potential, "gradient": gradient, "flux": flux}


@pytest.fixture(scope="module", params=[1, 2], ids=["P1", "P2"])
def resident(request):
    """Si 夹具胞 + 五级应力前置（不跑 SCF：三原语只消费调用方给的场），P=1 与 P=2 各起一次。"""
    ranks = int(request.param)
    with mpi_session(ranks) as session:
        cell, cutoff, k_cart = si_setup_args()
        upf = read_upf(PP_PATH)
        session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
        session.allocate_eigensolve(8, 2)
        session.allocate_kb(SI_ANGULAR, 1)
        session.allocate_forces(
            1,
            [SI_ANGULAR],
            [int(np.asarray(upf["mesh"]["r"]).size)],
            np.zeros(1, dtype=np.uint8),
            np.zeros(1, dtype=np.int32),
            4.0 * cutoff,
        )
        # 25e-1b：PREPARE_STRESS 增 pwproj_ready wire 时序门（应力径向表/耦合消费 F 组与驻留块）。
        init_pwproj_tables(session, [upf])
        session.allocate_stress(0.5)
        points = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        volume = float(session.volume)
        yield {
            "session": session,
            "fields": _fields(session, points),
            "npt": points,
            "volume": volume,
        }


def _ok(status: object) -> None:
    assert int(status) == 0, f"核返回非 OK 状态：{status}"


def _close(label: str, mine, expected) -> float:
    """``mine ≈ expected``（``TOL`` 相对，尺度取参考最大分量且不小于 1）并返回实测偏差。"""
    expected = np.asarray(expected, dtype=np.float64)
    deviation = float(np.max(np.abs(np.asarray(mine) - expected)))
    scale = max(float(np.max(np.abs(expected))), 1.0)
    assert float(np.max(np.abs(expected))) > 1e-6, f"{label}: 参考恒为零 ⇒ 无区分度"
    assert deviation < TOL * scale, f"{label}: |mpi - reference| = {deviation:.3e}"
    print(f"[measured] {label}: {deviation:.3e}")
    return deviation


# --------------------------------------------------------------- 三条原语：逐项对 18e 参考
def test_stress_xc_spin_matches_reference(resident) -> None:
    """③′ 自旋 per-channel 对角项：MPI 轨 ↔ 18e 参考核 ``1e-12``（非对角精确 0）。"""
    fields = resident["fields"]
    status, stress_6 = resident["session"].stress_xc_spin(
        XC_ENERGY, fields["potential"], fields["density"]
    )
    _ok(status)
    expected = calc_stress_xc_spin(
        XC_ENERGY, fields["potential"], fields["density"], resident["volume"], resident["npt"]
    )
    _close("mpi stress_xc_spin", voigt_to_matrix(stress_6), expected)
    assert not np.any(np.asarray(stress_6)[3:]), "对角核的非对角分量必须精确为 0"


def test_stress_gga_flux_matches_reference(resident) -> None:
    """③″ GGA 通量项（nspin=1 切片）：MPI 轨 ↔ 18e 参考核 ``1e-12``，非对角必须非零。"""
    fields = resident["fields"]
    flux, gradient = fields["flux"][:, 0], fields["gradient"][:, 0]
    status, stress_6 = resident["session"].stress_gga_flux(flux, gradient)
    _ok(status)
    _close(
        "mpi stress_gga_flux",
        voigt_to_matrix(stress_6),
        calc_stress_gga_flux(flux, gradient, resident["npt"]),
    )
    assert np.any(np.asarray(stress_6)[3:]), "平滑非对称场的通量项非对角应为非零"


def test_stress_flux_spin_matches_reference(resident) -> None:
    """③‴ 自旋交叉通道通量项：MPI 轨 ↔ 18e 参考核 ``1e-12``。"""
    fields = resident["fields"]
    status, stress_6 = resident["session"].stress_flux_spin(fields["flux"], fields["gradient"])
    _ok(status)
    _close(
        "mpi stress_flux_spin",
        voigt_to_matrix(stress_6),
        calc_stress_flux_spin(fields["flux"], fields["gradient"], resident["npt"]),
    )


# ------------------------------------------------------------ 加法编排：spin_xc_terms 总装
def test_spin_xc_terms_matches_reference(resident) -> None:
    """nspin=2 GGA：``spin_xc_terms`` = 对角核 + 交叉通道通量核（参考总装一致、不加倍）。"""
    fields = resident["fields"]
    matrix = spin_xc_terms(
        resident["session"],
        XC_ENERGY,
        fields["potential"],
        fields["density"],
        fields["flux"],
        fields["gradient"],
    )
    integral = (
        resident["volume"] / resident["npt"] * float(np.sum(fields["potential"] * fields["density"]))
    )
    expected = calc_stress_xc_diagonal(XC_ENERGY, integral, resident["volume"]) + (
        calc_stress_flux_spin(fields["flux"], fields["gradient"], resident["npt"])
    )
    _close("mpi spin_xc_terms(spin)", matrix, expected)
    diagonal_only = spin_xc_terms(
        resident["session"], XC_ENERGY, fields["potential"], fields["density"]
    )
    _close(
        "mpi spin_xc_terms(diagonal only)",
        diagonal_only,
        calc_stress_xc_diagonal(XC_ENERGY, integral, resident["volume"]),
    )


def test_voigt_convention_round_trips() -> None:
    """6 向量 ↔ 3×3 的 Voigt 约定在本轨与 threads/GPU 同源（防包装侧私自换序）。"""
    vector = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
    assert np.allclose(voigt(voigt_to_matrix(vector)), vector, rtol=0.0, atol=0.0)
