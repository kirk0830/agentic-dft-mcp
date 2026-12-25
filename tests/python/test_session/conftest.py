"""T4 Session facade 的 pytest fixture 定义。

共享常量/helper 在唯一命名模块 ``si_fixtures.py``（避免 ``tests/python`` 下多个 sibling
``conftest`` 裸模块名碰撞，见该模块 docstring）；本文件只放 fixture，并从那里取依赖。
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT / "tests" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests" / "python"))

# 不经 conftest 直接 import adm：``si_fixtures`` 保证 numpy 先于 adm 载入（逐位 golden 的
# 数值前提，见该模块注释）。破坏这一顺序会让 test_reference 的 sha256 基线在最后 1 ulp 上红。
from si_fixtures import (  # noqa: E402  (Si 体系共享常量 / helper / adm 依赖)
    EIGEN_TOL,
    PP_PATH,
    SI_ANGULAR,
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_EXPANSION,
    SI_NBAND,
    enumerate_planewaves,
    init_gplusk_ekin_kb,
    make_session,
    read_upf,
    run,
    si_input,
    write_initial_guess,
)


@pytest.fixture(scope="module")
def si_pseudopotential():
    return read_upf(PP_PATH)


@pytest.fixture(scope="module")
def si_basis():
    return enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)


@pytest.fixture(scope="module")
def si_scf():
    """run 全网格参考（Γ-only 12 步收敛；G6 的定点单步对照）。

    显式 ``use_symmetry=False``：Session 驻留链无对称约化路径，G6 单步对照须与全网格 oracle
    同口径（wave-26 S1 默认翻转后 driver 默认走 ir-k）。
    """
    return run(
        si_input(), max_iter=200, tol_drho=1e-8, tol_energy=1e-8, use_symmetry=False
    )


@pytest.fixture(scope="module")
def si_resident(si_pseudopotential, si_basis):
    """全覆盖驻留 session：setup + 三组 prepare + cache/三势 staging + 首代 eigensolve。"""
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    kinetic_rows = init_gplusk_ekin_kb(session, si_basis, si_pseudopotential)
    write_initial_guess(session, 0)
    status, converged, niter, residual_norms = session.eigensolve(
        0, SI_NBAND, EIGEN_TOL, 100, SI_EXPANSION, si_basis["ng"]
    )
    return {
        "session": session,
        "basis": si_basis,
        "pseudopotential": si_pseudopotential,
        "kinetic_rows": kinetic_rows,
        "status": status,
        "converged": converged,
        "niter": niter,
        "residual_norms": residual_norms,
    }


@pytest.fixture(scope="module")
def si_closed_resident(si_resident):
    """同 `si_resident` 但已 clean（只消费其数值，不测生命周期）。"""
    yield si_resident
    si_resident["session"].clean()
