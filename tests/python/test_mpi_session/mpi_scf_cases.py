"""M3b MpiSession 验收测试的共享常量 / helper（唯一命名，避免 sibling ``conftest`` 裸名碰撞）。

卡片（``docs/tasks/wave-3/16a-7-m3b-mpisession.md``）要求**复用既有体系夹具而非重造物理**：
Si / 多 k / SiC / 展宽的输入构造、SCF 收敛门（``SCF_KWARGS`` / ``SIC_SCF_KWARGS`` /
``SMEARING_SIGMA``）、``ORACLE_TOL`` 与 ``assert_matches_oracle`` 一律取自 T5b 参考环夹具
（``test_session/test_reference/conftest.py``），Si 几何常量取自 ``test_session/si_fixtures.py``。
本模块只加"怎么起 MPI server、跑完怎么收尸、驻留场怎么取"这类测试基础设施。

导入顺序即数值契约：``numpy`` 必须先于 ``adm`` 载入（逐位对照与 BLAS 归约序相关，与
``test_session/si_fixtures.py`` 的同款注释同一个理由）。

**P=1 逐位对照的实测边界**（本文件服务于 gate 5）：staging 推送 / ``FETCH_FIELD`` 归并 /
FFT（``grid_to_g`` / ``g_to_grid``）/ ``rho_from_wfc`` / ``hpsi`` 在 client 进程核与 server
进程核之间**逐位相同**；唯一例外是 ``eigensolve`` 的 Davidson 迭代，``evals`` 差实测
~1.2e-13（run-to-run 各自确定性，跨进程才差）——故全链收敛量按 ``ORACLE_TOL``（1e-8）对照，
逐位断言只落在不含 Davidson 迭代的路径上（见各 test 模块 docstring）。
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
_EXTRA_PATHS = (REPO_ROOT / "python", REPO_ROOT / "tests" / "python", REPO_ROOT / "tests" / "python" / "test_session")
for _extra in _EXTRA_PATHS:
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.scf import enumerate_kpoints, enumerate_planewaves, run_scf  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_gplusk_ekin_kb,
    fill_forces_staging,
    init_rho_from_atomic,
    calc_vh_vloc_vxc,
    init_kbproj_vloc_core_tables,
    reference_scf,
    init_wfc,
)
from adm.session._staging import _fill_radial_tables  # noqa: E402  (25d-3b 方案 A 显式装填)
from si_fixtures import (  # noqa: E402  (Si 体系常量 / 赝势读取 / 输入构造)
    PP_PATH,
    SI_ANGULAR,
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_NBAND,
    SI_OCCUPATION,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
    read_upf,
    si_input,
)
from test_session.test_reference.conftest import (  # noqa: E402  (T5b 权威容差 / 输入 / 对照 helper)
    ORACLE_TOL,
    SCF_KWARGS,
    SIC_SCF_KWARGS,
    SMEARING_SIGMA,
    assert_matches_oracle,
    multik_input,
    sic_input,
)

#: 验收门覆盖的 rank 数（计数交叉校验与 push∘fetch 用 2/4；全链对照另含 1）。
MPI_RANKS = (2, 4)
ALL_RANKS = (1, 2, 4)

#: MPI 轨导出量（forces）对照的绝对底（A1.7② 实测定档）。两次独立 SCF（mine vs oracle）各收敛到
#: 1e-8，导出量差可达数倍收敛门 ⇒ 1e-8 绝对底对 forces 结构性偏薄。实测 1.262/1.277/1.280e-8
#: （si-gamma forces，CI main b09ccb5 job 150950341037）+ 1.771e-8（P1 全链 chain worst，同 job）
#: → 选定 6e-8 → 裕度 3.39×（对 chain worst）/ 4.69×（对 forces worst 1.280e-8）。
#: 与 23k-g spin rho_spin 逐量 6e-8 同档；相对项 ORACLE_RTOL 与 n_electrons/charge 纯绝对判据
#: 均不变，threading 族用点不动。
MPI_FORCES_ATOL = 6e-8


def _resolve_binary(raw: str) -> Path:
    """``ADM_SERVER_BIN`` → 绝对路径（相对路径按仓库根解析，避免测试 cwd 漂移）。"""
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


#: server 二进制（SPMD 构建；``mpirun -n P`` 与单 rank 直跑都用它）。
SERVER_BIN = _resolve_binary(os.environ.get("ADM_SERVER_BIN", "build-server/server/adm_compute_server"))
MPIRUN = shutil.which("mpirun")


def unresolved_libraries(binary: Path) -> str:
    """``ldd`` 输出里 ``not found`` 的行（缺伪根 ``LD_LIBRARY_PATH`` 时 server 会在 READY 前挂死）。"""
    try:
        listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    except OSError as error:
        return str(error)
    return "; ".join(line.strip() for line in listing.stdout.splitlines() if "not found" in line)


def server_problem(ranks: int) -> str | None:
    """server 不可用的原因（``None`` = 可用）；缺二进制/缺库一律显式 skip，不算通过。"""
    if not SERVER_BIN.exists():
        return f"缺 server 二进制 {SERVER_BIN}（构建见 docs/env/08-server-build.md）"
    unresolved = unresolved_libraries(SERVER_BIN)
    if unresolved:
        return f"server 动态库不可解析（须导出伪根 LD_LIBRARY_PATH）：{unresolved}"
    if ranks > 1 and MPIRUN is None:
        return f"ranks={ranks} 需要 PATH 上的 mpirun"
    return None


def close_session(session: Session) -> None:
    """``clean`` + ``close``：MPI 轨的 ``close`` 是 facade 外的进程收尾（防 mpirun 僵尸）。"""
    impl = session._impl
    try:
        if not impl.closed:
            impl.clean()
    finally:
        close = getattr(impl, "close", None)
        if close is not None:
            close()


@contextlib.contextmanager
def mpi_session(ranks: int) -> Iterator[Session]:
    """起一个 ``n_ranks=ranks`` 的 MPI 轨 Session，出块无条件 clean + close。"""
    problem = server_problem(ranks)
    if problem is not None:
        pytest.skip(problem)
    session = Session(backend="mpi", n_ranks=ranks, server_binary=str(SERVER_BIN))
    try:
        yield session
    finally:
        close_session(session)


@contextlib.contextmanager
def threads_session() -> Iterator[Session]:
    """同体系的 threads 轨 Session（P=1 逐位对照基准）。"""
    session = Session(backend="threads")
    try:
        yield session
    finally:
        session.clean()


#: gate-4 的四个 SCF 案例：名字 → (输入构造, 收敛门, 额外 kwargs)。容差与输入全取自 T5b 夹具。
CASES: dict[str, tuple[object, dict, dict]] = {
    "si-gamma": (si_input, SCF_KWARGS, {}),
    "si-multik": (multik_input, SCF_KWARGS, {}),
    "sic-multispecies": (sic_input, SIC_SCF_KWARGS, {}),
    "si-smearing": (si_input, SCF_KWARGS, {"smearing_sigma": SMEARING_SIGMA}),
}
CASE_NAMES = tuple(CASES)


def oracle_result(name: str) -> dict:
    """冻结的 ``run_scf`` oracle（与参考环共用同一份收敛门）。"""
    builder, kwargs, extra = CASES[name]
    return run_scf(builder(), **kwargs, **extra)


def mpi_reference(name: str, ranks: int) -> dict:
    """MpiSession 上的 ``reference_scf``（跑完 clean + close，返回 caller-owned plain dict）。"""
    builder, kwargs, extra = CASES[name]
    with mpi_session(ranks) as session:
        return reference_scf(session, prepare_input(builder()), **kwargs, **extra)


def threads_reference(name: str) -> dict:
    """threads 轨 Session 上的同一 ``reference_scf``（P=1 全链对照基准）。"""
    builder, kwargs, extra = CASES[name]
    with threads_session() as session:
        return reference_scf(session, prepare_input(builder()), **kwargs, **extra)


def si_setup_args(kmesh: tuple[int, int, int] = (1, 1, 1)) -> tuple[np.ndarray, float, np.ndarray]:
    """Si 体系的 setup 入参 ``(cell, cutoff, k_cart)``：几何取夹具，k 点取 ``adm.scf`` 纯函数。"""
    basis = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    kpoints = enumerate_kpoints(list(kmesh), basis["reciprocal"])
    return SI_CELL_BOHR, SI_CUTOFF_HARTREE, np.asarray(kpoints["k_cart"], dtype=np.float64)


def prepare_si_session(session: Session, *, kmesh: tuple[int, int, int] = (1, 1, 1)) -> dict:
    """Si 全覆盖备料：setup + 五组 prepare + 三组 staging + 势组装 + 一次 hpsi。

    全部经**生产原语**（``_staging`` / ``_warmstart`` / ``Session.push_*``），测试不重造物理；
    这样 threads 与 MPI 两轨拿到的是同一份客户端算出的驻留值，逐位对照才有意义。

    **方案 A（25d-3b / 25e-1b）**：threads 与 MPI 生产轨 D 组径向四槽均不随 staging 装填
    （两轨径向表统一走 pwproj F 组；D 槽保留至 25e-3 删除）；跨轨逐位对比前，用保留的装填函数
    在两轨显式写入同一份 UPF 源数据（D 四场仍在对比集），覆盖不减、断言不弱化。
    """
    pseudopotential = read_upf(PP_PATH)
    cell, cutoff, k_cart = si_setup_args(kmesh)
    natom = int(SI_POSITIONS_BOHR.shape[0])
    mesh_size = int(np.asarray(pseudopotential["mesh"]["r"]).size)
    presence = np.array([1 if pseudopotential["nlcc"] is not None else 0], dtype=np.uint8)
    session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(natom, [SI_ANGULAR], [mesh_size], presence, SI_SPECIES_INDEX, SI_CUTOFF_RHO)
    init_kbproj_vloc_core_tables(session, [pseudopotential])
    _fill_radial_tables(session, 0, pseudopotential)
    # 25e-1b：MPI 生产已驻留算 P（25e-1a RPC 面 + 分派门切换）⇒ 两轨同 C++ 核同输入（驻留-驻留
    # 同源），kb_p 逐位可比；旧「两轨都强制 resident_p=False 同源钉」随 MPI 生产切驻留退役
    # （oracle 参考环的 resident_p=False 旧路保留，见 _init_kb_legacy）。
    init_gplusk_ekin_kb(
        session, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart
    )
    fill_forces_staging(session, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
    init_wfc(session, 0, SI_NBAND)
    init_rho_from_atomic(session, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
    calc_vh_vloc_vxc(
        session,
        np.asarray(session.rho_grid()).copy(),
        [pseudopotential],
        SI_SPECIES_INDEX,
        SI_POSITIONS_BOHR,
    )
    session.hpsi(0)
    return {"pseudopotential": pseudopotential}


#: 驻留场快照（覆盖 slab / density G / wave 球 / replicated 四种口径；名 → 访问器）。
FIELD_ACCESSORS: dict[str, object] = {
    "rho_grid": lambda session: session.rho_grid(),
    "rho_complex": lambda session: session.rho_complex(),
    "vxc_grid": lambda session: session.vxc_grid(),
    "potential_grid_field": lambda session: session.potential_grid_field(),
    "rho_g": lambda session: session.rho_g(),
    "vh_g": lambda session: session.vh_g(),
    "vloc_g": lambda session: session.vloc_g(),
    "vxc_g": lambda session: session.vxc_g(),
    "wfc": lambda session: session.wfc(0),
    "hpsi_apply": lambda session: session.hpsi_apply(0),
    "kinetic": lambda session: session.kinetic(0),
    "g_shifted": lambda session: session.g_shifted(0),
    "kb_p": lambda session: session.kb_p(0),
    "kb_c": lambda session: session.kb_c(),
    "beta_radial": lambda session: session.beta_radial(0),
    "projector_coupling": lambda session: session.projector_coupling(0),
    "grid_radius": lambda session: session.grid_radius(0),
    "grid_weights": lambda session: session.grid_weights(0),
    "vloc_form_factor": lambda session: session.vloc_form_factor(0),
    "core_form_factor": lambda session: session.core_form_factor(0),
    "positions": lambda session: session.positions(),
    "charges": lambda session: session.charges(),
    # 25e-1b：pwproj F 组径向三场（threads 驻留视图 / MPI FETCH_FIELD 归并；同源逐位）。
    "pwproj_radial": lambda session: session.pwproj_radial(0),
    "pwproj_grid_radius": lambda session: session.pwproj_grid_radius(0),
    "pwproj_grid_weights": lambda session: session.pwproj_grid_weights(0),
}

#: 写点（``push_X``）→ 读点对照：23 个 push_X 全覆盖（M3c 冻结的写契约面 + wave-8/19d rho_g +
#: 25e-1b pwproj 径向三场）。
PUSH_CASES: dict[str, tuple[object, object]] = {
    "g_shifted": (lambda s, v: s.push_g_shifted(0, v), lambda s: s.g_shifted(0)),
    "kinetic": (lambda s, v: s.push_kinetic(0, v), lambda s: s.kinetic(0)),
    "kb_p": (lambda s, v: s.push_kb_p(0, v), lambda s: s.kb_p(0)),
    "kb_c": (lambda s, v: s.push_kb_c(v), lambda s: s.kb_c()),
    "beta_radial": (lambda s, v: s.push_beta_radial(0, v), lambda s: s.beta_radial(0)),
    "projector_coupling": (
        lambda s, v: s.push_projector_coupling(0, v),
        lambda s: s.projector_coupling(0),
    ),
    "grid_radius": (lambda s, v: s.push_grid_radius(0, v), lambda s: s.grid_radius(0)),
    "grid_weights": (lambda s, v: s.push_grid_weights(0, v), lambda s: s.grid_weights(0)),
    "vloc_form_factor": (
        lambda s, v: s.push_vloc_form_factor(0, v),
        lambda s: s.vloc_form_factor(0),
    ),
    "core_form_factor": (
        lambda s, v: s.push_core_form_factor(0, v),
        lambda s: s.core_form_factor(0),
    ),
    "rho_complex": (lambda s, v: s.push_rho_complex(v), lambda s: s.rho_complex()),
    "rho_grid": (lambda s, v: s.push_rho_grid(v), lambda s: s.rho_grid()),
    "rho_g": (lambda s, v: s.push_rho_g(v), lambda s: s.rho_g()),
    "vh_g": (lambda s, v: s.push_vh_g(v), lambda s: s.vh_g()),
    "vloc_g": (lambda s, v: s.push_vloc_g(v), lambda s: s.vloc_g()),
    "vxc_grid": (lambda s, v: s.push_vxc_grid(v), lambda s: s.vxc_grid()),
    "wfc": (lambda s, v: s.push_wfc(0, v), lambda s: s.wfc(0)),
    "evals": (lambda s, v: s.push_evals(0, v), lambda s: s.evals(0)),
    "positions": (lambda s, v: s.push_positions(v), lambda s: s.positions()),
    "charges": (lambda s, v: s.push_charges(v), lambda s: s.charges()),
    # 25e-1b：pwproj 径向三场写点（MPI 轨 PUSH_FIELD 逆置换/广播；threads 视图写同形）。
    "pwproj_radial": (
        lambda s, v: s.push_pwproj_radial(0, v),
        lambda s: s.pwproj_radial(0),
    ),
    "pwproj_grid_radius": (
        lambda s, v: s.push_pwproj_grid_radius(0, v),
        lambda s: s.pwproj_grid_radius(0),
    ),
    "pwproj_grid_weights": (
        lambda s, v: s.push_pwproj_grid_weights(0, v),
        lambda s: s.pwproj_grid_weights(0),
    ),
}


def assert_bitwise(name: str, actual: np.ndarray, expected: np.ndarray) -> None:
    """逐位相同（形状 / dtype / 每个元素）——P=1 归并与 push∘fetch 的唯一判据。"""
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, f"{name} 形状 {actual.shape} != 期望 {expected.shape}"
    assert actual.dtype == expected.dtype, f"{name} dtype {actual.dtype} != 期望 {expected.dtype}"
    maxabs = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
    assert np.array_equal(actual, expected), f"{name} 非逐位相同（maxabs={maxabs:.3e}）"


def pattern_like(array: np.ndarray, salt: int = 1) -> np.ndarray:
    """与 ``array`` 同形状/dtype 的确定性 ramp（push∘fetch 恒等探针；非物理量）。"""
    template = np.asarray(array)
    ramp = np.arange(template.size, dtype=np.float64).reshape(template.shape)
    values = 0.125 * ramp + 1.0e-3 * salt
    if np.iscomplexobj(template):
        values = values + 1j * (0.0625 * ramp - 2.0e-3 * salt)
    return values.astype(template.dtype)
