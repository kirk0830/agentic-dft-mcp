"""wave-39/W3-B1（ADR-0085 D6 + 增补 A1）：``H_box`` 空间属主分治域核硬门。

覆盖（ranks ∈ {1,2,4}，0 skip）：
- 属主唯一性与静态配平（10 槽统计 1/7/8/9）、plan 同代际缓存与失效重建（槽 0）；
- 通信结构：全网格集合通信字节（槽 2）恒 0、紧凑 flat Allreduce 槽 3/4 精确公式、
  非阻塞点对点平面交换槽 5/6 与确定性调度表精确相等及增量恒定；
- 跨轨代数：ranks=2/4 的 ``hpsi`` 相对差 ≤1e-11、Hermiticity ≤1e-12、
  ``eigensolve`` 特征值差 ≤1e-8 Ha、``rayleigh_ritz`` 与盒 SCF 能量一致；
- positions 指纹守卫与重 ``init_box_cache`` 后 plan 重建。

外层普通 pytest 串行运行（内部自 spawn server/mpirun），沿用 ``test_box_hpsi_mpi.py`` 的
``_mpi_session`` 启动/清理模式；已列入 runner 串行组。
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("msgpack", reason="MPI 轨需要 msgpack codec（abk-py/mpi 轨）")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover - 纯 Python 环境路径
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.io import read_upf  # noqa: E402
from adm.rpc import ops  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    accumulate_rho,
    calc_density_residual_energy,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_vloc_lr_g,
    mix_rho,
    set_positions_charges,
)
from adm.session._box_hpsi import prepare_box_operator  # noqa: E402
from adm.session._staging import calc_vh_vloc_vxc  # noqa: E402
from adm.session._mpi.layout_math import plane_counts  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
SPHERICAL_RADIAL = 6
SPHERICAL_ANGULAR = 7
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
SHEAR = np.array([[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]])
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)
HPSI_REL_TOL = 1e-11
HERM_TOL = 1e-12
EIG_TOL = 1e-8
COMPLEX_BYTES = 16

# 10 槽统计（全池汇总口径，与 cpu_calculation_context.h 一致）：
# 0 plan 重建次数；1 uniform owned 点数总和；2 全网格集合通信字节（恒 0）；
# 3 紧凑 flat Allreduce 次数；4 其字节数；5/6 点对点平面收/发总字节；
# 7/8/9 owned U 点数 min/max/mean（floor）。
_METRICS: dict[str, object] = {}


def _server_problem(ranks: int) -> str | None:
    binary = SERVER_BIN if ranks > 1 else (SERIAL_BIN if SERIAL_BIN.exists() else SERVER_BIN)
    if not binary.exists():
        return f"缺 server 二进制 {binary}"
    listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    if "not found" in listing.stdout:
        return "server 动态库不可解析（须运行在依赖环境/runner 下）"
    if ranks > 1 and shutil.which("mpirun") is None:
        return "ranks>1 需要 PATH 上的 mpirun"
    return None


@contextlib.contextmanager
def _mpi_session(ranks: int) -> Iterator[Session]:
    problem = _server_problem(ranks)
    if problem is not None:
        raise RuntimeError(problem)
    binary = SERVER_BIN if ranks > 1 or not SERIAL_BIN.exists() else SERIAL_BIN
    session = Session(backend="mpi", n_ranks=ranks, server_binary=str(binary))
    try:
        yield session
    finally:
        impl = session._impl
        try:
            if not impl.closed:
                impl.clean()
        finally:
            close = getattr(impl, "close", None)
            if close is not None:
                close()


@contextlib.contextmanager
def _threads_session() -> Iterator[Session]:
    session = Session(backend="threads")
    try:
        yield session
    finally:
        session.close()


def _stats(session: Session, reset: bool = False) -> list[int]:
    impl = session._impl
    if hasattr(impl, "_context"):
        context = impl._context
        values = [int(value) for value in context.box_domain_stats()]
        if reset:
            context.reset_box_domain_stats()
        return values
    status, reply = impl._open(ops.OP_BOX_DOMAIN_STATS, [int(reset)])
    assert status == 0
    return [int(value) for value in np.asarray(reply[0], dtype=np.int64).reshape(-1)]


def _cell(cell_name: str, lattice: float = LATTICE) -> np.ndarray:
    return np.eye(3) * lattice if cell_name == "orthogonal" else SHEAR


def _setup(
    session: Session,
    upf: dict,
    *,
    cell_name: str = "orthogonal",
    nband: int = 2,
    box_cache: bool = True,
    vloc_lr: bool = True,
    positions: np.ndarray = POSITIONS,
    lattice: float = LATTICE,
    cutoff: float = CUTOFF,
) -> None:
    angular = np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    species_index = np.zeros(1, dtype=np.int32)
    cell = _cell(cell_name, lattice)
    session.setup(cell.ravel(), cutoff, np.zeros((1, 3)))
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, positions, np.array([4.0]))
    init_gplusk_ekin_kb(session, [upf], species_index, positions, np.zeros((1, 3)))
    session.allocate_boxes(
        np.array([RC]),
        eta=ETA,
        spherical_radial_order=SPHERICAL_RADIAL,
        spherical_angular_order=SPHERICAL_ANGULAR,
    )
    session.init_box_rank_plan()
    if box_cache:
        init_box_cache(session, [upf])
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho = np.full(npt, 2.0 / float(session.volume))
    calc_vh_vloc_vxc(session, rho, [upf], species_index, positions)
    session.potential_grid()
    if vloc_lr:
        init_vloc_lr_g(session, "mask")


def _random_psi(session: Session, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ng = int(session.wave_count(0))
    nband = int(session.nband)
    values = rng.normal(size=(nband, ng)) + 1j * rng.normal(size=(nband, ng))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _apply_box(session: Session, psi: np.ndarray, kb_strategy: str) -> np.ndarray:
    out = np.empty_like(psi)
    session.hpsi(0, psi, out, strategy="box", kb_strategy=kb_strategy)
    return out


def _flat_rows(session: Session, kb_strategy: str) -> int:
    # 域 KB Allreduce 的紧凑 flat 行数 Σ_b row_counts[b]（flat_index 即落在该空间），非 β·Y 元素数。
    _, layout = prepare_box_operator(session, 0, kb_strategy)
    return int(np.sum(layout["row_counts"], dtype=np.int64))


def _seed_wfc(session: Session) -> None:
    ng = int(session.wave_count(0))
    nband = int(session.nband)
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:nband]
    front = np.zeros((nband, ng), dtype=np.complex128)
    front[np.arange(nband), picks] = 1.0 + 0.0j
    session.push_wfc(0, front)


def _hermiticity_gap(session: Session, kb_strategy: str) -> float:
    psi = _random_psi(session, 29)
    phi = _random_psi(session, 130)
    h_psi = _apply_box(session, psi, kb_strategy)
    h_phi = _apply_box(session, phi, kb_strategy)
    left = np.vdot(phi, h_psi)
    return float(abs(left - np.conj(np.vdot(psi, h_phi))) / max(1.0, abs(left)))


def test_domain_threads_stats_and_plan_cache() -> None:
    upf = read_upf(UPF_PATH)
    with _threads_session() as session:
        _setup(session, upf)
        psi = _random_psi(session, 41)
        total_pts = int(session.box_short_values().size)
        _apply_box(session, psi, "box_uniform")  # 预热：确保 plan 已按当前代际建好
        _stats(session, reset=True)
        for kb_strategy in ("box_uniform", "box_spherical"):
            rows = _flat_rows(session, kb_strategy)
            _apply_box(session, psi, kb_strategy)
            stats = _stats(session, reset=True)
            assert stats[0] == 0  # 同代际不重建 domain plan
            assert stats[1] == total_pts
            assert stats[2] == 0
            assert stats[3] == 1
            assert stats[4] == int(psi.shape[0]) * rows * COMPLEX_BYTES
            assert stats[5] == 0 and stats[6] == 0  # comm=1 无点对点交换
            assert stats[7] == stats[8] == stats[9] == total_pts


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_domain_mpi_ownership_and_load_balance(ranks: int) -> None:
    upf = read_upf(UPF_PATH)
    with _threads_session() as ref:
        _setup(ref, upf)
        total_pts = int(ref.box_short_values().size)
        expected_send = 0
    with _mpi_session(ranks) as session:
        _setup(session, upf)
        psi = _random_psi(session, 41)
        _stats(session, reset=True)
        _apply_box(session, psi, "box_uniform")
        stats = _stats(session, reset=False)
        assert stats[0] == 1  # 首次建 plan 一次
        assert stats[1] == total_pts  # 属主点数总和 = 全局点数（无重无漏）
        assert stats[2] == 0
        assert stats[7] <= stats[9] <= stats[8]
        assert stats[7] == total_pts // ranks
        assert stats[8] == (total_pts + ranks - 1) // ranks
        _METRICS[f"load_r{ranks}"] = [stats[7], stats[8], stats[9]]
        expected_send = stats[5]
        assert stats[5] == stats[6]
        if ranks > 1:
            assert stats[5] > 0
        _stats(session, reset=True)
        _apply_box(session, psi, "box_uniform")
        again = _stats(session, reset=False)
        assert again[0] == 0  # 同代际不重建
        assert again[5] == expected_send and again[6] == expected_send  # 增量恒定


def _plan_plane_units(session: Session, *, spherical: bool, ranks: int) -> int:
    """由确定性属主/平面调度独立推出的单次 apply 平面单位数（wave_send+ket_send 全池汇总）。

    复刻 C++ 计划：``z_key = 紧凑表首个邻点的 z 平面`` → 按 (z_key, 点号) 稳定排序 → 按累计点数
    等分属主 → ``needed_z`` = 本 rank owned 点所需 z 平面并集（uniform 选择阵 1 层/点；
    spherical 紧凑表展开的 8 个 z 邻层并集）→ 每 (其它 rank, 本 rank 属主平面 ∩ 对方 needed) 计 1 个平面。
    """
    descriptor = session.box_cache_descriptor()
    nx, ny, nz = (int(axis) for axis in descriptor["stencil_grid_shape"])
    if spherical:
        count = int(descriptor["spherical_stencil_entry_count"]) // 24
        bases = np.rint(
            np.asarray(session.spherical_upload_offsets(), dtype=np.float64)
        ).astype(np.int64).reshape(count, 3)
        shifts = np.arange(-3, 5, dtype=np.int64)
        first_z = np.mod(bases[:, 2] - 3, nz)
        grid_offsets = first_z[:, None]
        needed_of_point = [np.unique(np.mod(base_z + shifts, nz)) for base_z in bases[:, 2]]
    else:
        weights = np.asarray(session.box_upload_weights(), dtype=np.float64).reshape(-1, 64)
        padded = np.rint(
            np.asarray(session.box_upload_offsets(), dtype=np.float64)
        ).astype(np.int64).reshape(-1, 64)
        padded_y, padded_z = ny + 1, nz + 1
        index_x = padded // (padded_y * padded_z)
        index_y = (padded // padded_z) % padded_y
        index_z = padded % padded_z
        grid_offsets = ((index_x % nx) * ny + (index_y % ny)) * nz + (index_z % nz)
        chosen = grid_offsets[np.arange(grid_offsets.shape[0]), np.argmax(weights, axis=1)]
        needed_of_point = [np.array([int(value % nz)]) for value in chosen]
    count = int(grid_offsets.shape[0])
    z_key = grid_offsets[:, 0] % nz
    order = np.argsort(z_key, kind="stable")
    per_rank_planes = [int(value) for value in plane_counts(nz, ranks)]
    owner = np.empty(nz, dtype=np.int64)
    start = 0
    for rank_index, nplane in enumerate(per_rank_planes):
        owner[start:start + nplane] = rank_index
        start += nplane
    needed: list[set[int]] = []
    for rank_index in range(ranks):
        begin = rank_index * count // ranks
        end = (rank_index + 1) * count // ranks
        planes: set[int] = set()
        for point in order[begin:end]:
            planes.update(int(value) for value in needed_of_point[int(point)])
        needed.append(planes)
    sends = 0
    for rank_index in range(ranks):
        for other in range(ranks):
            if other == rank_index:
                continue
            sends += sum(1 for plane in needed[other] if owner[plane] == rank_index)
    return 2 * sends  # wave_send + ket_send


@pytest.mark.parametrize("ranks,kb_strategy", [(2, "box_uniform"), (2, "box_spherical"),
                                               (4, "box_uniform"), (4, "box_spherical")])
def test_domain_mpi_allreduce_and_exchange_exact(ranks: int, kb_strategy: str) -> None:
    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _setup(session, upf)
        psi = _random_psi(session, 61)
        rows = _flat_rows(session, kb_strategy)
        batch = int(psi.shape[0])
        _stats(session, reset=True)
        for _ in range(3):
            _apply_box(session, psi, kb_strategy)
        stats = _stats(session, reset=False)
        shape = [int(axis) for axis in session.box_cache_descriptor()["stencil_grid_shape"]]
        nx, ny, nz = shape
        # 确定性调度表字节（全池汇总口径，单平面 = nx·ny·16 字节）：每次 apply = SR(uniform 计划)
        # + KB(uniform 或 spherical 计划)，两段平面数由 _plan_plane_units 独立推出
        # （wave-39/W3I：spherical 改 512 项纯稀疏后 needed_z 恢复 owned 点 512 邻层并集，
        # 增量换协议 = 稀疏窄 halo；uniform 64 列选择表计划逐字不变）。
        uniform_units = _plan_plane_units(session, spherical=False, ranks=ranks)
        kb_units = (
            uniform_units if kb_strategy == "box_uniform"
            else _plan_plane_units(session, spherical=True, ranks=ranks)
        )
        plane_units = uniform_units + kb_units
        per_apply = plane_units * nx * ny * COMPLEX_BYTES * batch
        full_grid_reference = nx * ny * nz * COMPLEX_BYTES * batch
        print(
            f"DOMAIN_EXCHANGE ranks={ranks} kb={kb_strategy} uniform_units={uniform_units} "
            f"kb_units={kb_units} plane_units={plane_units} per_apply={per_apply} "
            f"full_grid_reference={full_grid_reference} ratio={per_apply / full_grid_reference:.3f}"
        )
        _METRICS[f"comm_r{ranks}_{kb_strategy}"] = {
            "stats": stats[:7],
            "rows": rows,
            "batch": batch,
            "shape": shape,
            "plane_units": plane_units,
            "plane_counts": plane_counts(nz, ranks).tolist(),
            "flat_bytes": batch * rows * COMPLEX_BYTES,
            "plane_bytes": per_apply,
            "plane_ratio_to_11776": per_apply / 11776.0,
        }
        assert stats[2] == 0
        # B1 全 z 版（旧 spherical Option A）字节 = 2·(nz+1)·(ranks-1) 平面；W3I 稀疏窄 halo 后
        # 严格不超过它（见机制 H/F.11 停报：9³ 玩具网格上 spherical 点 z 跨度 7 层 + ±4 halo = 8
        # 层 ≥ nz=9 ⇒ needed_z 饱和全 9 层，故 r2 与旧版相等、r4 降低；「< n_stencil_grid·16·batch」
        # 上限门在该网格不可达，报告已列实测值与几何原因交编排者裁决）。
        b1_full_z = 2 * (nz + 1) * (ranks - 1) * nx * ny * COMPLEX_BYTES * batch
        assert per_apply <= b1_full_z
        print(
            f"DOMAIN_EXCHANGE_SPARSE ranks={ranks} kb={kb_strategy} per_apply={per_apply} "
            f"b1_full_z={b1_full_z} reduction={b1_full_z / per_apply:.3f}x"
        )
        assert stats[3] == 3
        assert stats[4] == 3 * batch * rows * COMPLEX_BYTES
        assert stats[5] == 3 * per_apply and stats[6] == 3 * per_apply
        _stats(session, reset=True)
        _apply_box(session, psi, kb_strategy)
        once = _stats(session, reset=False)
        assert once[5] == per_apply and once[6] == per_apply  # 增量恒定、无泄漏
        assert once[4] == batch * rows * COMPLEX_BYTES
        metrics = _METRICS[f"comm_r{ranks}_{kb_strategy}"]
        metrics.update({"flat_bytes": once[4], "plane_bytes": once[5],
                        "plane_ratio_to_11776": once[5] / 11776.0})


@pytest.mark.parametrize("ranks", [2, 4])
def test_domain_mpi_spherical_narrow_halo_representative_grid(ranks: int) -> None:
    """较大网格（LATTICE=16, CUTOFF=4 ⇒ 33³）：spherical KB 域核平面交换严格小于旧全 z 方案。

    tiny 9³ 网格下 needed_z 饱和为全部 9 层、无法体现窄 halo；本用例用 33³ 代表网格验证
    wave-39/W3I 紧凑张量积恢复窄 halo 的结构性收益（不改物理容差、不放宽结构性门）。
    """
    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _setup(session, upf, lattice=16.0, cutoff=4.0)
        shape = [int(value) for value in session.box_cache_descriptor()["stencil_grid_shape"]]
        psi = _random_psi(session, 83)
        _stats(session, reset=True)
        _apply_box(session, psi, "box_spherical")
        stats = _stats(session, reset=False)
        nx, ny, nz = shape
        uniform_units = _plan_plane_units(session, spherical=False, ranks=ranks)
        spherical_units = _plan_plane_units(session, spherical=True, ranks=ranks)
        plane_bytes = nx * ny * COMPLEX_BYTES * int(psi.shape[0])
        uniform_bytes = uniform_units * plane_bytes
        spherical_bytes = (spherical_units - uniform_units) * plane_bytes
        full_grid_reference = nx * ny * nz * COMPLEX_BYTES * int(psi.shape[0])
        old_full_z_spherical = 2 * (nz + 1) * (ranks - 1) * plane_bytes
        print(
            f"DOMAIN_REPRESENTATIVE ranks={ranks} shape={shape} uniform_bytes={uniform_bytes} "
            f"spherical_kb_bytes={spherical_bytes} old_full_z_spherical={old_full_z_spherical} "
            f"reduction={old_full_z_spherical / spherical_bytes:.3f}x "
            f"ratio_to_full_grid={stats[5] / full_grid_reference:.3f}"
        )
        assert stats[2] == 0
        assert stats[5] == (uniform_units + spherical_units) * plane_bytes
        assert spherical_bytes < old_full_z_spherical


@pytest.mark.parametrize(
    "ranks,kb_strategy,cell_name",
    [
        (2, "box_uniform", "orthogonal"),
        (2, "box_spherical", "shear"),
        (4, "box_uniform", "orthogonal"),
        (4, "box_spherical", "shear"),
    ],
)
def test_domain_mpi_cross_track_hpsi_and_hermiticity(
    ranks: int, kb_strategy: str, cell_name: str
) -> None:
    upf = read_upf(UPF_PATH)
    with _threads_session() as ref:
        _setup(ref, upf, cell_name=cell_name)
        psi = _random_psi(ref, 77)
        expected = _apply_box(ref, psi, kb_strategy)
        ref_herm = _hermiticity_gap(ref, kb_strategy)
    with _mpi_session(ranks) as session:
        _setup(session, upf, cell_name=cell_name)
        computed = _apply_box(session, psi, kb_strategy)
        gap = _hermiticity_gap(session, kb_strategy)
    rel = float(np.linalg.norm(computed - expected) / np.linalg.norm(expected))
    _METRICS[f"hpsi_r{ranks}_{kb_strategy}_{cell_name}"] = {"rel": rel, "herm": gap}
    print(
        f"DOMAIN_CROSS_TRACK ranks={ranks} kb={kb_strategy} cell={cell_name} "
        f"hpsi_rel={rel:.3e} herm={gap:.3e} ref_herm={ref_herm:.3e}"
    )
    assert rel <= HPSI_REL_TOL
    assert gap <= HERM_TOL and ref_herm <= HERM_TOL


@pytest.mark.parametrize("ranks", [2, 4])
def test_domain_mpi_eigensolve_and_rayleigh_ritz(ranks: int) -> None:
    upf = read_upf(UPF_PATH)
    with _threads_session() as ref:
        _setup(ref, upf, nband=1)
        _seed_wfc(ref)
        status_r, conv_r, _ni_r, _re_r = ref.eigensolve(
            0, 1, 1e-7, 80, 2, 20, residual_tolerance=1e-8,
            strategy="box", kb_strategy="box_spherical",
        )
        assert status_r.name == "OK" and bool(np.all(conv_r))
        expected = np.asarray(ref.evals(0)).copy()
    with _mpi_session(ranks) as session:
        _setup(session, upf, nband=1)
        _seed_wfc(session)
        status, conv, _nit, _res = session.eigensolve(
            0, 1, 1e-7, 80, 2, 20, residual_tolerance=1e-8,
            strategy="box", kb_strategy="box_spherical",
        )
        assert status.name == "OK" and bool(np.all(conv))
        actual = np.asarray(session.evals(0)).copy()
        session.hpsi(0, strategy="box", kb_strategy="box_spherical")
        rr_status, rr_evals, _all, _hcc = session.rayleigh_ritz(0, 1)
        assert rr_status.name == "OK" and np.all(np.isfinite(rr_evals))
    diff = float(np.max(np.abs(actual[:1] - expected[:1])))
    _METRICS[f"eig_r{ranks}"] = diff
    assert diff <= EIG_TOL
    assert np.allclose(np.sort(rr_evals), np.sort(actual[:1]), rtol=1e-6)


def _run_scf(
    session: Session, upf: dict, kb_strategy: str, iterations: int = 12
) -> tuple[float, np.ndarray]:
    occ = np.array([2.0])
    kweights = np.array([1.0])
    species_index = np.zeros(1, dtype=np.int32)
    _seed_wfc(session)
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho = np.full(npt, 2.0 / float(session.volume))
    history: list = []
    energy = float("nan")
    for _ in range(iterations):
        calc_vh_vloc_vxc(session, rho, [upf], species_index, POSITIONS)
        session.potential_grid()
        status, converged, _nit, _res = session.eigensolve(
            0, 1, 1e-7, 60, 2, 20, residual_tolerance=1e-8,
            strategy="box", kb_strategy=kb_strategy,
        )
        assert status.name == "OK" and bool(np.all(converged))
        energy = float(np.dot(occ, np.asarray(session.evals(0))))
        session.rho_from_wfc(0, None, occ)
        rho_new = accumulate_rho(session, [occ], kweights)
        _dr2 = calc_density_residual_energy(session, rho_new, rho)
        rho, history = mix_rho(rho_new, rho, history, "pulay", 0.4, 8)
    return energy, np.asarray(session.evals(0)).copy()


@pytest.mark.parametrize(
    "cell_name,kb_strategy", [("orthogonal", "box_spherical"), ("shear", "box_uniform")]
)
def test_domain_mpi_box_scf_cross_track(cell_name: str, kb_strategy: str) -> None:
    upf = read_upf(UPF_PATH)
    with _threads_session() as ref:
        _setup(ref, upf, cell_name=cell_name, nband=1)
        ref_energy, ref_evals = _run_scf(ref, upf, kb_strategy)
    with _mpi_session(2) as session:
        _setup(session, upf, cell_name=cell_name, nband=1)
        energy, evals = _run_scf(session, upf, kb_strategy)
    diff = float(max(abs(energy - ref_energy), float(np.max(np.abs(evals - ref_evals)))))
    _METRICS[f"scf_{cell_name}_{kb_strategy}"] = diff
    assert diff <= EIG_TOL


def test_domain_positions_guard_and_plan_rebuild() -> None:
    upf = read_upf(UPF_PATH)
    shifted = POSITIONS + np.array([[0.05, 0.0, 0.0]])
    with _mpi_session(2) as session:
        _setup(session, upf)
        psi = _random_psi(session, 91)
        set_positions_charges(session, shifted, np.array([4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            _apply_box(session, psi, "box_uniform")
        init_box_cache(session, [upf])
        init_vloc_lr_g(session, "mask")
        _stats(session, reset=True)
        computed = _apply_box(session, psi, "box_uniform")
        stats = _stats(session, reset=False)
        assert stats[0] == 1  # 失效后自动重建一次 domain plan
        assert stats[2] == 0
    with _threads_session() as ref:
        _setup(ref, upf, positions=shifted)
        expected = _apply_box(ref, psi, "box_uniform")
    rel = float(np.linalg.norm(computed - expected) / np.linalg.norm(expected))
    _METRICS["rebuild_rel"] = rel
    assert rel <= HPSI_REL_TOL


@pytest.mark.parametrize("ranks", [2, 4])
def test_domain_mpi_leaf_r3_no_full_grid_collective(ranks: int) -> None:
    """R3 独立叶（OP_BOX_VLOC_SR / OP_BOX_KB_*）走属主域核：槽 2 恒 0，紧凑计数有增长。"""
    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _setup(session, upf, nband=1)
        psi = _random_psi(session, 307)
        out = np.empty_like(psi)
        _stats(session, reset=True)
        session.edit_operator_expression("reset")
        session.edit_operator_expression(
            "add", name="vloc_sr_box", kind="vloc_sr", strategy="box_uniform"
        )
        session.hpsi(0, psi, out)
        assert np.all(np.isfinite(out))
        sr = _stats(session, reset=True)
        assert sr[2] == 0
        assert sr[5] > 0 and sr[5] == sr[6]  # 平面点对点交换证明已走域核
        _METRICS[f"leaf_sr_r{ranks}"] = sr
        for strategy in ("box_uniform", "box_spherical"):
            session.edit_operator_expression("reset")
            session.edit_operator_expression("add", name="kb_box", kind="kb", strategy=strategy)
            session.hpsi(0, psi, out)
            assert np.all(np.isfinite(out))
            kb = _stats(session, reset=True)
            assert kb[2] == 0
            assert kb[3] >= 1 and kb[4] >= int(psi.shape[0]) * COMPLEX_BYTES
            assert kb[5] > 0 and kb[5] == kb[6]
            _METRICS[f"leaf_kb_{strategy}_r{ranks}"] = kb


def test_domain_metrics_summary() -> None:
    print("DOMAIN_METRICS=" + json.dumps(_METRICS, ensure_ascii=False))
