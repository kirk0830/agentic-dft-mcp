"""平面波并行 FFT（mpi4py）：z-slab ↔ z-pencil 转置，与 numpy 参考实现同契约（ADR-0017 step4）。

为什么单开一个模块：``planewave.py`` 是串行 numpy 参考路径（**默认路径，逐位不变**）；并行 FFT
是 **opt-in 的独立新增**，只在显式调用时走 MPI。同一物理原语换一种"来源"（这里来源是多 rank
通信），按 RULES §3 的"同量多法时名字带来源"落在模块路径上（``planewave_mpi``），函数名里
不再塞 ``mpi`` 前缀噪声。

契约与 :func:`abk.scf.planewave.fft_grid_to_g` / :func:`fft_g_to_grid` **逐字一致，不得分叉**：

- ``field_G = fftn(field_r) / npt``，``field_r = npt · ifftn(field_G)``，``npt = prod(grid_shape)``；
- 展平顺序 C 序、**ix 最快、iz 最外**：``index = (iz·ny + iy)·nx + ix``；同一套展平下标就是
  :func:`abk.scf.planewave.enumerate_planewaves` 的 FFT 频率序下标（``sphere_index`` 同一索引空间）；
- 批量只在末维（单带）；本模块**只做单带**，批量带合并留后续任务卡。

两套并存的分布（记号为 ``docs/tasks/wave-0/01-report-pw-storage-parallel.md`` §5 自有记号）：

- **实空间 z-slab**（:func:`decompose_slab`）：z 方向连续切，``nplane[ip] = nz/P + (ip < nz%P)``，
  ``zstart[ip]`` 为前缀和，本 rank 的 ``npt_loc = nplane[irank]·npt_plane`` 个格点，
  布局 ``[iz][iy][ix]``（ix 最快、z 最外），下游的 |ψ|²、V(r) 乘法逐 slab 本地无通信。
- **倒空间 z-pencil**（:func:`decompose_sticks`）：以整条 (ix,iy) 棒为最小单元，**绝不在 z 方向
  切开一条棒**；分配用"降序 + 贪心最少平面波"启发式均衡本 rank 的 ``ng``；``ig2isz[ig]`` 把本地
  系数序映射到 FFT 工作缓冲位置 ``stick_index·nz + iz``。

**只传球内的棒**（球内没有任何 iz 的 (ix,iy) 列整列丢弃）：这些列的 G 系数在球外、按基组约定恒
为 0，传它们是把通信量白送；丢弃是精确的，不是近似。

转置（每变换方向**恰好一次** Alltoallv，计数数学见报告 §5.2）::

    numg[ip] = ns(me) · nplane[ip]     # slab→stick：我发给 ip，我的棒 × 对方的 z 层
    numr[ip] = ns[ip] · nplane[me]     #              ip 发给我，对方的棒 × 我的 z 层

``P == 1`` 走纯 memcpy 分支、**不产生任何 MPI 调用**（与串行逐位相同）。

3-pass 变换序（报告 §5.3；正向 real→G）：x 批量 1D FFT → y 批量 1D FFT → Alltoallv（slab→stick）
→ z 批量 1D FFT → 按 ``ig2isz`` 散射 + ``/npt``。逆变换镜像：z 1D IFFT → Alltoallv（stick→slab）
→ y 1D IFFT → x 1D IFFT → ``·npt``。xy 用两次批量 1D FFT 而不是一次 2D FFT。

与串行的数值关系：转置是纯重排（逐位）；1D FFT 顺序与 numpy ``fftn`` 内部一致（轴 2→1→0），故
**正向在 P=1 时逐位等于** ``fft_grid_to_g``；逆变换的轴序是 0→1→2（合约定的 z 先行），与 numpy
内部的 2→1→0 不同，故与串行只差浮点舍入（``~1e-16`` 相对）。

**本模块不做**（后续任务卡）：批量带合并、通信/计算重叠、通信成本基准优化、GPU-aware MPI、
cuFFT+MPI、hpsi/算符并行、密度 k-求和并行。
"""

from __future__ import annotations

import numpy as np


def mpi_available():
    """``mpi4py`` 可导入时返回 True（供测试/脚本做 skip 判断，不触发初始化）。"""
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        return False
    return True


def _import_mpi():
    """延迟导入 mpi4py：本模块必须在没有 mpi4py 的环境里也能被导入（abk-py 无 mpi4py）。"""
    try:
        from mpi4py import MPI
    except ImportError as error:  # pragma: no cover - 仅无 mpi4py 的环境走到
        raise ImportError(
            "abk.scf.planewave_mpi 需要 mpi4py（并行 FFT 为 opt-in）："
            "micromamba create -n abk-mpi python=3.12 mpich mpi4py numpy -c conda-forge"
        ) from error
    return MPI


def _comm(comm):
    """``comm=None`` 时取 ``MPI.COMM_WORLD``（单测/脚本的默认池内域）。"""
    return _import_mpi().COMM_WORLD if comm is None else comm


def decompose_slab(grid_shape, comm=None):
    """实空间 z-slab 分解：本 rank 的 z 平面区间与格点数。

    Args
        grid_shape: ``enumerate_planewaves(...)["grid_shape"]``，即 ``(nx, ny, nz)``。
        comm: 池内通讯域（``None`` → ``MPI.COMM_WORLD``）。

    Returns
        dict，键：``ngrid`` / ``npt`` / ``npt_plane``（=nx·ny）/ ``nz`` / ``nrank`` / ``irank`` /
        ``nplane``（(nrank,) 每 rank 的 z 层数）/ ``zstart``（(nrank,) 前缀和）/
        ``nplane_loc`` / ``zstart_loc`` / ``npt_loc``（本 rank 实空间点数）。

    Raises
        ValueError: ``nrank > nz``（要求每 rank 至少一个 z 平面）。
    """
    comm = _comm(comm)
    ngrid = tuple(int(value) for value in grid_shape)
    if len(ngrid) != 3:
        raise ValueError(f"grid_shape must be (nx, ny, nz), got {ngrid}")
    nx, ny, nz = ngrid
    nrank = comm.Get_size()
    irank = comm.Get_rank()
    if nrank > nz:
        raise ValueError(f"nrank={nrank} exceeds nz={nz}: every rank needs at least one z plane")
    npt_plane = nx * ny
    base, extra = divmod(nz, nrank)
    nplane = base + (np.arange(nrank) < extra).astype(np.int64)
    zstart = np.zeros(nrank, dtype=np.int64)
    if nrank > 1:
        zstart[1:] = np.cumsum(nplane)[:-1]
    return {
        "ngrid": ngrid,
        "npt": nx * ny * nz,
        "npt_plane": npt_plane,
        "nz": nz,
        "nrank": nrank,
        "irank": irank,
        "nplane": nplane,
        "zstart": zstart,
        "nplane_loc": int(nplane[irank]),
        "zstart_loc": int(zstart[irank]),
        "npt_loc": int(nplane[irank]) * npt_plane,
    }


def _balanced_owner(stick_counts, nrank):
    """降序 + 贪心最少平面波：把棒分给当前累计平面波数最少的 rank（并列取棒数少者，再取小 rank）。

    纯本地、确定性（输入相同则输出逐位相同），与 rank 数无关地可复现。球外空棒（``count==0``）
    不参与分配，标记为 ``-1``：它们整列不需要变换，也就不该占通信量。
    """
    owner = np.full(stick_counts.size, -1, dtype=np.int64)
    active = np.flatnonzero(stick_counts > 0)
    if active.size == 0:
        return owner
    acc_ng = np.zeros(nrank, dtype=np.int64)
    acc_ns = np.zeros(nrank, dtype=np.int64)
    for istick in active[np.argsort(-stick_counts[active], kind="stable")]:
        # 词典序 = (累计平面波数, 累计棒数, rank)：贪心均衡按平面波数，并列再按棒数摊平。
        target = min(range(nrank), key=lambda ip: (acc_ng[ip], acc_ns[ip], ip))
        owner[istick] = target
        acc_ng[target] += stick_counts[istick]
        acc_ns[target] += 1
    return owner


def decompose_sticks(pws, comm=None):
    """倒空间 z-pencil 分解：本 rank 的棒集合、本地系数序与 FFT 缓冲映射。

    Args
        pws: ``enumerate_planewaves(...)`` 的返回（只用 ``grid_shape`` / ``sphere_index`` / ``ng``）。
        comm: 池内通讯域（``None`` → ``MPI.COMM_WORLD``）。

    Returns
        dict，键：

        - ``ngrid`` / ``nrank`` / ``irank``；
        - ``ns``：本 rank 的棒数（只数球内棒）；``ng``：本 rank 的球内平面波数；
        - ``ig2isz``：(ng,) int，本地系数序 → FFT 工作缓冲位置 ``stick_index·nz + iz``，
          其中 ``stick_index`` 是本地棒序（按全局 (ix,iy) 升序），``iz`` 是网格 z 下标（FFT 频率序）；
        - ``ig2npt``：(ng,) int，本地系数序 → 完整 FFT 网格展平下标（与 ``sphere_index`` 同索引空间，
          两者是同一集合的不同排列，用于散射回全局网格）；
        - ``stick_istick``：(ns,) int，本地每棒的全局棒号 ``ix·ny + iy``；
        - ``owner``：(nx·ny,) int，每根全局棒的归属 rank（球外空棒 = ``-1``，不参与通信）；
        - ``stick_groups``：长度 nrank 的列表，第 ip 项是该 rank 的全局棒号（升序）——转置用的
          块序（棒升序、块内 z 升序）由它唯一确定，所有 rank 看到的顺序一致。

    分配只在 rank0 上算一次，结果广播；确定性（同输入同分解），故各 rank 的映射表天然一致。
    """
    comm = _comm(comm)
    ngrid = tuple(int(value) for value in pws["grid_shape"])
    nx, ny, nz = ngrid
    nrank = comm.Get_size()
    irank = comm.Get_rank()
    sphere_index = np.asarray(pws["sphere_index"], dtype=np.int64)

    ix_all, iy_all, iz_all = np.unravel_index(sphere_index, ngrid)
    istick_all = ix_all * ny + iy_all
    stick_counts = np.bincount(istick_all, minlength=nx * ny).astype(np.int64)

    if irank == 0:
        owner = _balanced_owner(stick_counts, nrank)
    else:
        owner = np.empty(nx * ny, dtype=np.int64)
    comm.Bcast(owner, root=0)

    stick_groups = [np.flatnonzero(owner == ip) for ip in range(nrank)]
    mine = stick_groups[irank]
    ns = int(mine.size)

    # 全局棒号 → 本地棒序（升序），再按 (本地棒序, iz) 排序得到本地系数序。
    local_of_stick = np.full(nx * ny, -1, dtype=np.int64)
    local_of_stick[mine] = np.arange(ns, dtype=np.int64)
    local_ordinal = local_of_stick[istick_all]
    chosen = np.flatnonzero(local_ordinal >= 0)
    # 键唯一（同一棒内 iz 不重复），故 argsort 的稳定性无关紧要，结果确定。
    key = local_ordinal[chosen] * nz + iz_all[chosen]
    order = np.argsort(key)
    ig2isz = key[order].astype(np.int64)
    ig2npt = sphere_index[chosen][order]

    return {
        "ngrid": ngrid,
        "nrank": nrank,
        "irank": irank,
        "ns": ns,
        "ng": int(ig2isz.size),
        "ig2isz": ig2isz,
        "ig2npt": ig2npt,
        "stick_istick": mine.astype(np.int64),
        "owner": owner,
        "stick_groups": stick_groups,
    }


def _block_index(stick_istick, nplane, ngrid):
    """(棒数, nplane) → slab 展平下标块：``tap(棒) + k·npt_plane``，序为 [棒][平面]。

    ``tap(ix,iy) = iy·nx + ix`` 就是 slab 布局 ``[iz][iy][ix]`` 里一个 xy 平面的列偏移，
    与具体哪一个 z 平面无关（局部平面序 k 走 ``k·npt_plane``）。
    """
    nx, ny, _ = ngrid
    tap = (stick_istick % ny) * nx + (stick_istick // ny)
    return tap[:, None] + (np.arange(nplane) * (nx * ny))[None, :]


def _alltoallv(sendbuf, sendcounts, recvcounts, comm):
    """一次 ``MPI_Alltoallv``（``MPI_DOUBLE_COMPLEX``），位移取各自前缀和。

    ``nrank == 1`` 时**不调用任何 MPI**（P==1 全本地拷贝的分支要求）。``nrank > 1`` 时**无条件**
    调用集合操作，哪怕本 rank 的计数全为 0——集合操作必须所有 rank 一起进；按"自己没数据就跳过"
    会直接死锁（某 rank 没有棒时正是这种情形）。
    """
    MPI = _import_mpi()
    nrank = comm.Get_size()
    sendcounts = np.ascontiguousarray(sendcounts, dtype=np.int32)
    recvcounts = np.ascontiguousarray(recvcounts, dtype=np.int32)
    senddispls = np.zeros(nrank, dtype=np.int32)
    recvdispls = np.zeros(nrank, dtype=np.int32)
    if nrank > 1:
        senddispls[1:] = np.cumsum(sendcounts)[:-1]
        recvdispls[1:] = np.cumsum(recvcounts)[:-1]
    recvbuf = np.zeros(max(int(recvcounts.sum()), 1), dtype=np.complex128)
    if nrank > 1:
        comm.Alltoallv(
            [
                np.ascontiguousarray(sendbuf, dtype=np.complex128),
                sendcounts,
                senddispls,
                MPI.DOUBLE_COMPLEX,
            ],
            [recvbuf, recvcounts, recvdispls, MPI.DOUBLE_COMPLEX],
        )
    return recvbuf[: int(recvcounts.sum())]


def transpose_slab_to_stick(field_slab, slab, sticks, comm=None):
    """Alltoallv 转置：实空间 z-slab 布局 → 倒空间 z-pencil 布局（纯重排，无 FFT）。

    Args
        field_slab: 本 rank 的 slab 数据，长度 ``slab["npt_loc"]``，布局 ``[iz][iy][ix]``。
        slab: :func:`decompose_slab` 的返回。
        sticks: :func:`decompose_sticks` 的返回。
        comm: 池内通讯域。

    Returns
        (ns, nz) 复数数组：第 j 行是本地第 j 条棒的完整 z 序列（``iz`` 为网格下标）。

    块序（各 rank 一致，是正确性的前提）：发给 ip 的块按"ip 的棒升序 × 我的 z 平面升序"；
    从 ip 收到的块按"我的棒升序 × ip 的 z 平面升序"。
    """
    comm = _comm(comm)
    ngrid = slab["ngrid"]
    nz = slab["nz"]
    irank = slab["irank"]
    nrank = slab["nrank"]
    nplane = slab["nplane"]
    nplane_loc = slab["nplane_loc"]
    values = np.ascontiguousarray(field_slab, dtype=np.complex128).reshape(-1)

    # 计数：我发给 ip = ns(我) × nplane[ip]；ip 发给我 = ns[ip] × nplane(我)。
    sendcounts = np.array([g.size * nplane_loc for g in sticks["stick_groups"]], dtype=np.int64)
    recvcounts = np.array([sticks["ns"] * nplane[ip] for ip in range(nrank)], dtype=np.int64)
    sendcounts[irank] = 0
    recvcounts[irank] = 0

    blocks = []
    for ip, group in enumerate(sticks["stick_groups"]):
        if ip == irank or group.size == 0 or nplane_loc == 0:
            continue
        blocks.append(values[_block_index(group, nplane_loc, ngrid).ravel()])
    sendbuf = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.complex128)

    recvbuf = _alltoallv(sendbuf, sendcounts, recvcounts, comm)

    ns = sticks["ns"]
    stick_buf = np.zeros((ns, nz), dtype=np.complex128)
    # 自己发给自己的那一块（P==1 时就是全部）：slab 里我的平面 × 我的棒，纯 memcpy 语义。
    if ns and nplane_loc:
        mine = _block_index(sticks["stick_istick"], nplane_loc, ngrid)
        stick_buf[:, slab["zstart_loc"] : slab["zstart_loc"] + nplane_loc] = values[mine]
    cursor = 0
    for ip in range(nrank):
        count = int(recvcounts[ip])
        if count == 0:
            continue
        stick_buf[:, slab["zstart"][ip] : slab["zstart"][ip] + nplane[ip]] = recvbuf[
            cursor : cursor + count
        ].reshape(ns, nplane[ip])
        cursor += count
    return stick_buf


def transpose_stick_to_slab(field_stick, slab, sticks, comm=None):
    """Alltoallv 转置：倒空间 z-pencil 布局 → 实空间 z-slab 布局（:func:`transpose_slab_to_stick` 的逆）。

    Args
        field_stick: (ns, nz) 复数数组，第 j 行是本地第 j 条棒的完整 z 序列。
        slab: :func:`decompose_slab` 的返回。
        sticks: :func:`decompose_sticks` 的返回。
        comm: 池内通讯域。

    Returns
        长度 ``slab["npt_loc"]`` 的复数数组，布局 ``[iz][iy][ix]``。等于"球内 G 系数按约定取、
        球外取 0"的全网格 ``npt·ifftn`` 的本 rank 切片——与 :func:`abk.scf.planewave.fft_g_to_grid`
        对同一 G 数组（球外补 0）的结果一致。球外整列（不在任何棒上）在转置前的那层缓冲上恒为 0，
        但那不是最终输出：xy 的 IFFT 会把各列混合，输出在全网格上非零。
    """
    comm = _comm(comm)
    ngrid = slab["ngrid"]
    irank = slab["irank"]
    nrank = slab["nrank"]
    nplane = slab["nplane"]
    nplane_loc = slab["nplane_loc"]
    zstart = slab["zstart"]
    stick_values = np.ascontiguousarray(field_stick, dtype=np.complex128).reshape(-1, slab["nz"])

    # 计数：我发给 ip = ns(我) × nplane[ip]；ip 发给我 = ns[ip] × nplane(我)。
    ns = sticks["ns"]
    sendcounts = np.array([ns * nplane[ip] for ip in range(nrank)], dtype=np.int64)
    recvcounts = np.array([g.size * nplane_loc for g in sticks["stick_groups"]], dtype=np.int64)
    sendcounts[irank] = 0
    recvcounts[irank] = 0

    blocks = []
    for ip in range(nrank):
        if ip == irank or nplane[ip] == 0 or ns == 0:
            continue
        blocks.append(
            stick_values[:, zstart[ip] : zstart[ip] + nplane[ip]].ravel()
        )
    sendbuf = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.complex128)

    recvbuf = _alltoallv(sendbuf, sendcounts, recvcounts, comm)

    slab_values = np.zeros(slab["npt_loc"], dtype=np.complex128)
    if ns and nplane_loc:
        mine = _block_index(sticks["stick_istick"], nplane_loc, ngrid)
        local_z = slice(zstart[irank], zstart[irank] + nplane_loc)
        slab_values[mine.ravel()] = stick_values[:, local_z].ravel()
    cursor = 0
    for ip in range(nrank):
        count = int(recvcounts[ip])
        if count == 0:
            continue
        group = sticks["stick_groups"][ip]
        dest = _block_index(group, nplane_loc, ngrid).ravel()
        slab_values[dest] = recvbuf[cursor : cursor + count]
        cursor += count
    return slab_values


def fft_grid_to_g_mpi(field_slab, pws, comm=None):
    """实空间网格场 → 倒空间系数（并行 3-pass），``field_G = fftn(field_r)/npt``。

    与 :func:`abk.scf.planewave.fft_grid_to_g` 同契约，但输入/输出都是**本 rank 局部**的：
    输入长度 ``npt_loc``（z-slab 布局），输出长度 ``ng``（本地系数序，见 :func:`decompose_sticks`）。
    球外系数不返回（基组只用球内分量；串行版的球外分量按约定恒 0，二者在球内逐位对齐）。

    Args
        field_slab: 本 rank 的实空间 slab，(npt_loc,) 或 (npt_loc, …) 单带前置维；末维必须 ``npt_loc``。
        pws: ``enumerate_planewaves(...)`` 的返回。
        comm: 池内通讯域。

    Returns
        长度 ``ng`` 的复数数组（本地 G 系数序）。

    分解在每次调用内部重算（含一次棒归属广播）：单带卡以正确性为先，跨调用缓存分解留后续卡
    （批量带/通信优化时一并处理）。
    """
    comm = _comm(comm)
    slab = decompose_slab(pws["grid_shape"], comm)
    sticks = decompose_sticks(pws, comm)
    nx, ny, _ = slab["ngrid"]
    values = np.ascontiguousarray(field_slab, dtype=np.complex128).reshape(-1)
    if values.size != slab["npt_loc"]:
        raise ValueError(f"field_slab length {values.size} != npt_loc {slab['npt_loc']}")

    part = values.reshape(slab["nplane_loc"], ny, nx)
    part = np.fft.fft(part, axis=2)  # x（本 rank 全平面，无通信）
    part = np.fft.fft(part, axis=1)  # y
    stick_buf = transpose_slab_to_stick(part.ravel(), slab, sticks, comm)
    stick_buf = np.fft.fft(stick_buf, axis=1)  # z（整条棒长 nz）
    return stick_buf.ravel()[sticks["ig2isz"]] / float(slab["npt"])


def fft_g_to_grid_mpi(field_g, pws, comm=None):
    """倒空间系数 → 实空间网格场（并行 3-pass 逆），``field_r = npt·ifftn(field_G)``。

    :func:`fft_grid_to_g_mpi` 的逆；与 :func:`abk.scf.planewave.fft_g_to_grid` 同契约，输入是
    本 rank 的局部系数（长度 ``ng``，本地系数序），输出是本 rank 的 z-slab（长度 ``npt_loc``）。

    Args
        field_g: 长度 ``ng`` 的复数数组（本地 G 系数序）。
        pws: ``enumerate_planewaves(...)`` 的返回。
        comm: 池内通讯域。

    Returns
        长度 ``npt_loc`` 的复数数组（实空间 slab 布局 ``[iz][iy][ix]``）。
    """
    comm = _comm(comm)
    slab = decompose_slab(pws["grid_shape"], comm)
    sticks = decompose_sticks(pws, comm)
    nx, ny, nz = slab["ngrid"]
    coefficients = np.ascontiguousarray(field_g, dtype=np.complex128).reshape(-1)
    if coefficients.size != sticks["ng"]:
        raise ValueError(f"field_g length {coefficients.size} != ng {sticks['ng']}")

    stick_buf = np.zeros((sticks["ns"], nz), dtype=np.complex128)
    stick_buf.ravel()[sticks["ig2isz"]] = coefficients
    stick_buf = np.fft.ifft(stick_buf, axis=1)  # z
    part = transpose_stick_to_slab(stick_buf, slab, sticks, comm)
    part = part.reshape(slab["nplane_loc"], ny, nx)
    part = np.fft.ifft(part, axis=1)  # y
    part = np.fft.ifft(part, axis=2)  # x
    return part.ravel() * float(slab["npt"])
