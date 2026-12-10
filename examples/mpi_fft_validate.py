"""并行 FFT 正确性验证脚本（任务卡 wave-2/22）：``mpiexec -n P python examples/mpi_fft_validate.py``。

被测：``python/adm/scf/planewave_mpi.py``（mpi4py 的 z-slab ↔ z-pencil 分解 + Alltoallv 转置 +
单带 3-pass 并行 FFT）。验证方式：**与串行 numpy 参考实现**（``adm.scf.planewave``）逐项对照，
局部数据用 Allgatherv 拼回完整网格（z-slab 是 z 连续切，按 rank 序拼接即完整网格）。

正确性硬门（任务卡）：
1. 分解覆盖性：各 rank 的 z 平面数之和 = nz；各 rank 的 G 下标并集 = ``pws["sphere_index"]``（无重无漏）。
2. 转置 round-trip（无 FFT）：slab→stick→slab 与原 slab **逐位**相等；stick→slab→stick 逐位。
3. 分项 FFT：仅 x / 仅 y / 仅 z 三个单轴变换 == 串行对应轴（x = 轴 2、y = 轴 1、z = 轴 0）。
4. 全 3-pass：正向 == :func:`fft_grid_to_g`（球内）；逆向 == :func:`fft_g_to_grid`；容差 1e-12 相对。
5. round-trip：slab → G → slab 的相对差 ~1e-12。

网格取自 Si 金刚石（实验晶格常数 5.43 Å）的三个截断：8 Ha → 21³、30 Ha → 37³、80 Ha → 61³。

字节级相等只在**应当**相等的地方断言（转置是纯重排；分项 FFT 与串行同一 pocketfft 调用），其余
按 1e-12 相对容差判定；实测值一律打印，不做"必然加速/必然相等"的伪造断言。

用法::

    micromamba run -n abk-mpi mpiexec -n 4 python examples/mpi_fft_validate.py

退出码：0 全部通过；1 有失败项（rank0 打印明细）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import BOHR_PER_ANGSTROM  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import planewave as pw  # noqa: E402
from adm.scf import planewave_mpi as pwm  # noqa: E402

#: Si 金刚石 fcc 原胞晶格常数（Å），与 tests/python 的基准体系一致。
SI_LATTICE_ANGSTROM = 5.43
#: 截断扫描（Hartree）→ 对应 padded 网格 21³ / 37³ / 61³。
CUTOFF_HARTREE = (8.0, 30.0, 80.0)
#: 退化用例：球极小（只有 7 条棒），rank 数 4 以上时**会有 rank 一条棒都分不到**。
#: 专防"本 rank 没数据就跳过集合操作"的死锁（集合操作必须所有 rank 一起进）。
TINY_CUTOFF_HARTREE = 0.6
#: 并行 vs 串行的相对容差（1D FFT 舍入 + 转置重排；转置本身纯重排应逐位）。
TOL = 1e-12


def diamond_cell(length_angstrom):
    """金刚石结构 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64)


def gather_slab(local, slab, comm):
    """把各 rank 的 z-slab 局部数据拼回完整网格（slab 布局 ``[iz][iy][ix]`` 展平）。"""
    counts = [int(nplane) * slab["npt_plane"] for nplane in slab["nplane"]]
    displs = [int(start) * slab["npt_plane"] for start in slab["zstart"]]
    full = np.zeros(slab["npt"], dtype=np.complex128)
    comm.Allgatherv(
        np.ascontiguousarray(local, dtype=np.complex128),
        [full, counts, displs, MPI.DOUBLE_COMPLEX],
    )
    return full


def to_serial_order(slab_order_values, slab):
    """slab 布局 ``[iz][iy][ix]`` 展平 → 串行约定 ``grid_shape`` C 序展平（``planewave.py``）。

    两者是同一批格点的不同排列：slab 布局 ix 最快、z 最外（z-slab 连续），串行约定是
    ``reshape(grid_shape)`` 的 C 序（``nz`` 最快）。
    """
    nx, ny, nz = slab["ngrid"]
    values = np.reshape(slab_order_values, (nz, ny, nx))
    return np.ascontiguousarray(values.transpose(2, 1, 0)).ravel()


def to_slab_order(serial_values, slab):
    """串行约定 ``grid_shape`` C 序 → slab 布局 ``[iz][iy][ix]`` 展平（:func:`to_serial_order` 的逆）。"""
    return np.ascontiguousarray(np.reshape(serial_values, slab["ngrid"]).transpose(2, 1, 0)).ravel()


def gather_ints(local, comm):
    """把各 rank 的整数向量（长度可不同）拼成一个向量。"""
    counts = [int(size) for size in comm.allgather(int(local.size))]
    displs = [0] * len(counts)
    for index in range(1, len(counts)):
        displs[index] = displs[index - 1] + counts[index - 1]
    full = np.zeros(sum(counts), dtype=np.int64)
    comm.Allgatherv(
        np.ascontiguousarray(local, dtype=np.int64),
        [full, counts, displs, MPI.LONG_LONG],
    )
    return full


class Recorder:
    """断言收集器：每个 rank 记录自己的检查项，失败总数 Allreduce 汇总。"""

    def __init__(self, comm):
        self.comm = comm
        self.failures = []
        self.lines = []

    def check(self, name, passed, detail):
        if not passed:
            self.failures.append(f"rank{self.comm.Get_rank()}: {name}: {detail}")
        self.lines.append((name, bool(passed), detail))

    def finish(self, title):
        total = int(self.comm.allreduce(len(self.failures), op=MPI.SUM))
        if self.comm.Get_rank() == 0:
            for name, passed, detail in self.lines:
                print(f"  [{'ok' if passed else 'FAIL'}] {name}: {detail}", flush=True)
            print(f"{title}: {'PASS' if total == 0 else 'FAIL'}（{total} 项失败）", flush=True)
            for failure in self.failures:
                print(f"    {failure}", flush=True)
        return total == 0


def run_case(pws, comm, recorder, tag):
    """一个网格规模上的全套断言（分解 / 转置 / 分项 FFT / 全 3-pass / round-trip）。"""
    nrank = comm.Get_size()
    slab = pwm.decompose_slab(pws["grid_shape"], comm)
    sticks = pwm.decompose_sticks(pws, comm)
    nx, ny, nz = slab["ngrid"]
    grid = slab["ngrid"]
    npt = slab["npt"]
    rng = np.random.default_rng(20250622 + npt)

    # --- 1. 分解覆盖性 -------------------------------------------------------------
    nplane_sum = int(comm.allreduce(slab["nplane_loc"], op=MPI.SUM))
    recorder.check(
        f"{tag} slab 覆盖性",
        nplane_sum == nz and slab["npt_loc"] == slab["nplane_loc"] * slab["npt_plane"],
        f"Σ nplane = {nplane_sum} vs nz = {nz}；本 rank npt_loc = {slab['npt_loc']}",
    )
    ng_sum = int(comm.allreduce(sticks["ng"], op=MPI.SUM))
    ns_sum = int(comm.allreduce(sticks["ns"], op=MPI.SUM))
    gathered_g = gather_ints(sticks["ig2npt"], comm)
    union_ok = gathered_g.size == pws["ng"] and np.array_equal(
        np.sort(gathered_g), np.sort(pws["sphere_index"])
    )
    recorder.check(
        f"{tag} G 棒覆盖性",
        ng_sum == pws["ng"] and union_ok,
        f"Σ ng = {ng_sum} vs ng = {pws['ng']}；Σ ns = {ns_sum}；下标并集无重无漏 = {union_ok}",
    )

    # --- 2. 转置 round-trip（无 FFT，须逐位） ---------------------------------------
    # 只传球内棒：球外整列不参与变换，故本原语在球内列上逐位恒等、球外列回填 0。
    inside_xy = (sticks["owner"] >= 0).reshape(nx, ny)  # [ix][iy]（串行 C 序的前两轴）
    inside_plane = inside_xy.T.ravel()  # 一个 z 平面内 [iy][ix] 展平的列掩码（slab 布局）
    field_slab = rng.normal(size=slab["npt_loc"]) + 1j * rng.normal(size=slab["npt_loc"])
    inside_flat = np.tile(inside_plane, slab["nplane_loc"])
    stick_buf = pwm.transpose_slab_to_stick(field_slab, slab, sticks, comm)
    back_slab = pwm.transpose_stick_to_slab(stick_buf, slab, sticks, comm)
    slab_round_bitwise = np.array_equal(back_slab[inside_flat], field_slab[inside_flat])
    outside_zero = not np.any(back_slab[~inside_flat])
    recorder.check(
        f"{tag} 转置 slab→stick→slab",
        slab_round_bitwise and outside_zero,
        f"球内列逐位 = {slab_round_bitwise}（最大差 "
        f"{np.max(np.abs(back_slab - field_slab)[inside_flat]):.3e}），球外列回填 0 = {outside_zero}",
    )

    # 注意：转置是集合操作，所有 rank 必须一起进——不能按"本 rank 有没有棒"分支跳过（会死锁）。
    # 本 rank 无棒（ns=0）时这几行退化成空集合，照样参与 Alltoallv。
    field_stick = rng.normal(size=(sticks["ns"], nz)) + 1j * rng.normal(size=(sticks["ns"], nz))
    slab_from_stick = pwm.transpose_stick_to_slab(field_stick, slab, sticks, comm)
    stick_back = pwm.transpose_slab_to_stick(slab_from_stick, slab, sticks, comm)
    stick_round_bitwise = np.array_equal(stick_back, field_stick)
    recorder.check(
        f"{tag} 转置 stick→slab→stick",
        stick_round_bitwise,
        f"逐位 = {stick_round_bitwise}，最大差 "
        f"{np.max(np.abs(stick_back - field_stick)) if field_stick.size else 0.0:.3e}"
        f"（本 rank ns = {sticks['ns']}）",
    )

    # 串行参照：同一批格点换成 ``planewave.py`` 的 ``grid_shape`` C 序展平。
    serial_field = to_serial_order(gather_slab(field_slab, slab, comm), slab)
    field_grid = serial_field.reshape(grid)

    # --- 3. 分项 FFT：仅 x / 仅 y / 仅 z == 串行对应轴 -----------------------------
    # 串行 C 序下 grid_shape = (nx, ny, nz) → x = 轴 0、y = 轴 1、z = 轴 2。
    local = field_slab.reshape(slab["nplane_loc"], ny, nx)
    only_x = to_serial_order(gather_slab(np.fft.fft(local, axis=2).ravel(), slab, comm), slab)
    diff_x = float(np.max(np.abs(only_x.reshape(grid) - np.fft.fft(field_grid, axis=0))))
    recorder.check(f"{tag} 仅 x FFT", diff_x == 0.0, f"与串行轴 0 的最大差 {diff_x:.3e}（应 0）")

    only_y = to_serial_order(gather_slab(np.fft.fft(local, axis=1).ravel(), slab, comm), slab)
    diff_y = float(np.max(np.abs(only_y.reshape(grid) - np.fft.fft(field_grid, axis=1))))
    recorder.check(f"{tag} 仅 y FFT", diff_y == 0.0, f"与串行轴 1 的最大差 {diff_y:.3e}（应 0）")

    # 仅 z：z 在最外维，slab 本地不完整，必须经转置拿到整条棒才能做。
    stick_z = np.fft.fft(pwm.transpose_slab_to_stick(field_slab, slab, sticks, comm), axis=1)
    only_z = to_serial_order(
        gather_slab(pwm.transpose_stick_to_slab(stick_z, slab, sticks, comm), slab, comm), slab
    )
    reference_z = np.fft.fft(field_grid, axis=2)
    # 只传球内列 → 球外整列不参与变换（其 G 系数按基组约定恒 0），故只在球内列上比较。
    # 注意 boolean 掩码消耗前两轴 (ix, iy)，必须写在最前（写 [:, mask] 会去匹配 (iy, iz)）。
    diff_z = float(np.max(np.abs(only_z.reshape(grid) - reference_z)[inside_xy, :]))
    recorder.check(
        f"{tag} 仅 z FFT",
        diff_z < TOL * float(np.max(np.abs(reference_z))),
        f"球内列上与串行轴 2 的最大差 {diff_z:.3e}",
    )

    # --- 4. 全 3-pass 正向 == 串行 fft_grid_to_g（球内） ---------------------------
    g_mpi = pwm.fft_grid_to_g_mpi(field_slab, pws, comm)
    full_serial_g = pw.fft_grid_to_g(serial_field, grid)
    expect_local = full_serial_g[sticks["ig2npt"]]
    scale = float(np.max(np.abs(full_serial_g)))
    diff_fwd = float(np.max(np.abs(g_mpi - expect_local))) if g_mpi.size else 0.0
    recorder.check(
        f"{tag} 正向 3-pass（P={nrank}）",
        diff_fwd <= TOL * scale,
        f"球内最大差 {diff_fwd:.3e}（相对 {diff_fwd / scale:.3e}），"
        f"逐位 = {np.array_equal(g_mpi, expect_local)}",
    )

    # --- 5. 全 3-pass 逆向 == 串行 fft_g_to_grid ----------------------------------
    if comm.Get_rank() == 0:
        global_g = rng.normal(size=pws["ng"]) + 1j * rng.normal(size=pws["ng"])
    else:
        global_g = np.zeros(pws["ng"], dtype=np.complex128)
    comm.Bcast(global_g, root=0)
    full_g = np.zeros(npt, dtype=np.complex128)
    full_g[pws["sphere_index"]] = global_g
    expect_grid = to_slab_order(pw.fft_g_to_grid(full_g, grid), slab)

    local_g = global_g[np.searchsorted(pws["sphere_index"], sticks["ig2npt"])]
    gathered = gather_slab(pwm.fft_g_to_grid_mpi(local_g, pws, comm), slab, comm)
    scale_inv = float(np.max(np.abs(expect_grid)))
    diff_inv = float(np.max(np.abs(gathered - expect_grid)))
    recorder.check(
        f"{tag} 逆向 3-pass（P={nrank}）",
        diff_inv <= TOL * scale_inv,
        f"最大差 {diff_inv:.3e}（相对 {diff_inv / scale_inv:.3e}），"
        f"逐位 = {np.array_equal(gathered, expect_grid)}",
    )

    # --- 6. round-trip：G → slab → G（球内系数恒等） ------------------------------
    # slab → G 的正向变换会丢掉球外系数（基组只用球内分量，这是定义而非近似），故 round-trip
    # 只能在 G 空间闭合：从球内系数出发，逆变换再正变换应逐位回到原系数。
    back_g = pwm.fft_grid_to_g_mpi(pwm.fft_g_to_grid_mpi(local_g, pws, comm), pws, comm)
    scale_rt = float(np.max(np.abs(local_g))) if local_g.size else 1.0
    diff_rt = float(np.max(np.abs(back_g - local_g))) if local_g.size else 0.0
    recorder.check(
        f"{tag} round-trip G→slab→G",
        diff_rt <= TOL * scale_rt,
        f"最大差 {diff_rt:.3e}（相对 {diff_rt / scale_rt:.3e}），"
        f"逐位 = {np.array_equal(back_g, local_g)}",
    )


def main():
    comm = MPI.COMM_WORLD
    recorder = Recorder(comm)
    if comm.Get_rank() == 0:
        print(
            f"adm 并行 FFT 验证：mpiexec -n {comm.Get_size()}"
            f"（mpi4py {MPI.Get_library_version().splitlines()[0]}，numpy {np.__version__}）",
            flush=True,
        )
    cell = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    for cutoff in CUTOFF_HARTREE + (TINY_CUTOFF_HARTREE,):
        pws = pw.enumerate_planewaves(cell, cutoff)
        tag = f"{pws['grid_shape'][0]}³@{cutoff:g}Ha"
        if comm.Get_rank() == 0:
            print(f"[{tag}] npt = {pws['npt']}, ng = {pws['ng']}", flush=True)
        run_case(pws, comm, recorder, tag)

    ok = recorder.finish("并行 FFT 验证")
    comm.Barrier()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
