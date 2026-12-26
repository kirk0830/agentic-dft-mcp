"""wave-22/B6a-2：server 侧 kb 两 handler（``box_uniform`` / ``box_spherical``）真 MPI 数值门。

覆盖卡面硬门 1/3 的 MPI 侧：

1. **跨轨数值**：server P=1/2/4 结果 vs threads 串行参考 ≤1e-12（实测 ~6e-16，FFTW vs
   pocketfft 差异）；server P=1/2/4 互等**逐位**（``np.array_equal``）。
2. **多物种 KB 列解码**：2 物种异参（H.LDA.UPF + Si.pz-n-nc.UPF：通道数/l 列表不同，KB 列
   序 l→m→atom→ζ 与盒行序 l→ζ→m 不同）server 数值对照 threads。
3. **s≥2 加密网格（wave-22/B6a-3）**：``box_refine_by_species=[2]`` 走驻留加密网格分布式
   FFT 槽（同一 ``fft_g_to_grid`` 核的第二套 plan/划分/映射）；server P=1/2/4 vs threads s=2
   ≤1e-12，P 间逐位相等（s=1 回归由既有用例覆盖）。

零几何 fetch 计量在 ``test_box_strategies_mpi.py``（P=1/2/4 表达式 act 路径）覆盖。
本模块 spawn 子进程（mpirun/server），已列在 ``tools/run_python_tests.sh`` 串行分组。

"""
