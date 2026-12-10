"""GPU FFT（cuFFT）vs numpy（pocketfft）按尺寸基准：网格 × 能带数（任务卡 wave-2/20）。

用法（需要装好 cupy 且 CUDA 设备可用的环境；abk-py 无 cupy，须用别的解释器）::

    CUDA_PATH=<cuda-root> LD_LIBRARY_PATH=<cuda-libs> \
        micromamba run -n <gpu-env> python examples/gpu_fft_benchmark.py

测的是**同一个原语**：``field_G = fftn(field_r)/npt``（``planewave.fft_grid_to_g`` 的 numpy 版
与 ``planewave_gpu.fft_grid_to_g`` 的 cuFFT 版，归一化/axes 逐字同契约）。三种计时：

- ``numpy``：纯 CPU 参考路径（pocketfft）。
- ``gpu(xfer)``：**真实工作流成本**——numpy 进 → host→device → cuFFT → device→host → numpy 出。
- ``gpu(kernel)``：device 常驻数据的纯 cuFFT + 缩放时间（对照，看 launch/传输各占多少）。

另记 ``transfer``：仅 host→device→host 一次往返的时间，用来把 ``gpu(xfer)`` 拆成传输与计算。
计时方式：预热 1 次 + 重复 5 次取中位。显存按 ``nbands·npt·16 B`` 的若干个工作缓冲估算，
超过设备可用显存 60% 的组合直接跳过（8 GB 预算，AGENTS.md 环境硬约束），并记录实测峰值。
"""

import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import planewave as pw  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import planewave_gpu as pwg  # noqa: E402

#: 网格扫描：21³ 是 Si 参考（wave-2/19 的 padded 网格），其余按体积递增。
GRID_SHAPES = [(21, 21, 21), (40, 40, 40), (64, 64, 64), (100, 100, 100)]
#: 批量能带数扫描（末维 npt，前导维 nbands）。
NBANDS_LIST = [1, 8, 32, 64]
#: 重复次数（取中位）与预热次数。
N_REPEAT = 5
N_WARMUP = 1
#: 显存占用上限：按设备可用显存的这个比例裁剪组合（8 GB 卡的其他占用要留余量）。
MEMORY_HEADROOM = 0.6


def median_seconds(function, n_repeat=N_REPEAT):
    """跑 ``function()`` 预热后再重复 ``n_repeat`` 次，返回中位耗时（秒）。"""
    for _ in range(N_WARMUP):
        function()
    samples = []
    for _ in range(n_repeat):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def make_field(nbands, npt, seed):
    """批量复数场 (nbands, npt)；固定种子保证两种实现吃同一份输入。"""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(nbands, npt)) + 1j * rng.normal(size=(nbands, npt))


def main():
    if not pwg.gpu_available():
        print("cupy 设备/cuFFT 不可用：本脚本需要 cupy（见 docs/design/python-scf-flow.md 的 GPU FFT 段）")
        return 1

    import cupy

    device = cupy.cuda.Device(0)
    properties = cupy.cuda.runtime.getDeviceProperties(0)
    free_bytes, total_bytes = device.mem_info
    name = properties["name"]
    name = name.decode() if isinstance(name, bytes) else name
    print(f"cupy {cupy.__version__} / {name} / compute capability "
          f"{properties['major']}.{properties['minor']}")
    print(f"device memory total {total_bytes / 1e9:.2f} GB, free {free_bytes / 1e9:.2f} GB")
    print(f"numpy {np.__version__} / repeats {N_REPEAT} (median), warmup {N_WARMUP}\n")

    header = (
        f"{'grid':>12} {'npt':>8} {'nb':>3} {'numpy ms':>10} {'gpu(xfer) ms':>13} "
        f"{'gpu(kernel) ms':>15} {'xfer ms':>9} {'speedup':>8} {'kernel x':>9} {'peak MB':>8}"
    )
    print(header)
    print("-" * len(header))

    budget_bytes = free_bytes * MEMORY_HEADROOM
    crossover_notes = []
    for grid_shape in GRID_SHAPES:
        npt = int(np.prod(grid_shape))
        for nbands in NBANDS_LIST:
            # 工作缓冲：host 场 + device 场 + cuFFT 输出 + 缩放输出 ≈ 4 份 (nbands, npt) 复数
            working_bytes = 4 * nbands * npt * 16
            if working_bytes > budget_bytes:
                print(f"{str(grid_shape):>12} {npt:8d} {nbands:3d}  跳过："
                      f"估算工作集 {working_bytes / 1e9:.2f} GB 超过预算 {budget_bytes / 1e9:.2f} GB")
                continue

            host_field = make_field(nbands, npt, seed=20250601 + nbands)
            device_field = cupy.asarray(host_field)

            numpy_seconds = median_seconds(lambda: pw.fft_grid_to_g(host_field, grid_shape))
            transfer_seconds = median_seconds(
                lambda: cupy.asnumpy(cupy.asarray(host_field))
            )
            gpu_transfer_seconds = median_seconds(
                lambda: pwg.fft_grid_to_g(host_field, grid_shape)
            )
            gpu_kernel_seconds = median_seconds(
                lambda: pwg.fft_grid_to_g(device_field, grid_shape)
            )
            cupy.cuda.Device(0).synchronize()
            # 设备侧峰值代理：cupy 内存池在本次组合里累计分配的字节数（含 cuFFT 工作区与临时
            # 输出；池不主动归还，故这是本组合的峰值上界）。free_all_blocks() 之后才释放。
            peak_bytes = cupy.get_default_memory_pool().total_bytes()

            speedup = numpy_seconds / gpu_transfer_seconds
            kernel_speedup = numpy_seconds / gpu_kernel_seconds
            print(
                f"{str(grid_shape):>12} {npt:8d} {nbands:3d} {numpy_seconds * 1e3:10.3f} "
                f"{gpu_transfer_seconds * 1e3:13.3f} {gpu_kernel_seconds * 1e3:15.3f} "
                f"{transfer_seconds * 1e3:9.3f} {speedup:8.2f} {kernel_speedup:9.2f} "
                f"{peak_bytes / 1e6:8.1f}"
            )
            if speedup > 1.0:
                crossover_notes.append((grid_shape, nbands, speedup))
            del host_field, device_field
            cupy.get_default_memory_pool().free_all_blocks()

    print()
    if crossover_notes:
        print("GPU（含传输）开始赢 numpy 的组合：")
        for grid_shape, nbands, speedup in crossover_notes:
            print(f"  grid {grid_shape} × nbands {nbands}: {speedup:.2f}x")
    else:
        print("本次扫描中 GPU（含传输）没有任何组合赢过 numpy：小网格/少能带被传输与 launch 开销吃掉。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
