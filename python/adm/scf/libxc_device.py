"""C libxc 7.2.1 **CUDA 构建**的设备求值桥（ADR-0082 D1/D4/D10，路线 C）。

路线 C 的公式权威仍是 libxc 单一来源：把官方 libxc 用 CUDA 构建（独立前缀，见
:data:`adm.scf.libxc.LIBXC_CUDA_PREFIX`）编出 device 路径，泛函求值直接吃**设备指针**
（GB-A1：GPU4PySCF/CP2K/GPAW/cuEST 的生产做法）——零泛函场往返、无闭式 PBE 复刻。

**D10 生命周期契约（GB-X1 实测 4 条硬约束，本模块逐条钉死）**：

① ``xc_func_init_flags`` 必须**显式**给 ``XC_FLAGS_ON_DEVICE``（262144）或 ``XC_FLAGS_ON_HOST``
   （524288）；``flags = 0`` ⇒ 库内 abort。本模块 device 句柄一律经 :class:`_DeviceFunctional`
   传 ``XC_FLAGS_ON_DEVICE``；host 路径（:mod:`adm.scf.libxc`）同样显式
   ``xc_func_init_flags(..., XC_FLAGS_ON_HOST)``——7.2.1 CUDA 构建的默认 flags 是 ``ON_DEVICE``，
   无 flags 的 ``xc_func_init`` 会把 host 路径按设备模式初始化。
② **求值异步**：``xc_func_end``/free 前必须同步流（不同步 ⇒ 段错误，GB-X1 3/3 复现）。同步在
   :meth:`_DeviceFunctional.__exit__`（RAII）里无条件做——「launch → sync → end/free」。
③ **宿主指针禁入** ON_DEVICE 泛函（⇒ 库内 abort，``cudaMemoryTypeUnregistered``）。故本模块
   入口一律显式拒绝非 ``cupy.ndarray`` 入参（:class:`TypeError`，可恢复错误），输出也在设备
   分配（``cupy.zeros``）。
④ **同 SONAME 双库禁同进程**（cuda + cpu 变体同进程加载后 device 求值崩溃）。本模块在 dlopen
   前先过 :func:`adm.scf.libxc.register_loaded_library`；GPU 轨进程的 host 路径由
   :func:`adm.scf.libxc.library_path` 选同一个 cuda 构建（其 host 路径与 cpu 构建逐位相同，
   GB-X1 T2.4），故进程内只有一个 ``libxc.so.15``。

**阈值语义与 host 桥同源**（值不在这里另立）：dens/sigma 阈值仍由
:data:`adm.scf.libxc.LIBXC_DENSITY_THRESHOLD` / ``LIBXC_SIGMA_THRESHOLD``（0.0）经 setter 关掉，
真空语义只由调用方掩码（:mod:`adm.scf.potential_gga_gpu` 的总密度 > 1e-14）定义。

**布局与 host 桥同契约**（同一份 libxc 头）：``rho``/``vrho`` 末轴自旋通道（C 序展平即 libxc
的格点交错序），``sigma``/``vsigma`` 末轴 σ 上三角分量（nspin=1: ``[σ]``；nspin=2:
``[σ_uu, σ_ud, σ_dd]``），``zk`` 是 ``npt`` 长每粒子能量（按总密度归一）。**不做** x + c 求和
（谁组合由 :mod:`adm.scf.potential_gga_gpu` 决定，x 前 c 后同 host）。
"""

from __future__ import annotations

import ctypes
from functools import lru_cache

from . import libxc

#: ``xc_func_init_flags`` 的显式后端标志（单一来源 :mod:`adm.scf.libxc`；本地 ``xc.h`` 7.2.1：
#: ``XC_FLAGS_ON_DEVICE (1<<18)``、``XC_FLAGS_ON_HOST (1<<19)``，GB-X1 核实）。
XC_FLAGS_ON_DEVICE = libxc.XC_FLAGS_ON_DEVICE
XC_FLAGS_ON_HOST = libxc.XC_FLAGS_ON_HOST

_DOUBLE_POINTER = ctypes.POINTER(ctypes.c_double)


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "adm.scf.libxc_device 需要 cupy（device libxc 求值为 GPU 轨专属）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def available():
    """CUDA 构建是否可定位（不 dlopen、不探测设备；GPU 轨调用方用它做能力判断）。"""
    try:
        return libxc.device_library_path() is not None
    except OSError:
        return False


def _bind_prototypes(library):
    """钉死 ctypes 原型（缺 ``argtypes`` 时 64 位指针会被当成 C int 截断）。"""
    library.xc_func_alloc.argtypes = []
    library.xc_func_alloc.restype = ctypes.c_void_p
    library.xc_func_free.argtypes = [ctypes.c_void_p]
    library.xc_func_free.restype = None
    # D10①：带 flags 的初始化（device 路径唯一合法入口）。
    library.xc_func_init_flags.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.xc_func_init_flags.restype = ctypes.c_int
    library.xc_func_end.argtypes = [ctypes.c_void_p]
    library.xc_func_end.restype = None
    library.xc_func_set_dens_threshold.argtypes = [ctypes.c_void_p, ctypes.c_double]
    library.xc_func_set_dens_threshold.restype = None
    library.xc_func_set_sigma_threshold.argtypes = [ctypes.c_void_p, ctypes.c_double]
    library.xc_func_set_sigma_threshold.restype = None
    library.xc_gga_exc_vxc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        _DOUBLE_POINTER,
        _DOUBLE_POINTER,
        _DOUBLE_POINTER,
        _DOUBLE_POINTER,
        _DOUBLE_POINTER,
    ]
    library.xc_gga_exc_vxc.restype = None
    library.xc_version_string.argtypes = []
    library.xc_version_string.restype = ctypes.c_char_p


@lru_cache(maxsize=1)
def _library():
    """加载并缓存 CUDA 构建的 libxc 句柄（首次调用才 dlopen；版本/单库守卫在此）。"""
    path = libxc.device_library_path()
    if path is None:
        searched = ", ".join(str(prefix) for prefix in libxc.device_prefix_candidates())
        raise OSError(
            "找不到 libxc 的 CUDA 构建（device 求值需要它）；已搜前缀："
            f"{searched}。可用 ADM_LIBXC_CUDA_ROOT / ADM_LIBXC_CUDA_PATH 显式指定。"
        )
    libxc.register_loaded_library(path)  # D10④：与已载库不同路径即报错（替代段错误）
    library = ctypes.CDLL(path)
    _bind_prototypes(library)
    library_version = library.xc_version_string().decode()
    if library_version.split(".", 1)[0] != libxc.SUPPORTED_MAJOR_VERSION:
        raise OSError(
            f"device 桥钉死 libxc {libxc.SUPPORTED_MAJOR_VERSION}.x（与 host 桥同版本，"
            f"ADR-0082 D8），检测到 {library_version}（{path}）"
        )
    return library


def version():
    """CUDA 构建的 libxc 版本串（与 :func:`adm.scf.libxc.version` 必须一致：同版本跨轨门）。"""
    return _library().xc_version_string().decode()


def device_library_path():
    """CUDA 构建的 ``libxc.so.15`` 路径（同 :func:`adm.scf.libxc.device_library_path`）。"""
    return libxc.device_library_path()


class _DeviceFunctional:
    """D10 RAII 句柄：alloc → init_flags(ON_DEVICE) → setter →（调用方求值）→ sync → end → free。

    退出（正常或异常）时**先同步当前流的泛函内核再** ``xc_func_end`` + ``xc_func_free``
    （D10②：求值异步，不同步即段错误）；alloc 失败或 init_flags 失败立即 free 并抛异常，
    句柄不泄漏给调用方。
    """

    __slots__ = ("_library", "_handle")

    def __init__(self, library, functional, nspin):
        # 建句柄前先把本流排空：device 泛函的 init/end 在宿主侧读写 cudaMallocManaged 内存，
        # 若此时流上还有未完成的 cupy 内核（前一次 device 泛函已 end/free 之后实测能复现），
        # `xc_func_init_flags` 会段错误（WSL2 + CUDA 12.9 实测，见卡验收节）。与 `__exit__`
        # 的 end 前同步成对：进出 libxc 时流上都不留飞行中的内核（D10② 的更严形式）。
        _import_cupy().cuda.get_current_stream().synchronize()
        handle = library.xc_func_alloc()
        if not handle:
            raise MemoryError("xc_func_alloc 返回空指针（堆分配失败）")
        status = library.xc_func_init_flags(handle, functional, nspin, XC_FLAGS_ON_DEVICE)
        if status != 0:
            library.xc_func_free(handle)
            raise RuntimeError(
                f"xc_func_init_flags(id={functional}, nspin={nspin}, ON_DEVICE) 失败"
                f"（libxc 状态 {status}）"
            )
        self._library = library
        self._handle = handle
        # 阈值语义只留一处（与 host 桥同常量）：关掉 libxc 自己的掩码，真空由调用方掩码定义。
        library.xc_func_set_dens_threshold(handle, libxc.LIBXC_DENSITY_THRESHOLD)
        library.xc_func_set_sigma_threshold(handle, libxc.LIBXC_SIGMA_THRESHOLD)

    def __enter__(self):
        return self._handle

    def __exit__(self, _exception_type, _exception, _traceback):
        # D10②：求值异步 ⇒ end/free 前必须同步流（GB-X1：不同步 3/3 段错误）。
        _import_cupy().cuda.get_current_stream().synchronize()
        self._library.xc_func_end(self._handle)
        self._library.xc_func_free(self._handle)
        self._handle = None
        return False


def _device_pointer(cupy, array, label):
    """设备数组 → ``double*``（D10③：非 ``cupy.ndarray`` 即拒，宿主指针禁入 ON_DEVICE）。"""
    if not isinstance(array, cupy.ndarray):
        raise TypeError(
            f"{label} 必须是 cupy 设备数组（D10③：宿主指针喂 ON_DEVICE 泛函会让 libxc abort）；"
            f"收到 {type(array).__name__}"
        )
    return ctypes.cast(array.data.ptr, _DOUBLE_POINTER)


def calc_gga_exc_vxc_spin(rho_spin, sigma_spin, nspin, functional):
    """单个 GGA 泛函在 ``nspin`` 通道下的每粒子能量与两个偏导（**device 求值**）。

    与 host 桥 :func:`adm.scf.libxc.calc_gga_exc_vxc_spin` 逐条同契约（同一 libxc、同一布局、
    同一阈值语义），差别只在执行侧：入出参全是设备指针，求值在 GPU 上。

    Args
        rho_spin: ``(npt, nspin)`` 设备密度（Bohr⁻³；末轴自旋通道，C 序展平即交错序）。
        sigma_spin: ``(npt, 1)`` 或 ``(npt, 3)`` 设备 σ（``∇ρ·∇ρ`` 与上三角
            ``[σ_uu, σ_ud, σ_dd]`` 分量，Bohr⁻⁸）。
        nspin: ``XC_UNPOLARIZED``(1) 或 ``XC_POLARIZED``(2)。
        functional: libxc 泛函 id（``GGA_X_PBE`` / ``GGA_C_PBE``）。

    Returns
        ``(energy, potential, sigma_potential)``：设备数组，形状 ``(npt,)``、``(npt, nspin)``、
        ``(npt, σ分量数)``（``zk`` 每粒子 Hartree；``vrho``/``vsigma`` 是 ∂(ρε) 的偏导）。
        **单个泛函**的输出：不做 x + c 求和、不做真空掩码、不做实空间散度。

    Raises
        TypeError: 入参不是 cupy 设备数组（D10③）。
        ValueError: ``nspin``/形状不符（在 ``xc_func_init_flags`` **之前**拒绝，避免库内 abort）。
        OSError: 找不到 CUDA 构建，或与已载 libxc 不同路径（D10④）。
        RuntimeError: ``xc_func_init_flags`` 拒绝该 id / nspin。
    """
    cupy = _import_cupy()
    if int(nspin) not in libxc.SUPPORTED_NSPIN:
        raise ValueError(f"nspin 只支持 {libxc.SUPPORTED_NSPIN}（共线），收到 {nspin}")
    if not isinstance(rho_spin, cupy.ndarray) or not isinstance(sigma_spin, cupy.ndarray):
        raise TypeError(
            "rho_spin/sigma_spin 必须是 cupy 设备数组（D10③：宿主指针喂 ON_DEVICE 泛函会 abort）"
        )
    density = cupy.ascontiguousarray(rho_spin, dtype=cupy.float64)
    sigma = cupy.ascontiguousarray(sigma_spin, dtype=cupy.float64)
    channel_count = libxc._sigma_channel_count(int(nspin))
    if density.ndim != 2 or int(density.shape[-1]) != int(nspin):
        raise ValueError(
            f"nspin={nspin} 要求 rho_spin 形状 (npt, {nspin})，收到 {tuple(density.shape)}"
        )
    if sigma.shape != (int(density.shape[0]), channel_count):
        raise ValueError(
            f"nspin={nspin} 要求 sigma_spin 形状 ({int(density.shape[0])}, {channel_count})，"
            f"收到 {tuple(sigma.shape)}"
        )
    points = int(density.shape[0])
    energy = cupy.zeros(points, dtype=cupy.float64)
    potential = cupy.zeros((points, int(nspin)), dtype=cupy.float64)
    sigma_potential = cupy.zeros((points, channel_count), dtype=cupy.float64)
    if points == 0:
        return energy, potential, sigma_potential
    library = _library()
    with _DeviceFunctional(library, int(functional), int(nspin)) as handle:
        library.xc_gga_exc_vxc(
            handle,
            points,
            _device_pointer(cupy, density, "rho_spin"),
            _device_pointer(cupy, sigma, "sigma_spin"),
            _device_pointer(cupy, energy, "energy"),
            _device_pointer(cupy, potential, "potential"),
            _device_pointer(cupy, sigma_potential, "sigma_potential"),
        )
    return energy, potential, sigma_potential
