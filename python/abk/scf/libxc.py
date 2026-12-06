"""C libxc 5.2.3 的 ctypes 桥（零安装）——LDA 交换关联求值后端（ADR-0031）。

为什么用 ctypes 而不是 pylibxc / pybind11：C libxc 5.2.3 已装在依赖前缀
（``~/soft/abk-deps/usr``，零安装），且 C++ 侧早已链接**同一份** ``libxc.so.9``
（``CMakeLists.txt`` 的 ``libxc::libxc``）。ctypes 直包同一个二进制 ⇒ Python 与 C++ 落在
同一个 5.2.3 上，同源对拍不引入版本差（ADR-0031 决策 1）。

契约（本地 ``xc.h`` / ``xc_funcs.h`` 5.2.3 核实）：

* ``xc_func_init(&f, id, nspin)`` / ``xc_func_end(&f)``：``f`` 是 ``xc_func_type``（x86-64
  ``sizeof`` = 408、``alignof`` = 8，见任务卡 BL-gga-01 实测）。本桥**不复刻字段布局**：只按
  8 字节对齐 over-allocate 一块不透明存储交给 C，布局耦合因此只剩「装得下 + 对齐」两条，
  且从不读字段 ⇒ 5.x 小版本增删字段不影响本桥（跨大版本仍须重新核实尺寸）。
* ``xc_lda_exc_vxc(&f, np, rho, zk, vrho)``：``nspin = 1`` 时四个数组都是 ``np`` 长。
* ``xc_gga_exc_vxc(&f, np, rho, sigma, zk, vrho, vsigma)``：``nspin = 1`` 时五个数组都是
  ``np`` 长。``sigma = ∇ρ·∇ρ``（Bohr⁻⁸，**标量收缩**，不是三个分量）；``vsigma`` 是
  ∂(ρε)/∂σ。libxc **只给** 这两个偏导，实空间散度项（``−∇·(2·vsigma·∇ρ)``）须调用方自做。
* 单位（RULES §5 原子单位）：ρ 为 Bohr⁻³；``zk`` 是每粒子能量 Hartree/电子；``vrho`` 是
  ∂(ρε)/∂ρ，Hartree。本模块**不做**任何单位换算。
* 泛函 id（本地 ``xc_funcs.h`` 核实）：``LDA_X`` = 1、``LDA_C_PZ`` = 9（与现硬编码 LDA PZ
  同一参数化）；``GGA_X_PBE`` = 101、``GGA_C_PBE`` = 130。PBE 之类的 GGA 泛函**没有**合并
  id，须 x + c 两次调用再求和（BL-gga-02）。
* 只支持 ``nspin = 1``：极化（nspin = 2）属 BL-spin 卡的范围，本模块不提供。

库定位（零安装；按顺序取第一个可用）：

1. 环境变量 ``ABK_LIBXC_PATH``（绝对路径，显式覆盖）；
2. ``ctypes.util.find_library("xc")``（ldconfig 已注册的系统安装）；
3. 依赖前缀 ``$ABK_DEPS_ROOT``（默认 ``$HOME/soft/abk-deps``）下 ``usr/lib*`` 的
   ``libxc.so.9`` / ``libxc.so``（``tools/install_prefix_env.sh`` 的伪根布局）。

abk-py 环境的 ``LD_LIBRARY_PATH`` 不含依赖前缀，故第 1/3 条是常规路径：纯 dlopen 绝对路径，
不需要改共享 env、也不需要装任何包。``libxc.so.9`` 自身只依赖 libc/libm，故 dlopen 即成功。
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

#: libxc 泛函 id（本地 ``xc_funcs.h`` 5.2.3 核实）。数值即 C 头里的宏值，跨 5.x 稳定。
LDA_X = 1
LDA_C_PZ = 9
#: Perdew-Wang 1992 局域相关。**不是**本仓库的 reference 后端，只作 PBE 相关能局域 base 的
#: 对拍对象：PBE（GGA_C_PBE）在 σ=0 处退化到 PW92 而不是 PZ81（见 tests/python/test_scf/
#: test_potential_gga.py 的均匀气锚点）。
LDA_C_PW = 12
GGA_X_PBE = 101
GGA_C_PBE = 130

#: ``XC_UNPOLARIZED``（本地 ``xc.h``）。本卡只走非极化（nspin = 2 属 BL-spin）。
XC_UNPOLARIZED = 1

#: 交给 libxc 的 ``xc_func_set_dens_threshold``：**0.0 = 关闭 libxc 自己的密度掩码**。
#: 为什么不设 1e-14：libxc 的 LDA_X 把该阈值作用在**自旋缩放后的**密度（ρ/2）上，实测
#: ``1e-14`` 会让 ρ ∈ (1e-14, 2e-14] 的交换能被打成 0 而相关能照算，与参考判据
#: ``ρ > 1e-14`` 造出 ~1.6e-5 的假差。真空语义**只**由
#: ``abk.scf.potential.calc_exc_vxc_lda_libxc`` 的掩码定义；libxc 侧对 ρ ≤ 0 / NaN 自己写 0，
#: ρ = +inf 会写出非有限值，但两者都落在掩码区内，不会外泄。
LIBXC_DENSITY_THRESHOLD = 0.0

#: 交给 libxc 的 ``xc_func_set_sigma_threshold``：同样**0.0 = 关闭**。理由同密度阈值：σ 的
#: 真空/低梯度语义由 ``abk.scf.potential.calc_exc_vxc_gga_libxc`` 的掩码定义，libxc 侧不另设
#: 断点（实测 5.2.3 的 GGA 默认阈值 1e-20/1e-16 在本仓库的 σ 量级下不出差，但语义只留一处）。
LIBXC_SIGMA_THRESHOLD = 0.0

#: ``xc_func_type`` 的不透明存储字节数：5.2.3 实测 408，over-allocate 到 512。
#: 只承诺「装得下 + 8 字节对齐」，字段布局不进 Python（跨版本脆性因此最小化）。
FUNC_STORAGE_BYTES = 512

_DOUBLE_POINTER = ctypes.POINTER(ctypes.c_double)


def _library_search_directories():
    """依赖前缀下可能放 ``libxc.so.9`` 的目录（多架构布局 ``lib/<tuple>/`` 优先）。"""
    prefix = Path(os.environ.get("ABK_DEPS_ROOT", Path.home() / "soft" / "abk-deps")) / "usr"
    directories = sorted(prefix.glob("lib/*-linux-gnu*"))  # 多架构：lib/x86_64-linux-gnu
    return [*directories, prefix / "lib", prefix / "lib64"]


def library_path():
    """按 ``ABK_LIBXC_PATH`` → ``find_library`` → 依赖前缀的顺序定位 C libxc。

    Returns
        dlopen 可用的库名或绝对路径。

    Raises
        OSError: 三处都找不到（信息里列出搜过的目录，便于用户设 ``ABK_LIBXC_PATH``）。
    """
    explicit = os.environ.get("ABK_LIBXC_PATH")
    if explicit:
        return explicit
    discovered = ctypes.util.find_library("xc")
    if discovered:
        return discovered
    for directory in _library_search_directories():
        for soname in ("libxc.so.9", "libxc.so"):
            candidate = directory / soname
            if candidate.exists():
                return str(candidate)
    searched = ", ".join(str(directory) for directory in _library_search_directories())
    raise OSError(f"找不到 C libxc（libxc.so.9）；已搜 {searched}。可用 ABK_LIBXC_PATH 显式指定。")


def _bind_prototypes(library):
    """钉死 ctypes 原型：缺 ``argtypes`` 时 64 位指针会被当成 C int 截断。"""
    library.xc_func_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    library.xc_func_init.restype = ctypes.c_int
    library.xc_func_end.argtypes = [ctypes.c_void_p]
    library.xc_func_end.restype = None
    library.xc_func_set_dens_threshold.argtypes = [ctypes.c_void_p, ctypes.c_double]
    library.xc_func_set_dens_threshold.restype = None
    library.xc_lda_exc_vxc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        _DOUBLE_POINTER,
        _DOUBLE_POINTER,
        _DOUBLE_POINTER,
    ]
    library.xc_lda_exc_vxc.restype = None
    # GGA：rho/sigma 进，zk/vrho/vsigma 出（nspin=1 时五个数组都 np 长）。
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
    library.xc_func_set_sigma_threshold.argtypes = [ctypes.c_void_p, ctypes.c_double]
    library.xc_func_set_sigma_threshold.restype = None
    library.xc_version_string.argtypes = []
    library.xc_version_string.restype = ctypes.c_char_p


@lru_cache(maxsize=1)
def _library():
    """加载并缓存 C libxc 句柄（首次调用才 dlopen；``lru_cache`` 兼作一次性初始化）。"""
    library = ctypes.CDLL(library_path())
    _bind_prototypes(library)
    return library


def version():
    """C libxc 的版本字符串（对拍契约：C++ 与 Python 必须是同一个 5.2.3）。"""
    return _library().xc_version_string().decode()


def _func_storage():
    """``xc_func_type`` 的不透明存储（8 字节对齐；生命周期 = 本函数返回值的作用域）。"""
    return (ctypes.c_double * (FUNC_STORAGE_BYTES // ctypes.sizeof(ctypes.c_double)))()


def _double_pointer(values):
    """numpy 数组 → ``double*``（零拷贝；调用方保证 C 连续 float64，见 ``calc_exc_vxc``）。"""
    return values.ctypes.data_as(_DOUBLE_POINTER)


def _evaluate(functional, density, energy, potential):
    """init → 关掉 libxc 自己的密度掩码 → ``xc_lda_exc_vxc`` → end（``finally`` 保不泄漏）。"""
    library = _library()
    # storage 必须在本函数作用域内存活：ctypes.addressof 只给地址，临时对象会被立即回收。
    storage = _func_storage()
    handle = ctypes.addressof(storage)
    status = library.xc_func_init(handle, functional, XC_UNPOLARIZED)
    if status != 0:
        raise RuntimeError(f"xc_func_init(id={functional}) 失败（libxc 状态 {status}）")
    try:
        library.xc_func_set_dens_threshold(handle, LIBXC_DENSITY_THRESHOLD)
        library.xc_lda_exc_vxc(
            handle, density.size, _double_pointer(density), _double_pointer(energy),
            _double_pointer(potential),
        )
    finally:
        library.xc_func_end(handle)


def calc_exc_vxc(rho_grid, functional):
    """单个 LDA 泛函（``nspin = 1``）的每粒子交换关联能与势。

    Args
        rho_grid: 密度（Bohr⁻³），任意形状；非 C 连续 float64 时复制一次（本函数不改输入）。
        functional: libxc 泛函 id（``LDA_X`` / ``LDA_C_PZ`` 等，见模块文档）。

    Returns
        ``(energy, potential)``：与输入同长的 ``zk``（Hartree/电子）与 ``vrho``（Hartree），
        **单个泛函**的输出，不做 x + c 求和（谁组合由 ``abk.scf.potential`` 决定）。

    Raises
        RuntimeError: ``xc_func_init`` 拒绝该 id / nspin。
    """
    density = np.ascontiguousarray(rho_grid, dtype=np.float64)
    energy = np.zeros(density.size)
    potential = np.zeros(density.size)
    if density.size:
        _evaluate(functional, density, energy, potential)
    return energy, potential


def _evaluate_gga(functional, density, sigma, energy, potential, sigma_potential):
    """init → 关掉 libxc 自己的密度/σ 掩码 → ``xc_gga_exc_vxc`` → end（``finally`` 保不泄漏）。"""
    library = _library()
    storage = _func_storage()
    handle = ctypes.addressof(storage)
    status = library.xc_func_init(handle, functional, XC_UNPOLARIZED)
    if status != 0:
        raise RuntimeError(f"xc_func_init(id={functional}) 失败（libxc 状态 {status}）")
    try:
        library.xc_func_set_dens_threshold(handle, LIBXC_DENSITY_THRESHOLD)
        library.xc_func_set_sigma_threshold(handle, LIBXC_SIGMA_THRESHOLD)
        library.xc_gga_exc_vxc(
            handle, density.size, _double_pointer(density), _double_pointer(sigma),
            _double_pointer(energy), _double_pointer(potential),
            _double_pointer(sigma_potential),
        )
    finally:
        library.xc_func_end(handle)


def calc_gga_exc_vxc(rho_grid, sigma_grid, functional):
    """单个 GGA 泛函（``nspin = 1``）的每粒子交换关联能及其两个偏导。

    Args
        rho_grid: 密度（Bohr⁻³）。
        sigma_grid: ``∇ρ·∇ρ``（Bohr⁻⁸，与 ``rho_grid`` 同形/同长）。
        functional: libxc 泛函 id（``GGA_X_PBE`` / ``GGA_C_PBE`` 等，见模块文档）。

    Returns
        ``(energy, potential, sigma_potential)``：``zk``（Hartree/电子）、
        ``vrho = ∂(ρε)/∂ρ`` 与 ``vsigma = ∂(ρε)/∂σ``（均 Hartree 量纲），**单个泛函**的输出，
        不做 x + c 求和、也不含实空间散度项（散度势由
        :func:`abk.scf.potential.calc_exc_vxc_gga_libxc` 组装）。

    Raises
        RuntimeError: ``xc_func_init`` 拒绝该 id / nspin。
        ValueError: 两个输入长度不一致。
    """
    density = np.ascontiguousarray(rho_grid, dtype=np.float64)
    sigma = np.ascontiguousarray(sigma_grid, dtype=np.float64)
    if density.shape != sigma.shape:
        raise ValueError(f"sigma shape {sigma.shape} does not match rho shape {density.shape}")
    energy = np.zeros(density.size)
    potential = np.zeros(density.size)
    sigma_potential = np.zeros(density.size)
    if density.size:
        _evaluate_gga(functional, density, sigma, energy, potential, sigma_potential)
    return energy, potential, sigma_potential
