"""C libxc 5.2.3 的 ctypes 桥（零安装）——LDA 交换关联求值后端（ADR-0031）。

为什么用 ctypes 而不是 pylibxc / pybind11：C libxc 5.2.3 由源码构建装进 C++ 专用依赖
env 前缀（``$ADM_DEPS_ROOT``，默认 ``~/data/micromamba/envs/adm-deps``；ADR-0051 A1.1），
且 C++ 侧早已链接**同一份** ``libxc.so.9``
（``CMakeLists.txt`` 的 ``libxc::libxc``）。ctypes 直包同一个二进制 ⇒ Python 与 C++ 落在
同一个 5.2.3 上，同源对拍不引入版本差（ADR-0031 决策 1）。

契约（本地 ``xc.h`` / ``xc_funcs.h`` 5.2.3 核实）：

* ``xc_func_init(&f, id, nspin)`` / ``xc_func_end(&f)``：``f`` 是 ``xc_func_type``（x86-64
  ``sizeof`` = 408、``alignof`` = 8，见任务卡 BL-gga-01 实测）。本桥**不复刻字段布局**：只按
  8 字节对齐 over-allocate 一块不透明存储交给 C，布局耦合因此只剩「装得下 + 对齐」两条，
  且从不读字段 ⇒ 5.x 小版本增删字段不影响本桥（跨大版本仍须重新核实尺寸）。
* ``xc_lda_exc_vxc(&f, np, rho, zk, vrho)``：``nspin = 1`` 时三个数组都是 ``np`` 长；
  ``nspin = 2``（共线极化，:func:`calc_exc_vxc_spin`）时 ``rho`` / ``vrho`` 是 ``2np``、
  ``zk`` 仍是 ``np``，且**按格点交错**（``rho[2i] = ρ_up(i)``、``rho[2i+1] = ρ_down(i)``，
  ``vrho`` 同；本地 5.2.3 实测钉死，不是 ``[all_up; all_down]`` 分块）。``zk`` 按
  **总密度** ``ρ = ρ_up + ρ_down`` 归一（每粒子），``vrho`` 是 ∂(ρε)/∂ρ_up 与
  ∂(ρε)/∂ρ_down，故上下势不同。
* ``xc_gga_exc_vxc(&f, np, rho, sigma, zk, vrho, vsigma)``：``nspin = 1`` 时五个数组都是
  ``np`` 长。``sigma = ∇ρ·∇ρ``（Bohr⁻⁸，**标量收缩**，不是三个分量）；``vsigma`` 是
  ∂(ρε)/∂σ。libxc **只给** 这两个偏导，实空间散度项（``−∇·(2·vsigma·∇ρ)``）须调用方自做。
  **极化（``nspin = 2``）的 σ 是三个分量**（BL-spin-02）：本地 5.2.3 实测同样是**按格点
  交错**（``sigma[3i+0] = σ_uu``、``[3i+1] = σ_ud``、``[3i+2] = σ_dd``，**不是**分块
  ``[all_uu; all_ud; all_dd]``），``vsigma`` 同序；见 :func:`calc_gga_exc_vxc_spin`。
  排布由本模块的实测钉死的依据（不是照抄惯例）：交换的精确自旋标度
  ``f_x = ½[f_x^unpol(2ρ_up, 4σ_uu) + f_x^unpol(2ρ_down, 4σ_dd)]`` 逐点对上，且 PBE 交换
  的 ``vsigma_ud`` 精确为 0；PBE 相关只依赖 ``S = σ_uu + 2σ_ud + σ_dd``，故
  ``vsigma_uu = vsigma_dd = vsigma_ud/2``。
* 单位（RULES §5 原子单位）：ρ 为 Bohr⁻³；``zk`` 是每粒子能量 Hartree/电子；``vrho`` 是
  ∂(ρε)/∂ρ，Hartree。本模块**不做**任何单位换算。
* 泛函 id（本地 ``xc_funcs.h`` 核实）：``LDA_X`` = 1、``LDA_C_PZ`` = 9（与现硬编码 LDA PZ
  同一参数化）；``GGA_X_PBE`` = 101、``GGA_C_PBE`` = 130。PBE 之类的 GGA 泛函**没有**合并
  id，须 x + c 两次调用再求和（BL-gga-02）。``LDA_X`` / ``LDA_C_PZ`` / ``LDA_C_PW`` 都接受
  ``nspin = 2``（本地 5.2.3 实测 ``xc_func_init`` 返回 0）。
* **运行期 nspin 校验**：``nspin`` 只允许 1/2，且 ``rho``/``vrho`` 长度必须是 ``nspin·np``、
  ``zk`` 必须是 ``np``。校验在 ``xc_func_init`` **之前**完成——libxc 对越界的 ``nspin``
  直接 ``assert`` 中止进程（实测 exit 134），数组尺寸不符则越界读写；两者都不是可恢复错误。
  本模块对这些误用一律抛 :class:`ValueError`（BL-gga-01 的已知 abort 限制在此修复）。

库定位（零安装；按顺序取第一个可用）：

1. 环境变量 ``ADM_LIBXC_PATH``（绝对路径，显式覆盖）；
2. ``ctypes.util.find_library("xc")``（ldconfig 已注册的系统安装）；
3. 依赖根 ``$ADM_DEPS_ROOT``（默认 ``~/data/micromamba/envs/adm-deps``，conda 扁平前缀；
   旧 deb 伪根 ``<root>/usr`` 仍识别）下的 ``lib`` / ``lib64`` / ``lib/<tuple>``
   （``tools/setup_deps_env.sh`` 的前缀布局）。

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

#: ``XC_UNPOLARIZED`` / ``XC_POLARIZED``（本地 ``xc.h`` 5.2.3 核实）：``nspin`` 的取值。
XC_UNPOLARIZED = 1
XC_POLARIZED = 2

#: 本桥接受的 ``nspin``：1（非极化）与 2（共线极化）。非共线 nspin = 4 属 ADR-0008 预留。
SUPPORTED_NSPIN = (XC_UNPOLARIZED, XC_POLARIZED)

#: 交给 libxc 的 ``xc_func_set_dens_threshold``：**0.0 = 关闭 libxc 自己的密度掩码**。
#: 为什么不设 1e-14：libxc 的 LDA_X 把该阈值作用在**自旋缩放后的**密度（ρ/2）上，实测
#: ``1e-14`` 会让 ρ ∈ (1e-14, 2e-14] 的交换能被打成 0 而相关能照算，与参考判据
#: ``ρ > 1e-14`` 造出 ~1.6e-5 的假差。真空语义**只**由
#: ``adm.scf.potential.calc_exc_vxc_lda_libxc`` 的掩码定义；libxc 侧对 ρ ≤ 0 / NaN 自己写 0，
#: ρ = +inf 会写出非有限值，但两者都落在掩码区内，不会外泄。
LIBXC_DENSITY_THRESHOLD = 0.0

#: 交给 libxc 的 ``xc_func_set_sigma_threshold``：同样**0.0 = 关闭**。理由同密度阈值：σ 的
#: 真空/低梯度语义由 ``adm.scf.potential.calc_exc_vxc_gga_libxc`` 的掩码定义，libxc 侧不另设
#: 断点（实测 5.2.3 的 GGA 默认阈值 1e-20/1e-16 在本仓库的 σ 量级下不出差，但语义只留一处）。
LIBXC_SIGMA_THRESHOLD = 0.0

#: ``xc_func_type`` 的不透明存储字节数：5.2.3 实测 408，over-allocate 到 512。
#: 512 仅对 libxc 5.x 成立（5.2.3 实测 408B）；``_library()`` 对非 5.x 版本显式报错。
#: 只承诺「装得下 + 8 字节对齐」，字段布局不进 Python（跨版本脆性因此最小化）。
FUNC_STORAGE_BYTES = 512

_DOUBLE_POINTER = ctypes.POINTER(ctypes.c_double)


def _library_search_directories():
    """依赖根下可能放 ``libxc.so.9`` 的目录（conda 扁平前缀；旧伪根 ``<root>/usr`` 兼容）。"""
    root = Path.home() / "data" / "micromamba" / "envs" / "adm-deps"
    if "ADM_DEPS_ROOT" in os.environ:
        root = Path(os.environ["ADM_DEPS_ROOT"])
    prefix = root / "usr" if (root / "usr").is_dir() else root
    directories = sorted(prefix.glob("lib/*-linux-gnu*"))  # 多架构：lib/x86_64-linux-gnu
    return [*directories, prefix / "lib", prefix / "lib64"]


def library_path():
    """按 ``ADM_LIBXC_PATH`` → ``find_library`` → 依赖前缀的顺序定位 C libxc。

    Returns
        dlopen 可用的库名或绝对路径。

    Raises
        OSError: 三处都找不到（信息里列出搜过的目录，便于用户设 ``ADM_LIBXC_PATH``）。
    """
    explicit = os.environ.get("ADM_LIBXC_PATH")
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
    raise OSError(f"找不到 C libxc（libxc.so.9）；已搜 {searched}。可用 ADM_LIBXC_PATH 显式指定。")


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
    library_version = library.xc_version_string().decode()
    if library_version.split(".", 1)[0] != "5":
        raise OSError(f"libxc 512B over-allocate 假设仅对 5.x 成立，检测到 {library_version}")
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


def _evaluate(functional, nspin, density, energy, potential):
    """init → 关掉 libxc 自己的密度掩码 → ``xc_lda_exc_vxc`` → end（``finally`` 保不泄漏）。

    ``density`` / ``potential`` 是 ``nspin·np`` 长的**格点交错**数组（极化时
    ``[up0, down0, up1, down1, …]``），``energy`` 是 ``np`` 长。nspin 与尺寸的校验放在
    ``xc_func_init`` 之前：libxc 对非法 nspin 直接 assert 中止、对尺寸不符会越界读写，两者
    都不可恢复，故必须先拒绝。
    """
    if nspin not in SUPPORTED_NSPIN:
        raise ValueError(f"nspin 只支持 {SUPPORTED_NSPIN}（共线），收到 {nspin}")
    expected = nspin * energy.size
    if density.size != expected or potential.size != expected:
        raise ValueError(
            f"nspin={nspin} 要求 rho/vrho 为 {expected}（=nspin·np）且 zk 为 {energy.size}"
            f"（np），收到 rho={density.size}、zk={energy.size}、vrho={potential.size}"
        )
    library = _library()
    # storage 必须在本函数作用域内存活：ctypes.addressof 只给地址，临时对象会被立即回收。
    storage = _func_storage()
    handle = ctypes.addressof(storage)
    status = library.xc_func_init(handle, functional, nspin)
    if status != 0:
        raise RuntimeError(f"xc_func_init(id={functional}, nspin={nspin}) 失败（libxc 状态 {status}）")
    try:
        library.xc_func_set_dens_threshold(handle, LIBXC_DENSITY_THRESHOLD)
        library.xc_lda_exc_vxc(
            handle, energy.size, _double_pointer(density), _double_pointer(energy),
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
        **单个泛函**的输出，不做 x + c 求和（谁组合由 ``adm.scf.potential`` 决定）。

    Raises
        RuntimeError: ``xc_func_init`` 拒绝该 id / nspin。
    """
    density = np.ascontiguousarray(rho_grid, dtype=np.float64)
    energy = np.zeros(density.size)
    potential = np.zeros(density.size)
    if density.size:
        _evaluate(functional, XC_UNPOLARIZED, density, energy, potential)
    return energy, potential


def calc_exc_vxc_spin(rho_spin_grid, nspin, functional):
    """单个 LDA 泛函在 ``nspin`` 通道（共线 1/2）下的每粒子交换关联能与自旋分辨势。

    布局：输入的**末轴是自旋通道**（``rho_spin_grid[..., 0] = ρ_up``、
    ``[..., 1] = ρ_down``），C 序展平后正是 libxc 要求的格点交错 ``rho[2np]``（本地 5.2.3
    实测），故不需要手工交错；前导轴是任意网格形状。``nspin = 1`` 走同一函数（末轴长 1），
    结果与 :func:`calc_exc_vxc` 逐位一致——极化与非极化共用一处校验/求值路径。

    物理（``nspin = 2``）：``zk`` 按总密度 ``ρ_up + ρ_down`` 归一（每粒子 Hartree），
    ``potential[..., 0/1]`` 是 ∂(ρε)/∂ρ_up 与 ∂(ρε)/∂ρ_down（Hartree）。**这是单个泛函**
    的输出：不做 x + c 求和，也不做真空掩码（掩码用总密度，见
    :func:`adm.scf.potential.calc_exc_vxc_lda_spin`）。

    Args
        rho_spin_grid: 密度（Bohr⁻³），形状 ``(..., nspin)``；非 C 连续 float64 时复制一次。
        nspin: 自旋通道数，只能是 ``XC_UNPOLARIZED``(1) 或 ``XC_POLARIZED``(2)。
        functional: libxc 泛函 id。

    Returns
        ``(energy, potential)``：``energy`` 形状 ``(...)``（``zk``，Hartree/电子）；
        ``potential`` 形状 ``(..., nspin)``（``vrho``，Hartree）。

    Raises
        ValueError: ``nspin`` 非法、末轴长度不等于 ``nspin``，或数组尺寸与 nspin 不一致
            （在 ``xc_func_init`` 之前拒绝，避免 libxc 的 assert/越界——见模块文档）。
        RuntimeError: ``xc_func_init`` 拒绝该 id / nspin。
    """
    if nspin not in SUPPORTED_NSPIN:
        raise ValueError(f"nspin 只支持 {SUPPORTED_NSPIN}（共线），收到 {nspin}")
    density = np.ascontiguousarray(rho_spin_grid, dtype=np.float64)
    if density.ndim < 1 or density.shape[-1] != nspin:
        raise ValueError(
            f"nspin={nspin} 要求 rho_spin_grid 末轴长为 {nspin}（(..., nspin)），"
            f"收到形状 {density.shape}"
        )
    energy = np.zeros(density.shape[:-1])
    potential = np.zeros(density.shape)
    if energy.size:
        _evaluate(
            functional, nspin, density.reshape(-1), energy.reshape(-1), potential.reshape(-1)
        )
    return energy, potential


def _sigma_channel_count(nspin):
    """GGA 的 σ 分量数：``1``（nspin=1）或 ``3``（nspin=2: uu/ud/dd，对称二阶张量的上三角）。"""
    return nspin * (nspin + 1) // 2


def _evaluate_gga(functional, nspin, density, sigma, energy, potential, sigma_potential):
    """init → 关掉 libxc 自己的密度/σ 掩码 → ``xc_gga_exc_vxc`` → end（``finally`` 保不泄漏）。

    ``density``/``potential`` 是 ``nspin·np`` 长、``sigma``/``sigma_potential`` 是
    ``_sigma_channel_count(nspin)·np`` 长的**格点交错**数组，``energy`` 是 ``np`` 长。
    nspin 与尺寸的校验在 ``xc_func_init`` 之前（理由同 :func:`_evaluate`）。
    """
    if nspin not in SUPPORTED_NSPIN:
        raise ValueError(f"nspin 只支持 {SUPPORTED_NSPIN}（共线），收到 {nspin}")
    point_count = energy.size
    channel_count = _sigma_channel_count(nspin)
    if (
        density.size != nspin * point_count
        or potential.size != nspin * point_count
        or sigma.size != channel_count * point_count
        or sigma_potential.size != channel_count * point_count
    ):
        raise ValueError(
            f"nspin={nspin} 要求 rho/vrho 为 {nspin}·np={nspin * point_count}、"
            f"sigma/vsigma 为 {channel_count}·np={channel_count * point_count}、zk 为 np="
            f"{point_count}，收到 rho={density.size}、sigma={sigma.size}、zk={point_count}、"
            f"vrho={potential.size}、vsigma={sigma_potential.size}"
        )
    library = _library()
    storage = _func_storage()
    handle = ctypes.addressof(storage)
    status = library.xc_func_init(handle, functional, nspin)
    if status != 0:
        raise RuntimeError(
            f"xc_func_init(id={functional}, nspin={nspin}) 失败（libxc 状态 {status}）"
        )
    try:
        library.xc_func_set_dens_threshold(handle, LIBXC_DENSITY_THRESHOLD)
        library.xc_func_set_sigma_threshold(handle, LIBXC_SIGMA_THRESHOLD)
        library.xc_gga_exc_vxc(
            handle, point_count, _double_pointer(density), _double_pointer(sigma),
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
        :func:`adm.scf.potential.calc_exc_vxc_gga_libxc` 组装）。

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
        _evaluate_gga(
            functional, XC_UNPOLARIZED, density.reshape(-1), sigma.reshape(-1),
            energy, potential, sigma_potential,
        )
    return energy, potential, sigma_potential


def calc_gga_exc_vxc_spin(rho_spin_grid, sigma_spin_grid, nspin, functional):
    """单个 GGA 泛函在 ``nspin`` 通道（共线 1/2）下的每粒子交换关联能及其偏导。

    布局与 LDA 自旋桥同构：末轴是自旋通道，C 序展平后正是 libxc 要求的格点交错序，故不需要
    手工交错。``sigma_spin_grid`` 的末轴是 σ 的**上三角分量**（本地 5.2.3 实测交错排布）：

    - ``nspin = 1``：``[σ]``（``σ = ∇ρ·∇ρ``，与 :func:`calc_gga_exc_vxc` 同一契约）。
    - ``nspin = 2``：``[σ_uu, σ_ud, σ_dd]``，其中 ``σ_ab = ∇ρ_a·∇ρ_b``（Bohr⁻⁸），
      ``a/b ∈ {up, down}``。**每格点连续三项**，不是分块。

    物理（``nspin = 2``）：``zk`` 按总密度 ``ρ_up + ρ_down`` 归一（每粒子 Hartree），
    ``potential[..., 0/1] = ∂(ρε)/∂ρ_up, ∂(ρε)/∂ρ_down``，``sigma_potential[..., 0/1/2] =
    ∂(ρε)/∂σ_uu, ∂(ρε)/∂σ_ud, ∂(ρε)/∂σ_dd``。**这是单个泛函**的输出：不做 x + c 求和，不做
    真空掩码，也**不做**实空间散度（交叉通量 ``2·vsigma_uu·∇ρ_up + vsigma_ud·∇ρ_down`` 的
    散度由 :func:`adm.scf.potential.calc_exc_vxc_gga_spin_libxc` 组装）。

    Args
        rho_spin_grid: 密度（Bohr⁻³），形状 ``(..., nspin)``。
        sigma_spin_grid: σ 分量，形状 ``(..., 1)``（nspin=1）或 ``(..., 3)``（nspin=2）。
        nspin: ``XC_UNPOLARIZED``(1) 或 ``XC_POLARIZED``(2)。
        functional: libxc 泛函 id。

    Returns
        ``(energy, potential, sigma_potential)``：形状分别为 ``(...)``、``(..., nspin)``、
        ``(..., _sigma_channel_count(nspin))``。``nspin = 1`` 时与 :func:`calc_gga_exc_vxc`
        逐位一致（同一求值路径）。

    Raises
        ValueError: ``nspin`` 非法、末轴长度与 ``nspin`` 不符，或数组尺寸与 nspin 不一致
            （在 ``xc_func_init`` 之前拒绝，避免 libxc 的 assert/越界）。
        RuntimeError: ``xc_func_init`` 拒绝该 id / nspin。
    """
    if nspin not in SUPPORTED_NSPIN:
        raise ValueError(f"nspin 只支持 {SUPPORTED_NSPIN}（共线），收到 {nspin}")
    sigma_channel_count = _sigma_channel_count(nspin)
    density = np.ascontiguousarray(rho_spin_grid, dtype=np.float64)
    sigma = np.ascontiguousarray(sigma_spin_grid, dtype=np.float64)
    if density.ndim < 1 or density.shape[-1] != nspin:
        raise ValueError(
            f"nspin={nspin} 要求 rho_spin_grid 末轴长为 {nspin}（(..., nspin)），"
            f"收到形状 {density.shape}"
        )
    if sigma.ndim < 1 or sigma.shape[-1] != sigma_channel_count:
        raise ValueError(
            f"nspin={nspin} 要求 sigma_spin_grid 形状 (..., {sigma_channel_count})，"
            f"收到形状 {sigma.shape}"
        )
    if sigma.shape[:-1] != density.shape[:-1]:
        raise ValueError(
            f"sigma_spin_grid 的前导轴须与 rho_spin_grid 一致，收到 rho={density.shape}、"
            f"sigma={sigma.shape}"
        )
    energy = np.zeros(density.shape[:-1])
    potential = np.zeros(density.shape)
    sigma_potential = np.zeros(sigma.shape)
    if energy.size:
        _evaluate_gga(
            functional, nspin, density.reshape(-1), sigma.reshape(-1), energy.reshape(-1),
            potential.reshape(-1), sigma_potential.reshape(-1),
        )
    return energy, potential, sigma_potential
