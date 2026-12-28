"""adm.session —— backend-agnostic SCF 原语 facade（ADR-0039 D1-D5，T4；ADR-0041 D7/F7；ADR-0042 D3/D4）。

接缝 = **原语方法面**（名字 / 参数 / 返回 tuple 形状）：三计算轨**同形**实现同一面——
``threads``（in-process 多线程 FFTW/OpenBLAS，``ThreadsSession``）、``mpi``（Stage M RPC 计算服务器
客户端，纯 socket 零 MPI，``MpiSession``）、``gpu``（cupy 驻留，``GpuSession``）。故调用方按本面
书写的编排代码**不随 backend 改写**。公开入口 :class:`Session` 是**组合委托薄 facade**
（``_facade.py``）：``Session(backend="threads"|"mpi"|"gpu", ...)`` 逐方法委托到对应实现类。

三轨**视图语义差异**（同一 API，取数形态不同；docstring 各自注明）：
``threads`` = 零拷贝驻留 numpy 视图；``mpi`` = FETCH_FIELD 归并**快照**（每次调用新取）；``gpu`` =
``cupy.asnumpy`` **副本** + ``_refresh`` 就地刷新（复现 threads 的别名可见性）。

原语分层（F-ORCH：agent 逐轮亲自编排，无一键 monolith）：

- **备料**（``read_upf`` / ``make_mp_kmesh`` / ``generate_gbas_k`` / ``estimate_nbands`` /
  ``calc_vnn``，``_prep.py``）：setup **之前**的一次性纯数据准备（不持 session 句柄，回纯值 +
  简表 metadata；ADR-0042 D1/D2）；
- **分配**（``session.setup`` / ``allocate_*``，纯内存，无数值）；
- **热点核**（``eigensolve`` / ``hpsi`` / ``rayleigh_ritz`` / ``rho_from_wfc`` / ``potential_grid`` /
  ``grid_to_g`` / ``g_to_grid`` / ``forces``，C++ 或 cupy 实现）；
- **非热点数值原语**（本模块导出的 ``calc_*`` / ``init_*`` / ``set_*`` / ``mix_rho`` / ``solve_warm``，
  Python numpy，禁 fusion）。对称性一路在 ``_symmetry.py``（``density_g_triples`` 布局桥 +
  ``symmetrize_channels`` 逐通道群平均；MCP 面是 ``calc_symmetry_ops`` / ``symmetrize_rho_g``）。

写点统一走 ``push_X``（threads = 零拷贝视图写 / MPI = scatterv / GPU = device 槽下发）。
``run`` 是冻结 oracle，不是产品入口（F-SEAM）。
"""

from ._atomic_radial_mapping import AtomicRadialFlattenedMapping
from ._box_borrow import box_borrow_descriptor
from ._box_cache import box_cache_descriptor, init_box_cache
from ._box_coupling import accumulate_boxes_to_grid, upload_wave_to_boxes
from ._box_fft import box_fft_descriptor, init_box_fft
from ._box_spectral import box_spectral_descriptor, init_box_spectral
from ._facade import Session
from ._generic_contraction import (
    field_form_factor_force,
    quadratic_form_contract,
    quadratic_form_value,
)
from ._hartree_multipole import (
    hartree_multipole_build_count,
    hartree_multipole_descriptor,
    inspect_hartree_multipole,
    push_hartree_multipole,
)
from ._layout import density_g_rows, density_rows, gather_rows, scatter_rows, wave_rows
from ._point_stencil import (
    build_point_stencil,
    point_stencil_tables,
    stencil_gather_points,
    stencil_scatter_points,
)
from ._potential_group import potential_group_descriptor
from ._psinkr import ensure_psinkr, invalidate_psinkr, psinkr_descriptor
from ._prep import (
    calc_vnn,
    estimate_nbands,
    generate_gbas_k,
    make_mp_kmesh,
    read_upf,
)
from ._reduce import (
    accumulate_rho,
    calc_density_residual_energy,
    calc_drho,
    calc_energy,
    calc_occupation,
    check_rho_e_conv,
    mix_rho,
)
from ._radial_basis import radial_basis_table
from ._reference import reference_scf
from ._stress import allocate_stress, calc_stress, init_stress_staging, stress_terms
from ._symmetry import (
    CHANNEL_CHARACTERS,
    CHARACTER_MAGNETIZATION,
    CHARACTER_TOTAL,
    density_g_triples,
    symmetrize_channels,
)
from ._staging import (
    calc_vh_vloc_vxc,
    fill_forces_staging,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    init_rho_from_atomic,
    set_positions_charges,
)
from ._threads import ThreadsSession
from ._vloc_glist import calc_vloc_lr_on_g_list
from ._vloc_lr import init_vloc_lr_g, vloc_lr_g_descriptor
from ._warmstart import WARM_START_RESIDUAL_NORM, init_wfc, solve_warm

__all__ = [
    "AtomicRadialFlattenedMapping",
    "CHANNEL_CHARACTERS",
    "CHARACTER_MAGNETIZATION",
    "CHARACTER_TOTAL",
    "Session",
    "ThreadsSession",
    "WARM_START_RESIDUAL_NORM",
    "accumulate_boxes_to_grid",
    "accumulate_rho",
    "allocate_stress",
    "box_borrow_descriptor",
    "box_cache_descriptor",
    "box_fft_descriptor",
    "box_spectral_descriptor",
    "calc_density_residual_energy",
    "calc_drho",
    "calc_energy",
    "calc_occupation",
    "calc_stress",
    "calc_vh_vloc_vxc",
    "calc_vnn",
    "check_rho_e_conv",
    "density_g_rows",
    "density_g_triples",
    "density_rows",
    "ensure_psinkr",
    "field_form_factor_force",
    "estimate_nbands",
    "fill_forces_staging",
    "gather_rows",
    "hartree_multipole_build_count",
    "hartree_multipole_descriptor",
    "inspect_hartree_multipole",
    "push_hartree_multipole",
    "generate_gbas_k",
    "init_box_cache",
    "init_box_fft",
    "init_box_spectral",
    "init_gplusk_ekin_kb",
    "init_kbproj_vloc_core_tables",
    "init_pwproj_tables",
    "init_rho_from_atomic",
    "init_stress_staging",
    "calc_vloc_lr_on_g_list",
    "init_vloc_lr_g",
    "init_wfc",
    "invalidate_psinkr",
    "make_mp_kmesh",
    "mix_rho",
    "potential_group_descriptor",
    "psinkr_descriptor",
    "quadratic_form_contract",
    "quadratic_form_value",
    "read_upf",
    "reference_scf",
    "scatter_rows",
    "set_positions_charges",
    "solve_warm",
    "stress_terms",
    "symmetrize_channels",
    "upload_wave_to_boxes",
    "vloc_lr_g_descriptor",
    "wave_rows",
    "radial_basis_table",
    "build_point_stencil",
    "point_stencil_tables",
    "stencil_gather_points",
    "stencil_scatter_points",
]
