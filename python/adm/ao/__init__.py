"""adm.ao —— AO（原子轨道）方向：双中心积分 → 原子对块 → 稀疏矩阵 → 本征求解（Python-only）。

起点是 :mod:`adm.ao_basis` 的 AO basis 存储契约（ADR-0068）与 ADR-0071 的稀疏本征路线：
元素级 CSR 存储（D2）、只经 ``LinearOperator`` 回调的求解面（D1）、
``lobpcg`` 主路 + ``eigsh`` 交叉验证 + 稠密 LAPACK oracle（D3）、S 奇异阈值分岔。
内部矩阵与本征值统一 Ha（动能 Ry→Ha 唯一换算点在 ``two_center`` 建表处，ADR-0088 D6），
求解与 Löwdin 变换支持 ``float64`` 实对称与 ``complex128`` Hermitian（任意 k 点）。

模块
    :mod:`adm.ao.angular`    实 Gaunt（Lebedev）+ 正则立体谐（复用仓库唯一球谐核）
    :mod:`adm.ao.radial`     k 空间球贝塞尔变换（FFT / 直接求积）+ ``R→0`` 解析极限
    :mod:`adm.ao.two_center` 径向双中心表 ``AoTwoCenterTable``（T036，批量求值/解析导数）
    :mod:`adm.ao.kb`         KB 投影交叉表、``V_kb`` 块装配与解析位置导数
    :mod:`adm.ao.derivatives` 双中心矩阵元解析位置导数（立体谐齐次多项式梯度）
    :mod:`adm.ao.neighbors`  周期镜像近邻表（``cKDTree`` wrapper）
    :mod:`adm.ao.blocks`      ``(I,J,R)`` 稠密块装配 + k 折叠（元素级 CSR）
    :mod:`adm.ao.potential`   球求积势矩阵元 ``⟨φ_μ|V|φ_ν⟩``（球格点缓存 + 场插值上球）
    :mod:`adm.ao.co_point_set` 共动球格点点集（T044）与周期 Becke 划分及解析位置导数
    :mod:`adm.ao.point_quadrature` 任意点集基函数/密度/解析梯度与算符中立矩阵元回积
    :mod:`adm.ao.vloc`          局域势点值与矩阵块薄组合（消费 U1 统一 vloc_lr 链）
    :mod:`adm.ao.rho`         AO 密度矩阵 ``AoDensityMatrix`` + 辅助网格直评 ``ρ(r)``
    :mod:`adm.ao.energy`      ``ρ→V_H→V_total(r)`` 接线 + ``run`` 口径能量分项（Hartree 边界）
    :mod:`adm.ao.sparse`      ``AoCsrMatrix``（T037）元素级 CSR + matvec + ``LinearOperator``
    :mod:`adm.ao.solve`       ``AoEigenPair``（T038，本征值 Ha）+ 实/复 Hermitian 本征求解与 S 分岔
    :mod:`adm.ao.driver`      最小闭环 driver（写回 ``AoEigenPair``）+ 含势环端到端入口

命名（ADR-0024）：函数名不复述包域 ``ao``。
"""

from __future__ import annotations

from .angular import (
    GAUNT_ZERO_TOL,
    LEBEDEV_ORDERS,
    GauntTableCache,
    build_gaunt_table,
    calc_solid_harmonic,
)
from .driver import AoSetupCache, run_minimal_loop, run_potential_loop
from .blocks import (
    add_pair_blocks,
    assemble_pair_blocks,
    calc_system_layout,
    fold_to_k,
)
from .energy import (
    HARTREE_TO_RYDBERG,
    assemble_energy_terms,
    calc_hartree_potential_grid,
    calc_kinetic_energy,
    calc_local_potential_g,
    calc_rydberg_field,
    calc_total_potential_grid,
)
from .neighbors import (
    NeighborTableCache,
    build_image_offsets,
    build_neighbor_pairs,
)
from .potential import (
    AoSphereGrid,
    SphericalGridCache,
    assemble_potential_blocks,
    calc_sphere_orders,
)
from .rho import (
    AoDensityMatrix,
    build_density_matrix,
    calc_orbital_grid_values,
    calc_rho_grid,
)
from .radial import (
    FFT_MAX_L,
    FFT_MIN_RADIUS,
    OPERATOR_K_POWER,
    OPERATOR_KINETIC,
    OPERATOR_OVERLAP,
    OPERATORS,
    calc_coupling_values,
    calc_k_grid,
    calc_profile_from_source,
    calc_radial_fourier,
    calc_trapezoid_weights,
)
from .solve import (
    EIGENPAIR_MAX_ITER,
    EIGENPAIR_RESIDUAL_TOL,
    OVERLAP_NULL_FACTOR,
    AoEigenPair,
    calc_eigenpair_residuals,
    calc_lowdin_inverse_sqrt,
    calc_overlap_floor,
    solve_dense_generalized,
    solve_generalized,
)
from .sparse import (
    AoCsrMatrix,
    build_csr_from_coo,
    build_linear_operator,
    calc_dense,
    calc_matvec,
)
from .two_center import (
    AoTwoCenterTable,
    build_table_from_radials,
    build_two_center_table,
    calc_profile_derivatives_batch,
    calc_profile_values,
    calc_profile_values_batch,
)
from .kb import (
    assemble_kb_matrix_blocks,
    build_kb_projection_table,
    calc_kb_matrix_block_derivatives,
    extract_kb_projector_radials,
)
from .derivatives import (
    calc_pair_block_position_gradient,
    calc_pair_block_vector_gradient,
    calc_solid_harmonic_gradient,
)
from .co_point_set import (
    AoCoMovingPointSet,
    build_ao_co_moving_point_set,
    calc_becke_partition,
    calc_becke_partition_weighted_derivative,
    calc_co_moving_quadrature_weights,
    co_moving_points,
)
from .point_quadrature import (
    eval_ao_basis_on_points,
    eval_ao_density_on_points,
    integrate_field_matrix_blocks,
)
from .hartree_multipole import (
    eval_hartree_multipole_on_points,
    init_hartree_multipole,
)
from .hartree_multipole_matrix import (
    assemble_hartree_multipole_blocks,
    assemble_hartree_multipole_k_blocks,
    build_compact_co_moving_quadrature,
    calc_hartree_chain_energy,
    calc_hartree_chain_force,
)
from .vloc import (
    assemble_vloc_k_blocks,
    assemble_vloc_matrix_blocks,
    eval_vloc_on_points,
)

__all__ = [
    "LEBEDEV_ORDERS",
    "GAUNT_ZERO_TOL",
    "build_gaunt_table",
    "calc_solid_harmonic",
    "GauntTableCache",
    "OPERATOR_OVERLAP",
    "OPERATOR_KINETIC",
    "OPERATORS",
    "OPERATOR_K_POWER",
    "FFT_MAX_L",
    "FFT_MIN_RADIUS",
    "calc_k_grid",
    "calc_trapezoid_weights",
    "calc_radial_fourier",
    "calc_coupling_values",
    "calc_profile_from_source",
    "AoTwoCenterTable",
    "build_two_center_table",
    "build_table_from_radials",
    "calc_profile_values",
    "calc_profile_values_batch",
    "calc_profile_derivatives_batch",
    "extract_kb_projector_radials",
    "build_kb_projection_table",
    "assemble_kb_matrix_blocks",
    "calc_kb_matrix_block_derivatives",
    "calc_solid_harmonic_gradient",
    "calc_pair_block_vector_gradient",
    "calc_pair_block_position_gradient",
    "build_image_offsets",
    "build_neighbor_pairs",
    "NeighborTableCache",
    "AoSetupCache",
    "calc_system_layout",
    "assemble_pair_blocks",
    "add_pair_blocks",
    "fold_to_k",
    "AoSphereGrid",
    "SphericalGridCache",
    "calc_sphere_orders",
    "assemble_potential_blocks",
    "AoCsrMatrix",
    "build_csr_from_coo",
    "calc_matvec",
    "calc_dense",
    "build_linear_operator",
    "OVERLAP_NULL_FACTOR",
    "EIGENPAIR_RESIDUAL_TOL",
    "EIGENPAIR_MAX_ITER",
    "AoEigenPair",
    "calc_overlap_floor",
    "calc_lowdin_inverse_sqrt",
    "calc_eigenpair_residuals",
    "solve_generalized",
    "solve_dense_generalized",
    "run_minimal_loop",
    "run_potential_loop",
    "AoDensityMatrix",
    "build_density_matrix",
    "calc_orbital_grid_values",
    "calc_rho_grid",
    "HARTREE_TO_RYDBERG",
    "calc_local_potential_g",
    "calc_hartree_potential_grid",
    "calc_total_potential_grid",
    "calc_rydberg_field",
    "calc_kinetic_energy",
    "assemble_energy_terms",
    "AoCoMovingPointSet",
    "build_ao_co_moving_point_set",
    "co_moving_points",
    "calc_becke_partition",
    "calc_becke_partition_weighted_derivative",
    "calc_co_moving_quadrature_weights",
    "eval_ao_basis_on_points",
    "eval_ao_density_on_points",
    "integrate_field_matrix_blocks",
    "eval_vloc_on_points",
    "eval_hartree_multipole_on_points",
    "init_hartree_multipole",
    "build_compact_co_moving_quadrature",
    "assemble_hartree_multipole_blocks",
    "assemble_hartree_multipole_k_blocks",
    "calc_hartree_chain_energy",
    "calc_hartree_chain_force",
    "assemble_vloc_matrix_blocks",
    "assemble_vloc_k_blocks",
]
