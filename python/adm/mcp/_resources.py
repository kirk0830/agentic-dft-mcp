"""MCP Resource：agent 可读的 SCF 物理知识（ADR-0057 后续）。

用 fastmcp 的 @mcp.resource 装饰器注册只读数据端点。agent 用 read_resource 读取。
"""

from __future__ import annotations

from typing import Any

from ._range_sep_guide import RANGE_SEP_RECIPE_GUIDE

SCF_PHYSICS_GUIDE = """\
# SCF 自洽场物理指南

## 核心循环（定点迭代）
密度 ρ → 势（V_H + V_loc + V_xc）→ Hamiltonian → 本征求解 → 占据 → 新密度 → 判敛 → 混合回势

## 收敛判据
- 密度变化 drho = ||ρ_new - ρ_old|| / ||ρ_old|| < tol_rho (默认 1e-6)
- 自由能变化 |ΔF| < tol_energy (默认 1e-8 Hartree)

## 常见问题诊断
- 密度振荡：降低 mix_rho alpha（默认 0.7→0.3）或 restart=True
- 占据异常：检查 nbands 是否足够、smearing sigma 是否合理
- 不收敛：增加 max_iter、检查 k 点密度、尝试不同混合参数

## 单位制
- 长度：Bohr
- 能量：Hartree
- k/G 向量：Bohr⁻¹
- 力：Hartree/Bohr
- 应力：Hartree/Bohr³

## 关键原语分组
- prep：备料（赝势/k网格/G球/能带估计）
- kernel：热点核（eigensolve/hpsi/rho_from_wfc/forces）
- scf：非热点数值（占据/能量/混合/势组合）
- data：数据平面（inspect_field/push_field）
"""


def register_resources(mcp: Any) -> None:
    """注册所有 Resource 到 fastmcp server。"""

    @mcp.resource(
        "adm://scf-physics-guide",
        name="SCF 物理指南",
        description="SCF 自洽场循环、收敛判据、常见问题诊断、单位制",
        mime_type="text/markdown",
        tags={"physics", "guide"},
    )
    async def scf_guide() -> str:
        return SCF_PHYSICS_GUIDE

    @mcp.resource(
        "adm://range-separation-guide",
        name="原子中心算子范围分离实现指南",
        description="原子中心算子的掩码范围分离实现配方（vloc/vkb 案例 + G-A..G-D 通用积木 + 机制 H 偏差披露）",
        mime_type="text/markdown",
        tags={"physics", "guide", "box", "range-separation"},
    )
    async def range_separation_guide() -> str:
        return RANGE_SEP_RECIPE_GUIDE
