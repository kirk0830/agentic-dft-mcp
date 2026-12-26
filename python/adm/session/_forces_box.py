"""``Session.forces`` 策略分派骨架（ADR-0085 R2）。

canonical 直通 C++ ``context.forces``（逐位不变）；``box`` 旧借场力已按 ADR-0085 R2
删除，自洽盒力实装中，暂抛 ``NotImplementedError``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["ForcesOps", "forces_dispatch"]


def forces_dispatch(
    session: object,
    strategy: str,
    species_index: NDArray[np.int32],
    angular_by_species: object,
    presence: NDArray[np.uint8],
    occupations_by_k: object,
    kweights: NDArray[np.float64],
    alpha: float,
) -> tuple[object, NDArray[np.float64]]:
    """``Session.forces`` 的策略分派（缺省 canonical 逐位不变；box 暂未实装）。"""
    if strategy not in ("canonical", "box"):
        raise ValueError(
            f"forces 的 strategy 须为 'canonical' 或 'box'（力策略枚举），收到 {strategy!r}"
        )
    if strategy == "canonical":
        return session._impl.forces(  # type: ignore[attr-defined]
            species_index, angular_by_species, presence, occupations_by_k, kweights, alpha
        )
    raise NotImplementedError("ADR-0085 R2：旧借场盒力已删除，自洽盒力待 W4 自洽力卡实装")


class ForcesOps:
    """``Session.forces`` 策略分派 mixin（缺省 canonical 逐位不变；box 暂抛 NotImplementedError）。"""

    def forces(
        self,
        species_index: NDArray[np.int32],
        angular_by_species: Sequence[NDArray[np.int32]],
        presence: NDArray[np.uint8],
        occupations_by_k: Sequence[NDArray[np.float64]],
        kweights: NDArray[np.float64],
        alpha: float,
        strategy: str = "canonical",
    ) -> tuple[object, NDArray[np.float64]]:
        """总 Hellmann-Feynman 力，返回 ``(status, forces)``：``forces`` ``(natom, 3)`` **Hartree/Bohr**。

        物理：``F_a = −dE/dR_a``（Hellmann-Feynman + 非局域 KB + 局域赝势 + NLCC + 离子-离子 Ewald 全
        含在内；公式唯一实现在 C++/``adm.scf.forces``）。``status`` = ``ForcesStatus``，**非 OK 则不
        返回可信力**（mpi 轨给全 0 占位）。

        参数：
            species_index: ``(natom,)`` int32 原子→物种索引（caller-owned，不驻留）。
            angular_by_species: 逐物种投影子角动量（须与 ``allocate_forces`` 时一致）。
            presence: ``(nspecies,)`` uint8，1 = 有 NLCC 芯。
            occupations_by_k: 逐 k 占据（长度 ≤ ``nband``；力只用占据加权，不重算 μ）。
            kweights: ``(nk,)`` float64，``Σ_k w_k = 1``（漏乘会让力整体偏 ``nk`` 倍）。
            alpha: Ewald 分裂参数（Bohr⁻¹）：惯例由 ``ΣZ`` 与 ``cutoff_rho``（密度截断，
                ``g_max=√(2·cutoff_rho)``；见 ``forces_cutoff_rho_hartree``）选；GPU 轨校验它与该
                规则一致，不一致即 ``ValueError``（不静默忽略）。
                〔superseded by ADR-0030 A2，2026-12-13：旧文档写的「与 ``4·cutoff`` 选」把 NCPP
                的 4×（密度截断 = 4·波函数截断）在 caller 侧又乘了一次，与能量侧
                （``ewald.py`` ``g_max=√(2·cutoff_rho)``）分裂；``cutoff_rho`` 已是密度截断，
                下游禁再乘 NCPP 因子。〕
            strategy: 力核策略枚举 ``"canonical"``（缺省，全局倒空间整套精确力，逐位不变）或
                ``"box"``（旧借场力已按 ADR-0085 R2 删除，自洽盒力实装中，暂抛
                ``NotImplementedError``）。未知策略值抛 ``ValueError``。

        前置：``allocate_forces`` + staging 已填（位置/电荷/形状因子）+ 收敛态 ``rho_grid`` 与
        ``vxc_grid`` 就位（力核读驻留，不读 push 数组）。自旋（``nspin=2``）守卫：驻留
        ``vxc_grid()`` 单槽必须是两道均值势且与当前密度同代（``calc_vh_vloc_vxc`` 后 ``push_vxc_grid``
        均值），否则 ``RuntimeError``；``nspin=1`` 不受此守卫限制。
        """
        from . import _stress  # noqa: PLC0415

        _stress._guard_vxc(self, "forces")
        return forces_dispatch(
            self, strategy, species_index, angular_by_species, presence, occupations_by_k,
            kweights, alpha,
        )
