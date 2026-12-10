"""abk.session 的 backend 分派 facade（ADR-0041 D7 / F7）。

**为什么需要它**：原语面（名字/参数/返回 tuple 形状）必须与 backend 无关——编排层（agent）写的
SCF 步骤不随 backend 改写。故公开的 :class:`Session` 只是一个**薄组合**：它持一个 ``_impl``
（``"threads"`` ⇒ :class:`abk.session._threads.ThreadsSession`；``"mpi"`` ⇒ Stage M M3b 的
``MpiSession``），每个公开方法/访问器**逐方法 1:1 委托**，自己不持状态、不加数值、不做编排。

**入口不变**：``Session(backend="threads", n_threads=1)`` 仍是唯一公开构造方式（缺省 threads），
``abk.session.Session`` 仍是公开具体类（无 ``isinstance(Session)`` 消费点，故不引入 ABC）。

**MPI 分支（M3b 已接通）**：``backend="mpi"`` 时**惰性** ``from ._mpi.session import MpiSession``
（构造即起 ``mpirun -n P abk_compute_server`` 子进程并握手）。惰性 import 的意义是把
"只有 threads 的人不付 mpi 依赖"写成结构约束（M3a 的 transport/process 也不会在 import 期被拉扯）。

**GPU 分支（wave-4/07a 已接通）**：``backend="gpu"`` 时**惰性** ``from ._gpu.session import
GpuSession``（cupy 驻留轨，ADR-0030 增补 A1）。同上：threads-only 用户不付 cupy 依赖，且
``_gpu`` 包在 import 期不碰任何设备（设备探测发生在构造 GpuSession 时）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


class Session:
    """backend-agnostic SCF 原语 facade（组合委托，见模块 docstring）。

    参数：
        backend: ``"threads"``（in-process 多线程 FFTW/OpenBLAS，已实现）或 ``"mpi"``
            （RPC 计算服务器客户端，归 Stage M M3b）。
        n_threads: threads 轨的 FFTW 线程数（进程一次初始化；多 session 共享全局配置）。
        n_ranks / rpc_timeout / server_binary / env: mpi 轨构造参数（M3b）；threads 轨忽略。
    """

    def __init__(
        self,
        backend: str = "threads",
        n_threads: int = 1,
        *,
        n_ranks: int | None = None,
        rpc_timeout: float | None = None,
        server_binary: str | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        if backend == "threads":
            from ._threads import ThreadsSession

            self._impl: Any = ThreadsSession(backend=backend, n_threads=n_threads)
            return
        if backend == "mpi":
            try:
                from ._mpi.session import MpiSession
            except ImportError as error:
                raise ImportError(
                    "backend='mpi' 需要 abk.session._mpi.session.MpiSession（RPC 计算服务器客户端，"
                    f"Stage M M3b）加载失败：{error}"
                ) from error
            self._impl = MpiSession(
                n_ranks=n_ranks,
                rpc_timeout=rpc_timeout,
                server_binary=server_binary,
                env=env,
            )
            return
        if backend == "gpu":
            try:
                from ._gpu.session import GpuSession
            except ImportError as error:
                raise ImportError(
                    "backend='gpu' 需要 abk.session._gpu.session.GpuSession（cupy 驻留轨，"
                    f"ADR-0030 增补 A1）加载失败：{error}"
                ) from error
            self._impl = GpuSession(backend=backend, n_threads=n_threads)
            return
        raise NotImplementedError(
            f"backend={backend!r} 尚未实现：只有 'threads'（in-process）、'mpi'（Stage M M3b）"
            "与 'gpu'（cupy 驻留轨）"
        )

    # ---- 生命周期 -----------------------------------------------------------------
    def setup(
        self,
        lattice: NDArray[np.float64],
        cutoff: float,
        k_cart: NDArray[np.float64],
    ) -> None:
        self._impl.setup(lattice, cutoff, k_cart)

    def clean(self) -> None:
        self._impl.clean()

    def prepare_eigensolve(self, nband: int, expansion_factor: int) -> None:
        self._impl.prepare_eigensolve(nband, expansion_factor)

    def prepare_kb(self, angular_momenta: NDArray[np.int32], natom: int) -> None:
        self._impl.prepare_kb(angular_momenta, natom)

    def prepare_rho(self) -> None:
        self._impl.prepare_rho()

    def prepare_potential(self) -> None:
        self._impl.prepare_potential()

    def prepare_forces(
        self,
        natom: int,
        angular_by_species: Sequence[NDArray[np.int32]],
        radial_sizes: Sequence[int],
        presence: NDArray[np.uint8],
        species_index: NDArray[np.int32],
        cutoff_rho_hartree: float,
    ) -> None:
        self._impl.prepare_forces(
            natom, angular_by_species, radial_sizes, presence, species_index, cutoff_rho_hartree
        )

    # ---- 9 热点核原语（None 哨兵语义见 ThreadsSession/MpiSession 实现）-----------------
    def eigensolve(
        self,
        ik: int,
        nband: int,
        energy_tolerance: float,
        max_iterations: int,
        expansion_factor: int,
        max_subspace: int,
    ) -> tuple[object, NDArray[np.bool_], int]:
        return self._impl.eigensolve(
            ik, nband, energy_tolerance, max_iterations, expansion_factor, max_subspace
        )

    def hpsi(
        self,
        ik: int,
        psi: NDArray[np.complex128] | None = None,
        result: NDArray[np.complex128] | None = None,
    ) -> None:
        self._impl.hpsi(ik, psi, result)

    def rayleigh_ritz(
        self, ik: int, nband: int
    ) -> tuple[object, NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
        return self._impl.rayleigh_ritz(ik, nband)

    def accept_wfc(self, ik: int) -> None:
        self._impl.accept_wfc(ik)

    def rho_from_wfc(
        self,
        ik: int,
        wfc_borrowed: NDArray[np.complex128] | None = None,
        occupation: NDArray[np.float64] | None = None,
    ) -> None:
        self._impl.rho_from_wfc(ik, wfc_borrowed, occupation)

    def potential_grid(self) -> None:
        self._impl.potential_grid()

    def grid_to_g(
        self,
        field_grid: NDArray[np.complex128] | None = None,
        field_g: NDArray[np.complex128] | None = None,
    ) -> None:
        self._impl.grid_to_g(field_grid, field_g)

    def g_to_grid(
        self,
        field_g: NDArray[np.complex128] | None = None,
        field_grid: NDArray[np.complex128] | None = None,
    ) -> None:
        self._impl.g_to_grid(field_g, field_grid)

    def forces(
        self,
        species_index: NDArray[np.int32],
        angular_by_species: Sequence[NDArray[np.int32]],
        presence: NDArray[np.uint8],
        occupations_by_k: Sequence[NDArray[np.float64]],
        kweights: NDArray[np.float64],
        alpha: float,
    ) -> tuple[object, NDArray[np.float64]]:
        return self._impl.forces(
            species_index, angular_by_species, presence, occupations_by_k, kweights, alpha
        )

    # ---- 标量访问器 ---------------------------------------------------------------
    @property
    def backend(self) -> str:
        return self._impl.backend

    @property
    def n_threads(self) -> int:
        return self._impl.n_threads

    @property
    def closed(self) -> bool:
        return self._impl.closed

    @property
    def ngrid_x(self) -> int:
        return self._impl.ngrid_x

    @property
    def ngrid_y(self) -> int:
        return self._impl.ngrid_y

    @property
    def ngrid_z(self) -> int:
        return self._impl.ngrid_z

    @property
    def volume(self) -> float:
        return self._impl.volume

    @property
    def nk(self) -> int:
        return self._impl.nk

    @property
    def nband(self) -> int:
        return self._impl.nband

    @property
    def expansion_factor(self) -> int:
        return self._impl.expansion_factor

    @property
    def kb_rank(self) -> int:
        return self._impl.kb_rank

    @property
    def nplane_local(self) -> int:
        return self._impl.nplane_local

    @property
    def ng_local_density(self) -> int:
        return self._impl.ng_local_density

    @property
    def setup_done(self) -> bool:
        return self._impl.setup_done

    @property
    def eigensolve_ready(self) -> bool:
        return self._impl.eigensolve_ready

    @property
    def kb_ready(self) -> bool:
        return self._impl.kb_ready

    @property
    def rho_ready(self) -> bool:
        return self._impl.rho_ready

    @property
    def potential_ready(self) -> bool:
        return self._impl.potential_ready

    @property
    def forces_ready(self) -> bool:
        return self._impl.forces_ready

    @property
    def forces_natom(self) -> int:
        return self._impl.forces_natom

    @property
    def forces_nspecies(self) -> int:
        return self._impl.forces_nspecies

    @property
    def forces_cutoff_rho_hartree(self) -> float:
        return self._impl.forces_cutoff_rho_hartree

    # ---- 对象访问器（map/comm/partition；MPI 轨部分为 M3b 待实现）-----------------------
    @property
    def comm(self) -> object:
        return self._impl.comm

    @property
    def partition_wave(self) -> object:
        return self._impl.partition_wave

    @property
    def partition_density(self) -> object:
        return self._impl.partition_density

    def map_wave(self, ik: int) -> object:
        return self._impl.map_wave(ik)

    def map_density(self) -> object:
        return self._impl.map_density()

    # ---- 零拷贝驻留视图（threads 轨专属 affordance；MPI 轨以 fetch 快照实现）-----------
    def reciprocal(self) -> NDArray[np.float64]:
        return self._impl.reciprocal()

    def lattice(self) -> NDArray[np.float64]:
        return self._impl.lattice()

    def stick_columns_wave(self) -> NDArray[np.int32]:
        return self._impl.stick_columns_wave()

    def stick_columns_density(self) -> NDArray[np.int32]:
        return self._impl.stick_columns_density()

    def wfc(self, ik: int) -> NDArray[np.complex128]:
        return self._impl.wfc(ik)

    def wfc_back(self, ik: int) -> NDArray[np.complex128]:
        return self._impl.wfc_back(ik)

    def evals(self, ik: int) -> NDArray[np.float64]:
        return self._impl.evals(ik)

    def hpsi_apply(self, ik: int) -> NDArray[np.complex128]:
        return self._impl.hpsi_apply(ik)

    def kinetic(self, ik: int) -> NDArray[np.float64]:
        return self._impl.kinetic(ik)

    def g_shifted(self, ik: int) -> NDArray[np.float64]:
        return self._impl.g_shifted(ik)

    def kb_p(self, ik: int) -> NDArray[np.complex128]:
        return self._impl.kb_p(ik)

    def kb_c(self) -> NDArray[np.float64]:
        return self._impl.kb_c()

    def rho_grid(self) -> NDArray[np.float64]:
        return self._impl.rho_grid()

    def rho_complex(self) -> NDArray[np.complex128]:
        return self._impl.rho_complex()

    def rho_g(self) -> NDArray[np.complex128]:
        return self._impl.rho_g()

    def potential_grid_field(self) -> NDArray[np.complex128]:
        return self._impl.potential_grid_field()

    def vh_g(self) -> NDArray[np.complex128]:
        return self._impl.vh_g()

    def vloc_g(self) -> NDArray[np.complex128]:
        return self._impl.vloc_g()

    def vxc_grid(self) -> NDArray[np.float64]:
        return self._impl.vxc_grid()

    def vxc_complex(self) -> NDArray[np.complex128]:
        return self._impl.vxc_complex()

    def vxc_g(self) -> NDArray[np.complex128]:
        return self._impl.vxc_g()

    def positions(self) -> NDArray[np.float64]:
        return self._impl.positions()

    def charges(self) -> NDArray[np.float64]:
        return self._impl.charges()

    def beta_radial(self, kappa: int) -> NDArray[np.float64]:
        return self._impl.beta_radial(kappa)

    def projector_coupling(self, kappa: int) -> NDArray[np.float64]:
        return self._impl.projector_coupling(kappa)

    def grid_radius(self, kappa: int) -> NDArray[np.float64]:
        return self._impl.grid_radius(kappa)

    def grid_weights(self, kappa: int) -> NDArray[np.float64]:
        return self._impl.grid_weights(kappa)

    def vloc_form_factor(self, kappa: int) -> NDArray[np.complex128]:
        return self._impl.vloc_form_factor(kappa)

    def core_form_factor(self, kappa: int) -> NDArray[np.complex128]:
        return self._impl.core_form_factor(kappa)

    # ---- push 写点（seam：threads = 视图写，MPI = scatterv；见 ADR-0041 D7）------------
    def push_g_shifted(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_g_shifted(ik, values)

    def push_kinetic(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_kinetic(ik, values)

    def push_kb_p(self, ik: int, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._impl.push_kb_p(ik, values)

    def push_kb_c(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_kb_c(values)

    def push_beta_radial(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_beta_radial(kappa, values)

    def push_projector_coupling(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._impl.push_projector_coupling(kappa, values)

    def push_grid_radius(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_grid_radius(kappa, values)

    def push_grid_weights(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_grid_weights(kappa, values)

    def push_vloc_form_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        return self._impl.push_vloc_form_factor(kappa, values)

    def push_core_form_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        return self._impl.push_core_form_factor(kappa, values)

    def push_rho_complex(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._impl.push_rho_complex(values)

    def push_rho_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_rho_grid(values)

    def push_vh_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._impl.push_vh_g(values)

    def push_vloc_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._impl.push_vloc_g(values)

    def push_vxc_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_vxc_grid(values)

    def push_wfc(self, ik: int, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._impl.push_wfc(ik, values)

    def push_evals(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_evals(ik, values)

    def push_positions(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_positions(values)

    def push_charges(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._impl.push_charges(values)
