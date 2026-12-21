"""T4 Session facade 测试夹具的共享常量与 helper（Si 金刚石 Γ-only 体系 + Python oracle）。

本模块是**唯一命名**的共享依赖：``tests/python`` 下多个 sibling 目录都有裸名 ``conftest``
模块，pytest prepend 导入模式把各目录都插进 ``sys.path`` 后 ``conftest`` 会互相碰撞
（``test_mpi_session/conftest.py`` 先占据 ``sys.modules['conftest']``）。故 test_session 的
测试模块一律 ``from si_fixtures import ...``，pytest fixture 本体仍留在 ``conftest.py``。

复用 ``tests/python/test_scf/conftest.py`` 的体系常量/helper（Si 5.43 Å、cutoff 8 Ha）与
``adm.scf`` 的矩阵自由 oracle。夹具里的 numpy 填充公式（kinetic = |G+k|²/2、KB 因子化、
三势）是**测试夹具**，不是生产原语（生产填充归 T5，ADR-0039:136-143）。

布局约定（serial）：波函数球内行经 ``map_wave(ik).g_index_glb`` 直接对齐 numpy C-order 展平网格；
density 实空间用 ``map_density().g_index_grid``、倒空间用 Miller 三元组重算的 C-order 下标
（``density_g_rows``），两者在 C++ 侧是 transpose 关系，故 ``scatter_rows``/``gather_rows`` 统一
承担行↔全网格互转。density 布局是 fullmesh（``ng_local_density == npt``）。
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT / "tests" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests" / "python"))

# 导入顺序即数值契约：numpy 必须先于 adm 载入。adm._core 与 numpy 各自带一份 BLAS，
# 先载谁决定后续归约走哪份库，逐位 golden 基线（test_reference/test_bitwise_golden.py）
# 就是按"numpy 先"录的。此处 numpy 已在文件头导入，勿把 adm 导入上移。
from adm.io import read_upf  # noqa: E402
from adm.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    calc_exc_vxc_lda_pz,
    calc_kb_factorization,
    calc_rho_from_atomic,
    calc_rho_from_core,
    calc_rho_from_wfc,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
    enumerate_planewaves,
    fft_g_to_grid,
    fft_grid_to_g,
    run_scf,
)
from adm.scf.hamiltonian import hpsi_kb_blocks, hpsi_kinetic, hpsi_potential  # noqa: E402
from adm.session._kb_blocks import kb_c_block_layout  # noqa: E402
from adm.scf.ewald import _select_alpha  # noqa: E402  (Ewald 分裂参数与能量侧同一规则)
from adm.session import Session  # noqa: E402
from test_scf.conftest import (  # noqa: E402  (Si 金刚石体系常量)
    PP_PATH,
    SI_CUTOFF_HARTREE,
    SI_LATTICE_ANGSTROM,
    diamond_cell,
    si_input,
)

SI_CELL_BOHR = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
SI_FRACTIONAL = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64)
SI_POSITIONS_BOHR = SI_FRACTIONAL @ SI_CELL_BOHR
SI_SPECIES_INDEX = np.zeros(2, dtype=np.int32)
SI_K_CART = np.zeros((1, 3), dtype=np.float64)
SI_NBAND = 4
SI_EXPANSION = 2
SI_ANGULAR = np.array([0, 1], dtype=np.int32)
SI_CUTOFF_RHO = 4.0 * SI_CUTOFF_HARTREE
SI_OCCUPATION = np.full(SI_NBAND, 2.0)
SI_KWEIGHTS = np.array([1.0], dtype=np.float64)

EIGEN_TOL = 1e-10
PSI_FLOOR = 1e-5


def density_rows(session):
    """density 实空间布局的逐行展平网格下标（serial fullmesh ⇒ 0..npt-1 的置换）。"""
    return np.asarray(session.map_density().g_index_grid)


def density_g_rows(session):
    """density 倒空间布局的逐行 → numpy C-order 展平网格下标。

    C++ 倒空间行序与实空间行序用不同的 FFTW 线性化（transpose 关系），故 G 空间场的
    C-order 桥必须由 Miller 三元组重算：``(mx*ny + my)*nz + mz``。
    """
    triples = np.asarray(session.map_density().g_miller_index).reshape(-1, 3)
    nx, ny, nz = session.ngrid_x, session.ngrid_y, session.ngrid_z
    miller_x, miller_y, miller_z = triples[:, 0] % nx, triples[:, 1] % ny, triples[:, 2] % nz
    return (miller_x * ny + miller_y) * nz + miller_z


def wave_rows(session, ik):
    """第 ik 个 k 的球内逐行展平网格下标。"""
    return np.asarray(session.map_wave(ik).g_index_glb)


def scatter_rows(values, rows, npt):
    """布局行序 → 全网格（未列点置 0）。"""
    full = np.zeros(npt, dtype=np.asarray(values).dtype)
    full[rows] = values
    return full


def gather_rows(values, rows):
    """全网格 → 布局行序（`scatter_rows` 的逆）。"""
    return np.asarray(values)[rows]


def make_session(k_cart=SI_K_CART):
    """新建并 setup 一个 threads 轨 Session（Si 几何，q=0 或给定 k）。"""
    session = Session()
    session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, np.asarray(k_cart, dtype=np.float64))
    return session


def init_gplusk_ekin_kb(session, basis, pseudopotential, k_cart=SI_K_CART):
    """按 map 行序填 kinetic/g_shifted/kb_p + 逐物种耦合块（测试夹具 oracle），返回逐 k kinetic 行。

    25e-3b：全矩阵 push 面已删 ⇒ 耦合经 context 逐物种块写点 ``push_kb_c_block`` 供数
    （单物种体系：单块 = 全矩阵，块长 rank²）。
    """
    reciprocal = np.asarray(basis["reciprocal"], dtype=np.float64)
    rows_per_k = []
    for ik in range(session.nk):
        map_wave = session.map_wave(ik)
        triples = np.asarray(map_wave.g_miller_index).reshape(-1, 3)
        g_cart = triples @ reciprocal + np.asarray(k_cart, dtype=np.float64)[ik]
        kinetic = 0.5 * np.einsum("ij,ij->i", g_cart, g_cart)
        session.push_kinetic(ik, kinetic)
        session.push_g_shifted(ik, g_cart)
        projectors, coupling = calc_kb_factorization(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            SI_POSITIONS_BOHR,
            np.asarray(session.g_shifted(ik)),
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
        )
        # 无公开 push_kb_p（kb_p 由驻留算 P 内核写）⇒ 夹具经 context 内部写句柄供数。
        session._impl._context.kb_p(ik, writeable=True)[:] = projectors
        session._impl._context.push_kb_c_block(0, np.asarray(coupling, dtype=np.float64).reshape(-1))
        rows_per_k.append(kinetic)
    return rows_per_k


def density_from_wfc(session, ik, occupation=SI_OCCUPATION):
    """按 Python oracle 由当前 wfc front 算全网格价密度（C-order，Bohr^-3）。"""
    coefficients = np.asarray(session.wfc(ik)).copy()
    npt = session.ngrid_x * session.ngrid_y * session.ngrid_z
    grid_wfc = np.zeros((coefficients.shape[0], npt), dtype=np.complex128)
    grid_wfc[:, wave_rows(session, ik)] = coefficients
    grid_shape = (session.ngrid_x, session.ngrid_y, session.ngrid_z)
    return calc_rho_from_wfc(grid_wfc, np.asarray(occupation), float(session.volume), grid_shape)


def potential_staging(session, basis, rho_full, pseudopotential, core_full=None):
    """由全网格价密度填三势 staging 并调用 assembly；返回 C-order 参考量。

    ``core_full`` 给定时只叠加进 XC 输入密度（NLCC 芯密度），不进 Hartree 与返回的价密度。
    """
    grid_shape = basis["grid_shape"]
    g_rows = density_g_rows(session)
    real_rows = density_rows(session)
    rho_g_full = fft_grid_to_g(np.asarray(rho_full), grid_shape)
    vh_full = calc_vhartree(rho_g_full, np.asarray(basis["g2"], dtype=np.float64))
    structure_factor = calc_structure_factor(np.asarray(basis["g_cart"]), SI_POSITIONS_BOHR)
    vloc_full = calc_vloc(
        np.asarray(basis["g_cart"]),
        structure_factor,
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
        pseudopotential["local"],
        float(session.volume),
        float(pseudopotential["header"]["z_valence"]),
    )
    rho_for_vxc = np.asarray(rho_full) if core_full is None else np.asarray(rho_full) + core_full
    _exc_full, vxc_full = calc_exc_vxc_lda_pz(np.asarray(rho_for_vxc))
    session.push_vh_g(gather_rows(vh_full, g_rows))
    session.push_vloc_g(gather_rows(vloc_full, g_rows))
    session.push_vxc_grid(gather_rows(vxc_full, real_rows))
    session.potential_grid()
    potential_g = vh_full + fft_grid_to_g(np.asarray(vxc_full), grid_shape) + vloc_full
    return {
        "real_rows": real_rows,
        "g_rows": g_rows,
        "structure_factor": structure_factor,
        "rho_g": rho_g_full,
        "vh_g": vh_full,
        "vloc_g": vloc_full,
        "vxc_full": np.asarray(vxc_full),
        "potential_g": potential_g,
    }


def potential_g_from_field(session, basis):
    """驻留实空间势 → C-order 全网格 V(G)（numpy fftn/npt，与 C++ 归一化同口径）。"""
    field = scatter_rows(np.asarray(session.potential_grid_field()), density_rows(session), basis["npt"])
    return fft_grid_to_g(field, basis["grid_shape"])


def fill_forces_staging(session, basis, pseudopotential):
    """按 UPF 表填 D-staging（positions/charges/单原子形状因子）。

    单物种 Si 体系：``species_index=0``、``presence`` 由 UPF 是否带 ``PP_NLCC`` 决定。
    返回 C-order 参考量（forces oracle 用），形状因子以 ``density_g_rows`` 行序写入驻留缓冲。
    D 组径向四槽（β/D_ij/径向网格）在 threads 轨零读写（25d-3b）：不再直写（径向表走 pwproj
    F 组，由 ``init_pwproj_tables`` 备料）。
    """
    mesh = pseudopotential["mesh"]
    z_valence = float(pseudopotential["header"]["z_valence"])
    has_nlcc = pseudopotential["nlcc"] is not None
    g_rows = density_g_rows(session)
    unit_structure_factor = np.ones(basis["npt"], dtype=np.complex128)
    session.push_positions(np.asarray(SI_POSITIONS_BOHR, dtype=np.float64))
    session.push_charges(np.full(SI_POSITIONS_BOHR.shape[0], z_valence, dtype=np.float64))
    betas = pseudopotential["nonlocal"]["beta"]
    vloc_form_factor = calc_vloc(
        np.asarray(basis["g_cart"]),
        unit_structure_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["local"],
        float(session.volume),
        z_valence,
    )
    session.push_vloc_form_factor(0, gather_rows(vloc_form_factor, g_rows))
    core_form_factor = None
    if has_nlcc:
        core_form_factor = calc_rho_from_core(
            np.sqrt(np.asarray(basis["g2"], dtype=np.float64)),
            unit_structure_factor,
            mesh["r"],
            mesh["rab"],
            np.asarray(pseudopotential["nlcc"], dtype=np.float64),
            float(session.volume),
        )
        session.push_core_form_factor(0, gather_rows(core_form_factor, g_rows))
    return {
        "presence": np.array([1 if has_nlcc else 0], dtype=np.uint8),
        "charges": np.full(SI_POSITIONS_BOHR.shape[0], z_valence),
        "vloc_form_factor": vloc_form_factor,
        "core_form_factor": core_form_factor,
        "betas": betas,
    }


def write_initial_guess(session, ik, nband=SI_NBAND):
    """首代初猜（镜像 Python `_calc_initial_guess`）：最低 kinetic 的 nband 个本地行取单位矢。"""
    front = np.zeros_like(np.asarray(session.wfc(ik)))
    kinetic = np.asarray(session.kinetic(ik))
    picks = np.argsort(kinetic, kind="stable")[:nband]
    front[np.arange(picks.size), picks] = 1.0 + 0.0j
    session.push_wfc(ik, front)


def hpsi_reference(session, basis, ik, coefficients, potential_g):
    """Python hpsi oracle（球内行序 = C++ 本地行序，故 basis 用 map 的行下标）。

    25e-3b：全矩阵观测已删 ⇒ KB 项消费公开逐物种块（``kb_c_block`` + ``kb_c_block_offsets``，
    经 ``hpsi_kb_blocks`` 分块施加）；其余两项与 ``hpsi`` 同一实现（kinetic + potential）。
    """
    map_wave = session.map_wave(ik)
    local_basis = {
        "kinetic": np.asarray(session.kinetic(ik)).copy(),
        "sphere_index": np.asarray(map_wave.g_index_glb),
    }
    blocks, offsets = kb_c_block_layout(session)
    result = np.asarray(
        hpsi_kinetic(np.asarray(coefficients), local_basis["kinetic"]), dtype=np.complex128
    )
    result += hpsi_potential(
        np.asarray(coefficients), np.asarray(potential_g), local_basis["sphere_index"],
        basis["grid_shape"],
    )
    result += hpsi_kb_blocks(
        np.asarray(coefficients),
        np.asarray(session.kb_p(ik)),
        blocks,
        offsets,
        float(session.volume),
    )
    return result


def ewald_alpha(charges, cutoff_rho=SI_CUTOFF_RHO):
    """Ewald 分裂参数（与能量侧 `_select_alpha` 同一规则，forces 参考用）。"""
    return _select_alpha(float(np.sum(charges)), np.sqrt(2.0 * cutoff_rho))
