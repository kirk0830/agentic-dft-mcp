"""wave-7/18f 发布门（三）：自旋 / GGA 解析应力经 MCP 的 **六格 × 三轨** 矩阵。

**矩阵**（每格都是立方胞、Γ-only、``use_nlcc=False``——解析应力两侧必须同一物理口径）：

=========  ================================  ========  =====  ============================
格（id）   赝势                              xc        nspin  备注
=========  ================================  ========  =====  ============================
a          C.LDA.UPF + Si.pz-n-nc.UPF         lda_pz    1      多物种（C + Si 闪锌矿）
b          Si.pz-n-nc.UPF                     lda_pz    2      Mermin 展宽 0.02 Ha
c          Si_ONCV_PBE-1.0.upf                pbe       1      GGA 单通道
d          Si_ONCV_PBE-1.0.upf                pbe       2      GGA 自旋
e          C_ONCV_PBE-1.0.upf + Si_ONCV_PBE    pbe       2      多物种 × GGA × 自旋（3C-SiC）
f          C_ONCV_PBE-1.0.upf + Si_ONCV_PBE    pbe       1      多物种 × GGA × 单通道（3C-SiC）
=========  ================================  ========  =====  ============================

e 格现用**真实** C + Si 闪锌矿（3C-SiC，PBE 平衡晶格 ``a=4.36 Å``，ΣZ=8 偶 ⇒ 闭壳层 ζ=0）：
两份同族 ONCV PBE 赝势（Schlipf-Gygi 库，``tests/data`` 新增 ``C_ONCV_PBE-1.0.upf``），
逐物种 ④⑤⑦ 与 GGA/自旋项是直积，两物种总装必须逐位不变（本格即该不变量的 MCP 侧证据）。

〔考古注（wave-10/21d 之前）〕``tests/data`` 曾只有一份 PBE 赝势（``Si_ONCV_PBE-1.0.upf``），
故 e 格当时把金刚石位拆成 ``["Si", "X"]`` 两个物种、两份赝势都指向同一 UPF——参考腿（Session
状态级两物种表示）可跑，但 FD 腿（``run``，config 级带 species 校验）因 ``Symbol 'X'`` ≠
赝势元素 ``'Si'`` 不可构造而 skip。21d 补齐真 C PBE UPF 后该格升级为真实多物种 GGA 自旋检验，
断言逻辑（同一收敛态对 18e 参考）不变〔判据形态在 wave-12/23k-b 改为 house norm，见常量注释〕。

**每格每轨断言什么**

1. ``run_to_convergence``（skill tool，``use_nlcc=False``）收敛；
2. ``allocate_stress(alpha)`` → ``calc_stress(stress_state=…)`` 回的 ``stress`` 与 **18e Python 参考**
   （``adm.scf.stress_analytic.calc_stress_analytic``）的六个独立分量（Voigt ``xx,yy,zz,yz,xz,xy``）
   在 ``SAME_STATE_FLOOR + SAME_STATE_RTOL[backend]·max|σ|`` 内一致（house norm；见常量注释）；
3. 矩阵对称（工具契约）且非零（对照有区分度）。

**参考态为什么必须来自同一收敛态**：``adm/session/_stress.py`` 头部钉死生产入口读**驻留密度行序**的
G（全 FFT 网格），而 :func:`adm.scf.stress_analytic.stress_state_from_reference` 的缺省按截断**重枚举**
动能球——本构型是 283 vs 9261 行，两者差 ``1e-4`` 量级（``tests/python/test_session/test_stress_binding.py``
成文记录）。本门要钉的是**核的数值实现**，故参考态由 MCP 收敛态自己的取数面组装：同一
``rho``/``v_xc``/波函数/占据、同一 ``pws["g_cart"]`` 全网格行、同一 ``ewald`` 字典（同一 α）。

GGA/自旋的 XC 对角项用 ``volume/npt·Σ_s v_xc^s ρ_s``——与 C++ 核 ``calc_stress_xc_spin`` 的均匀网格
测度**同一口径**；``energy_terms["rho_vxc"]`` 走 SCF 自己的求积，与本测度只差 ``1e-10`` 相对量级，
用它钉不出机器的逐位一致性。

**case a 为何也带展宽**：C + Si 闭壳层在本截断下 Δρ 在 ``3e-2`` 振荡，``pulay``/``linear`` 各档均不
收敛（18a 的同一构型也如此）；``smearing_sigma=0.02``（Mermin）60 代收敛。展宽只改占据（应力对
占据线性），不改变被测的七项装配。

FD 腿（``validate_stress_fd`` tool，``@pytest.mark.slow``）：**六格**（a/b/c/d/e/f）解析 vs 全 SCF 应变中心差分
对角三格 ``≤ 1e-3`` Hartree/Bohr³（ADR-0042 D7：硬截断 G 球重枚举的壳层跳变，**不放宽**）。

**FD 腿为何与参考腿用不同构型/关键字**（``FD_OVERRIDES``）：参考腿查的是 MCP 取数面/装配与 Python
参考的逐位一致性，构型必须钉死；FD 腿查的是**解析核对全 SCF 应变中心差分**，不经过 MCP 取数面，故
同一物理通道可以换用**收敛稳健**的构型——否则应变下 SCF 不收敛会把 FD 导数变成噪声（容差不变，
不是放宽，而是让前提成立）：

- **a 格**：5.43 Å 拉伸 C+Si 闪锌矿是硬 SCF 构型：去展宽 Δρ 大幅振荡不收敛，保留 Mermin
  ``σ=0.02`` 后仍有多路应变 SCF 撞迭代上限（实测 300 代不够）。故 FD 腿改用 18a 已验收的
  **压缩** C+Si 闪锌矿（``a=3.567 Å``，同一 C+Si / LDA / nspin=1 通道），仍带 ``σ=0.02`` 并把
  ``max_iter`` 提到 600 留余量；实测偏差 ``9.0e-5``。
- **b 格**：Si₂ 金刚石是偶数电子闭壳层 Γ-only 绝缘体（``ζ=0``），展宽在物理上没有必要；去展宽后
  FD 闭合到 ``1.2e-10``。自旋 + 展宽组合的 FD 边界问题另立调查卡 ``BL-stress-spin-smear-fd``
  （H+Si 自旋 + 展宽在 18e 已过 ``4.4e-6``，不是通用 bug），本格不依赖该组合。
  **σ 须 ≪ 带隙，否则 FD 腿振荡**：``ζ≈0`` 绝缘体在 ``σ ≳ gap/10`` 时占据被推到带簇上，应变腿
  混相不收敛（实测 Si₂ 金刚石 ``σ=0.02`` Ha 腿停在 drho~3e-3）；harness 的逐腿收敛门
  （wave-10/21a-fix）会把这类分量标 ``leg_not_converged`` 并排除出 worst，不当物理偏差报告。
- **e 格**：已启用（wave-10/21d）。构型是真实 3C-SiC 闪锌矿 PBE，``a=4.36 Å``（PBE 平衡晶格），
  ``σ=0``（8 价电子闭壳层 ζ=0 绝缘体，PBE 带隙 ~0.1 Ha；展宽在物理上无必要，且按 21a 教训
  ``σ`` 须 ≪ 带隙）、``cutoff=20`` Ha、``max_iter=400``。实测（本机 CPU 参考腿）参考 SCF 收敛、
  对角三分量 FD 腿全部收敛（逐腿 35–44 代，``drho ≤ 1e-10``），``max|analytic-fd| = 9.6e-5``
  Hartree/Bohr³（``FD_TOL=1e-3`` 不变）。故 FD 腿直接沿用 ``CASES`` 构型，无需 ``FD_OVERRIDES``。
  〔考古注〕21d 之前 ``tests/data`` 只有一份 PBE 赝势，config 级「两物种 × PBE」不可构造——
  ``Symbol 'X'`` 与赝势元素 ``'Si'`` 不符会被 ``run`` 的 species 校验拒绝，e 格 FD 腿曾整格 skip。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.io import read_upf  # noqa: E402
from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp._values import resolve_array  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.planewave import enumerate_planewaves, fft_grid_to_g  # noqa: E402
from adm.scf.stress_analytic import (  # noqa: E402
    calc_stress_analytic,
    ewald_reference,
    voigt,
)
from adm.scf.stress_multispecies import flat_species_tables, species_tables_list  # noqa: E402
from adm.session._layout import density_rows, mesh_point_count, scatter_rows  # noqa: E402
from adm.validation import NSPIN2_PBE_TOL_DRHO_FLOOR, validate_stress_fd  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    Bridge,
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
    wire,
)


pytestmark = pytest.mark.usefixtures("enable_all_groups")

DATA_DIR = REPO_ROOT / "tests" / "data"
C_LDA = DATA_DIR / "C.LDA.UPF"
SI_LDA = DATA_DIR / "Si.pz-n-nc.UPF"
SI_PBE = DATA_DIR / "Si_ONCV_PBE-1.0.upf"
#: 异元素 PBE UPF（wave-10/21d 采集；Schlipf-Gygi 库，与 ``SI_PBE`` 同族 ONCV PBE）。
C_PBE = DATA_DIR / "C_ONCV_PBE-1.0.upf"

#: 解析 vs 参考的判据：``SAME_STATE_FLOOR + SAME_STATE_RTOL[backend]·max|matrix|``（house norm，
#: C++ 侧 ``stress_total_test.cpp:870-873`` / ``stress_nonlocal_test.cpp:887-891`` 的 ``TOL·scale`` 同一形态）。
#:
#: 为什么不再用绝对 1e-12（ADR-0050 A1.1①）：应力张量是**对消主导**量——对角分量由 O(10) 的能量项
#: 相减得到，本门实测 |σ| 只有 ``8.3e-4``（e 格近平衡 3C-SiC）到 ``1.7e-3``（b 格），而对角项的组装
#: 中间量是 O(1) 的 ``ρ·v_xc`` 体积分；绝对界定了 ``1e-12`` 就等于要求相对 ``1e-9``，低于跨机
#: （另一份 libxc / 另一套 BLAS 派发）的求和序残差——CI 实测 e/threads ``2.647e-12`` 红。
#:
#: 为什么按后端分档（ADR-0050 A1.1②「serial 严格 / MPI 放松」）：threads/gpu 的归约序在单进程内
#: 确定（GPU 只是另一处核），mpi 后端的结果要过 server 子进程的 allreduce（``n_ranks=1`` 时归约树
#: 退化，仍多一层进程边界与序列化）⇒ 同一判据一刀切只能取最松或最紧。
#:
#: 定档（本机 abk-gpu + adm-deps libxc 5.2.3，5 格 × 3 后端实测；见 CHANGELOG wave-12/23k-b）：
#: 本机最坏 ``max|mcp-reference| = 6.5e-13``（e/mpi，相对 ``max|matrix|`` = ``7.8e-10``）；
#: CI 最坏 ``2.647e-12``（e/threads，相对 ``3.2e-9``）。取 ``threads/gpu = 1e-7`` ⇒ 对 CI 最坏
#: 有 **32×** 裕度；``mpi = 5e-7``（= threads 档 × 5；本机 mpi/threads 最坏比实测 1.4×，留 3.5×
#: 覆盖 CI  runner 的跨机归约差异）⇒ 对 CI 最坏有 158× 裕度。真实实现差异（漏项/错系数）是
#: ``1e-3`` Hartree/Bohr³ 档（``FD_TOL``），故 1e-7 相对量级不会掩盖任何公式错。
SAME_STATE_FLOOR = 1e-12
SAME_STATE_RTOL = {"threads": 1e-7, "gpu": 1e-7, "mpi": 5e-7}
#: 解析 vs 全 SCF FD 的容差（ADR-0042 D7；与 16c-5 应力门、FD harness 同一数字）。
FD_TOL = 1e-3
#: 解析-解析（生产 ``calc_stress`` vs harness 解析腿）判据 = ``ALIGNED_TOL + ALIGNED_RTOL·scale``
#: （house norm，与 21b MCP 门同口径；harness 自旋/GGA 腿 G 球对齐驻留密度行后到 1e-8 级）。
ALIGNED_TOL = 1e-8
ALIGNED_RTOL = 1e-7

LATTICE_ANGSTROM = 5.43
CUTOFF_HARTREE = 20.0
#: 自旋 LDA 的 Mermin 展宽（Ha；见模块 docstring）。
SPIN_SIGMA = 0.02

TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11}
GGA_SCF = {"max_iter": 400, "tol_drho": 1e-10, "tol_energy": 1e-10}
#: nspin2×pbe 的 FD 腿口径（ADR-0082 D13/D9 登记地板）：libxc 7.2.1 的 ``GGA_C_PBE`` 在 ζ=0 给
#: 上下通道差 ≤1 ulp ⇒ ``use_symmetry=False``（harness 强制）的磁化通道残差地板 ~2.5e-9，
#: ``tol_drho=1e-10`` 下磁化通道残差在放松头几步就会超过 ``10× 首步`` 被发散早停（首步 ~6e-9 →
#: 6e-7）。取产品登记的默认地板 ``adm.validation.NSPIN2_PBE_TOL_DRHO_FLOOR=1e-8``（与
#: ``validate_stress_fd`` 的默认逐字同源，不新造数字）。实测该组合下腿 33–41 代收敛、
#: ``max|解析−fd| = 2.60e-8``（≪ ``FD_TOL=1e-3``）。**只用于 FD 腿**（参考腿走对称路径仍 1e-10）。
GGA_SPIN_SCF = {**GGA_SCF, "tol_drho": NSPIN2_PBE_TOL_DRHO_FLOOR}

BACKENDS = ("threads", "gpu", "mpi")
#: 逐 backend 的 ``init_session`` 入参（mpi 轨由 server 自己拉起计算子进程，client 零 MPI）。
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}


def _diamond(symbols, pp_path, xc, nspin=1, lattice_angstrom=LATTICE_ANGSTROM):
    """金刚石位原始输入（Å 契约）：B 位分数坐标 (¼,¼,¼)，kmesh 全 1。

    ``lattice_angstrom`` 供 FD 腿的压缩构型覆盖（见模块 docstring「FD 腿为何与参考腿不同构型」），
    参考腿用缺省 5.43 Å。
    """
    half = lattice_angstrom / 2.0
    raw = {
        "cell": [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        "atoms": {
            "symbols": list(symbols),
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": CUTOFF_HARTREE,
        "xc": xc,
        "pp_path": pp_path,
    }
    if nspin == 2:
        raw["nspin"] = 2
        raw["initial_magnetization"] = [0.0, 0.0]
    return raw


def _smearing(options):
    return {**options, "smearing_sigma": SPIN_SIGMA, "smearing_method": "fermi-dirac"}


#: 六格矩阵：``id -> (原始输入, run_to_convergence 的关键字)``。
CASES = {
    "a_multispecies_lda_nspin1": (
        _diamond(["C", "Si"], [str(C_LDA), str(SI_LDA)], "lda_pz"),
        _smearing(TIGHT_SCF),
    ),
    "b_si_lda_nspin2": (_diamond(["Si", "Si"], str(SI_LDA), "lda_pz", 2), _smearing(TIGHT_SCF)),
    "c_si_pbe_nspin1": (_diamond(["Si", "Si"], str(SI_PBE), "pbe"), GGA_SCF),
    "d_si_pbe_nspin2": (_diamond(["Si", "Si"], str(SI_PBE), "pbe", 2), GGA_SCF),
    "e_multispecies_pbe_nspin2": (
        # 真实 3C-SiC 闪锌矿 PBE 构型（a=4.36 Å = PBE 平衡晶格）；σ=0（ζ=0 闭壳层绝缘体），
        # 同一构型同时供参考腿与 FD 腿（实测两腿均收敛，见模块 docstring 的 e 格条）。
        _diamond(["C", "Si"], [str(C_PBE), str(SI_PBE)], "pbe", 2, lattice_angstrom=4.36),
        GGA_SCF,
    ),
    "f_multispecies_pbe_nspin1": (
        # e 格的 nspin=1（单通道 GGA）版：同一 3C-SiC PBE 构型（a=4.36 Å，ΣZ=8 偶闭壳层 σ=0）；
        # 钉多物种 GGA nspin=1 的 ①⑤ 走单通道路径 + ③ 走 GGA 通量，参考腿与 FD 腿同此构型。
        _diamond(["C", "Si"], [str(C_PBE), str(SI_PBE)], "pbe", 1, lattice_angstrom=4.36),
        GGA_SCF,
    ),
}

#: FD 腿 a 格的压缩闪锌矿晶格（Å；18a 已验收构型，见模块 docstring）。
COMPRESSED_LATTICE_ANGSTROM = 3.567

#: FD 腿逐格构型/关键字覆盖（缺省沿用 ``CASES``）。理由见模块 docstring
#: 「FD 腿为何与参考腿用不同构型/关键字」——容差 ``FD_TOL`` 不变。
FD_OVERRIDES = {
    "a_multispecies_lda_nspin1": (
        _diamond(
            ["C", "Si"],
            [str(C_LDA), str(SI_LDA)],
            "lda_pz",
            lattice_angstrom=COMPRESSED_LATTICE_ANGSTROM,
        ),
        # C+Si 闪锌矿 Γ-only 电荷振荡：无展宽不收敛（实验），故保留 Mermin 展宽；
        # 同通道 5.43 Å 构型下应变腿 SCF 会撞 300 代上限，这里统一给 600 留余量
        # （压缩构型实测 58 代内收敛，容差不变）。
        {**_smearing(TIGHT_SCF), "max_iter": 600},
    ),
    "b_si_lda_nspin2": (
        # Si₂ 金刚石是绝缘体（ζ=0），无需展宽；无展宽的 FD 闭合到 1.2e-10。
        # 自旋+smearing 组合的 FD 边界问题另立调查卡 BL-stress-spin-smear-fd
        # （H+Si 自旋+展宽在 18e 已过 4.4e-6，不是通用 bug），本格不背这个包袱。
        CASES["b_si_lda_nspin2"][0],
        dict(TIGHT_SCF),
    ),
    # d/e 两格是 nspin2×pbe：FD 腿强制 use_symmetry=False ⇒ 磁化通道在 D13 登记的噪声地板上
    # （见 ``GGA_SPIN_SCF`` 注释）；构型不变、容差 FD_TOL 不变。
    "d_si_pbe_nspin2": (CASES["d_si_pbe_nspin2"][0], dict(GGA_SPIN_SCF)),
    "e_multispecies_pbe_nspin2": (CASES["e_multispecies_pbe_nspin2"][0], dict(GGA_SPIN_SCF)),
}

#: FD 腿无法构造的格（跳过并说明；参考腿保留该格）。wave-10/21d 补齐真 C PBE UPF 后暂空：
#: 六格全部可构造（机制保留，供将来新增不可构造构型）。
FD_MISSING = {}


def _fd_case(case):
    """FD 腿的 ``(原始输入, 关键字)``：``FD_OVERRIDES`` 优先，否则沿用参考腿的 ``CASES``。"""
    return FD_OVERRIDES.get(case, CASES[case])


@pytest.fixture(autouse=True)
def _release_sessions():
    """每格收尾：关会话 + 清备料/会话槽表（句柄跨用例失效，防串味）。"""
    yield
    close_all_sessions()


def _skip_reason(backend):
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


def _charges(bags, species_index):
    return np.array(
        [float(bags[index]["header"]["z_valence"]) for index in species_index], dtype=np.float64
    )


def _angular(bags):
    return [[int(beta["angular_momentum"]) for beta in bag["nonlocal"]["beta"]] for bag in bags]


def _field(handles, session_id, key):
    """``stress_state`` 的单个句柄 → 数组（``None`` 原样）。"""
    return resolve_array(handles.get(key), session_id)


def _per_k(handles, session_id, key):
    """``stress_state`` 的逐通道逐 k 句柄 → ``[ispin][ik]`` 的数组嵌套。"""
    return [
        [np.asarray(resolve_array(item, session_id), dtype=np.float64) for item in channel]
        for channel in handles[key]
    ]


def _reference_state(session, session_id, config, stress_state, energy_terms, kweights,
                     occupation, ewald):
    """从 MCP 收敛态自己的取数面组装 18e 参考 state（同一 G 行 / 同一 ewald，见模块 docstring）。"""
    cell = np.asarray(config["cell"], dtype=np.float64)
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    species_index = np.asarray(config["species_index"], dtype=np.int32)
    cutoff = float(config["cutoff_hartree"])
    bags = [read_upf(str(path)) for path in config["pp_paths"]]
    pws = enumerate_planewaves(cell, cutoff)
    state = {
        "cell": cell,
        "positions": positions,
        "charges": _charges(bags, species_index),
        "cutoff": cutoff,
        "volume": float(abs(np.linalg.det(cell))),
        "g_cart": np.asarray(pws["g_cart"], dtype=np.float64),
        "grid_g_cart": np.asarray(pws["g_cart"], dtype=np.float64),
        "grid_shape": tuple(int(value) for value in pws["grid_shape"]),
        "xc": str(config["xc"]),
        "xc_energy": float(energy_terms["xc"]),
        "ewald": ewald,
    }
    nk = len(kweights)
    if stress_state is None:
        # LDA nspin=1：驻留 ρ 散回 C-order 全网格 + 显式占据（``calc_occupation`` 备料句柄）
        impl = getattr(session, "_impl", session)
        rho_grid = scatter_rows(
            np.asarray(session.rho_grid(), dtype=np.float64),
            density_rows(impl),
            mesh_point_count(impl),
        )
        occupations = np.asarray(resolve_array(occupation, session_id), dtype=np.float64)
        state["rho_grid"] = rho_grid
        state["rho_g"] = fft_grid_to_g(rho_grid, pws["grid_shape"])
        state["k_states"] = [
            {
                "coefficients": np.asarray(session.wfc(ik), dtype=np.complex128),
                "occupation": occupations.reshape(-1) if nk == 1 else occupations[ik],
                "g_shifted": np.asarray(session.g_shifted(ik), dtype=np.float64),
                "k_weight": float(kweights[ik]),
            }
            for ik in range(nk)
        ]
    else:
        nspin = int(stress_state["nspin"])
        rho = _field(stress_state, session_id, "rho_spin_grid")
        rho_spin = (
            np.asarray(rho, dtype=np.float64)
            if rho is not None
            else np.asarray(_field(stress_state, session_id, "rho_grid"), np.float64)[:, None]
        )
        potential = np.asarray(_field(stress_state, session_id, "vxc_spin"), dtype=np.float64)
        potential = potential.reshape(-1, rho_spin.shape[-1])
        total = rho_spin.sum(axis=-1)
        wfc = [
            [np.asarray(resolve_array(item, session_id), dtype=np.complex128) for item in channel]
            for channel in stress_state["wfc"]
        ]
        occupations = _per_k(stress_state, session_id, "occupations")
        state["rho_grid"] = total
        state["rho_g"] = fft_grid_to_g(total, pws["grid_shape"])
        state["rho_spin_grid"] = rho_spin
        # 与 C++ ``calc_stress_xc_spin`` 同一均匀网格测度（见模块 docstring）。
        state["rho_vxc_integral"] = float(
            state["volume"] / total.size * np.sum(potential * rho_spin)
        )
        state["k_states"] = [
            {
                "coefficients": np.concatenate([channel[ik] for channel in wfc]),
                "occupation": np.concatenate([channel[ik] for channel in occupations]),
                "g_shifted": np.asarray(session.g_shifted(ik), dtype=np.float64),
                "k_weight": float(kweights[ik]),
            }
            for ik in range(nk)
        ]
        assert len(wfc) == nspin, f"取数面通道数 {len(wfc)} != nspin {nspin}"
    if len(bags) == 1:
        state.update(flat_species_tables(bags[0], use_nlcc=False))
    else:
        state["species"] = species_tables_list(bags, use_nlcc=False)
        state["species_index"] = species_index
    return state


async def _measure(case, backend):
    """跑一格一轨：SCF → allocate → calc_stress → 参考态 → 返回两方 Voigt 与诊断。"""
    raw, options = CASES[case]
    config = prepare_input(raw)
    cell = np.asarray(config["cell"], dtype=np.float64)
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    species_index = np.asarray(config["species_index"], dtype=np.int32)
    cutoff = float(config["cutoff_hartree"])
    cutoff_rho = 4.0 * cutoff
    bags = [read_upf(str(path)) for path in config["pp_paths"]]
    charges = _charges(bags, species_index)
    volume = float(abs(np.linalg.det(cell)))
    # α 与能量侧同一规则、同一值（核的契约：staging 与 Ewald 参考表同一 α）。
    alpha = float(ewald_reference(cell, positions, charges, cutoff_rho, volume)["alpha"])
    ewald = ewald_reference(cell, positions, charges, cutoff_rho, volume, alpha=alpha)

    async with Client(build_server()) as client:
        bridge = Bridge(client)
        opened = await bridge.call("init_session", backend=backend, **SESSION_ARGS[backend])
        assert "error" not in opened, opened.get("error")
        session_id = str(opened["context"]["session_id"])
        try:
            scf = await bridge.call(
                "run_to_convergence",
                session_id=session_id,
                config=wire(raw),
                use_nlcc=False,
                **options,
            )
            assert "error" not in scf, scf.get("error")
            data = scf["data"]
            assert data["converged"] is True, (
                f"{case}/{backend}: SCF 未收敛（{data['n_iterations']} 代，"
                f"Δρ={data['drho_history'][-1]:.3e}）——矩阵门的前提不成立"
            )
            await bridge.call("allocate_stress", session_id=session_id, alpha=alpha)
            artifacts = [
                (await bridge.call("read_upf", path=str(path)))["handles"]["artifact"]
                for path in config["pp_paths"]
            ]
            kmesh = await bridge.call(
                "make_mp_kmesh", cell=cell.tolist(), divisions=[int(v) for v in config["kmesh"]]
            )
            kweights = [float(value) for value in kmesh["data"]["weights"]]
            arguments = {
                "session_id": session_id,
                "kweights": kweights,
                "energies": data["energy_terms"],
                "angular_by_species": _angular(bags),
                "pseudopotential": artifacts[0] if len(artifacts) == 1 else artifacts,
                "positions": positions.tolist(),
                "charges": charges.tolist(),
                "cutoff_rho_hartree": cutoff_rho,
                "use_nlcc": False,
                "stress_state": data["stress_state"],
            }
            if len(artifacts) > 1:
                arguments["species_index"] = species_index.tolist()
            occupation = None
            if data["stress_state"] is None:  # LDA nspin=1：取数面没有占据，须显式给
                evals = await bridge.call(
                    "inspect_field", session_id=session_id, field="evals", kpoint=0
                )
                occupied = await bridge.call(
                    "calc_occupation",
                    session_id=session_id,
                    kweights=kweights,
                    n_electrons=float(data["n_electrons"]),
                    sigma=float(options.get("smearing_sigma", 0.0)),
                    evals_by_k=[list(evals["data"])],
                    method=str(options.get("smearing_method", "fermi-dirac")),
                )
                occupation = occupied["handles"]["occupation"]
                arguments["occupations"] = occupation
            stress = await bridge.call("calc_stress", **arguments)
            assert "error" not in stress, stress.get("error")
            state = _reference_state(
                default_registry().get(session_id),
                session_id,
                config,
                data["stress_state"],
                data["energy_terms"],
                kweights,
                occupation,
                ewald,
            )
            # 参考装配的数组是会话槽的**视图**：必须在会话关闭前跑完纯 numpy 的 18e 参考。
            reference = voigt(calc_stress_analytic(state).total)
        finally:
            await bridge.call("close", session_id=session_id)
    matrix = np.asarray(stress["data"]["stress"], dtype=np.float64)
    return {
        "case": case,
        "backend": backend,
        "matrix": matrix,
        "mine": voigt(matrix),
        "reference": reference,
        "nspin": int(config.get("nspin", 1)),
        "xc": str(config["xc"]),
        "diagnostics": stress.get("diagnostics", {}),
    }


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_calc_stress_matches_python_reference_on_shared_converged_state(case, backend):
    """六格 × 三轨：``calc_stress`` 的六个独立分量对 18e Python 参考在 ``TOL·max|σ|`` 内。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = asyncio.run(_measure(case, backend))
    deviation = float(np.max(np.abs(measured["mine"] - measured["reference"])))
    matrix = measured["matrix"]
    scale = float(np.max(np.abs(matrix)))
    tolerance = SAME_STATE_FLOOR + SAME_STATE_RTOL[backend] * scale
    print(
        f"[{case}/{backend}] max|mcp-reference| = {deviation:.3e} "
        f"(max|matrix| = {scale:.3e}, tolerance = {tolerance:.3e}) "
        f"voigt={np.array2string(measured['mine'], precision=8)}"
    )
    assert deviation <= tolerance, (
        f"{case}/{backend}: max|mcp-reference| = {deviation:.3e} > "
        f"{SAME_STATE_FLOOR:.0e} + {SAME_STATE_RTOL[backend]:.0e}·max|matrix| = {tolerance:.3e}"
        f"（先查 G 行来源与 ewald 字典是否与 staging 同源，再谈应力公式）"
    )
    # 工具契约：矩阵对称（半格口径）、非零（对照有区分度）、自诊断与构型一致。
    assert np.array_equal(matrix, matrix.T), "应力张量必须对称"
    assert scale > 1e-4, "恒为零矩阵 ⇒ 本对照没有区分度"
    diagnostics = measured["diagnostics"]
    assert int(diagnostics.get("nspin", measured["nspin"])) == measured["nspin"]
    assert str(diagnostics.get("xc", measured["xc"])) == measured["xc"]


@pytest.mark.slow
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("case", ["b_si_lda_nspin2", "c_si_pbe_nspin1", "d_si_pbe_nspin2"])
def test_harness_analytic_matches_calc_stress_on_resident_g_rows(case):
    """wave-26/G1：自旋/GGA 解析-解析 ≤1e-8（harness 解析腿 G 球对齐驻留密度行，同 21b）。

    覆盖 ``nspin=2×lda_pz`` 与 ``nspin∈{1,2}×pbe`` 三格；``components=(0,)`` 只让 FD 腿做一格
    （解析应力的完整 ``(3, 3)`` 总会回传），故对照的是整张解析应力矩阵。
    """
    raw, options = CASES[case]
    measured = asyncio.run(_measure(case, "threads"))
    record = validate_stress_fd(
        raw, step_strain=1e-3, scf_kwargs={**options, "use_symmetry": False}, components=(0,)
    )
    assert record.to_metadata()["system"]["g_sphere_source"] == "resident_density_rows"
    reference = voigt(record.analytic_stress)
    deviation = float(np.max(np.abs(measured["mine"] - reference)))
    scale = float(np.max(np.abs(measured["mine"])))
    tolerance = ALIGNED_TOL + ALIGNED_RTOL * scale
    print(f"[{case}] max|calc_stress - harness analytic| = {deviation:.3e} "
          f"(max|matrix| = {scale:.3e}, tolerance = {tolerance:.3e})")
    assert deviation <= tolerance, (
        f"{case}: max|calc_stress - harness analytic| = {deviation:.3e} > {tolerance:.3e}"
    )


@pytest.mark.slow
@pytest.mark.timeout(1800)  # pytest.ini 全局 600 s；本门 4 格 × 7 次紧 SCF 实测 > 10 min（就近覆盖）
@pytest.mark.parametrize("case", sorted(CASES))
def test_calc_stress_closes_against_finite_difference(case):
    """FD 腿：每格解析 vs 全 SCF 应变中心差分（对角三格）``≤ 1e-3`` Hartree/Bohr³。"""
    missing = FD_MISSING.get(case)
    if missing is not None:
        pytest.skip(missing)
    raw, options = _fd_case(case)

    async def scenario():
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            return await bridge.call(
                "validate_stress_fd",
                config=wire(raw),
                step_strain=1e-3,
                scf_kwargs={**options, "use_nlcc": False, "use_symmetry": False},
                components=[0, 1, 2],
            )

    record = asyncio.run(scenario())
    assert "error" not in record, record.get("error")
    deviation = float(record["values"]["max_abs_deviation"]["hartree_per_bohr3"])
    print(f"[fd:{case}] max|analytic-fd| = {deviation:.3e} Hartree/Bohr^3")
    assert record["verification"]["passed"] is True, (
        f"{case}: max|analytic-fd| = {deviation:.3e} >= {FD_TOL:.1e}"
    )
    assert deviation <= FD_TOL
    assert deviation > 0.0, "两条腿枚举的 G 球不同（截断工程偏差），恒零 ⇒ FD 没生效"
    config = prepare_input(raw)
    assert record["system"]["nlcc_included"] is False
    assert record["system"]["xc_functional"] == str(config["xc"])
    assert record["system"]["spin_polarised"] is (int(config.get("nspin", 1)) == 2)
