"""解析应力生产参考自测（``adm.scf.stress_analytic`` 七项 + 总装 + Session 取数 + FD 闭环）。

**被测**：``python/adm/scf/stress_analytic.py``（七项 numpy 组装 + k 循环 + Session 视图适配）
与 ``python/adm/validation/_stress_finite_difference.py``（应力 FD harness）。

**期望值来源（独立于被测实现，不是自证）**

1. **C++ golden 数据逐分量**（``tests/data/stress*/``）：每项都有 ``analytic_*``（与解析式**同源**
   的 numpy 独立转写）与 ``fd_*``（固定参考 G 集合的有限差分）。本文件断言
   ``本实现 ≈ analytic_*`` 到 ``1e-12``（实测机器精度）**且** ``analytic_* ≈ fd_*`` 到 ``1e-6``
   ——两步合起来才算钉死：前者说明复现了 golden 的代数，后者说明该代数确实是能量导数。
2. **错约定必须被拒**（``tests/data/stress_total/`` 的六个 wrong 变体与各项 flipped/doubled）：
   用本实现的**逐项分解**重建同一批错应力，断言 (a) 与文件记录的错值到 ``1e-12`` 一致（分解口径
   相同），(b) 与 ``fd_*`` 的差远大于容差。这是 C++ 验收里同一批 TrapPinning 的 Python 侧版本。
3. **全 SCF 闭环**：参考 SCF（Session 原语面）→ 解析应力 vs 重枚举 G 球的 FD 应力
   （``adm.scf.stress.calc_stress``）。容差 **1e-3 Hartree/Bohr³**，来源是硬截断 G 球重枚举的壳层
   跳变（BL report :28-31）：与解析式同源、固定 G 集合的 numpy FD 只差 ``2.6e-16``（见上条），
   故 1e-3 里没有公式误差的空间，只有截断工程偏差。位形取金刚石理想位：两原子都坐落在反演
   中心 ⇒ 解析力恒等于零（点群对称），固定分数坐标的应力因此就是全导数，闭环可用 F ≈ 0 的
   构型比较（任务卡要求）；``nlcc_included=False`` 两侧统一（芯密度没有 Session 视图）。

**范围**：``nspin=1`` / LDA(``lda_pz``) / NCPP，**任意物种数**（多物种的逐物种累加在
``tests/python/test_stress_multispecies.py``；本文件守单物种锚点）；NLCC 项在本文件只对 golden
数据钉死（标实验性）。

运行（abk-py 环境；全程约 40 s，含 16 次紧 SCF）：
    micromamba run -n abk-py python -m pytest tests/python/test_stress_analytic.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import BOHR_PER_ANGSTROM, HARTREE_TO_EV, prepare_input  # noqa: E402
from adm.scf.stress import calc_stress  # noqa: E402
from adm.scf.stress_analytic import (  # noqa: E402
    STRAIN_COMPONENTS,
    calc_stress_analytic,
    calc_stress_ewald_analytic,
    calc_stress_kinetic_analytic,
    calc_stress_nonlocal_analytic,
    stress_state_from_reference,
    voigt,
)
from adm.session import Session, reference_scf  # noqa: E402
from adm.validation import (  # noqa: E402
    DEFAULT_TOLERANCE_HARTREE_PER_BOHR3,
    validate_stress_fd,
)

DATA_DIR = REPO_ROOT / "tests" / "data"
PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"

GOLDEN_TOL = 1e-12  # 本实现 vs golden analytic_*（同源独立转写；实测机器精度）
GOLDEN_FD_TOL = 1e-6  # golden analytic_* vs golden fd_*（固定 G 集合、h = 1e-3）
TRAP_TOL = 1e-6  # 错约定与 FD 的最小可区分差（实测 1e-3~1e-1 量级）
LOOP_TOL = 1e-3  # 解析 vs 重枚举 G 球的 FD（硬截断壳层跳变；ADR-0042 D7 放宽裁决）

LATTICE_ANGSTROM = 5.43
CUTOFF_HARTREE = 8.0
STRAIN_STEP = 1e-3
TIGHT_SCF = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}


# --------------------------------------------------------------------- golden 文件解析
def _read(path):
    """``key value...`` 行格式 → ``{key: [token, ...]}``（``%.17g`` 可精确回读）。"""
    raw = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if parts:
            raw[parts[0]] = parts[1:]
    return raw


def _scalar(raw, key):
    return float(raw[key][0])


def _array(raw, key, expected, complex_=False):
    """按期望长度解码；自动吃掉可选的显式计数前缀（两类写入风格都兼容）。"""
    values = [float(token) for token in raw[key]]
    if complex_:
        if len(values) == 2 * expected + 1 and int(values[0]) == 2 * expected:
            values = values[1:]
        assert len(values) == 2 * expected, f"{key}: {len(values)} != {2 * expected}"
        return np.array(values[0::2]) + 1j * np.array(values[1::2])
    if len(values) == expected + 1 and int(values[0]) == expected:
        values = values[1:]
    assert len(values) == expected, f"{key}: {len(values)} != {expected}"
    return np.array(values, dtype=np.float64)


def _penalty(label, mine, golden, fd=None):
    """``mine ≈ golden`` 断言 + golden 自身的 ``fd`` 交叉验证；返回实测偏差。"""
    difference = float(np.max(np.abs(np.asarray(mine) - np.asarray(golden))))
    assert difference < GOLDEN_TOL, f"{label}: |mine-golden| = {difference:.3e}"
    if fd is not None:
        verify = float(np.max(np.abs(np.asarray(golden) - np.asarray(fd))))
        assert verify < GOLDEN_FD_TOL, (
            f"{label}: golden analytic vs fd = {verify:.3e} —— 数据坏了，先修数据再谈实现")
    return difference


def _kb_data(state, momenta):
    """``calc_stress_nonlocal_analytic`` 的 ``kb_data``（与 ``calc_kb_factorization`` 入参同源）。"""
    return (
        [{"radial": state["beta_radial"][i], "angular_momentum": momenta[i]}
         for i in range(len(momenta))],
        state["projector_coupling"],
        state["positions"],
        state["grid_radius"],
        state["grid_weights"],
        momenta,
    )


def _radial_tables(raw):
    nmesh = int(_scalar(raw, "nmesh"))
    return {
        "grid_radius": _array(raw, "grid_radius", nmesh),
        "grid_weights": _array(raw, "grid_weights", nmesh),
    }


def _basic_state(raw):
    """``tests/data/stress/``：动能/Hartree/XC 的固定参考态（一个 k 点、球内 G）。"""
    ng, nband = int(_scalar(raw, "ng")), int(_scalar(raw, "nband"))
    g_cart = _array(raw, "g_cart", 3 * ng).reshape(ng, 3)
    return {
        "volume": _scalar(raw, "volume"),
        "cutoff": _scalar(raw, "cutoff"),
        "g_cart": g_cart,
        "rho_g": _array(raw, "rho_g", ng, complex_=True),
        "rho_grid": _array(raw, "rho_slab", int(_scalar(raw, "npt"))),
        "k_states": [{
            "coefficients": _array(raw, "psi", nband * ng, complex_=True).reshape(nband, ng),
            "occupation": _array(raw, "occupation", nband),
            "g_shifted": g_cart + _array(raw, "kpoint", 3),
            "k_weight": 1.0,
        }],
    }


def _local_state(raw):
    ng = int(_scalar(raw, "ng"))
    state = _radial_tables(raw)
    state.update({
        "volume": _scalar(raw, "volume"),
        "cutoff": _scalar(raw, "cutoff"),
        "g_cart": _array(raw, "g_cart", 3 * ng).reshape(ng, 3),
        "rho_g": _array(raw, "rho_g", ng, complex_=True),
        "structure_factor": _array(raw, "structure_factor", ng, complex_=True),
        "local_radial": _array(raw, "local_radial", state["grid_radius"].size),
        "valence_charge": _scalar(raw, "valence_charge"),
        "k_states": [],
    })
    return state


def _nlcc_state(raw):
    ng = int(_scalar(raw, "ng"))
    state = _radial_tables(raw)
    state.update({
        "volume": _scalar(raw, "volume"),
        "cutoff": _scalar(raw, "cutoff"),
        "g_cart": _array(raw, "g_cart", 3 * ng).reshape(ng, 3),
        "structure_factor": _array(raw, "structure_factor", ng, complex_=True),
        "vxc_g": _array(raw, "vxc_g", ng, complex_=True),
        "core_radial": _array(raw, "core_radial", state["grid_radius"].size),
        "k_states": [],
    })
    return state


def _ewald_state(raw):
    ng, npairs = int(_scalar(raw, "ng")), int(_scalar(raw, "npairs"))
    reference = {
        "alpha": _scalar(raw, "alpha"),
        "g_cart": _array(raw, "g_cart", 3 * ng).reshape(ng, 3),
        "g_squared": _array(raw, "g_squared", ng),
        "s_ion": _array(raw, "charge_structure_factor", ng, complex_=True),
        "pair_vectors": _array(raw, "pair_vectors", 3 * npairs).reshape(npairs, 3),
        "pair_distances": _array(raw, "pair_distances", npairs),
        "pair_charge_products": _array(raw, "pair_charge_products", npairs),
        "total_charge": _scalar(raw, "total_charge"),
        "volume": _scalar(raw, "volume"),
    }
    return {
        "volume": reference["volume"],
        "cutoff": _scalar(raw, "cutoff"),
        "g_cart": reference["g_cart"],
        "ewald": reference,
        "k_states": [],
    }, reference


def _nonlocal_state(raw):
    ng, nmesh = int(_scalar(raw, "ng")), int(_scalar(raw, "nmesh"))
    nproj, nband = int(_scalar(raw, "nproj")), int(_scalar(raw, "nband"))
    natom = int(_scalar(raw, "natom"))
    momenta = [int(token) for token in raw["angular_momenta"][-nproj:]]
    state = _radial_tables(raw)
    state.update({
        "volume": _scalar(raw, "volume"),
        "cutoff": _scalar(raw, "cutoff"),
        "k_states": [{
            "coefficients": _array(raw, "wfc_bands", nband * ng, complex_=True).reshape(
                nband, ng),
            "occupation": _array(raw, "occupation", nband),
            "g_shifted": _array(raw, "g_shifted", 3 * ng).reshape(ng, 3),
            "k_weight": 1.0,
        }],
        "beta_radial": _array(raw, "beta_radial", nproj * nmesh).reshape(nproj, nmesh),
        "angular_momenta": momenta,
        "projector_coupling": _array(raw, "projector_coupling", nproj * nproj).reshape(
            nproj, nproj),
        "positions": _array(raw, "atom_positions", 3 * natom).reshape(natom, 3),
    })
    return state


def _total_state(raw):
    """``tests/data/stress_total/``：七项全 + Ewald 参考 + 逐 k 展平（按 ``k_ng`` 切回）。"""
    nk, nband, ng = (int(_scalar(raw, key)) for key in ("nk", "nband", "ng"))
    nmesh, natom, nproj = (int(_scalar(raw, key)) for key in ("nmesh", "natom", "nproj"))
    k_ng = [int(token) for token in raw["k_ng"][-nk:]]
    weights = [float(token) for token in raw["k_weights"][-nk:]]
    g_shifted = _array(raw, "k_g_shifted", 3 * sum(k_ng)).reshape(-1, 3)
    coefficients = _array(raw, "k_wfc_bands", nband * sum(k_ng), complex_=True)
    occupation = _array(raw, "k_occupation", nband * nk).reshape(nk, nband)
    momenta = [int(token) for token in raw["angular_momenta"][-nproj:]]
    k_states, row, column = [], 0, 0
    for index, count in enumerate(k_ng):
        k_states.append({
            "coefficients": coefficients[column:column + nband * count].reshape(nband, count),
            "occupation": occupation[index],
            "g_shifted": g_shifted[row:row + count],
            "k_weight": weights[index],
        })
        row += count
        column += nband * count
    ewald_ng, npairs = int(raw["ewald_g_squared"][0]), int(raw["pair_distances"][0])
    state = _radial_tables(raw)
    state.update({
        "volume": _scalar(raw, "volume"),
        "cutoff": _scalar(raw, "cutoff"),
        "g_cart": _array(raw, "g_cart", 3 * ng).reshape(ng, 3),
        "rho_g": _array(raw, "rho_g", ng, complex_=True),
        "rho_grid": _array(raw, "rho_slab", int(_scalar(raw, "npt"))),
        "structure_factor": _array(raw, "structure_factor", ng, complex_=True),
        "vxc_g": _array(raw, "vxc_g", ng, complex_=True),
        "local_radial": _array(raw, "local_radial", nmesh),
        "core_radial": _array(raw, "core_radial", nmesh),
        "valence_charge": _scalar(raw, "valence_charge"),
        "beta_radial": _array(raw, "beta_radial", nproj * nmesh).reshape(nproj, nmesh),
        "angular_momenta": momenta,
        "projector_coupling": _array(raw, "projector_coupling", nproj * nproj).reshape(
            nproj, nproj),
        "positions": _array(raw, "atom_positions", 3 * natom).reshape(natom, 3),
        "k_states": k_states,
        "ewald": {
            "alpha": _scalar(raw, "alpha"),
            "g_cart": _array(raw, "ewald_g_cart", 3 * ewald_ng).reshape(ewald_ng, 3),
            "g_squared": _array(raw, "ewald_g_squared", ewald_ng),
            "s_ion": _array(raw, "charge_structure_factor", ewald_ng, complex_=True),
            "pair_vectors": _array(raw, "pair_vectors", 3 * npairs).reshape(npairs, 3),
            "pair_distances": _array(raw, "pair_distances", npairs),
            "pair_charge_products": _array(raw, "pair_charge_products", npairs),
            "total_charge": _scalar(raw, "total_charge"),
            "volume": _scalar(raw, "volume"),
        },
    })
    return state


BASIC_CASES = sorted((DATA_DIR / "stress").glob("*.txt"))
LOCAL_CASES = sorted((DATA_DIR / "stress_local").glob("*.txt"))
NLCC_CASES = sorted((DATA_DIR / "stress_nlcc").glob("*.txt"))
EWALD_CASES = sorted((DATA_DIR / "stress_ewald").glob("*.txt"))
NONLOCAL_CASES = sorted((DATA_DIR / "stress_nonlocal").glob("*.txt"))
TOTAL_CASES = sorted((DATA_DIR / "stress_total").glob("*.txt"))


# ------------------------------------------------------------------- ①②③ 动能/Hartree/XC
@pytest.mark.parametrize("path", BASIC_CASES, ids=lambda path: path.stem)
def test_kinetic_hartree_xc_vs_golden(path):
    """①②③ 逐分量：本实现 vs golden 解析值，且 golden 解析值 vs golden FD（固定 G 集合）。"""
    raw = _read(path)
    stress = calc_stress_analytic(_basic_state(raw))
    _penalty("kinetic", voigt(stress.kinetic), _array(raw, "analytic_kinetic", 6),
             _array(raw, "fd_kinetic", 6))
    _penalty("hartree", voigt(stress.hartree), _array(raw, "analytic_hartree", 6),
             _array(raw, "fd_hartree", 6))
    _penalty("xc", voigt(stress.xc), _array(raw, "analytic_xc", 6),
             _array(raw, "fd_xc", 6))


@pytest.mark.parametrize("path", BASIC_CASES, ids=lambda path: path.stem)
def test_hartree_trace_is_isotropic_energy_density(path):
    """② 的静水锚点：``Tr σ_H = −E_H/Ω``（电子自斥 ⇒ 本征为压，取负号后为正压）。"""
    raw = _read(path)
    state = _basic_state(raw)
    trace = float(np.trace(calc_stress_analytic(state).hartree))
    assert trace == pytest.approx(-_scalar(raw, "hartree_energy") / state["volume"], rel=1e-12)
    # golden 的 FD 迹（h = 1e-3 差分）只到 1e-6 相对精度，故用较松的相对容差交叉验证。
    assert trace == pytest.approx(_scalar(raw, "trace_fd_hartree"), rel=1e-5)
    assert trace < 0.0


@pytest.mark.parametrize("path", BASIC_CASES, ids=lambda path: path.stem)
def test_kinetic_trace_follows_free_electron_form(path):
    """① 的迹：``Tr σ_kin = −Σ_nk f_nk Σ_G |c|²|q|²/Ω = −2T/Ω``（动能是 q² 的齐次二次式）。"""
    raw = _read(path)
    state = _basic_state(raw)
    entry = state["k_states"][0]
    quadratic = float(np.sum(entry["occupation"][:, None] * np.abs(entry["coefficients"]) ** 2
                             * np.einsum("gi,gi->g", entry["g_shifted"], entry["g_shifted"])))
    trace = float(np.trace(calc_stress_analytic(state).kinetic))
    assert trace == pytest.approx(-quadratic / state["volume"], rel=1e-13)
    assert trace == pytest.approx(_scalar(raw, "trace_fd_kinetic"), rel=1e-5)


# --------------------------------------------------------------------------- ④ 局域
@pytest.mark.parametrize("path", LOCAL_CASES, ids=lambda path: path.stem)
def test_local_vs_golden(path):
    """④ 局域（type3 负 + 库仑回加正的相对符号由 golden FD 钉死）。"""
    raw = _read(path)
    stress = calc_stress_analytic(_local_state(raw))
    fd = _array(raw, "fd_local", 6)
    _penalty("local", voigt(stress.local), _array(raw, "analytic_local", 6), fd)
    flipped = float(np.max(np.abs(_array(raw, "analytic_local_flipped", 6) - fd)))
    assert flipped > TRAP_TOL, "相对符号取反的错值必须与 FD 显著不符（否则这对符号没被钉住）"


# ---------------------------------------------------------------------------- ⑦ NLCC
@pytest.mark.parametrize("path", NLCC_CASES, ids=lambda path: path.stem)
def test_nlcc_vs_golden(path):
    """⑦ NLCC（实验性）：通量符号与 ``−δE_cc/Ω``，对 golden 解析值与 golden FD 双钉。"""
    raw = _read(path)
    stress = calc_stress_analytic(_nlcc_state(raw))
    fd = _array(raw, "fd_nlcc", 6)
    _penalty("nlcc", voigt(stress.nlcc), _array(raw, "analytic_nlcc", 6), fd)
    flipped = float(np.max(np.abs(_array(raw, "analytic_nlcc_flipped", 6) - fd)))
    assert flipped > TRAP_TOL


# ---------------------------------------------------------------------------- ⑥ Ewald
@pytest.mark.parametrize("path", EWALD_CASES, ids=lambda path: path.stem)
def test_ewald_vs_golden(path):
    """⑥ Ewald：倒空间通量 4π/Ω²、实空间 pair 通量、本底 ∝ Q²/(αΩ²)（三者都由 FD 钉死）。"""
    raw = _read(path)
    state, reference = _ewald_state(raw)
    fd = _array(raw, "fd_ewald", 6)
    _penalty("ewald", voigt(calc_stress_analytic(state).ewald),
             _array(raw, "analytic_ewald", 6), fd)
    # 直接调项函数（state 里给的是 ewald 参考 dict 的等价内容）必须同值。
    assert np.array_equal(calc_stress_ewald_analytic(reference),
                          calc_stress_ewald_analytic(state["ewald"]))
    assert float(np.max(np.abs(voigt(calc_stress_ewald_analytic(reference))))) > TRAP_TOL


EWALD_TRAPS = ("analytic_ewald_flux_flipped", "analytic_ewald_rec_flipped",
               "analytic_ewald_real_flipped", "analytic_ewald_background_power_wrong")


@pytest.mark.parametrize("path", EWALD_CASES, ids=lambda path: path.stem)
def test_ewald_partial_sign_traps_are_pinned(path):
    """⑥ 的四个错变体（倒空间/实空间/本底翻号与幂次）逐 case 都不与 FD 合拍。

    单个 case 里某些子项会被对称性（立方）或中性条件（``Q = 0`` 时本底项恒为零）抑制，
    故这里只要求"可辨识"；"每个错变体至少被一个 case 钉死"见下一个测试。
    """
    raw = _read(path)
    fd = _array(raw, "fd_ewald", 6)
    deviations = {name: float(np.max(np.abs(_array(raw, name, 6) - fd)))
                  for name in EWALD_TRAPS}
    if abs(_scalar(raw, "total_charge")) < 1e-12:
        # 中性体系本底项 ∝ Q² 恒为零 ⇒ "本底幂次错"在该 case 上无可观测差异（物理上正确）。
        deviations.pop("analytic_ewald_background_power_wrong")
    assert min(deviations.values()) > 1e-8, deviations


def test_each_ewald_trap_is_discriminated_somewhere():
    """四个错变体各至少被某个 case 明显拒绝（数据集的区分度是设计属性，需显式断言）。"""
    best = dict.fromkeys(EWALD_TRAPS, 0.0)
    for path in EWALD_CASES:
        raw = _read(path)
        fd = _array(raw, "fd_ewald", 6)
        for name in EWALD_TRAPS:
            best[name] = max(best[name], float(np.max(np.abs(_array(raw, name, 6) - fd))))
    assert min(best.values()) > 1e-3, best


# ----------------------------------------------------------------------- ⑤ KB 非局域
@pytest.mark.parametrize("path", NONLOCAL_CASES, ids=lambda path: path.stem)
def test_nonlocal_vs_golden(path):
    """⑤ KB：``1/Ω²`` 口径 + 列序 ``(l, m, atom, projector)``；H 用例覆盖同 l 多投影子。"""
    raw = _read(path)
    fd = _array(raw, "fd_nonlocal", 6)
    stress = calc_stress_analytic(_nonlocal_state(raw))
    _penalty("nonlocal_kb", voigt(stress.nonlocal_kb), _array(raw, "analytic", 6), fd)


@pytest.mark.parametrize("path", NONLOCAL_CASES, ids=lambda path: path.stem)
def test_overlap_eigenvalue_term_is_excluded_for_ncpp(path):
    """``−ε_nk·⟨β_a|β_b⟩`` 项不进 NCPP 应力：加上它的错值必须被 FD 否决。

    golden 记录了 ``overlap_shift``（所加的分量）与 ``analytic_overlap``（加错后的值）：
    本实现必须落在 ``analytic`` 一侧，且 ``analytic_overlap`` 离 FD 足够远。
    """
    raw = _read(path)
    fd = _array(raw, "fd_nonlocal", 6)
    mine = voigt(calc_stress_analytic(_nonlocal_state(raw)).nonlocal_kb)
    shift = _array(raw, "overlap_shift", 6)
    overlap = _array(raw, "analytic_overlap", 6)
    _penalty("nonlocal_kb", mine, _array(raw, "analytic", 6), fd)
    assert np.allclose(mine - shift, overlap, rtol=0.0, atol=GOLDEN_TOL)
    assert float(np.max(np.abs(overlap - fd))) > 10.0 * float(np.max(np.abs(mine - fd)))


@pytest.mark.parametrize("path", NONLOCAL_CASES, ids=lambda path: path.stem)
def test_nonlocal_matrix_is_mirrored_on_both_triangles(path):
    """⑤ KB 的 ``(3, 3)`` 输出对称：剪切分量同时写 ``[row, column]`` 与 ``[column, row]``。

    修复前只写 Voigt 上三角（下三角留 0），FD harness 比完整 ``(3, 3)`` 时对三斜/剪切胞
    出现伪偏差（BL-stress-voigt-symmetric-fill）。``si_triclinic_general`` 有非零剪切分量
    ⇒ 本断言对该 golden 有区分度；立方/近立方 case 的剪切分量是数值噪声，仅作逐位一致检查。
    """
    state = _nonlocal_state(_read(path))
    matrix = calc_stress_nonlocal_analytic(
        state["k_states"], _kb_data(state, state["angular_momenta"]), state["volume"])
    assert np.array_equal(matrix, matrix.T)
    if path.stem == "si_triclinic_general":
        assert max(abs(matrix[row, column])
                   for row, column in ((0, 1), (0, 2), (1, 2))) > 1e-6


@pytest.mark.parametrize("path", NONLOCAL_CASES, ids=lambda path: path.stem)
def test_nonlocal_flux_and_scale_traps_are_pinned(path):
    """⑤ 的 ``2×`` 通量错系数与整体翻号必须被 FD 否决（``analytic_doubled``/``analytic_flipped``）。"""
    raw = _read(path)
    fd = _array(raw, "fd_nonlocal", 6)
    for name in ("analytic_doubled", "analytic_flipped"):
        assert float(np.max(np.abs(_array(raw, name, 6) - fd))) > TRAP_TOL, name


# ------------------------------------------------------------------ 七项总装 + 错约定
@pytest.mark.parametrize("path", TOTAL_CASES, ids=lambda path: path.stem)
def test_total_seven_terms_vs_golden(path):
    """七项逐项 + 总装：每项对 golden 解析值，总装额外对 golden 总 FD。"""
    raw = _read(path)
    state = _total_state(raw)
    stress = calc_stress_analytic(state)
    nk = len(state["k_states"])
    unweighted = [dict(entry, k_weight=1.0) for entry in state["k_states"]]
    volume, momenta = state["volume"], state["angular_momenta"]
    kb_data = _kb_data(state, momenta)
    kinetic_per_k = np.concatenate([
        voigt(calc_stress_kinetic_analytic([entry], volume)) for entry in unweighted])
    nonlocal_per_k = np.concatenate([
        voigt(calc_stress_nonlocal_analytic([entry], kb_data, volume)) for entry in unweighted])
    _penalty("kinetic (per k)", kinetic_per_k, _array(raw, "analytic_kinetic", 6 * nk))
    _penalty("nonlocal (per k)", nonlocal_per_k, _array(raw, "analytic_nonlocal", 6 * nk))
    golden_names = {
        "hartree": "analytic_hartree",
        "xc": "analytic_exchange_correlation",
        "local": "analytic_local",
        "nlcc": "analytic_nlcc",
        "ewald": "analytic_ewald",
    }
    for name, key in golden_names.items():
        _penalty(name, voigt(stress.terms()[name]), _array(raw, key, 6))
    _penalty("total", voigt(stress.total), _array(raw, "analytic_total", 6),
             _array(raw, "fd_total", 6))


@pytest.mark.parametrize("path", TOTAL_CASES, ids=lambda path: path.stem)
def test_wrong_conventions_are_reconstructible_and_rejected(path):
    """六个错约定（漏 Ewald/k 权重/Hartree 双计/两处 1/Ω/翻号）重建一致且远离 FD。"""
    raw = _read(path)
    state = _total_state(raw)
    stress = calc_stress_analytic(state)
    total, volume = voigt(stress.total), state["volume"]
    fd_total = _array(raw, "fd_total", 6)
    unweighted = [dict(entry, k_weight=1.0) for entry in state["k_states"]]
    kb_data = _kb_data(state, state["angular_momenta"])
    unit_weight = np.zeros(6)
    for entry in unweighted:
        unit_weight += voigt(calc_stress_kinetic_analytic([entry], volume))
        unit_weight += voigt(calc_stress_nonlocal_analytic([entry], kb_data, volume))
    globals_sum = sum(voigt(stress.terms()[name])
                      for name in ("hartree", "xc", "local", "nlcc", "ewald"))
    variants = {
        "missing_ewald": total - voigt(stress.ewald),
        "double_hartree": total + voigt(stress.hartree),
        "ewald_flipped": total - 2.0 * voigt(stress.ewald),
        "unit_kweight": unit_weight + globals_sum,
        "kinetic_scale_wrong": total + (1.0 / volume - 1.0) * voigt(stress.kinetic),
        "nonlocal_scale_wrong": total + (volume - 1.0) * voigt(stress.nonlocal_kb),
    }
    for name, values in variants.items():
        recorded = _array(raw, f"analytic_total_{name}", 6)
        assert float(np.max(np.abs(values - recorded))) < GOLDEN_TOL, (
            f"{name}: 重建的错约定与 golden 记录不一致 ⇒ 逐项分解口径与 C++ 不同")
        if name == "unit_kweight" and len(state["k_states"]) == 1:
            continue  # 单 k 时 w_k ≡ 1 与正确约定重合 ⇒ 该 case 无区分度（多 k case 才钉）
        assert float(np.max(np.abs(values - fd_total))) > TRAP_TOL, (
            f"{name}: 与 FD 的差太小 ⇒ 这条钉死不具区分度")


def test_kinetic_derivative_primitive_is_not_doubled():
    """求导原语 ``−2q_iq_j`` 只计一次：单平面波闭式 ``σ = −q_iq_j/Ω``（不是 2 倍）。"""
    q_cart = np.array([[1.5, -0.5, 2.0]])
    volume = 8.0
    stress = calc_stress_kinetic_analytic(
        [{"coefficients": np.ones((1, 1), dtype=np.complex128),
          "occupation": np.array([1.0]),
          "g_shifted": q_cart,
          "k_weight": 1.0}],
        volume,
    )
    assert np.allclose(stress, -np.outer(q_cart[0], q_cart[0]) / volume, rtol=0.0, atol=1e-15)


def test_voigt_order_matches_strain_components():
    """Voigt 序 ``xx/yy/zz/yz/xz/xy``：与 ``STRAIN_COMPONENTS`` 上三角排布逐位一致。"""
    matrix = np.arange(9, dtype=np.float64).reshape(3, 3)
    matrix = matrix + matrix.T
    assert voigt(matrix).tolist() == [matrix[i, j] for i, j in STRAIN_COMPONENTS]
    assert tuple(STRAIN_COMPONENTS) == ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


# --------------------------------------------------------------- Session 取数范围守卫
def _reference_stub(**overrides):
    stub = {
        "config": {"pp_paths": [str(PP_PATH)], "cutoff_hartree": CUTOFF_HARTREE},
        "occupation": [np.array([2.0, 2.0])],
        "kpoints": {"weights": np.array([1.0])},
        "rho_spin": None,
    }
    stub.update(overrides)
    return stub


def test_state_adapter_spin_needs_captured_wavefunctions():
    """自旋/GGA 的 state 必须由参考 SCF 提供球内波函数：缺则显式报错（不静默造半成品）。

    范围门从 wave-7/18a 的「单物种」、wave-7/18e 的「``nspin=1``」逐次收窄后已全部拆除：
    自旋/GGA 的取数面不在驻留视图上（``reference_scf`` 仍限 ``nspin=1`` / ``lda_pz``），
    故适配器转调 :func:`adm.scf.stress_run.stress_state_from_result`，并在缺
    ``wavefunctions`` 时给出指路报错。正向覆盖见 ``tests/python/test_stress_spin_gga.py``。
    """
    with pytest.raises(ValueError, match="wavefunctions"):
        stress_state_from_reference(
            None, _reference_stub(rho_spin=[np.zeros(2)]), use_nlcc=False)


# 多物种的范围门已按 wave-7/18a 移除（适配器改为输出 ``species`` + ``species_index``）：
# 原来这里钉「``pp_paths != 1`` ⇒ NotImplementedError("单物种")」的用例随之作废，正向覆盖
# （逐物种表、混写拒绝、闭环 FD）在 ``tests/python/test_stress_multispecies.py``。


def test_state_adapter_refuses_to_guess_nlcc_scope():
    """Si 赝势带 PP_NLCC：``use_nlcc=None`` 必须报错（不猜参考 SCF 的 XC 输入密度）。"""
    with pytest.raises(NotImplementedError, match="PP_NLCC"):
        stress_state_from_reference(None, _reference_stub())
    with pytest.raises(NotImplementedError, match="rho_core_grid"):
        stress_state_from_reference(None, _reference_stub(), use_nlcc=True)


# ------------------------------------------------------------------- 全 SCF 闭环（FD）
def _diamond_config():
    """金刚石理想位（两原子都坐落反演中心 ⇒ 解析力恒为 0，应力即几何全导数）。"""
    half = LATTICE_ANGSTROM / 2.0
    return {
        "cell": np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]),
        "atoms": {"symbols": ["Si", "Si"],
                  "positions": np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]),
                  "fractional": True},
        "kmesh": [1, 1, 1],
        "cutoff": CUTOFF_HARTREE,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }


@pytest.fixture(scope="module")
def closed_loop():
    """解析侧（1 次参考 SCF）+ FD 侧（``calc_stress`` 12 次紧 SCF），module 内复用。"""
    config = _diamond_config()
    session = Session()
    try:
        reference = reference_scf(session, prepare_input(config), use_nlcc=False, **TIGHT_SCF)
        state = stress_state_from_reference(session, reference, use_nlcc=False)
        analytic = calc_stress_analytic(state).total
    finally:
        session.clean()
    cell = np.asarray(config["cell"], dtype=np.float64)
    positions = np.asarray(config["atoms"]["positions"], dtype=np.float64) @ cell
    finite_difference = calc_stress(
        cell, positions, list(config["atoms"]["symbols"]), [1, 1, 1], CUTOFF_HARTREE,
        "lda_pz", str(PP_PATH), strain_step=STRAIN_STEP,
        scf_options=dict(TIGHT_SCF, use_nlcc=False, use_symmetry=False),
    )
    return analytic, np.asarray(finite_difference, dtype=np.float64)


def test_closed_loop_analytic_matches_full_scf_finite_difference(closed_loop):
    """解析 vs 重枚举 G 球的 FD：容差 1e-3（硬截断壳层跳变；见模块文档 + ADR-0042 D7）。"""
    analytic, finite_difference = closed_loop
    deviation = float(np.max(np.abs(analytic - finite_difference)))
    assert deviation < LOOP_TOL, f"max|analytic-fd| = {deviation:.3e} >= {LOOP_TOL:.1e}"
    # 残差不为零：两条腿枚举的 G 球不同（同源 numpy FD 只差 2.6e-16，见 golden 对照）。
    assert deviation > 0.0


def test_closed_loop_respects_cubic_symmetry_and_pressure_sign(closed_loop):
    """立方站点群闭合 + 压力方向：Si 在 a = 5.43 Å、Γ-only、8 Ha 下欠结合 ⇒ 正压。"""
    analytic, finite_difference = closed_loop
    diagonal = np.diag(analytic).copy()
    assert float(np.max(np.abs(diagonal - diagonal.mean()))) < 1e-8
    assert float(np.max(np.abs([analytic[0, 1], analytic[0, 2], analytic[1, 2]]))) < 1e-8
    # 对称性 onto 容差按**浮点累加噪声底**给，不按 1e-15：非对角分量 ~1e-14、相对对角量级
    # ~1.5e-3 约 1e-11（k 循环 × G 求和的累加噪声），是数值噪声非物理破缺；立方对称的**物理**
    # 判据已由上面两条断言守住（对角等价 < 1e-8、非对角 < 1e-8），此处只钉对称矩阵本身。
    assert np.allclose(analytic, analytic.T, rtol=0.0, atol=1e-12)
    assert np.allclose(np.diag(finite_difference), diagonal, rtol=0.0, atol=LOOP_TOL)
    # 单位换算与 ``adm.ase.STRESS_TO_EV_PER_ANGSTROM3`` 同口径：Hartree/Bohr³ × HARTREE_TO_EV ×
    # BOHR_PER_ANGSTROM³ → eV/Å³（每个 Bohr³ 含 BOHR_PER_ANGSTROM³ 个 Å³，故是**乘**不是除）；
    # 1 eV/Å³ = 160.2177 GPa。
    pressure_gpa = (
        -np.trace(analytic) / 3.0
        * (HARTREE_TO_EV * BOHR_PER_ANGSTROM**3)
        * 160.21766208
    )
    assert 20.0 < pressure_gpa < 60.0, f"实测 {pressure_gpa:.1f} GPa（wave-2/13 记录 ≈ +38.7）"


# ------------------------------------------------------------------- harness Phase 2 解锁
def test_validation_harness_unlocked_and_self_describing():
    """``validate_stress_fd`` 不再抛 NotImplementedError：自描述结果 + 直接 pass。"""
    result = validate_stress_fd(
        _diamond_config(), step_strain=STRAIN_STEP, scf_kwargs={**TIGHT_SCF, "use_symmetry": False},
        components=(0, 1, 2),
    )
    assert result.passed, f"max|analytic-fd| = {result.max_abs_deviation_hartree_per_bohr3:.3e}"
    assert result.checked_components == (0, 1, 2)
    assert np.isnan(result.finite_difference_stress[0, 1])
    assert result.pressure_analytic_hartree_per_bohr3 > 0.0
    metadata = result.to_metadata()
    assert metadata["schema_version"] == "adm.validation.stress-finite-difference/v1"
    assert metadata["quantity"] == "stress"
    assert metadata["units"]["stress"] == "hartree/bohr^3"
    assert metadata["values"]["voigt_order"] == [[0, 0], [1, 1], [2, 2], [1, 2], [0, 2], [0, 1]]
    assert metadata["system"]["nlcc_included"] is False
    assert metadata["system"]["spin_polarised"] is False
    assert metadata["verification"]["step_strain"] == STRAIN_STEP
    assert metadata["verification"]["tolerance"]["hartree_per_bohr3"] == (
        DEFAULT_TOLERANCE_HARTREE_PER_BOHR3)
    assert metadata["verification"]["scf_runs"] == 7  # 1 参考 + 3 分量 × 2
    assert metadata["verification"]["passed"] is True
    assert metadata["affordances"][0]["action"] == "use_analytic_stress"
    assert json.loads(json.dumps(metadata))["values"]["max_abs_deviation"][
        "hartree_per_bohr3"] > 0.0


def test_validation_harness_argument_guards():
    """参数与范围守卫：非正步长/容差、空或越界分量、``use_nlcc=True`` 都显式报错。"""
    config = _diamond_config()
    with pytest.raises(ValueError, match="step_strain"):
        validate_stress_fd(config, step_strain=0.0)
    with pytest.raises(ValueError, match="tolerance"):
        validate_stress_fd(config, tolerance_hartree_per_bohr3=-1.0)
    with pytest.raises(ValueError, match="components"):
        validate_stress_fd(config, components=())
    with pytest.raises(ValueError, match="component index"):
        validate_stress_fd(config, components=(6,))
    with pytest.raises(NotImplementedError, match="use_nlcc"):
        validate_stress_fd(config, scf_kwargs={"use_nlcc": True})
