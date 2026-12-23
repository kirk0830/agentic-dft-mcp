"""解析应力**多物种**参考层自测（wave-7/18a：``adm.scf.stress_multispecies`` + 适配器分支）。

**被测**

1. ``python/adm/scf/stress_multispecies.py``：逐物种调分项核 + ``(3, 3)`` 累加（局域 ④ / KB 非局域 ⑤ /
   NLCC ⑦）与适配器逐物种表；三种表示守卫（``species`` 与扁平单物种键混写、``species_index``
   形状/取值、某物种无原子、逐物种表只给一部分）。
2. ``python/adm/scf/stress_analytic.py`` 的多物种分派（``state["species"]`` 存在时 ④⑤⑦ 走驱动层，
   ②③⑥ 仍共享总密度/逐原子电荷）与 ``stress_state_from_reference`` 的多物种分支。
3. ``python/adm/validation/_stress_finite_difference.py`` 的多物种范围（守卫已按本卡移除）。

**期望值来源（独立于被测实现，不是自证）**

- ``tests/data/stress_multispecies/``（生成器 ``tools/gen_stress_multispecies_golden.py``）：
  两个异核构型 ``h_si_triclinic``（H 无芯密度 + Si 有芯密度 ⇒ 钉住 NLCC 跳过无芯物种）与
  ``c_si_cubic``（两者都有芯密度）。每项都有 ``analytic_*``（与解析式**同源**的 numpy 独立转写）
  与 ``fd_*``（固定参考 G 集合的中心差分）。断言 ``本实现 ≈ analytic_*`` 到 ``1e-12``（机器精度）
  **且** ``analytic_* ≈ fd_*`` 到 ``1e-6``——前者说明复现了代数，后者说明该代数确实是能量导数。
- **错值变体**（同一文件的 ``analytic_local_total_structure_factor`` /
  ``analytic_local_diagonal_nspecies`` / ``analytic_nlcc_total_structure_factor`` /
  ``analytic_nonlocal_all_atoms`` / ``analytic_nonlocal_first_species_only``）：用本实现的
  **公开**分项核按错参数重建同一批错值，断言 (a) 与文件记录的错值到 ``1e-12`` 一致，
  (b) 与 ``fd_*`` 的差远大于容差。这是 BL-stress-multispecies 三条风险（总结构因子串物种 /
  G=0 对角放大 / KB 原子不分子集）的 Python 侧 TrapPinning。
- **全 SCF 闭环**：``validate_stress_fd`` 的多物种构型（H+Si 在 ``nspin=1`` 下电子数为奇数，
  闭壳层拒绝——自旋应力归 18e；故闭环取偶数电子的 H+H+Si 与 H+H+C）。容差
  **1e-3 Hartree/Bohr³**（硬截断 G 球重枚举的壳层跳变，ADR-0042 D7），**不放宽**。

**范围**：``nspin=1`` / LDA(``lda_pz``) / NCPP / 任意物种数。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_stress_multispecies.py
    micromamba run -n abk-py python -m pytest tests/python/test_stress_multispecies.py -m slow
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf.planewave import enumerate_planewaves  # noqa: E402
from adm.scf.potential import calc_structure_factor  # noqa: E402
from adm.scf.stress_analytic import (  # noqa: E402
    calc_stress_analytic,
    calc_stress_hartree_analytic,
    calc_stress_kinetic_analytic,
    calc_stress_nonlocal_analytic,
    stress_state_from_reference,
    voigt,
)
from adm.scf.stress_multispecies import (  # noqa: E402
    calc_stress_species_terms,
    flat_species_tables,
    species_structure_factors,
    species_tables_list,
)
from adm.validation import validate_stress_fd  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data"
H_PP_PATH = DATA_DIR / "H.LDA.UPF"
C_PP_PATH = DATA_DIR / "C.LDA.UPF"
SI_PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"

GOLDEN_TOL = 1e-12  # 本实现 vs golden analytic_*（同源独立转写；实测机器精度）
GOLDEN_FD_TOL = 1e-6  # golden analytic_* vs golden fd_*（固定 G 集合、h = 1e-3）
TRAP_TOL = 1e-6  # 错约定与 FD 的最小可区分差（实测 1e-3~1e-1 量级）
LOOP_TOL = 1e-3  # 解析 vs 重枚举 G 球的 FD（硬截断壳层跳变；ADR-0042 D7）

STRAIN_STEP = 1e-3
TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11, "use_symmetry": False}
#: 只含局域/KB/NLCC 三项的"错值变体"重建需要一个不含密度项的瘦 state。
TABULAR_KEYS = (
    "grid_radius", "grid_weights", "local_radial", "valence_charge",
    "beta_radial", "angular_momenta", "projector_coupling", "core_radial",
)


# --------------------------------------------------------------------------- golden 文件解析
def _read(path):
    raw = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if parts:
            raw[parts[0]] = parts[1:]
    return raw


def _scalar(raw, key):
    return float(raw[key][0])


def _integers(raw, key):
    return [int(token) for token in raw[key]]


def _array(raw, key, expected, complex_=False):
    """按期望长度解码；自动吃掉可选的显式计数前缀（``... <count> v1 v2 ...``）。"""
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


def _bag(raw, kappa, nmesh, nproj):
    prefix = f"species_{kappa}_"
    bag = {
        "symbol": raw[prefix + "symbol"][0],
        "grid_radius": _array(raw, prefix + "grid_radius", nmesh),
        "grid_weights": _array(raw, prefix + "grid_weights", nmesh),
        "local_radial": _array(raw, prefix + "local_radial", nmesh),
        "valence_charge": _scalar(raw, prefix + "valence_charge"),
        "beta_radial": _array(raw, prefix + "beta_radial", nproj * nmesh).reshape(nproj, nmesh),
        "angular_momenta": np.array(_integers(raw, prefix + "angular_momenta"), dtype=np.int64),
        "projector_coupling": _array(
            raw, prefix + "projector_coupling", nproj * nproj).reshape(nproj, nproj),
        "core_radial": (
            _array(raw, prefix + "core_radial", nmesh)
            if prefix + "core_radial" in raw else None
        ),
    }
    return bag


def _state(raw):
    """golden 文件 → 多物种 ``state``（纯 numpy；直接可喂 ``calc_stress_analytic``）。"""
    ng = int(_scalar(raw, "ng"))
    natom, nspecies = int(_scalar(raw, "natom")), int(_scalar(raw, "nspecies"))
    nmesh, nproj = _integers(raw, "nmesh"), _integers(raw, "nproj")
    g_cart = _array(raw, "g_cart", 3 * ng).reshape(ng, 3)
    ngk = len(raw["g_shifted"]) // 3  # k ≠ 0 的移位球与 Γ 球点数不同（各自枚举）
    g_shifted = _array(raw, "g_shifted", 3 * ngk).reshape(ngk, 3)
    nband = int(_scalar(raw, "nband"))
    state = {
        "volume": _scalar(raw, "volume"),
        "cutoff": _scalar(raw, "cutoff"),
        "g_cart": g_cart,
        "rho_g": _array(raw, "rho_g", ng, complex_=True),
        "vxc_g": _array(raw, "vxc_g", ng, complex_=True),
        "positions": _array(raw, "atom_positions", 3 * natom).reshape(natom, 3),
        "species_index": np.array(_integers(raw, "species_index"), dtype=np.int64),
        "species": [
            _bag(raw, kappa, nmesh[kappa], nproj[kappa]) for kappa in range(nspecies)
        ],
        "k_states": [{
            "coefficients": _array(raw, "wfc_bands", nband * ngk, complex_=True).reshape(
                nband, ngk),
            "occupation": _array(raw, "occupation", nband),
            "g_shifted": g_shifted,
            "k_weight": 1.0,
        }],
    }
    return state


def _flat_local(bag, structure_factor, state):
    """单物种扁平局域 state（走 ``_local_radial``；``structure_factor`` 可故意给成总 S）。"""
    return {
        "volume": state["volume"],
        "cutoff": state["cutoff"],
        "g_cart": state["g_cart"],
        "rho_g": state["rho_g"],
        "structure_factor": structure_factor,
        "grid_radius": bag["grid_radius"],
        "grid_weights": bag["grid_weights"],
        "local_radial": bag["local_radial"],
        "valence_charge": bag["valence_charge"],
        "k_states": [],
    }


def _flat_nlcc(bag, structure_factor, state):
    flat = _flat_local(bag, structure_factor, state)
    flat["vxc_g"] = state["vxc_g"]
    flat["core_radial"] = bag["core_radial"]
    return flat


def _kb_data(bag, positions):
    """``calc_stress_nonlocal_analytic`` 的 ``kb_data``（原子位置可故意给成全部原子）。"""
    return (
        [{"radial": bag["beta_radial"][index],
          "angular_momentum": int(bag["angular_momenta"][index])}
         for index in range(bag["angular_momenta"].size)],
        bag["projector_coupling"],
        np.asarray(positions, dtype=np.float64),
        bag["grid_radius"],
        bag["grid_weights"],
        [int(value) for value in bag["angular_momenta"]],
    )


def _nonlocal_direct(bag, positions, state):
    """单物种 KB 直接调用（``positions`` 可故意给成全部原子 ⇒ 重建"原子不分子集"错值）。"""
    return calc_stress_nonlocal_analytic(
        state["k_states"], _kb_data(bag, positions), state["volume"])


def _penalty(label, mine, golden, fd=None):
    difference = float(np.max(np.abs(np.asarray(mine) - np.asarray(golden))))
    assert difference < GOLDEN_TOL, f"{label}: |mine-golden| = {difference:.3e}"
    if fd is not None:
        verify = float(np.max(np.abs(np.asarray(golden) - np.asarray(fd))))
        assert verify < GOLDEN_FD_TOL, (
            f"{label}: golden analytic vs fd = {verify:.3e} —— 数据坏了，先修数据再谈实现")
    return difference


GOLDEN_CASES = sorted((DATA_DIR / "stress_multispecies").glob("*.txt"))


@pytest.fixture(params=GOLDEN_CASES, ids=lambda path: path.stem)
def golden(request):
    raw = _read(request.param)
    return raw, _state(raw)


# ------------------------------------------------------------------ ④⑤⑦ 逐项 vs golden
def test_local_vs_golden(golden):
    """④ 逐物种局域项：``S_κ`` 各自单位权重、对角用逐物种 ``E_loc,κ``（G=0 陷阱）。"""
    raw, state = golden
    terms = calc_stress_species_terms(
        state, state["g_cart"], state["rho_g"], state["k_states"], state["volume"],
        state["cutoff"])
    _penalty("local", voigt(terms["local"]), _array(raw, "analytic_local", 6),
             _array(raw, "fd_local", 6))


def test_nlcc_vs_golden(golden):
    """⑦ NLCC 逐物种求和；``h_si_triclinic`` 里 H 无芯密度 ⇒ 必须跳过（不报错）。"""
    raw, state = golden
    terms = calc_stress_species_terms(
        state, state["g_cart"], state["rho_g"], state["k_states"], state["volume"],
        state["cutoff"])
    _penalty("nlcc", voigt(terms["nlcc"]), _array(raw, "analytic_nlcc", 6),
             _array(raw, "fd_nlcc", 6))


def test_nonlocal_vs_golden(golden):
    """⑤ KB 非局域逐物种求和：每物种只喂自己原子子集，``becp`` 列序与该物种 ``C_κ`` 一致。"""
    raw, state = golden
    terms = calc_stress_species_terms(
        state, state["g_cart"], state["rho_g"], state["k_states"], state["volume"],
        state["cutoff"])
    _penalty("nonlocal", voigt(terms["nonlocal_kb"]),
             _array(raw, "analytic_nonlocal", 6), _array(raw, "fd_nonlocal", 6))


@pytest.mark.parametrize("path", GOLDEN_CASES, ids=lambda path: path.stem)
def test_nonlocal_sum_is_mirrored_on_both_triangles(path):
    """⑤ 逐物种累加继承镜像填充：``_sum_nonlocal`` 的 ``(3, 3)`` 必须对称。

    修复前每个物种只给上三角贡献，累加后下三角整体为零（BL-stress-voigt-symmetric-fill）；
    两个 golden 构型都有非零剪切分量，故本断言同时钉住"有区分度"。
    """
    raw = _read(path)
    state = _state(raw)
    matrix = calc_stress_species_terms(
        state, state["g_cart"], state["rho_g"], state["k_states"], state["volume"],
        state["cutoff"])["nonlocal_kb"]
    assert np.array_equal(matrix, matrix.T)
    off_diagonal = max(
        abs(matrix[row, column]) for row, column in ((0, 1), (0, 2), (1, 2)))
    assert off_diagonal > 1e-6, f"该 golden 应有非零剪切分量，实测最大 {off_diagonal:.3e}"


def test_three_terms_total_vs_golden(golden):
    """三项之和：逐物种累加后与 golden 总装（及 golden 自身 FD 之和）一致。"""
    raw, state = golden
    terms = calc_stress_species_terms(
        state, state["g_cart"], state["rho_g"], state["k_states"], state["volume"],
        state["cutoff"])
    total = terms["local"] + terms["nlcc"] + terms["nonlocal_kb"]
    _penalty("total", voigt(total), _array(raw, "analytic_total", 6),
             _array(raw, "fd_total", 6))


def test_shared_density_terms_ignore_species_split(golden):
    """②③ 与 ① 只依赖总密度 / 逐 k 波函数：多物种状态里逐位等于公开分项核的直算值。"""
    _raw, state = golden
    stress = calc_stress_analytic(state)
    assert np.array_equal(
        stress.kinetic, calc_stress_kinetic_analytic(state["k_states"], state["volume"]))
    assert np.array_equal(
        stress.hartree,
        calc_stress_hartree_analytic(state["rho_g"], state["g_cart"], state["volume"]))
    # 无 rho_grid ⇒ XC 项留零；无 cell/charges ⇒ Ewald 留零（"键缺失即跳过"契约不变）。
    assert np.array_equal(stress.xc, np.zeros((3, 3)))
    assert np.array_equal(stress.ewald, np.zeros((3, 3)))


def test_dispatch_through_calc_stress_analytic(golden):
    """``calc_stress_analytic`` 的 ④⑤⑦ 分派与直接调驱动层逐位相同（分派只搬入参）。"""
    raw, state = golden
    stress = calc_stress_analytic(state)
    direct = calc_stress_species_terms(
        state, state["g_cart"], state["rho_g"], state["k_states"], state["volume"],
        state["cutoff"])
    for name in ("local", "nonlocal_kb", "nlcc"):
        assert np.array_equal(getattr(stress, name), direct[name]), name
    _penalty("dispatched local", voigt(stress.local), _array(raw, "analytic_local", 6))


# ----------------------------------------------------- 逐物种结构因子与"无芯物种跳过"
def test_per_species_structure_factors_match_golden(golden):
    """``S_κ`` = 该物种原子子集的**单位权重**结构因子；求和 = 全原子无权 ``S(G)``。"""
    raw, state = golden
    factors = species_structure_factors(
        state["g_cart"], state["positions"], state["species_index"], len(state["species"]))
    for kappa, factor in enumerate(factors):
        _penalty(f"S_{kappa}", factor,
                 _array(raw, f"species_{kappa}_structure_factor", state["g_cart"].shape[0],
                        complex_=True))
    total = calc_structure_factor(state["g_cart"], state["positions"])
    assert np.allclose(sum(factors), total, rtol=0.0, atol=1e-14)
    # G = 0 处 S_κ 恰为该物种原子数（单位权重的可判定性锚点）。
    zero = np.flatnonzero(np.all(state["g_cart"] == 0.0, axis=1))
    if zero.size:
        counts = np.bincount(state["species_index"], minlength=len(state["species"]))
        for kappa, factor in enumerate(factors):
            assert factor[zero[0]] == pytest.approx(complex(counts[kappa]), abs=1e-12)


def test_coreless_species_is_skipped_not_fatal(golden):
    """无芯密度物种（H）贡献 0、不抛错：只留它时 ⑦ 为**零矩阵**，全体 ⑦ = 有芯物种之和。"""
    raw, state = golden
    coreless = [
        kappa for kappa, bag in enumerate(state["species"]) if bag["core_radial"] is None
    ]
    if not coreless:
        pytest.skip("该 golden 的两个物种都有芯密度（跳过语义由另一用例覆盖）")
    kappa = coreless[0]
    only_coreless = {
        **state,
        "species": [state["species"][kappa]],
        "species_index": np.zeros(state["positions"].shape[0], dtype=np.int64),
    }
    terms = calc_stress_species_terms(
        only_coreless, state["g_cart"], state["rho_g"], state["k_states"],
        state["volume"], state["cutoff"])
    assert np.array_equal(terms["nlcc"], np.zeros((3, 3)))
    # 全体 ⑦ 与"逐物种各算一次再相加（只累有芯物种）"逐位一致：跳过的物种不进任何求和。
    factors = species_structure_factors(
        state["g_cart"], state["positions"], state["species_index"], len(state["species"]))
    expected = np.zeros((3, 3))
    for factor, bag in zip(factors, state["species"]):
        if bag["core_radial"] is None:
            continue
        expected += calc_stress_analytic(_flat_nlcc(bag, factor, state)).nlcc
    full = calc_stress_species_terms(
        state, state["g_cart"], state["rho_g"], state["k_states"], state["volume"],
        state["cutoff"])
    assert np.array_equal(full["nlcc"], expected)
    _penalty("nlcc", voigt(full["nlcc"]), _array(raw, "analytic_nlcc", 6))


# ------------------------------------------------------------------- 错值变体（TrapPinning）
def test_wrong_variants_are_reconstructible_and_rejected(golden):
    """三条错法用**公开**分项核重建：与文件错值一致（1e-12），与 FD 差远大于容差。"""
    raw, state = golden
    nspecies = len(state["species"])
    factors = species_structure_factors(
        state["g_cart"], state["positions"], state["species_index"], nspecies)
    total_factor = np.sum(np.stack(factors), axis=0)
    fd_total = _array(raw, "fd_total", 6)

    # ① 局域项用总结构因子（异物种相位串进同一径向表 = 把异核当同核）。
    wrong_local = np.zeros((3, 3))
    for bag in state["species"]:
        wrong_local += calc_stress_analytic(
            _flat_local(bag, total_factor, state)).local
    _penalty("local with total S", voigt(wrong_local),
             _array(raw, "analytic_local_total_structure_factor", 6))
    assert np.max(np.abs(voigt(wrong_local) - fd_total)) > TRAP_TOL

    # ② 局域对角拿总 E_loc 传单物种核 ⇒ 对角被放大 nspecies 倍（G = 0 陷阱）。
    correct_local = calc_stress_species_terms(
        state, state["g_cart"], state["rho_g"], state["k_states"], state["volume"],
        state["cutoff"])["local"]
    wrong_diagonal = correct_local + (
        (1.0 - nspecies) * _scalar(raw, "local_energy") / state["volume"] * np.eye(3))
    _penalty("local diagonal scaled by nspecies", voigt(wrong_diagonal),
             _array(raw, "analytic_local_diagonal_nspecies", 6))
    assert np.max(np.abs(voigt(wrong_diagonal) - fd_total)) > TRAP_TOL

    # ③ 局域项之外的对照：NLCC 用总结构因子。
    wrong_nlcc = np.zeros((3, 3))
    for bag in state["species"]:
        if bag["core_radial"] is None:
            continue
        wrong_nlcc += calc_stress_analytic(_flat_nlcc(bag, total_factor, state)).nlcc
    _penalty("nlcc with total S", voigt(wrong_nlcc),
             _array(raw, "analytic_nlcc_total_structure_factor", 6))
    assert np.max(np.abs(voigt(wrong_nlcc) - fd_total)) > TRAP_TOL

    # ④ KB 项把全部原子位置喂给每个物种（物种循环但原子不分子集 ⇒ 异物种原子重复计数）。
    all_positions = state["positions"]
    wrong_kb = np.zeros((3, 3))
    for bag in state["species"]:
        wrong_kb += _nonlocal_direct(bag, all_positions, state)
    _penalty("nonlocal with all atoms", voigt(wrong_kb),
             _array(raw, "analytic_nonlocal_all_atoms", 6))
    assert np.max(np.abs(voigt(wrong_kb) - fd_total)) > TRAP_TOL

    # ⑤ KB 项只算第一个物种（漏项）——必须可与 FD 区分。
    first = 0
    subset = state["positions"][np.asarray(state["species_index"]) == first]
    wrong_first = _nonlocal_direct(state["species"][first], subset, state)
    _penalty("nonlocal first species only", voigt(wrong_first),
             _array(raw, "analytic_nonlocal_first_species_only", 6))
    assert np.max(np.abs(voigt(wrong_first) - fd_total)) > TRAP_TOL


# ------------------------------------------------------------------------------- 守卫
def _small_state():
    """瘦状态：2 个 G 点、两物种各一原子（守卫用例只碰形状/表示，不做数值判据）。"""
    species = species_tables_list(
        [read_upf(H_PP_PATH), read_upf(SI_PP_PATH)], use_nlcc=True)
    return {
        "volume": 8.0,
        "cutoff": 1.0,
        "g_cart": np.zeros((2, 3)),
        "rho_g": np.ones(2, dtype=np.complex128),
        "vxc_g": np.ones(2, dtype=np.complex128),
        "positions": np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
        "species_index": np.array([0, 1], dtype=np.int64),
        "species": species,
        "k_states": [],
    }


def test_guards_reject_mixed_representation():
    """``species`` 与扁平单物种键混写 ⇒ ValueError（两种表示会双计，不静默选边）。"""
    state = _small_state()
    state["local_radial"] = state["species"][0]["local_radial"]
    with pytest.raises(ValueError, match="flat single-species keys"):
        calc_stress_species_terms(
            state, state["g_cart"], state["rho_g"], [], state["volume"], state["cutoff"])


def test_guards_reject_bad_species_index():
    state = _small_state()
    state["species_index"] = np.array([0, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="species_index values"):
        calc_stress_species_terms(
            state, state["g_cart"], state["rho_g"], [], state["volume"], state["cutoff"])
    state = _small_state()
    state["species_index"] = np.array([0], dtype=np.int64)
    with pytest.raises(ValueError, match="does not match natom"):
        calc_stress_species_terms(
            state, state["g_cart"], state["rho_g"], [], state["volume"], state["cutoff"])
    state = _small_state()
    del state["species_index"]
    with pytest.raises(ValueError, match="needs 'species_index'"):
        calc_stress_species_terms(
            state, state["g_cart"], state["rho_g"], [], state["volume"], state["cutoff"])


def test_guards_reject_species_without_atoms():
    """``species`` 必须是"出现过的物种"一表一物：空物种意味着索引/袋序不自洽。"""
    state = _small_state()
    state["species"] = state["species"] + [dict(state["species"][0])]
    with pytest.raises(ValueError, match="have no atoms"):
        calc_stress_species_terms(
            state, state["g_cart"], state["rho_g"], [], state["volume"], state["cutoff"])


def test_guards_require_per_species_tables():
    """逐物种表只给一部分物种（漏 Si 的 KB 表）⇒ ValueError，不静默漏项。"""
    state = _small_state()
    del state["species"][1]["beta_radial"]
    with pytest.raises(ValueError, match="KB projector tables are per species"):
        calc_stress_species_terms(
            state, state["g_cart"], state["rho_g"], [], state["volume"], state["cutoff"])
    state = _small_state()
    del state["species"][1]["local_radial"]
    with pytest.raises(ValueError, match="local radial tables are per species"):
        calc_stress_species_terms(
            state, state["g_cart"], state["rho_g"], [], state["volume"], state["cutoff"])


# --------------------------------------------------------------- 适配器（视图 → state）
class _StubSession:
    """适配器读取的**视图面**最小实现（零物理量：密度全 0、波函数全 0）。

    只用于验证 `stress_state_from_reference` 的分支与键集合，不承担任何数值判据；
    ``map_density`` 的行序与 :func:`enumerate_planewaves` 的 FFT 频率序一致（真实 Session 的
    倒空间行序就是这套 Miller 三元组的 C-order 重算，见 ``adm.session._layout.density_g_rows``）。
    """

    def __init__(self, cell, cutoff, positions, charges):
        self._pws = enumerate_planewaves(cell, cutoff)
        self._positions = np.asarray(positions, dtype=np.float64)
        self._charges = np.asarray(charges, dtype=np.float64)
        self.ngrid_x, self.ngrid_y, self.ngrid_z = self._pws["grid_shape"]

    @property
    def volume(self):
        return float(self._pws["volume"])

    def lattice(self):
        return np.asarray(self._pws["cell"]).ravel()

    def charges(self):
        return self._charges

    def positions(self):
        return self._positions.ravel()

    def rho_g(self):
        return np.zeros(int(self._pws["npt"]), dtype=np.complex128)

    def rho_grid(self):
        return np.zeros(int(self._pws["npt"]), dtype=np.float64)

    def map_density(self):
        return SimpleNamespace(
            g_index_grid=np.arange(int(self._pws["npt"]), dtype=np.int32),
            g_miller_index=self._pws["integer_triples"],
        )

    def wfc(self, _ik):
        return np.zeros((2, self._pws["ng"]), dtype=np.complex128)

    def g_shifted(self, _ik):
        return np.asarray(self._pws["g_cart"][self._pws["sphere_index"]])


def _reference_stub(pp_paths, species_index=None, cutoff=4.0):
    return {
        "config": {
            "pp_paths": [str(path) for path in pp_paths],
            "species_index": np.asarray(species_index if species_index is not None else
                                        range(len(pp_paths)), dtype=np.int64),
            "cutoff_hartree": cutoff,
        },
        "occupation": [np.array([1.0, 0.5])],
        "kpoints": {"weights": np.array([1.0])},
        "rho_spin": None,
    }


def _stub_cell():
    return np.array([[6.0, 0.0, 0.0], [0.4, 6.5, 0.0], [0.15, 0.3, 7.0]])


def test_adapter_emits_species_bags_for_multiple_species():
    """多物种 ⇒ ``species`` + ``species_index``，且**没有**任何扁平单物种键（禁混写）。"""
    cell = _stub_cell()
    positions = np.array([[0.0, 0.0, 0.0], [0.27, 0.33, 0.41]]) @ cell
    session = _StubSession(cell, 4.0, positions, [1.0, 4.0])
    state = stress_state_from_reference(
        session, _reference_stub([H_PP_PATH, SI_PP_PATH], [0, 1]), use_nlcc=False)
    assert len(state["species"]) == 2
    assert state["species_index"].tolist() == [0, 1]
    assert not set(TABULAR_KEYS) & set(state)
    assert state["species"][0]["symbol"] == "H"
    assert state["species"][0]["core_radial"] is None  # use_nlcc=False
    assert state["species"][1]["valence_charge"] == pytest.approx(4.0)
    # 共享键（总密度/逐原子电荷/波函数）两种口径一致。
    assert state["charges"].tolist() == [1.0, 4.0]
    assert state["g_cart"].shape == (enumerate_planewaves(cell, 4.0)["ng"], 3)


def test_adapter_keeps_flat_keys_for_single_species():
    """单物种（零 churn）：既有扁平键、无 ``species``/``species_index``，可直喂组装。"""
    cell = _stub_cell()
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    # 截断抬高只为让 state 里的 Ewald 参考（``ewald_reference`` 内部选 α）落在可解区间：
    # 4 Ha + Q = 8 会把 α 压到 ~0.1 的边界（``_select_alpha`` 的步长漂移）。
    session = _StubSession(cell, 12.0, positions, [4.0, 4.0])
    state = stress_state_from_reference(
        session, _reference_stub([SI_PP_PATH], [0, 0], cutoff=12.0), use_nlcc=False)
    assert "species" not in state and "species_index" not in state
    assert set(flat_species_tables(read_upf(SI_PP_PATH), use_nlcc=False)) <= set(state)
    assert "core_radial" not in state  # use_nlcc=False ⇒ 不算该键
    stress = calc_stress_analytic(state)
    assert np.all(np.isfinite(stress.total))
    assert np.abs(stress.ewald).max() > 0.0  # Ewald 参考确实算出来了（不是空项）


# ------------------------------------------------------------------------ 全 SCF 闭环
def _loop_config(cell, symbols, fractional, cutoff, pp_paths):
    return {
        "cell": np.asarray(cell, dtype=np.float64),
        "atoms": {"symbols": list(symbols),
                  "positions": np.asarray(fractional, dtype=np.float64),
                  "fractional": True},
        "kmesh": [1, 1, 1],
        "cutoff": float(cutoff),
        "xc": "lda_pz",
        "pp_path": [str(path) for path in pp_paths],
    }


#: 偶数电子的多物种闭环构型（H+Si 是 5 个价电子，``nspin=1`` 闭壳层直接拒绝：自旋应力归 18e）。
LOOP_CONFIGS = {
    # 6 个价电子（H + H + Si）：H 物种无芯密度 + Ewald 混合电荷 Z = [1, 1, 4]；
    # 参考 SCF 38 代 / 2.3 s（紧口径 tol_drho = 1e-11）。
    "h_h_si": _loop_config(
        np.diag([4.0, 4.0, 4.0]), ["H", "H", "Si"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]], 15.0,
        [H_PP_PATH, SI_PP_PATH]),
    # 8 个价电子（C + Si）闪锌矿位：两物种都有芯密度与不同局域势/KB 投影子（C: 2+6 列、
    # Si: 1+3 列 ⇒ 逐物种 becp 列秩不同）；参考 SCF 27 代 / 1.0 s。
    "c_si_zincblende": _loop_config(
        np.array([[0.0, 1.7835, 1.7835],
                  [1.7835, 0.0, 1.7835],
                  [1.7835, 1.7835, 0.0]]), ["C", "Si"],
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], 20.0,
        [C_PP_PATH, SI_PP_PATH]),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(LOOP_CONFIGS), ids=sorted(LOOP_CONFIGS))
def test_validate_stress_fd_multispecies_closed_loop(name):
    """``validate_stress_fd`` 的多物种闭环：解析 vs 全 SCF FD ≤ 1e-3（六分量全查）。"""
    result = validate_stress_fd(
        LOOP_CONFIGS[name], step_strain=STRAIN_STEP, components=(0, 1, 2, 3, 4, 5),
        scf_kwargs=dict(TIGHT_SCF))
    deviation = result.max_abs_deviation_hartree_per_bohr3
    assert result.passed, f"{name}: max|analytic-fd| = {deviation:.3e} >= {LOOP_TOL:.1e}"
    assert deviation <= LOOP_TOL
    # 残差不为零：两条腿枚举的 G 球不同（硬截断壳层跳变的工程偏差，非公式误差）。
    assert deviation > 0.0
    metadata = result.to_metadata()
    assert metadata["system"]["symbols"] == [
        str(symbol) for symbol in LOOP_CONFIGS[name]["atoms"]["symbols"]]
    assert metadata["system"]["nlcc_included"] is False
    assert metadata["verification"]["passed"] is True
    assert len(metadata["system"]["pseudopotential"]) == 2  # 逐物种 UPF 名（不是重复的同一个）
