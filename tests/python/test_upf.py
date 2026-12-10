"""UPF v2 解析器自测（任务卡 wave-2/02、wave-2/04、wave-2/06、wave-2/07）。

被测：``python/adm/io/upf.py``（Python 先行 IO，ADR-0017 step2/3）。
期望值全部取自 docs/design/pp-data.md / tests/data/README.md 的实测格式事实（不是解析器自证）；
wave-2/06 的单位事实取自 docs/tasks/wave-0/08-report-upf-local-nlcc-units.md（PP_LOCAL=Ry、
PP_NLCC=Bohr⁻³ 体密度、PP_RHOATOM=4πr²ρ 径向密度）；
wave-2/07 的单位事实取自 docs/tasks/wave-0/07-report-upf-units.md（PP_DIJ/total_psenergy/
PP_CHI pseudo_energy = Ry；PP_BETA=r·β(r)、PP_CHI=r·R(r) 的 r× 长度约定）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_upf.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
# adm 目前无 __init__.py（packages 布局由绑定卡定），此处直接暴露 python/ 作命名空间包根。
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import calc_rho_from_rhoatom, read_upf  # noqa: E402  (须在 sys.path 修正后导入)

DATA_DIR = REPO_ROOT / "tests" / "data"
LDA_FILE = DATA_DIR / "Si.pz-n-nc.UPF"
PBE_FILE = DATA_DIR / "Si_ONCV_PBE-1.0.upf"

#: pp-data.md 实测事实：LDA/PZ (TM, NC) 与 PBE (ONCV, NC)，均 z_valence=4。
CASES = {
    "lda_tm": {
        "file": LDA_FILE,
        "functional": "LDA",
        "mesh_size": 1141,
        "number_of_proj": 2,
        "number_of_wfc": 2,
        "angular_momenta": [0, 1],
        "labels": ["3S", "3P"],
        "core_correction": True,
        "cutoff_radius": 1.8,
        # ‖rβ‖ = sqrt(∫(r·β)²dr) 实测：TM 的 β 未归一（≈3.45/4.0），见 wave-0/07
        "beta_radial_norm": [3.447894793172745, 4.018677974711133],
        "chi_normalized": True,
    },
    "pbe_oncv": {
        "file": PBE_FILE,
        "functional": "PBE",
        "mesh_size": 602,
        "number_of_proj": 4,
        "number_of_wfc": 0,
        "angular_momenta": [0, 0, 1, 1],
        "labels": [None, None, None, None],
        "core_correction": False,
        "cutoff_radius": 3.59,
        # ONCV 的 β 归一化到 ‖rβ‖ = 1（D_ij 即能量移）
        "beta_radial_norm": [1.0, 1.0, 1.0, 1.0],
        "chi_normalized": False,  # ONCV 样本 PP_PSWFC 为空
    },
}


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request):
    facts = CASES[request.param]
    return request.param, facts, read_upf(facts["file"])


def _mutated(tmp_path, source, old, new):
    """把真实文件的一段文本替换后写入临时文件（容差/报错用例用真实数据构造）。"""
    text = source.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"mutation anchor {old!r} occurs {text.count(old)} times"
    target = tmp_path / source.name
    target.write_text(text.replace(old, new), encoding="utf-8")
    return target


def _drop_section(text, tag):
    return re.sub(rf"\s*<{tag}\b.*?</{tag}>", "", text, flags=re.S)


def _raw_section(source, tag):
    """直接从文件文本取某单值数组段的**字面值**（不经解析器），用于校验边界换算。"""
    text = source.read_text(encoding="utf-8")
    match = re.search(rf"<{tag}\b[^>]*>(.*?)</{tag}>", text, flags=re.S)
    assert match is not None, f"{source.name}: no <{tag}> section"
    return np.array(match.group(1).split(), dtype=np.float64)


def _raw_attributes(source, name):
    """直接从文件文本取某属性的全部字面值（不经解析器），保持文件出现次序。"""
    text = source.read_text(encoding="utf-8")
    found = re.findall(rf"""{name}\s*=\s*("([^"]*)"|'([^']*)')""", text)
    assert found, f"{source.name}: no {name!r} attribute"
    return np.array([(double or single).strip() for _, double, single in found], dtype=np.float64)


# --------------------------------------------------------------------------- #
# 正常路径：两个 Si 文件
# --------------------------------------------------------------------------- #


def test_top_level_keys(case):
    _, _, parsed = case
    assert set(parsed) == {
        "path",
        "upf_version",
        "header",
        "mesh",
        "local",
        "nlcc",
        "nonlocal",
        "pswfc",
        "rhoatom",
        "units",
    }


def test_root_version_and_element(case):
    _, _, parsed = case
    assert parsed["upf_version"] == "2.0.1"  # v2.0.1 根标签（pp-data.md）
    assert parsed["header"]["element"] == "Si"


def test_header_core_fields(case):
    _, facts, parsed = case
    header = parsed["header"]
    assert header["z_valence"] == 4.0  # Si 3s2 3p2；非 zed=14
    assert header["pseudo_type"] == "NC"
    assert header["functional"] == facts["functional"]
    assert header["mesh_size"] == facts["mesh_size"]
    assert header["number_of_proj"] == facts["number_of_proj"]
    assert header["number_of_wfc"] == facts["number_of_wfc"]
    assert header["is_ultrasoft"] is False
    assert header["is_paw"] is False
    assert header["core_correction"] is facts["core_correction"]
    assert header["relativistic"] == "scalar"


def test_header_numeric_types(case):
    _, _, parsed = case
    header = parsed["header"]
    for key in ("z_valence", "total_psenergy"):
        assert isinstance(header[key], float)
    for key in ("mesh_size", "number_of_proj", "number_of_wfc", "l_max"):
        assert isinstance(header[key], int)


def test_mesh_grid(case):
    _, facts, parsed = case
    mesh = parsed["mesh"]
    size = facts["mesh_size"]
    assert mesh["r"].shape == (size,)
    assert mesh["rab"].shape == (size,)
    assert mesh["r"].dtype == np.float64
    assert mesh["rab"].dtype == np.float64
    assert np.all(np.diff(mesh["r"]) > 0.0)  # 径向网格单调递增
    assert np.all(mesh["rab"] > 0.0)  # 积分权重为正


def test_mesh_optional_attributes(case):
    name, _, parsed = case
    mesh = parsed["mesh"]
    if name == "lda_tm":  # TM 型写出 dx/xmin/rmax/zmesh
        assert mesh["dx"] == pytest.approx(0.0125)
        assert mesh["xmin"] == pytest.approx(-7.0)
        assert mesh["rmax"] == pytest.approx(100.0)
        assert mesh["zmesh"] == pytest.approx(14.0)
    else:  # ONCV 的 PP_MESH 无属性 -> 缺失记 None（不臆造）
        assert mesh["dx"] is None
        assert mesh["zmesh"] is None


def test_beta_projectors(case):
    _, facts, parsed = case
    betas = parsed["nonlocal"]["beta"]
    assert len(betas) == facts["number_of_proj"]
    assert [beta["index"] for beta in betas] == list(range(1, len(betas) + 1))
    assert [beta["angular_momentum"] for beta in betas] == facts["angular_momenta"]
    assert [beta["label"] for beta in betas] == facts["labels"]
    for beta in betas:
        assert beta["radial"].shape == (facts["mesh_size"],)
        assert beta["radial"].dtype == np.float64
        assert beta["cutoff_radius"] == pytest.approx(facts["cutoff_radius"])


def test_dij_matrix(case):
    _, facts, parsed = case
    dij = parsed["nonlocal"]["dij"]
    nproj = facts["number_of_proj"]
    assert dij.shape == (nproj, nproj)
    assert np.allclose(dij, dij.T)  # D_ij 对称
    assert np.all(np.diag(dij) > 0.0)


def test_pswfc(case):
    _, facts, parsed = case
    chis = parsed["pswfc"]
    assert len(chis) == facts["number_of_wfc"]
    if chis:
        assert [chi["angular_momentum"] for chi in chis] == facts["angular_momenta"]
        for chi in chis:
            assert chi["radial"].shape == (facts["mesh_size"],)
            assert chi["occupation"] == pytest.approx(2.0)


def test_rhoatom_normalization(case):
    name, _, parsed = case
    rhoatom = parsed["rhoatom"]
    assert rhoatom is not None
    assert rhoatom.shape == (parsed["header"]["mesh_size"],)
    assert np.all(rhoatom >= 0.0)
    # rhoatom = 4πr²ρ(r) -> ∫rhoatom dr = z_valence（ONCV 表为粗 0.01 网格，容差放宽 2%）
    tol = 1e-6 if name == "lda_tm" else 2e-2
    assert np.sum(rhoatom * parsed["mesh"]["rab"]) == pytest.approx(4.0, rel=tol)


def test_local_potential(case):
    # PP_LOCAL 两个 Si 文件都有：长度必须等于 mesh_size，输出单位 Hartree（Ry 已 /2）
    _, facts, parsed = case
    local = parsed["local"]
    assert local is not None
    assert local.shape == (facts["mesh_size"],)
    assert local.dtype == np.float64
    assert local.flags["C_CONTIGUOUS"]
    assert np.all(np.isfinite(local))
    assert np.any(local != 0.0)  # 非全零占位


def test_nlcc_presence_follows_file(case):
    # PP_NLCC 只有芯修正的赝势才有：TM(pz-n-nc, core_correction=T) 有，ONCV 段本身缺失 -> None
    name, facts, parsed = case
    nlcc = parsed["nlcc"]
    if facts["core_correction"]:
        assert nlcc is not None
        assert nlcc.shape == (facts["mesh_size"],)
        assert nlcc.dtype == np.float64
        assert np.all(np.isfinite(nlcc))
        assert np.all(nlcc >= 0.0)  # 芯密度非负
    else:
        assert nlcc is None, f"{name}: no PP_NLCC section in file, must not be invented"


# --------------------------------------------------------------------------- #
# 单位边界（wave-2/06）：PP_LOCAL Ry->Ha 换算、密度约定区分、N_core sanity
# --------------------------------------------------------------------------- #


def test_units_metadata_matches_contract(case):
    # 输出自带单位契约：能量量给出内部单位 Hartree（已边界换算），β/χ 标注 r× 长度约定
    _, _, parsed = case
    units = parsed["units"]
    assert units["local"] == "hartree"  # 边界已换算，不是文件字面 Ry
    assert units["nonlocal.dij"] == "hartree"
    assert units["header.total_psenergy"] == "hartree"
    assert units["pswfc.eigenvalue"] == "hartree"
    assert units["nlcc"] == "bohr^-3"  # 体密度
    assert units["rhoatom"] == "bohr^-1"  # 4πr²ρ 径向密度
    assert units["mesh.r"] == "bohr" and units["mesh.rab"] == "bohr"
    for key in ("nonlocal.beta.radial", "pswfc.radial"):
        assert units[key] == "r-times-radial"  # 保持 r× 约定，不由本层换算
    assert not any("pending" in value for value in units.values())


def test_local_converted_from_rydberg(case):
    # 独立从文件文本取 PP_LOCAL 字面值（不经解析器）：输出必须恰为 raw/2（Ry->Ha）
    name, _, parsed = case
    raw = _raw_section(CASES[name]["file"], "PP_LOCAL")
    local = parsed["local"]
    assert raw.shape == local.shape
    assert np.allclose(local, raw * 0.5, rtol=0.0, atol=0.0)
    assert not np.allclose(local, raw)  # 确实换算了，不是原样透传


def test_local_asymptotic_hartree(case):
    # 渐近 r->∞: V_loc = -Z_val/r (Hartree)；文件里是 -2·Z_val/r (Ry)
    name, _, parsed = case
    r = parsed["mesh"]["r"]
    z_valence = parsed["header"]["z_valence"]
    expected = -z_valence / r[-1]
    # ONCV 粗表末端 6.01 Bohr 处仍有表值离散误差 -> 1e-5
    tol = 1e-9 if name == "lda_tm" else 1e-5
    assert parsed["local"][-1] == pytest.approx(expected, rel=tol)


# --------------------------------------------------------------------------- #
# 单位边界（wave-2/07）：PP_DIJ / total_psenergy / pswfc eigenvalue 的 Ry->Ha；
# β/χ 保持 r× 长度约定（不换算），用归一化实测区分 TM 与 ONCV 口径
# --------------------------------------------------------------------------- #


def test_dij_converted_from_rydberg(case):
    # PP_DIJ 是能量量（Ry）：输出必须逐点恰为 raw/2，不得原样透传
    name, _, parsed = case
    raw = _raw_section(CASES[name]["file"], "PP_DIJ")
    dij = parsed["nonlocal"]["dij"]
    assert np.allclose(dij, raw.reshape(dij.shape) * 0.5, rtol=0.0, atol=0.0)
    assert not np.allclose(dij, raw.reshape(dij.shape))  # 确实换算了
    assert np.all(np.isfinite(dij))


def test_total_psenergy_converted_from_rydberg(case):
    # total_psenergy（Ry）-> Hartree：逐文件与字面值对照（ONCV 字面值带前导空白）
    name, _, parsed = case
    raw = _raw_attributes(CASES[name]["file"], "total_psenergy")
    assert raw.shape == (1,)
    assert parsed["header"]["total_psenergy"] == pytest.approx(raw[0] * 0.5, rel=0.0, abs=0.0)
    # 量级 sanity：Si 赝原子（4 价电子）总能量在 Hartree 下应为个位数负值
    assert -10.0 < parsed["header"]["total_psenergy"] < -1.0


def test_pswfc_eigenvalue_converted_from_rydberg(case):
    # PP_CHI 的 pseudo_energy（Ry）-> eigenvalue（Hartree）：逐个数、逐点 == raw/2
    name, facts, parsed = case
    chis = parsed["pswfc"]
    if not facts["chi_normalized"]:  # ONCV 样本无 PP_PSWFC 内容
        assert chis == []
        return
    raw = _raw_attributes(CASES[name]["file"], "pseudo_energy")
    assert len(chis) == raw.size
    for chi, raw_value in zip(chis, raw):
        assert isinstance(chi["eigenvalue"], float)
        assert chi["eigenvalue"] == pytest.approx(raw_value * 0.5, rel=0.0, abs=0.0)
        assert chi["eigenvalue"] < 0.0  # 束缚态本征值（Hartree，负数）


def test_chi_normalized(case):
    # PP_CHI = r·R(r)：∫χ²dr = 1（测度只有 dr，正说明表里含 r 因子）
    name, _, parsed = case
    chis = parsed["pswfc"]
    r = parsed["mesh"]["r"]
    rab = parsed["mesh"]["rab"]
    if not chis:
        assert parsed["header"]["number_of_wfc"] == 0
        return
    for chi in chis:
        assert np.sum(chi["radial"] ** 2 * rab) == pytest.approx(1.0, rel=1e-9)
        # R(r) = chi/r 在 r>0 处可用；r=0 表值随 r 线性趋零（含 r 因子的判据）
        finite = r > 0.0
        bulk = chi["radial"][finite] / r[finite]
        assert np.all(np.isfinite(bulk))
        # χ 在原点附近非零且约为零（r·R），量级远小于 1
        assert abs(chi["radial"][0]) < 0.1


def test_beta_radial_norm_distinguishes_convention(case):
    # PP_BETA = r·β(r)（未换算）：∫(rβ)²dr = 1 仅对 ONCV 成立；
    # TM/Espresso 的 β 未归一（‖rβ‖≈3.45/4.0），故 D_ij 量级差是归一化约定差、非单位差。
    name, facts, parsed = case
    r = parsed["mesh"]["r"]
    rab = parsed["mesh"]["rab"]
    norms = [np.sqrt(np.sum(beta["radial"] ** 2 * rab)) for beta in parsed["nonlocal"]["beta"]]
    # ONCV 样本是 0.01 Bohr 均匀粗表，归一化精度只到 1e-7；TM 对数网格到 1e-11
    tol = 1e-9 if name == "lda_tm" else 1e-5
    assert norms == pytest.approx(facts["beta_radial_norm"], rel=tol)
    if name == "pbe_oncv":
        assert all(abs(norm - 1.0) < 1e-6 for norm in norms)  # ONCV 归一化
    else:
        assert all(norm > 3.0 for norm in norms)  # TM 未归一
        # R(r) = beta/r：同样只有 r>0 可用，且首点随 r 趋零
        finite = r > 0.0
        assert np.all(np.isfinite(parsed["nonlocal"]["beta"][0]["radial"][finite] / r[finite]))


def test_nlcc_is_bulk_density_not_radial():
    # 约定区分：nlcc 在 r->0 处不消失（体密度），若误存成 4πr²ρ 则首点必随 r² 趋零。
    parsed = read_upf(LDA_FILE)
    nlcc = parsed["nlcc"]
    r = parsed["mesh"]["r"]
    inner = r < 1e-3
    assert inner.sum() >= 5
    # 体密度在原点是有限非零且几乎平坦；4πr²ρ 会从 ~1e-7 量级起步
    assert nlcc[inner][0] == pytest.approx(nlcc[inner][-1], rel=1e-6)
    assert nlcc[0] > 0.1
    # 两种约定的积分相差多个量级（bulk: 4π∫r²ρ dr；radial: ∫ρ dr）
    measure_bulk = 4.0 * np.pi * np.sum(r**2 * nlcc * parsed["mesh"]["rab"])
    measure_radial = np.sum(nlcc * parsed["mesh"]["rab"])
    assert measure_bulk > 3.0 * measure_radial


def test_nlcc_ncore_integral_measured_against_core_charge():
    # N_core = 4π∫ r²ρ_c·rab dr（wave-0/08 的 sanity 公式）。
    # 实测该 Si/TM 文件给出 1.69761，**不是** Z−Z_val = 14−4 = 10（偏差见
    # docs/design/upf-parser.md §10 的开放问题）：此处钉住实测值以防漂移，
    # 同时显式断言它与 10 不符，避免用未核实的目标值掩盖数据事实。
    parsed = read_upf(LDA_FILE)
    r = parsed["mesh"]["r"]
    n_core = 4.0 * np.pi * np.sum(r**2 * parsed["nlcc"] * parsed["mesh"]["rab"])
    assert n_core == pytest.approx(1.6976102075278008, rel=1e-9)
    core_by_header = 14 - parsed["header"]["z_valence"]  # zed=14（PP_INFO）− z_valence=4
    assert core_by_header == 10.0
    assert n_core != pytest.approx(core_by_header, rel=0.5)


def test_rhoatom_radial_density_and_recovery_helper(case):
    # rhoatom = 4πr²ρ（径向约定）；helper 恢复体密度后 4π∫r²ρ·rab dr 必须回到 z_valence
    name, _, parsed = case
    r = parsed["mesh"]["r"]
    rab = parsed["mesh"]["rab"]
    rhoatom = parsed["rhoatom"]
    bulk = calc_rho_from_rhoatom(r, rhoatom)
    assert bulk.shape == rhoatom.shape
    assert np.all(np.isfinite(bulk))
    assert np.all(bulk >= 0.0)
    tol = 1e-9 if name == "lda_tm" else 2e-2
    assert 4.0 * np.pi * np.sum(r**2 * bulk * rab) == pytest.approx(4.0, rel=tol)
    # 与 rhoatom 的差异就是 4πr² 因子（不能与 nlcc 的体密度约定互换）
    finite = r > 0.0
    assert np.allclose(rhoatom[finite] / bulk[finite], 4.0 * np.pi * r[finite] ** 2)


def test_rhoatom_helper_zero_radius_is_finite():
    # ONCV 表首点 r=0：4πr²=0，helper 不能返回 inf/nan
    parsed = read_upf(PBE_FILE)
    assert parsed["mesh"]["r"][0] == 0.0
    bulk = calc_rho_from_rhoatom(parsed["mesh"]["r"], parsed["rhoatom"])
    assert bulk[0] == 0.0 and np.all(np.isfinite(bulk))


def test_rhoatom_helper_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape"):
        calc_rho_from_rhoatom(np.linspace(0.0, 1.0, 4), np.zeros(3))


def test_absent_local_and_nlcc_are_none_not_error(tmp_path):
    # 可选段：缺失记 None，其余字段照常解析（不静默错、也不整体失败）
    text = LDA_FILE.read_text(encoding="utf-8")
    text = _drop_section(text, "PP_NLCC")
    text = _drop_section(text, "PP_LOCAL")
    path = tmp_path / "no_local_nlcc.UPF"
    path.write_text(text, encoding="utf-8")
    parsed = read_upf(path)
    assert parsed["local"] is None
    assert parsed["nlcc"] is None
    assert parsed["header"]["z_valence"] == 4.0
    assert parsed["rhoatom"] is not None


def test_local_size_mismatch_raises(tmp_path):
    # 段存在但长度与 mesh_size 不符：必须报错（存在即须可用）
    path = _mutated(
        tmp_path, LDA_FILE, '<PP_LOCAL type="real" size="1141"', '<PP_LOCAL type="real" size="1140"'
    )
    with pytest.raises(ValueError, match="PP_LOCAL"):
        read_upf(path)


def test_nlcc_non_numeric_raises(tmp_path):
    anchor = '  <PP_NLCC type="real" size="1141" columns="4">\n 5.389393434740342E-001'
    replacement = '  <PP_NLCC type="real" size="1141" columns="4">\n bad-number'
    path = _mutated(tmp_path, LDA_FILE, anchor, replacement)
    with pytest.raises(ValueError, match="PP_NLCC"):
        read_upf(path)


def test_arrays_consumable_by_numpy(case):
    _, _, parsed = case
    radial = parsed["mesh"]["r"]
    rab = parsed["mesh"]["rab"]
    beta0 = parsed["nonlocal"]["beta"][0]["radial"]
    # 常见内核消费路径：加权内积、插值、矩阵拼接（要求连续 float64）
    assert radial.flags["C_CONTIGUOUS"] and rab.flags["C_CONTIGUOUS"]
    assert np.dot(beta0, beta0 * rab) > 0.0
    # 插值到统一点火半径：结果必须是有限标量（板外为 0 的约定由消费方决定）
    probe = np.interp(0.5, radial, parsed["rhoatom"])
    assert np.isfinite(probe) and probe >= 0.0
    stacked = np.vstack([beta["radial"] for beta in parsed["nonlocal"]["beta"]])
    assert stacked.shape == (parsed["header"]["number_of_proj"], parsed["header"]["mesh_size"])


# --------------------------------------------------------------------------- #
# 容差：z_valence 前导空白 / 科学计数法；functional 直书
# --------------------------------------------------------------------------- #


def test_z_valence_scientific_notation():
    # Si.pz-n-nc.UPF 字面值 "4.000000000000000E+000"
    assert read_upf(LDA_FILE)["header"]["z_valence"] == 4.0


def test_z_valence_leading_whitespace():
    # Si_ONCV_PBE-1.0.upf 字面值 "    4.00"
    assert read_upf(PBE_FILE)["header"]["z_valence"] == 4.0


def test_z_valence_mutation_still_parses(tmp_path):
    # 把科学计数法形式的文件改成补空格形式，两种写法必须给出同一数值
    path = _mutated(
        tmp_path, LDA_FILE, 'z_valence="4.000000000000000E+000"', 'z_valence="    4.00"'
    )
    assert read_upf(path)["header"]["z_valence"] == 4.0


def test_functional_is_literal_not_guessed(case):
    # pp-data.md 容差事实：functional 直书 "LDA"，PZ 参数化只体现在文件名/PP_INFO 文字段
    _, facts, parsed = case
    assert parsed["header"]["functional"] == facts["functional"]
    assert "PZ" not in parsed["header"]["functional"]


# --------------------------------------------------------------------------- #
# 报错：缺失 section 与格式不一致必须显式失败，不静默
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("tag", ["PP_HEADER", "PP_MESH", "PP_NONLOCAL", "PP_PSWFC"])
def test_missing_required_section_raises(tmp_path, tag):
    text = LDA_FILE.read_text(encoding="utf-8")
    if tag == "PP_HEADER":
        text = re.sub(r"<PP_HEADER\b.*?/>", "", text, flags=re.S)
    else:
        text = _drop_section(text, tag)
    path = tmp_path / f"no_{tag.lower()}.UPF"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=tag):
        read_upf(path)


def test_absent_rhoatom_is_none_not_error(tmp_path):
    # PP_RHOATOM 是可选段（任务卡"若存在"）：缺失返回 None，其它字段照常
    text = _drop_section(LDA_FILE.read_text(encoding="utf-8"), "PP_RHOATOM")
    path = tmp_path / "no_rhoatom.UPF"
    path.write_text(text, encoding="utf-8")
    parsed = read_upf(path)
    assert parsed["rhoatom"] is None
    assert parsed["header"]["z_valence"] == 4.0


def test_absent_dij_is_none_not_error(tmp_path):
    # PP_DIJ 缺失：投影子照常返回，dij 记 None（由消费方决定是否可用）
    text = _drop_section(LDA_FILE.read_text(encoding="utf-8"), "PP_DIJ")
    path = tmp_path / "no_dij.UPF"
    path.write_text(text, encoding="utf-8")
    parsed = read_upf(path)
    assert parsed["nonlocal"]["dij"] is None
    assert len(parsed["nonlocal"]["beta"]) == 2


def test_unclosed_section_raises(tmp_path):
    path = _mutated(tmp_path, LDA_FILE, "  </PP_RAB>\n", "\n")
    with pytest.raises(ValueError, match="closing tag"):
        read_upf(path)


def test_self_closing_required_section_raises(tmp_path):
    path = _mutated(tmp_path, LDA_FILE, "  <PP_PSWFC>\n", "  <PP_PSWFC/>\n")
    with pytest.raises(ValueError, match="PP_PSWFC"):
        read_upf(path)


def test_non_numeric_attribute_raises(tmp_path):
    path = _mutated(
        tmp_path, LDA_FILE, 'z_valence="4.000000000000000E+000"', 'z_valence="four"'
    )
    with pytest.raises(ValueError, match="not a number"):
        read_upf(path)


def test_dij_size_mismatch_raises(tmp_path):
    anchor = '<PP_DIJ type="real" size="4" columns="4">'
    path = _mutated(tmp_path, LDA_FILE, anchor, anchor + " 1.0")
    with pytest.raises(ValueError, match="PP_DIJ"):
        read_upf(path)


def test_unsupported_version_raises(tmp_path):
    path = _mutated(tmp_path, LDA_FILE, '<UPF version="2.0.1">', '<UPF version="1.0.0">')
    with pytest.raises(ValueError, match="version"):
        read_upf(path)


def test_non_upf_file_raises(tmp_path):
    path = tmp_path / "not_a_upf.txt"
    path.write_text("this is not a pseudopotential\n", encoding="utf-8")
    with pytest.raises(ValueError, match="UPF"):
        read_upf(path)


def test_projector_count_mismatch_raises(tmp_path):
    path = _mutated(tmp_path, LDA_FILE, 'number_of_proj="2"', 'number_of_proj="3"')
    with pytest.raises(ValueError, match="number_of_proj"):
        read_upf(path)


def test_wfc_count_mismatch_raises(tmp_path):
    path = _mutated(tmp_path, LDA_FILE, 'number_of_wfc="2"', 'number_of_wfc="1"')
    with pytest.raises(ValueError, match="number_of_wfc"):
        read_upf(path)


def test_array_size_mismatch_raises(tmp_path):
    path = _mutated(
        tmp_path, LDA_FILE, '<PP_R type="real" size="1141"', '<PP_R type="real" size="1140"'
    )
    with pytest.raises(ValueError, match="PP_R"):
        read_upf(path)


def test_broken_array_data_raises(tmp_path):
    text = LDA_FILE.read_text(encoding="utf-8").replace(
        " 6.513442611103688E-005", " not-a-number", 1
    )
    path = tmp_path / "bad_data.UPF"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="non-numeric"):
        read_upf(path)
