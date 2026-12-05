"""UPF v2 赝势文件读取（IO 层，ADR-0017 step2/3：无营养部分留 Python）。

只做格式翻译：UPF 文本 -> plain dict + numpy 数组。单位换算**只在本 I/O 边界**发生
（RULES §5）：UPF 的能量量（``PP_LOCAL``、``PP_DIJ``、``total_psenergy``、PP_CHI 的
``pseudo_energy``）是 Rydberg（e²=2），这里 /2 换成内部 Hartree（e²=1），输出即内核可
直接消费的单位。β/χ 径向表保持文件的 **r× 长度约定**（``PP_BETA`` = r·β(r)，
``PP_CHI`` = r·R(r)），不在本层换算：FT 测度属内核层（见 docs/design/upf-parser.md §10）。
逐项状态见 :data:`UNITS`。

两种密度约定**不同**，不可混用：``nlcc`` 是体密度 ρ_c（Bohr⁻³，不含 4πr²），
``rhoatom`` 是径向密度 4πr²ρ（Bohr⁻¹，用 :func:`calc_rho_from_rhoatom` 恢复体密度）。

为什么不用 XML 库：真实 UPF v2 文件的 PP_INFO 人可读区可能含未转义字符
（如生成器输入里的 ``&input``），整文件并非 well-formed XML，``xml.etree`` 直接拒绝
（tests/data/Si.pz-n-nc.UPF 即如此）。因此按标签做文本切分 + 属性正则解析。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

#: 属性 ``name="value"`` 或 ``name='value'``（UPF 生成器混用单双引号）。
_ATTR_PATTERN = re.compile(r"""([A-Za-z_][A-Za-z0-9_.\-]*)\s*=\s*("[^"]*"|'[^']*')""")

_ROOT_PATTERN = re.compile(r"<UPF(?=[\s/>])([^>]*)>")

#: UPF 的能量量用 Rydberg（e²=2），内部单位是 Hartree（e²=1）→ 边界处 /2（RULES §5）。
#: 已核实需换算的量：PP_LOCAL、PP_DIJ、``total_psenergy``、PP_CHI 的 ``pseudo_energy``。
_RYDBERG_TO_HARTREE = 0.5

#: 输出单位契约（逐键），随 :func:`read_upf` 结果的 ``units`` 键返回。
#: 数值已在本层确定的量给出内部单位；β/χ 保持文件的 r× 长度约定（换算属内核 FT 层）。
UNITS = {
    "mesh.r": "bohr",
    "mesh.rab": "bohr",
    "local": "hartree",  # PP_LOCAL 由 Ry 换算而来（已 /2）
    "nlcc": "bohr^-3",  # 芯修正体密度 ρ_c（不含 4πr²）；有效部分芯，不归一化（wave-0/09）
    "rhoatom": "bohr^-1",  # 径向密度 4πr²ρ（恢复体密度用 calc_rho_from_rhoatom）
    "nonlocal.beta.radial": "r-times-radial",  # 文件存 r·β(r)，保持约定不换算
    "nonlocal.dij": "hartree",  # PP_DIJ 由 Ry 换算而来（已 /2）
    "pswfc.radial": "r-times-radial",  # 文件存 r·R(r)，保持约定不换算
    "pswfc.eigenvalue": "hartree",  # PP_CHI pseudo_energy 由 Ry 换算而来（已 /2）
    "header.total_psenergy": "hartree",  # 由 Ry 换算而来（已 /2）
}

#: PP_HEADER 字段分类。数值字段必须能转 float/int；缺失即视为文件不合法。
_HEADER_TEXT_REQUIRED = ("element", "pseudo_type", "functional")
_HEADER_TEXT_OPTIONAL = ("relativistic", "comment", "generated", "author", "date")
_HEADER_FLOAT_REQUIRED = ("z_valence",)
_HEADER_FLOAT_OPTIONAL = ("total_psenergy", "wfc_cutoff", "rho_cutoff")
_HEADER_INT_REQUIRED = ("mesh_size", "number_of_proj")
_HEADER_INT_OPTIONAL = ("l_max", "l_max_rho", "l_local", "number_of_wfc")
_HEADER_FLAGS = (
    "is_ultrasoft",
    "is_paw",
    "is_coulomb",
    "has_so",
    "has_wfc",
    "has_gipaw",
    "paw_as_gipaw",
    "core_correction",
)


def _rydberg_to_hartree(value):
    """Ry -> Hartree（RULES §5 边界换算）。``None`` 原样返回：可选字段缺失不臆造数值。"""
    return None if value is None else value * _RYDBERG_TO_HARTREE


def read_upf(path):
    """解析 UPF v2 赝势文件，返回 dict（字段语义与单位见 docs/design/upf-parser.md）。

    Args
        path: UPF 文件路径（str 或 os.PathLike）。

    Returns
        dict，键为 ``path`` / ``upf_version`` / ``header`` / ``mesh`` / ``local`` /
        ``nlcc`` / ``nonlocal`` / ``pswfc`` / ``rhoatom`` / ``units``。

        ``local``（PP_LOCAL）与 ``nlcc``（PP_NLCC）为可选段：缺失记 ``None``。

        单位（RULES §5，全部在本次调用内确定，见 ``units``）：
        ``local``（PP_LOCAL）、``nonlocal.dij``（PP_DIJ）、``header.total_psenergy``、
        ``pswfc[].eigenvalue``（PP_CHI ``pseudo_energy``）已是 **Hartree**（文件 Ry 值 /2，
        边界换算）；``nlcc`` 是芯修正**体密度**（Bohr⁻³）；``rhoatom`` 是 **4πr²ρ 径向
        密度**（Bohr⁻¹，用 :func:`calc_rho_from_rhoatom` 恢复体密度）；``mesh`` 为
        Bohr/Bohr；``nonlocal.beta[].radial`` = r·β(r)、``pswfc[].radial`` = r·R(r)
        （文件的 r× 长度约定，**不换算**，FT 测度归内核层）。

    Raises
        ValueError: 根标签不是 UPF v2、必需 section 缺失、属性无法解析为数值、
            数组长度与声明的 size/mesh_size 不一致。**必需段的任何缺失都报错，
            不静默返回空值**；可选段缺失才记 ``None``。
    """
    source = Path(path)
    text = source.read_text(encoding="utf-8")

    version = _read_version(text, source)
    header = _read_header(text, source)
    mesh_size = header["mesh_size"]
    mesh = _read_mesh(text, header, source)
    local_part = _read_optional_array(text, "PP_LOCAL", mesh_size, source)
    if local_part is not None:  # Ry -> Ha：能量换算只在 I/O 边界（RULES §5）
        local_part = _rydberg_to_hartree(local_part)
    nlcc = _read_optional_array(text, "PP_NLCC", mesh_size, source)
    nonlocal_part = _read_nonlocal(text, header, source)
    pswfc = _read_pswfc(text, header, source)
    rhoatom = _read_rhoatom(text, header, source)

    return {
        "path": str(source),
        "upf_version": version,
        "header": header,
        "mesh": mesh,
        "local": local_part,
        "nlcc": nlcc,
        "nonlocal": nonlocal_part,
        "pswfc": pswfc,
        "rhoatom": rhoatom,
        "units": dict(UNITS),
    }


def calc_rho_from_rhoatom(r, rhoatom):
    """把 ``rhoatom``（4πr²ρ 径向约定）恢复成体密度 ρ(r)（Bohr⁻³）。

    UPF 的 ``PP_RHOATOM`` 存 4πr²ρ，而 ``PP_NLCC`` 存体密度 ρ_c（见
    docs/design/upf-parser.md §10）；两者按同一公式消费会差一个 4πr²，故给出恢复 helper。

    Args
        r: 径向网格（Bohr），与 ``rhoatom`` 同形。
        rhoatom: ``read_upf(...)["rhoatom"]``。

    Returns
        ndarray float64，ρ(r) = rhoatom / (4πr²)。``r == 0`` 处 4πr² 为零且径向密度本身
        应为 0，该点取 0（避免 0/0 产生 inf/nan）。
    """
    radial_grid = np.asarray(r, dtype=np.float64)
    radial_density = np.asarray(rhoatom, dtype=np.float64)
    if radial_grid.shape != radial_density.shape:
        raise ValueError(
            f"r and rhoatom shapes differ: {radial_grid.shape} vs {radial_density.shape}"
        )
    scale = 4.0 * np.pi * radial_grid * radial_grid
    return np.divide(radial_density, scale, out=np.zeros_like(radial_density), where=scale > 0.0)


# --------------------------------------------------------------------------- #
# 文本切分原语
# --------------------------------------------------------------------------- #


def _iter_sections(text, tag_pattern):
    """按标签名产出 ``(tag_name, open_tag_attrs, body)``；自闭合标签的 body 为 None。

    ``tag_pattern`` 是正则片段（可带 ``\\.\\d+`` 这类后缀，用于 PP_BETA.1 等重复段）。
    """
    pattern = re.compile(r"<(" + tag_pattern + r")(?=[\s/>])")
    for match in pattern.finditer(text):
        name = match.group(1)
        end_open = text.find(">", match.end())
        if end_open < 0:
            raise ValueError(f"unterminated opening tag <{name}>")
        open_tag = text[match.end() : end_open]
        if open_tag.rstrip().endswith("/"):
            yield name, open_tag.rstrip()[:-1], None
            continue
        close = text.find(f"</{name}>", end_open)
        if close < 0:
            raise ValueError(f"section <{name}> has no closing tag")
        yield name, open_tag, text[end_open + 1 : close]


def _find_section(text, tag):
    """返回必需 section 的 ``(open_tag_attrs, body)``；缺失即报错。"""
    for _, open_tag, body in _iter_sections(text, re.escape(tag)):
        return open_tag, body
    raise ValueError(f"missing required section <{tag}>")


def _parse_attrs(open_tag):
    """解析开标签属性为 str->str（值已去引号并 strip 两端空白）。"""
    return {name: value[1:-1].strip() for name, value in _ATTR_PATTERN.findall(open_tag)}


def _as_float(attrs, key):
    try:
        return float(attrs[key])  # 容忍前导空白与科学计数法（pp-data.md 实测格式）
    except KeyError:
        raise ValueError(f"attribute {key!r} missing") from None
    except ValueError:
        raise ValueError(f"attribute {key}={attrs[key]!r} is not a number") from None


def _as_int(attrs, key):
    try:
        return int(float(attrs[key]))  # 允许 "   602" / "2.0" 这类写法
    except KeyError:
        raise ValueError(f"attribute {key!r} missing") from None
    except ValueError:
        raise ValueError(f"attribute {key}={attrs[key]!r} is not an integer") from None


def _opt_float(attrs, key):
    return _as_float(attrs, key) if key in attrs else None


def _opt_int(attrs, key):
    return _as_int(attrs, key) if key in attrs else None


def _as_flag(attrs, key):
    """``T``/``F``（大小写不限）-> bool；缺省为 False。"""
    value = attrs.get(key, "F").upper()
    return value in ("T", "TRUE", "1")


def _read_array(open_tag, body, tag, expected_length):
    """把 section body 的空白分隔数值转为 float64 一维数组，并做长度一致性校验。"""
    name = tag.split(".")[0]
    if body is None:
        raise ValueError(f"section <{tag}> is empty (self-closing)")
    tokens = body.split()
    if not tokens:
        raise ValueError(f"section <{tag}> contains no data")
    try:
        values = np.array(tokens, dtype=np.float64)
    except ValueError:
        raise ValueError(f"section <{tag}> contains non-numeric data") from None
    declared = _opt_int(_parse_attrs(open_tag), "size")
    if declared is not None and declared != values.size:
        raise ValueError(
            f"section <{tag}> declares size={declared} but holds {values.size} values"
        )
    if expected_length is not None and expected_length != values.size:
        raise ValueError(
            f"section <{name}> holds {values.size} values, expected mesh_size={expected_length}"
        )
    return values


def _read_optional_array(text, tag, expected_length, source):
    """读取可选的单值数组 section（``PP_LOCAL`` / ``PP_NLCC`` / ``PP_RHOATOM``）。

    段缺失 -> ``None``（可选段不报错，由调用方决定是否可接受）；段存在但为空 /
    非数值 / 长度不符 -> ``ValueError``（存在即须可用，不静默降级为 ``None``）。
    """
    for _, open_tag, body in _iter_sections(text, re.escape(tag)):
        try:
            return _read_array(open_tag, body, tag, expected_length)
        except ValueError as exc:
            raise ValueError(f"{source}: {exc}") from None
    return None


# --------------------------------------------------------------------------- #
# 各 section
# --------------------------------------------------------------------------- #


def _read_version(text, source):
    root = _ROOT_PATTERN.search(text)
    if root is None:
        raise ValueError(f"{source}: not a UPF file (no <UPF ...> root tag)")
    version = _parse_attrs(root.group(1)).get("version", "")
    if not version.startswith("2"):
        raise ValueError(f"{source}: unsupported UPF version {version!r}; reader handles v2 only")
    return version


def _read_header(text, source):
    open_tag, _ = _find_section(text, "PP_HEADER")
    attrs = _parse_attrs(open_tag)
    try:
        header = {}
        for key in _HEADER_TEXT_REQUIRED:
            if key not in attrs:
                raise ValueError(f"{source}: PP_HEADER attribute {key!r} missing")
            header[key] = attrs[key]
        for key in _HEADER_TEXT_OPTIONAL:
            header[key] = attrs.get(key)
        for key in _HEADER_FLOAT_REQUIRED:
            if key not in attrs:
                raise ValueError(f"{source}: PP_HEADER attribute {key!r} missing")
            header[key] = _as_float(attrs, key)
        header.update({key: _opt_float(attrs, key) for key in _HEADER_FLOAT_OPTIONAL})
        for key in _HEADER_INT_REQUIRED:
            if key not in attrs:
                raise ValueError(f"{source}: PP_HEADER attribute {key!r} missing")
            header[key] = _as_int(attrs, key)
        header.update({key: _opt_int(attrs, key) for key in _HEADER_INT_OPTIONAL})
        header.update({key: _as_flag(attrs, key) for key in _HEADER_FLAGS})
        # 赝原子总能量是能量量：Ry -> Ha（RULES §5 边界换算）
        header["total_psenergy"] = _rydberg_to_hartree(header["total_psenergy"])
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from None

    known = set(_HEADER_TEXT_REQUIRED) | set(_HEADER_TEXT_OPTIONAL) | set(_HEADER_FLAGS)
    known |= set(_HEADER_FLOAT_REQUIRED) | set(_HEADER_FLOAT_OPTIONAL)
    known |= set(_HEADER_INT_REQUIRED) | set(_HEADER_INT_OPTIONAL)
    # 未识别的属性原样保留：新生成器加字段时不丢信息，也不假装理解它。
    header["extra"] = {key: value for key, value in attrs.items() if key not in known}
    return header


def _read_mesh(text, header, source):
    open_tag, body = _find_section(text, "PP_MESH")
    attrs = _parse_attrs(open_tag)
    mesh_size = header["mesh_size"]

    r_open, r_body = _find_section(body, "PP_R")
    rab_open, rab_body = _find_section(body, "PP_RAB")
    try:
        radial = _read_array(r_open, r_body, "PP_R", mesh_size)
        rab = _read_array(rab_open, rab_body, "PP_RAB", mesh_size)
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from None

    return {
        "r": radial,
        "rab": rab,
        # PP_MESH 属性只部分文件提供（ONCV 无），缺失记 None 而非臆造。
        "dx": _opt_float(attrs, "dx"),
        "xmin": _opt_float(attrs, "xmin"),
        "rmax": _opt_float(attrs, "rmax"),
        "zmesh": _opt_float(attrs, "zmesh"),
    }


def _read_nonlocal(text, header, source):
    open_tag, body = _find_section(text, "PP_NONLOCAL")
    del open_tag
    mesh_size = header["mesh_size"]
    number_of_proj = header["number_of_proj"]

    betas = []
    dij = None
    for tag, proj_open, proj_body in _iter_sections(body, r"PP_BETA\.\d+"):
        attrs = _parse_attrs(proj_open)
        try:
            betas.append(
                {
                    "radial": _read_array(proj_open, proj_body, tag, mesh_size),
                    "index": _as_int(attrs, "index"),
                    "label": attrs.get("label"),
                    "angular_momentum": _as_int(attrs, "angular_momentum"),
                    "cutoff_radius_index": _opt_int(attrs, "cutoff_radius_index"),
                    "cutoff_radius": _opt_float(attrs, "cutoff_radius"),
                }
            )
        except ValueError as exc:
            raise ValueError(f"{source}: <{tag}>: {exc}") from None
    betas.sort(key=lambda beta: beta["index"])

    if len(betas) != number_of_proj:
        raise ValueError(
            f"{source}: PP_HEADER declares number_of_proj={number_of_proj}"
            f" but PP_NONLOCAL holds {len(betas)} projectors"
        )

    sections = list(_iter_sections(body, r"PP_DIJ"))
    if sections:
        tag, dij_open, dij_body = sections[0]
        del tag
        if dij_body is None:
            raise ValueError(f"{source}: section <PP_DIJ> is empty (self-closing)")
        tokens = dij_body.split()
        try:
            flat = np.array(tokens, dtype=np.float64)
        except ValueError:
            raise ValueError(f"{source}: section <PP_DIJ> contains non-numeric data") from None
        if flat.size != number_of_proj * number_of_proj:
            raise ValueError(
                f"{source}: PP_DIJ holds {flat.size} values,"
                f" expected number_of_proj^2={number_of_proj * number_of_proj}"
            )
        dij = flat.reshape(number_of_proj, number_of_proj)
        dij = _rydberg_to_hartree(dij)  # D_ij 是能量量：Ry -> Ha（RULES §5 边界）
        del dij_open

    return {"beta": betas, "dij": dij}


def _read_pswfc(text, header, source):
    sections = list(_iter_sections(text, re.escape("PP_PSWFC")))
    if not sections:
        raise ValueError(f"{source}: missing required section <PP_PSWFC>")
    _, _, body = sections[0]
    if body is None:
        raise ValueError(f"{source}: section <PP_PSWFC> is empty (self-closing)")
    mesh_size = header["mesh_size"]

    chis = []
    for tag, chi_open, chi_body in _iter_sections(body, r"PP_CHI\.\d+"):
        attrs = _parse_attrs(chi_open)
        try:
            chis.append(
                {
                    "radial": _read_array(chi_open, chi_body, tag, mesh_size),
                    "index": _as_int(attrs, "index"),
                    "label": attrs.get("label"),
                    "angular_momentum": _as_int(attrs, "l"),
                    "principal_quantum": _opt_int(attrs, "n"),
                    "occupation": _opt_float(attrs, "occupation"),
                    # 文件属性名 pseudo_energy（Ry）-> 本征值 Hartree（RULES §5 边界）
                    "eigenvalue": _rydberg_to_hartree(_opt_float(attrs, "pseudo_energy")),
                }
            )
        except ValueError as exc:
            raise ValueError(f"{source}: <{tag}>: {exc}") from None
    chis.sort(key=lambda chi: chi["index"])

    declared = header["number_of_wfc"]
    if declared is not None and declared != len(chis):
        raise ValueError(
            f"{source}: PP_HEADER declares number_of_wfc={declared}"
            f" but PP_PSWFC holds {len(chis)} wavefunctions"
        )
    return chis


def _read_rhoatom(text, header, source):
    return _read_optional_array(text, "PP_RHOATOM", header["mesh_size"], source)
