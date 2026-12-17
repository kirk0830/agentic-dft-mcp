"""pwproj MCP 原语端到端（wave-14/25c-2）：备料 tool → pwproj(ik) → buf:// 取数 → Python oracle。

钉住四件事：

1. 只读 25c-1 已导出的驻留 F 组绑定（``prepare_pwproj`` / staging push / ``pwproj(ik)`` / ``pwproj_p``），
   tool 层零重实现、零新句柄机制（机制 G）；
2. P 在 C++ 驻留侧算：tool 只回 ``buf://`` 句柄 + 形状/列块元数据，``data`` 恒 ``None``
   （ADR-0053 D1），数值经既有数据平面 ``resolve_handle`` → ``read_field`` 按需取；
3. 数值对 Python oracle :func:`adm.scf.pwproj.calc_pwproj` 逐元素 ≤ 1e-12
   （Si 真实 β natom≥2 多 k + H 多投影子/多 ζ，含默认 rab A 路线与重采样 opt-in）；
4. 错误口径：未备料 / 乱序通道 / 越界 ik / 错误形状都回同构错误 metadata（ValueError/RuntimeError
   经 ``wired`` 翻成 ``error.code``），不静默给零。

不依赖 mcp SDK（abk-py 无 mcp）：直接调已注册的 tool 函数，注册/句柄/数据平面全走真实实现。
运行：``pytest tests/python/test_mcp/test_mcp_pwproj.py``（需 build-py 已构建 adm._core）。
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；与 mcp_cases 同一 BLAS 逐位口径)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.mcp import default_registry, inspect_field, push_field  # noqa: E402
from adm.mcp._data import read_field  # noqa: E402
from adm.mcp._tools_kernel import pwproj as pwproj_tool  # noqa: E402
from adm.mcp._tools_numeric import init_pwproj_tables  # noqa: E402
from adm.mcp._tools_prep import read_upf as read_upf_tool  # noqa: E402
from adm.mcp._values import prep_book, reset  # noqa: E402
from adm.scf.pwproj import calc_pwproj  # noqa: E402
from adm.scf.radial_resample import calc_radial_resample  # noqa: E402
from adm.session import Session  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data"


@pytest.fixture()
def tool_sessions():
    """默认 registry 的会话 id 生成器（tool 内部固定读默认表，不能用测试用表）。"""
    table = default_registry()
    created: list[str] = []

    def adopt(session: object) -> str:
        session_id = table.adopt(session)
        created.append(session_id)
        return session_id

    yield adopt
    for session_id in created:
        if table.find(session_id) is not None:
            table.close(session_id)
    reset()


def _oracle_inputs(pseudopotential: dict, q_max: float | None) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """UPF β → ``(channels, mesh_r, mesh_weights)``；ζ = 同 l 内出现序号（与备料同约定）。

    ``q_max=None`` 为默认 A 路线（r·β 原样 + rab）；否则用同一 25a-i 重采样前端
    （``calc_radial_resample``）产出三元组，且各通道共用同一节点网格（备料也如此）。
    """
    grid = np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64)
    weights = np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64)
    zeta_by_l: dict[int, int] = {}
    raw = []
    for beta in pseudopotential["nonlocal"]["beta"]:
        level = int(beta["angular_momentum"])
        zeta = int(zeta_by_l.get(level, 0))
        zeta_by_l[level] = zeta + 1
        raw.append((level, zeta, np.asarray(beta["radial"], dtype=np.float64)))
    if q_max is None:
        return (
            [{"radial": radial, "angular_momentum": level, "zeta_index": zeta}
             for level, zeta, radial in raw],
            grid,
            weights,
        )
    sampled = [calc_radial_resample(grid, radial, float(q_max)) for _level, _zeta, radial in raw]
    return (
        [{"radial": item[2], "angular_momentum": level, "zeta_index": zeta}
         for (level, zeta, _radial), item in zip(raw, sampled)],
        sampled[0][0],
        sampled[0][1],
    )


def _run_case(
    adopt,
    pseudopotential_name: str,
    positions: np.ndarray,
    k_cart: np.ndarray,
    *,
    cutoff: float = 8.0,
    cell_size: float = 16.0,
    q_max: float | None = None,
    record_hook: Callable[[str, int], dict] | None = None,
) -> dict:
    """建会话 → 备料 → 逐 k 投影 → 取驻留 P，对 oracle 比逐元素误差。"""
    path = DATA_DIR / pseudopotential_name
    pseudopotential = read_upf(path)
    species = [int(beta["angular_momentum"]) for beta in pseudopotential["nonlocal"]["beta"]]
    natom = int(np.asarray(positions).shape[0])
    session = Session()
    session.setup(np.ravel(cell_size * np.eye(3), order="C"), cutoff, k_cart)
    session.allocate_eigensolve(4, 2)
    session.allocate_kb(np.asarray(species, dtype=np.int32), natom)
    session.allocate_forces(
        natom,
        [np.asarray(species, dtype=np.int32)],
        [int(np.asarray(pseudopotential["mesh"]["r"]).size)],
        np.zeros(1, dtype=np.uint8),
        np.zeros(0, dtype=np.int32),
        4.0 * cutoff,
    )
    session_id = adopt(session)

    prep = read_upf_tool(str(path))
    upf_handle = prep["handles"]["artifact"]
    # 只备 g_shifted 与 positions（既有数据平面）；P 由 pwproj tool 在 C++ 驻留侧算。
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    gk_by_k = []
    for ik in range(int(session.nk)):
        triples = np.asarray(session.map_wave(ik).g_miller_index, dtype=np.float64).reshape(-1, 3)
        gk = triples @ reciprocal + k_cart[ik]
        gk_by_k.append(gk)
        assert "error" not in push_field(session_id, "g_shifted", kpoint=ik, data=gk)
    assert "error" not in push_field(session_id, "positions", data=positions)

    staging = init_pwproj_tables(session_id, pseudopotential=upf_handle, resample_q_max=q_max)
    assert "error" not in staging, staging

    channels, mesh_r, mesh_w = _oracle_inputs(pseudopotential, q_max)
    records, errors = [], []
    for ik, gk in enumerate(gk_by_k):
        record = (
            pwproj_tool(session_id, ik=ik)
            if record_hook is None
            else record_hook(session_id, ik)
        )
        assert "error" not in record, record
        assert record["data"] is None  # ADR-0053：P 本体不进 JSON
        resolved, spec = default_registry().resolve_handle(record["handles"]["pwproj_p"])
        resident = np.asarray(read_field(resolved, spec, ik))
        expected = calc_pwproj(channels, positions, gk, mesh_r, mesh_w)
        assert resident.shape == expected.shape
        errors.append(float(np.max(np.abs(resident - expected))))
        records.append(record)
    return {"errors": errors, "records": records, "session_id": session_id}


def test_si_real_beta_multik_matches_oracle(tool_sessions) -> None:
    """Si 真 β（natom=3、l=0/1）+ 多 k（含 Γ）：逐元素误差 ≤ 1e-12，列块跨 k 一致。"""
    positions = np.array([[0.2, 0.3, 0.4], [3.1, 2.7, 1.9], [5.4, 1.2, 6.3]])
    k_cart = np.array([[0.0, 0.0, 0.0], [0.11, -0.07, 0.05], [0.23, 0.13, -0.09]])
    result = _run_case(tool_sessions, "Si.pz-n-nc.UPF", positions, k_cart)
    assert max(result["errors"]) <= 1e-12
    first = result["records"][0]
    for record in result["records"][1:]:
        assert record["diagnostics"]["columns_by_species"] == first["diagnostics"]["columns_by_species"]
        assert record["format"]["shape"][1] == first["format"]["shape"][1]
    assert first["diagnostics"]["columns_by_species"] == [12]  # (1+3)·3 原子
    assert first["diagnostics"]["angular_by_species"] == [[0, 1]]
    assert first["diagnostics"]["radial_indices_by_species"] == [[0, 0]]


def test_h_multiprojector_matches_oracle(tool_sessions) -> None:
    """H.LDA 三投影子（l=0 有 ζ=0/1）+ natom=2 + 多 k：逐元素误差 ≤ 1e-12。"""
    positions = np.array([[0.3, 0.4, 0.5], [5.1, 4.7, 3.9]])
    k_cart = np.array([[0.07, -0.03, 0.11], [-0.13, 0.09, -0.05]])
    result = _run_case(tool_sessions, "H.LDA.UPF", positions, k_cart, cutoff=10.0)
    assert max(result["errors"]) <= 1e-12
    first = result["records"][0]
    assert first["diagnostics"]["angular_by_species"] == [[0, 0, 1]]
    assert first["diagnostics"]["radial_indices_by_species"] == [[0, 1, 0]]
    assert first["diagnostics"]["columns_by_species"] == [10]  # (1+1+3)·2 原子


def test_resample_opt_in_matches_oracle(tool_sessions) -> None:
    """显式 ``resample_q_max`` 走 25a-i 三元组，仍对 oracle ≤ 1e-12（默认不切换）。"""
    positions = np.array([[0.2, 0.3, 0.4], [3.1, 2.7, 1.9]])
    k_cart = np.array([[0.0, 0.0, 0.0], [0.17, 0.11, -0.07]])
    result = _run_case(tool_sessions, "Si.pz-n-nc.UPF", positions, k_cart, q_max=6.0)
    assert max(result["errors"]) <= 1e-12


@pytest.mark.parametrize("natom", [1, 4])
def test_pwproj_response_never_reads_coefficients(tool_sessions, natom: int) -> None:
    """threads 两档 P（小/大）都不内联；回包组装零 ``pwproj_p`` 读取，显式读匹配 oracle。"""
    from unittest.mock import patch  # noqa: PLC0415

    from adm.mcp import default_registry  # noqa: PLC0415

    positions = np.array(
        [[0.2, 0.3, 0.4], [3.1, 2.7, 1.9], [5.4, 1.2, 6.3], [7.0, 4.0, 2.0]]
    )[:natom]
    k_cart = np.array([[0.0, 0.0, 0.0], [0.11, -0.07, 0.05]])

    def hook(session_id: str, ik: int) -> dict:
        session = default_registry().get(session_id)
        with patch.object(session, "pwproj_p", wraps=session.pwproj_p) as spy_p:
            record = pwproj_tool(session_id, ik=ik)
        assert spy_p.call_count == 0, "响应组装不得读取 pwproj_p 系数"
        assert record["data"] is None
        shape = [int(session.wave_count(ik)), int(session.pwproj_column_total)]
        assert record["format"]["shape"] == shape
        assert record["diagnostics"]["shape"] == shape
        return record

    result = _run_case(tool_sessions, "Si.pz-n-nc.UPF", positions, k_cart, record_hook=hook)
    assert max(result["errors"]) <= 1e-12


def test_pwproj_tool_returns_handle_and_column_metadata(tool_sessions) -> None:
    """成功回传只有句柄 + 形状/列块元数据：data 恒 None、dtype/shape/列序齐全。"""
    positions = np.array([[0.4, 0.5, 0.6]])
    result = _run_case(tool_sessions, "Si.pz-n-nc.UPF", positions, np.zeros((1, 3)), cutoff=4.0)
    record = result["records"][0]
    session_id = result["session_id"]
    assert record["handles"] == {"pwproj_p": f"buf://session/{session_id}/pwproj_p"}
    assert record["format"]["dtype"] == "complex128"
    assert len(record["format"]["shape"]) == 2
    assert record["diagnostics"]["natom"] == 1
    assert record["diagnostics"]["column_order"] == "(l,ζ)→m→atom；物种升序相接"
    assert "inspect_field" in [item["action"] for item in record["affordances"]]
    assert "error" not in inspect_field(session_id, "pwproj_p", kpoint=0)


def test_error_contracts(tool_sessions) -> None:
    """错误口径：未备料 RuntimeError / 非法 UPF 表 ValueError / 越界 ik / 组未就绪。"""
    session = Session()
    session.setup(np.ravel(12.0 * np.eye(3), order="C"), 4.0, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(np.array([0, 1], dtype=np.int32), 1)
    session.allocate_forces(
        1, [np.array([0, 1], dtype=np.int32)], [1141], np.zeros(1, dtype=np.uint8),
        np.zeros(0, dtype=np.int32), 16.0,
    )
    session_id = tool_sessions(session)

    unprepared = pwproj_tool(session_id, ik=0)
    assert "RuntimeError" in unprepared["error"]["message"]
    not_ready = inspect_field(session_id, "pwproj_p", kpoint=0)
    assert not_ready["error"]["code"] == "group_not_ready"

    pp = read_upf(DATA_DIR / "Si.pz-n-nc.UPF")
    bad = dict(pp)
    bad["mesh"] = dict(pp["mesh"])
    bad["mesh"]["rab"] = pp["mesh"]["rab"][:-1]
    malformed = init_pwproj_tables(session_id, pseudopotential=prep_book().put("upf", bad))
    assert "ValueError" in malformed["error"]["message"]

    good_handle = read_upf_tool(str(DATA_DIR / "Si.pz-n-nc.UPF"))["handles"]["artifact"]
    assert "error" not in init_pwproj_tables(session_id, pseudopotential=good_handle)
    out_of_range = pwproj_tool(session_id, ik=99)
    assert "ValueError" in out_of_range["error"]["message"]
    with pytest.raises(ValueError):
        session.allocate_pwproj(
            1,
            [np.array([1, 0], dtype=np.int32)],
            [np.array([0, 0], dtype=np.int32)],
            [1141],
        )
