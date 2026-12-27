"""SI-1 发布门：session/MCP 产品面 ir-k 约化原语（ADR-0081 D2/D3/D6/D7甲/D8/D9/D10）。

**被测的事（快门；慢门线程轨 SCF 在 ``test_mcp_server_ir_k_scf.py``）**

1. ``calc_symmetry_ops`` 的**可选** ``magnetization`` 种子入参：缺省/全零＝非磁分支（逐位等于
   原语非磁调用，向后兼容）；非零＝磁群分支（逐 op ``time_reversal`` 由 spglib 磁群探测给出）。
2. ``calc_ir_kpoints``（新 tool，备料族无会话）：9 键契约（键集/Σw=1/mapping 回映/nk_full/nk）＋
   与 ``adm.scf.symmetry.calc_ir_kpoints`` 直调逐位一致；小表内联 + 完整 dict 存备料句柄；metadata
   9 键逐键自描述＋「ir-k 轨迹非逐位」口径。
3. ``make_mp_kmesh`` 的 ``symmetry_reduction`` 开关：缺省 False 逐位保持完整 MP 5 键（现状）；
   True 输出 ir-k 9 键（与 ``calc_ir_kpoints`` tool 逐位一致）；非法组合显式报错。
4. 五个装配 tool 的 ``kweights`` 必填：漏传/``None`` ⇒ ``bad_argument``（禁静默 NaN/等权回退）。
5. ``@cached_prep`` 命中计数（计数法，禁计时断言）：同几何第二次探测/折叠零重算；几何变自然失效。
6. 线程轨 kpoints 逐位：产品面 ir-k 探测/折叠 == driver oracle ``_setup_kpoints``。

**期望值来源（不是实现自证）**

- kpoints 逐位锚点＝``adm.scf.driver._setup._setup_kpoints``（driver oracle 的同一探测+折叠）。
- 磁群分支锚点＝``adm.scf.symmetry.calc_symmetry_ops`` 原语直调（tool 层**只做解析与打包**，薄包装）。
- 逐位口径：全部比较用 ``np.array_equal`` / ``==``；容差锚点在慢门（house norm ``assert_close``）。

运行（abk-py，需 spglib + fastmcp）：

    python -m pytest tests/python/test_mcp/test_mcp_server_ir_k.py -q
"""

from __future__ import annotations

import asyncio
import inspect
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")
pytest.importorskip("spglib", reason="ir-k 折叠需要 spglib（可选依赖，缺包显式跳过）")

from adm.mcp import _tools_kernel, _tools_numeric  # noqa: E402
from adm.mcp._prep_cache import cache_stats, clear_prep_cache  # noqa: E402
from adm.mcp._values import prep_book  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.scf import enumerate_kpoints  # noqa: E402
from adm.scf.driver._setup import _setup_kpoints  # noqa: E402  (driver oracle，只读参照)
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.planewave import enumerate_planewaves  # noqa: E402
from adm.scf.symmetry import calc_ir_kpoints as ir_k_primitive  # noqa: E402
from adm.scf.symmetry import calc_symmetry_ops as ops_primitive  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions  # noqa: E402
from si_fixtures import SI_CELL_BOHR, SI_POSITIONS_BOHR  # noqa: E402
from test_scf.conftest import si_input as scf_si_input  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

#: Si 金刚石 2 原子几何（Bohr，内部单位；与 run / test_symmetry 同一体系）。
CELL = np.asarray(SI_CELL_BOHR, dtype=np.float64)
POSITIONS = np.asarray(SI_POSITIONS_BOHR, dtype=np.float64)
SYMBOLS = ["Si", "Si"]
RECIPROCAL = 2.0 * np.pi * np.linalg.inv(CELL).T

#: ir-k 9 键契约键集（D2/D9；完整 MP 网格是 5 键：kmesh/nk/k_fractional/k_cart/weights）。
IR_KEYS = (
    "kmesh",
    "nk",
    "nk_full",
    "k_fractional",
    "k_cart",
    "weights",
    "orbit_sizes",
    "mapping",
    "n_ops_used",
)
FULL_GRID_KEYS = ("kmesh", "nk", "k_fractional", "k_cart", "weights")

#: 装配 tool kweights 必填的五条入口（D8）。
ASSEMBLY_TOOLS = ("calc_occupation", "accumulate_rho", "calc_energy", "forces", "calc_stress")


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例起止清 prep 缓存与句柄表（缓存跨用例会抹掉命中计数/缺包用例的区分度）。"""
    clear_prep_cache()
    yield
    close_all_sessions()
    clear_prep_cache()


def _run(coroutine_factory):
    """跑一段 in-process MCP 场景（独立 event loop；server 生命周期随 client 走）。"""
    return asyncio.run(coroutine_factory())


def _kpoints_record_equal(left: dict, right: dict) -> None:
    """逐位比较两份 kpoints dict（数组/标量/元组按各自口径，禁容差）。"""
    assert set(left) == set(right), (sorted(left), sorted(right))
    for key in left:
        mine, oracle = left[key], right[key]
        if isinstance(oracle, np.ndarray):
            assert np.array_equal(np.asarray(mine), oracle), key
        elif isinstance(oracle, tuple):
            assert tuple(mine) == oracle, key
        else:
            assert mine == oracle, key


def _ops_from_record(record: dict) -> dict:
    assert "error" not in record, record.get("error")
    return {
        key: np.asarray(record["data"][key])
        for key in ("rotations", "translations", "time_reversal")
    }


# --------------------------------------------------------------------------- D3 magnetization


def test_calc_symmetry_ops_magnetization_default_bitwise_and_magnetic_branch() -> None:
    """D3：缺省/全零非磁逐位不变（向后兼容）＋喂种子磁矩走磁群分支（逐 op time_reversal）。"""
    nonmagnetic = ops_primitive(CELL, POSITIONS, SYMBOLS)
    magnetic_seed = np.array([0.5, -0.5], dtype=np.float64)
    magnetic = ops_primitive(CELL, POSITIONS, SYMBOLS, magnetization=magnetic_seed)

    async def scenario() -> tuple[dict, dict, dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            common = {"cell": CELL.tolist(), "positions": POSITIONS.tolist(), "symbols": SYMBOLS}
            default = await bridge.call("calc_symmetry_ops", **common)
            zeros = await bridge.call(
                "calc_symmetry_ops", **common, magnetization=[0.0, 0.0]
            )
            seeded = await bridge.call(
                "calc_symmetry_ops", **common, magnetization=magnetic_seed.tolist()
            )
            bad_shape = await bridge.call("calc_symmetry_ops", **common, magnetization=[0.5])
            return default, zeros, seeded, bad_shape

    default, zeros, seeded, bad_shape = _run(scenario)
    for record in (default, zeros):
        assert "error" not in record, record.get("error")
        data = _ops_from_record(record)
        for key in ("rotations", "translations", "time_reversal"):
            assert np.array_equal(data[key], np.asarray(nonmagnetic[key])), key
        diagnostics = record["diagnostics"]
        assert diagnostics["magnetic"] is False
        assert str(diagnostics["branch"]).startswith("nonmagnetic")
        assert diagnostics["n_operations"] == 48
        assert diagnostics["n_time_reversal"] == 48
        assert record["data"]["time_reversal"] == [True] * 48
        actions = [entry["action"] for entry in record["affordances"]]
        assert actions[:2] == ["calc_ir_kpoints", "symmetrize_rho_g"]

    assert "error" not in seeded, seeded.get("error")
    seeded_data = _ops_from_record(seeded)
    for key in ("rotations", "translations", "time_reversal"):
        assert np.array_equal(seeded_data[key], np.asarray(magnetic[key])), key
    flags = np.asarray(seeded["data"]["time_reversal"], dtype=bool)
    assert flags.shape == (48,) and flags.any() and not flags.all()
    diagnostics = seeded["diagnostics"]
    assert diagnostics["magnetic"] is True
    assert str(diagnostics["branch"]).startswith("magnetic")
    assert diagnostics["n_time_reversal"] == int(np.count_nonzero(magnetic["time_reversal"])) == 24
    assert diagnostics["uni_number"] == int(magnetic["uni_number"])
    assert diagnostics["bns_number"] == str(magnetic["bns_number"])
    assert "逐 op" in seeded["format"]["time_reversal"]
    assert "magnetization" in seeded["provenance"]["inputs"]
    assert "magnetization" not in default["provenance"]["inputs"]

    # 种子形状不符 → 同构错误 metadata（不静默广播）
    assert bad_shape["error"]["code"] == "primitive_error"
    assert "magnetization" in bad_shape["error"]["message"]
    assert bad_shape["data"] is None


# --------------------------------------------------------------------------- D2/D9 calc_ir_kpoints


def test_calc_ir_kpoints_tool_nine_key_contract_and_bitwise_primitive() -> None:
    """D2/D9：9 键契约 + Σw=1 + mapping 回映 + 与原语直调逐位一致 + metadata 自描述。"""
    expected = ir_k_primitive((3, 3, 3), RECIPROCAL, ops_primitive(CELL, POSITIONS, SYMBOLS))

    async def scenario() -> tuple[dict, dict, dict, dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            ops_record = await bridge.call(
                "calc_symmetry_ops",
                cell=CELL.tolist(),
                positions=POSITIONS.tolist(),
                symbols=SYMBOLS,
            )
            ops_handle = str(ops_record["handles"]["artifact"])
            by_reciprocal = await bridge.call(
                "calc_ir_kpoints",
                kmesh=[3, 3, 3],
                reciprocal=RECIPROCAL.tolist(),
                symmetry_ops=ops_handle,
            )
            by_cell = await bridge.call(
                "calc_ir_kpoints", kmesh=[3, 3, 3], cell=CELL.tolist(), symmetry_ops=ops_handle
            )
            missing_ops = await bridge.call(
                "calc_ir_kpoints", kmesh=[3, 3, 3], reciprocal=RECIPROCAL.tolist()
            )
            no_lattice = await bridge.call(
                "calc_ir_kpoints", kmesh=[3, 3, 3], symmetry_ops=ops_handle
            )
            scalar_time_reversal = await bridge.call(
                "calc_ir_kpoints",
                kmesh=[3, 3, 3],
                reciprocal=RECIPROCAL.tolist(),
                symmetry_ops={
                    "rotations": ops_record["data"]["rotations"],
                    "translations": ops_record["data"]["translations"],
                },
            )
            return by_reciprocal, by_cell, missing_ops, no_lattice, scalar_time_reversal

    by_reciprocal, by_cell, missing_ops, no_lattice, missing_tr = _run(scenario)
    for record in (by_reciprocal, by_cell):
        assert "error" not in record, record.get("error")
        assert set(record["data"]) == set(IR_KEYS)
        assert record["provenance"]["tool"] == "calc_ir_kpoints"
        handle = str(record["handles"]["artifact"])
        assert handle.startswith("buf://prep/ir_kpoints")
        artifact = prep_book().get(handle)
        assert set(artifact) == set(IR_KEYS)
        _kpoints_record_equal(artifact, expected)
        # 内联小表（k_cart/weights）逐位等于原语；mapping/orbit_sizes 小表也内联
        for key in ("k_fractional", "k_cart", "weights", "orbit_sizes", "mapping"):
            assert np.array_equal(np.asarray(record["data"][key]), expected[key]), key
        assert record["data"]["kmesh"] == [3, 3, 3]
        assert record["data"]["nk"] == 4 and record["data"]["nk_full"] == 27
        assert record["data"]["n_ops_used"] == 48

        # 契约不变量：Σw=1、w=orbit/nk_full、mapping 回映自洽
        weights = np.asarray(record["data"]["weights"], dtype=np.float64)
        orbit = np.asarray(record["data"]["orbit_sizes"], dtype=np.int64)
        mapping = np.asarray(record["data"]["mapping"], dtype=np.int64)
        assert float(np.sum(weights)) == pytest.approx(1.0, abs=1e-14)
        assert np.array_equal(weights, orbit / 27.0)
        assert int(np.sum(orbit)) == 27
        assert mapping.shape == (27,) and int(mapping.min()) == 0 and int(mapping.max()) == 3
        counts = np.bincount(mapping, minlength=4).astype(np.int64)
        assert np.array_equal(counts, orbit)
        grid = np.asarray(enumerate_kpoints((3, 3, 3), RECIPROCAL)["k_fractional"])
        for ir_index, k_fractional in enumerate(np.asarray(record["data"]["k_fractional"])):
            grid_index = int(
                np.argmax(np.all(np.isclose(grid, k_fractional, atol=1e-12), axis=1))
            )
            assert int(mapping[grid_index]) == ir_index

        # D9 metadata 自描述：9 键逐键 fmt + 单位 + 非逐位口径 + weights 流动 affordance
        assert set(record["format"]) == set(IR_KEYS)
        assert "bohr^-1" in record["units"] and "Σ w = 1" in record["units"]
        assert "Σw=1" in record["format"]["weights"]
        assert "逐 op" not in record["format"]["weights"]
        note = str(record["diagnostics"]["trajectory_note"])
        assert "非逐位" in note and "2.11e-10" in note
        assert record["diagnostics"]["reduction_factor"] == 6
        assert record["diagnostics"]["weights_sum"] == pytest.approx(1.0, abs=1e-14)
        actions = [entry["action"] for entry in record["affordances"]]
        assert actions[:3] == ["setup", "accumulate_rho", "calc_energy"]

    # reciprocal 与 cell 两路逐位同值
    assert by_reciprocal["data"] == by_cell["data"]
    assert by_reciprocal["diagnostics"] == by_cell["diagnostics"]

    # 错误路径（不静默猜/不补默认）
    assert missing_ops["error"]["code"] == "bad_argument"
    assert "symmetry_ops" in missing_ops["error"]["message"]
    assert no_lattice["error"]["code"] == "bad_argument"
    assert "reciprocal" in no_lattice["error"]["message"]
    assert missing_tr["error"]["code"] == "primitive_error"
    assert "time_reversal" in missing_tr["error"]["message"]


# --------------------------------------------------------------------------- D6 make_mp_kmesh


def test_make_mp_kmesh_tool_symmetry_reduction_switch() -> None:
    """D6：缺省 False 逐位保完整 MP 5 键；True 出 ir-k 9 键（与 calc_ir_kpoints tool 逐位一致）。"""
    kernel = enumerate_kpoints((3, 3, 3), RECIPROCAL)

    async def scenario() -> tuple[dict, ...]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            ops_record = await bridge.call(
                "calc_symmetry_ops",
                cell=CELL.tolist(),
                positions=POSITIONS.tolist(),
                symbols=SYMBOLS,
            )
            ops_handle = str(ops_record["handles"]["artifact"])
            default = await bridge.call(
                "make_mp_kmesh", cell=CELL.tolist(), divisions=[3, 3, 3]
            )
            explicit_off = await bridge.call(
                "make_mp_kmesh",
                cell=CELL.tolist(),
                divisions=[3, 3, 3],
                symmetry_reduction=False,
            )
            reduced = await bridge.call(
                "make_mp_kmesh",
                cell=CELL.tolist(),
                divisions=[3, 3, 3],
                symmetry_reduction=True,
                symmetry_ops=ops_handle,
            )
            ir_tool = await bridge.call(
                "calc_ir_kpoints", kmesh=[3, 3, 3], cell=CELL.tolist(), symmetry_ops=ops_handle
            )
            missing_ops = await bridge.call(
                "make_mp_kmesh",
                cell=CELL.tolist(),
                divisions=[3, 3, 3],
                symmetry_reduction=True,
            )
            stray_ops = await bridge.call(
                "make_mp_kmesh",
                cell=CELL.tolist(),
                divisions=[3, 3, 3],
                symmetry_ops=ops_handle,
            )
            return default, explicit_off, reduced, ir_tool, missing_ops, stray_ops

    default, explicit_off, reduced, ir_tool, missing_ops, stray_ops = _run(scenario)
    for record in (default, explicit_off):
        assert "error" not in record, record.get("error")
        assert set(record["data"]) == {"k_cart", "weights"}
        assert record["diagnostics"]["symmetry_reduction"] is False
        assert record["diagnostics"]["nk"] == 27
        artifact = prep_book().get(str(record["handles"]["artifact"]))
        assert set(artifact) == set(FULL_GRID_KEYS)
        assert np.array_equal(np.asarray(record["data"]["k_cart"]), kernel["k_cart"])
        assert np.array_equal(np.asarray(record["data"]["weights"]), kernel["weights"])
        assert np.array_equal(np.asarray(artifact["k_fractional"]), kernel["k_fractional"])
    assert default["data"] == explicit_off["data"]
    assert default["diagnostics"] == explicit_off["diagnostics"]

    assert "error" not in reduced, reduced.get("error")
    assert set(reduced["data"]) == set(IR_KEYS)
    assert reduced["diagnostics"]["symmetry_reduction"] is True
    assert reduced["diagnostics"]["nk"] == 4 and reduced["diagnostics"]["nk_full"] == 27
    assert reduced["diagnostics"]["n_ops_used"] == 48
    assert "非逐位" in str(reduced["diagnostics"]["trajectory_note"])
    reduced_artifact = prep_book().get(str(reduced["handles"]["artifact"]))
    ir_artifact = prep_book().get(str(ir_tool["handles"]["artifact"]))
    assert set(reduced_artifact) == set(IR_KEYS)
    _kpoints_record_equal(reduced_artifact, ir_artifact)
    _kpoints_record_equal(reduced["data"], ir_tool["data"])

    # 分支闭合：True 缺 ops / False 给 ops 都显式报错（不静默忽略）
    assert missing_ops["error"]["code"] == "primitive_error"
    assert "symmetry_ops" in missing_ops["error"]["message"]
    assert stray_ops["error"]["code"] == "primitive_error"
    assert "symmetry_reduction" in stray_ops["error"]["message"]


# --------------------------------------------------------------------------- D8 kweights 必填


def test_assembly_tools_require_kweights() -> None:
    """D8：五装配 tool 漏传/None kweights ⇒ bad_argument（禁静默 NaN/等权回退）。"""

    async def scenario() -> tuple[dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            opened = await bridge.call("init_session", backend="threads", n_threads=1)
            session_id = str(opened["context"]["session_id"])
            try:
                omitted = {
                    name: await bridge.call(name, session_id=session_id)
                    for name in ASSEMBLY_TOOLS
                }
                explicit_none = {
                    name: await bridge.call(name, session_id=session_id, kweights=None)
                    for name in ASSEMBLY_TOOLS
                }
                return omitted, explicit_none
            finally:
                await bridge.call("close", session_id=session_id)

    omitted, explicit_none = _run(scenario)
    for label, records in (("omitted", omitted), ("none", explicit_none)):
        for name, record in records.items():
            assert "error" in record, f"{label} {name} 没有报错：{record}"
            assert record["error"]["code"] == "bad_argument", (label, name, record["error"])
            assert "kweights" in record["error"]["message"], (label, name)
            assert record["provenance"]["tool"] == name
            assert record["data"] is None
            assert record["handles"] == {}


# --------------------------------------------------------------------------- D10 缓存计数


def test_prep_cache_hits_for_symmetry_and_ir_kpoints() -> None:
    """D10：同几何二次探测/折叠命中缓存（计数法）；几何变⇒参数变⇒自然失效。"""
    broken = POSITIONS.copy()
    broken[1] += np.array([0.0, 0.0, 0.02])

    async def scenario() -> tuple[dict, ...]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            common = {"cell": CELL.tolist(), "positions": POSITIONS.tolist(), "symbols": SYMBOLS}
            first = await bridge.call("calc_symmetry_ops", **common)
            second = await bridge.call("calc_symmetry_ops", **common)
            ir_first = await bridge.call(
                "calc_ir_kpoints",
                kmesh=[3, 3, 3],
                cell=CELL.tolist(),
                symmetry_ops=str(first["handles"]["artifact"]),
            )
            ir_second = await bridge.call(
                "calc_ir_kpoints",
                kmesh=[3, 3, 3],
                reciprocal=RECIPROCAL.tolist(),
                symmetry_ops=str(second["handles"]["artifact"]),
            )
            displaced = await bridge.call(
                "calc_symmetry_ops",
                cell=CELL.tolist(),
                positions=broken.tolist(),
                symbols=SYMBOLS,
            )
            return first, second, ir_first, ir_second, displaced

    first, second, ir_first, ir_second, displaced = _run(scenario)
    assert second["data"] == first["data"]
    assert ir_second["data"] == ir_first["data"]
    assert "error" not in displaced, displaced.get("error")
    assert displaced["diagnostics"]["n_operations"] < 48, "位移破缺应降对称群（几何变重探测）"
    stats = cache_stats()
    assert stats["misses"] == 3, stats
    assert stats["hits"] == 2, stats
    assert stats["size"] == 3, stats


# --------------------------------------------------------------------------- D7甲 签名零改动


def test_d7_weights_flow_and_assembly_signatures_unchanged() -> None:
    """D7甲：装配 tool 签名零改动（kweights 已暴露；W6-2 仅尾部追加 strategy/kb_strategy 透传）；ir-k 输出 weights 喂同一 dict 的 k_cart。"""
    expected_signatures = {
        _tools_numeric.calc_occupation: (
            "session_id", "kweights", "n_electrons", "sigma", "evals_by_k", "method"
        ),
        _tools_numeric.accumulate_rho: (
            "session_id", "occupations_by_k", "kweights", "rho_grid"
        ),
        _tools_numeric.calc_energy: (
            "session_id", "occupations_by_k", "kweights", "ewald_energy", "entropy",
            "smearing_sigma", "rho_val_grid", "rho_total_grid", "rho_core_grid", "exc_grid",
            "number_of_bands", "strategy", "kb_strategy",
            "wfc_by_channel", "evals_by_channel", "nspin", "vxc_grid",
        ),
        _tools_kernel.forces: (
            "session_id", "species_index", "angular_by_species", "presence",
            "occupations_by_k", "kweights", "alpha", "strategy", "kb_strategy",
            "wfc_by_channel",
        ),
        _tools_kernel.calc_stress: (
            "session_id", "occupations", "kweights", "energies", "angular_by_species",
            "pseudopotential", "positions", "charges", "cutoff_rho_hartree", "use_nlcc",
            "rho_core_grid", "species_index", "stress_state", "strategy", "kb_strategy",
        ),
    }
    for function, names in expected_signatures.items():
        assert tuple(inspect.signature(function).parameters) == names

    async def scenario() -> tuple[dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            listing = await bridge.listing()
            schemas = {
                tool.name: list((tool.input_schema or {}).get("properties", {}))
                for tool in listing
            }
            ops_record = await bridge.call(
                "calc_symmetry_ops",
                cell=CELL.tolist(),
                positions=POSITIONS.tolist(),
                symbols=SYMBOLS,
            )
            ir_record = await bridge.call(
                "calc_ir_kpoints",
                kmesh=[3, 3, 3],
                cell=CELL.tolist(),
                symmetry_ops=str(ops_record["handles"]["artifact"]),
            )
            return schemas, ir_record

    schemas, ir_record = _run(scenario)
    for name in ASSEMBLY_TOOLS:
        assert "kweights" in schemas[name], f"{name} inputSchema 缺 kweights"
        assert not {"weights", "w_k", "k_weights"} & set(schemas[name])
    assert set(schemas["calc_ir_kpoints"]) == {"kmesh", "reciprocal", "cell", "symmetry_ops"}
    # 同一 dict 的输出同时供 setup(k_cart) 与装配 tool(kweights)（路线甲）
    assert set(ir_record["data"]) == set(IR_KEYS)
    assert [entry["action"] for entry in ir_record["affordances"]][:3] == [
        "setup",
        "accumulate_rho",
        "calc_energy",
    ]


# --------------------------------------------------------------------------- 线程轨真轨对照


def test_ir_k_tool_kpoints_match_driver_oracle_threads() -> None:
    """产品面 ir-k 探测/折叠 == driver oracle ``_setup_kpoints``（逐位；键集 ir 9 / full 5）。"""
    config = prepare_input(scf_si_input(kmesh=[3, 3, 3]))
    pws = enumerate_planewaves(config["cell"], float(config["cutoff_hartree"]))
    oracle_kpoints, oracle_ops = _setup_kpoints(config, pws, True, 1e-5)
    assert set(oracle_kpoints) == set(IR_KEYS)

    async def scenario() -> tuple[dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            ops_record = await bridge.call(
                "calc_symmetry_ops",
                cell=config["cell"].tolist(),
                positions=config["atom_positions"].tolist(),
                symbols=list(config["symbols"]),
            )
            ir_record = await bridge.call(
                "calc_ir_kpoints",
                kmesh=[3, 3, 3],
                cell=config["cell"].tolist(),
                symmetry_ops=str(ops_record["handles"]["artifact"]),
            )
            return ops_record, ir_record

    ops_record, ir_record = _run(scenario)
    assert "error" not in ops_record and "error" not in ir_record
    ops_data = _ops_from_record(ops_record)
    for key in ("rotations", "translations", "time_reversal"):
        assert np.array_equal(ops_data[key], np.asarray(oracle_ops[key])), key
    artifact = prep_book().get(str(ir_record["handles"]["artifact"]))
    _kpoints_record_equal(artifact, oracle_kpoints)
    _kpoints_record_equal(ir_record["data"], oracle_kpoints)
