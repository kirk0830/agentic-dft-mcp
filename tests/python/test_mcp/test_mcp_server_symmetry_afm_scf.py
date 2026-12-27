"""SI-2 慢门：产品面 nspin=2 磁群 ir-k 全链 vs driver S2 oracle（ADR-0081 D4/D5/D11 本卡部分）。

**被测的全链**（磁序 AFM 种子 ``[0.5, -0.5]``，Si 金刚石 3×3×3 → 5 ir-k）

1. ``calc_symmetry_ops`` 喂共线种子磁矩（SI-1 D3）⇒ 磁群 227.130（48 op、24 θ=1）；
2. ``calc_ir_kpoints`` ⇒ 9 键 ir-k dict（nk=5、orbit_sizes [1,4,4,6,12]、Σw=1）；
   以上两步对 driver oracle ``_setup_kpoints`` 逐位一致（op 表 + 折叠 dict）。
3. ``setup``/装配 + 逐代 SCF：每代把 (ρ_total, m) 投到 **产品面 MCP tool**
   ``symmetrize_rho_g``（A 基 (npt,2)、逐通道 character total/m；G 空间 → 工具 → 实空间回写）；
4. 收敛后 ``forces`` + 产品面 MCP tool ``symmetrize_forces``（磁群 op 集；理想位力投影）。

**期望值来源（不是实现自证）**

- driver S2 oracle：``run(nspin=2, initial_magnetization=[0.5,-0.5], kmesh=3×3×3, use_symmetry=True,
  max_iter=300, tol_drho=1e-11, tol_energy=1e-12)``（同 ``test_scf/test_spin_symmetry.py`` 的
  ``afm_ir`` 腿）；能量/自由能/电荷按 house norm 容差对照（``atol=1e-8, rtol=1e-6``，同 SI-1 慢门）。
- **ir-k 轨迹非逐位**：driver AFM ir vs 全网格实测 ``ΔE ≈ 2.14e-10 Ha``（S2-acceptance）；
  本测试断言该量级 ``< 1e-9 Ha``，并断言产品面能量对全网格同量级（非逐位）。

**已知边界（诚实记录）**：产品面 MCP 数值 tool（calc_occupation / accumulate_rho / calc_energy /
calc_vh_vloc_vxc 等）是 **nspin=1** 形态（D7甲 签名冻结），无 nspin=2 通道入参；故本测试的「装配」
腿复用 Session facade 的 nspin=2 原语（``adm.session._reference`` 的同源装配/逐代函数，与
``reference_scf`` 同一产品 Session 面），只有对称性步骤走 MCP tool。D4/D5 两个新 tool 在链中被真实
调用（每代密度对称化 + 收敛后力投影）；MCP 数值 tool 的 nspin=2 通道化不在 SI-2 范围。

运行（abk-py，需 spglib + fastmcp + libxc；慢门 ~数十秒）：

    python -m pytest tests/python/test_mcp/test_mcp_server_symmetry_afm_scf.py -q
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
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")
pytest.importorskip("spglib", reason="磁群 ir-k 需要 spglib（可选依赖，缺包显式跳过）")

from adm.mcp import _values  # noqa: E402
from adm.mcp._prep_cache import clear_prep_cache  # noqa: E402
from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp._values import prep_book, resolve_array  # noqa: E402
from adm.mcp._wiring import materialise  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.scf import (  # noqa: E402
    calc_ir_kpoints as ir_kpoints_primitive,
    fft_g_to_grid,
    fft_grid_to_g,
    libxc,
    run,
)
from adm.scf.davidson import (  # noqa: E402
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)
from adm.scf.driver._convergence import _calc_spin_drho  # noqa: E402
from adm.scf.driver._density import (  # noqa: E402
    _split_density_by_magnetization,
    _split_total_and_magnetization,
)
from adm.scf.driver._setup import (  # noqa: E402
    DEFAULT_NBAND_SMEARING_FACTOR,
    _setup_kpoints,
)
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.planewave import enumerate_planewaves  # noqa: E402
from adm.scf.symmetry import calc_symmetry_ops as ops_primitive  # noqa: E402
from adm.session import _reference as reference_loop  # noqa: E402
from adm.session import _reference_spin as reference_spin  # noqa: E402
from adm.session import check_rho_e_conv, mix_rho  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions  # noqa: E402
from test_scf.conftest import si_input as scf_si_input  # noqa: E402
from test_session.test_reference.conftest import assert_close  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：端到端用例跳过
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

#: Si 金刚石 AFM 种子（S2 校准：48 op、24 θ=1、BNS 227.130 type-III）。
AFM_SEED = [0.5, -0.5]
#: 磁群身份（S2 Step 0 校准值）。
AFM_UNI_NUMBER = 1632
AFM_BNS_NUMBER = "227.130"
AFM_THETA1 = 24
#: 紧 SCF 参数（与 test_scf/test_spin_symmetry.py 的 afm_ir 腿同参）。
TIGHT = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-12}
#: house norm 容差（同 SI-1 慢门，非逐位）。
ORACLE_TOL = 1e-8
ORACLE_RTOL = 1e-6
#: 3×3×3 ir-k vs 全网格的 AFM 已知能量差量级（S2-acceptance 实测 2.14e-10 Ha；非逐位）。
IR_FULL_DELTA = 1e-9
#: 1 Ha/Bohr → eV/Å。
HA_BOHR_TO_EV_ANGSTROM = 27.211386245988 / 0.529177210903
#: 3×3×3 AFM 磁群 ir-k 轨道大小（S2 实测）。
AFM_ORBIT_SIZES = [1, 4, 4, 6, 12]


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例起止清 prep 缓存与句柄表（防跨用例串味）。"""
    clear_prep_cache()
    _values.reset()
    yield
    close_all_sessions()
    _values.reset()
    clear_prep_cache()


def _ops_from_record(record: dict) -> dict:
    assert "error" not in record, record.get("error")
    return {
        key: np.asarray(record["data"][key])
        for key in ("rotations", "translations", "time_reversal")
    }


def _kpoints_equal(left: dict, right: dict) -> None:
    """逐位比较两份 ir-k dict（数组/标量/元组按各自口径）。"""
    assert set(left) == set(right), (sorted(left), sorted(right))
    for key in left:
        mine, oracle = left[key], right[key]
        if isinstance(oracle, np.ndarray):
            assert np.array_equal(np.asarray(mine), oracle), key
        elif isinstance(oracle, tuple):
            assert tuple(mine) == oracle, key
        else:
            assert mine == oracle, key


async def _product_chain(monkeypatch) -> dict:
    """产品面 nspin=2 磁群 ir-k 全链（MCP 对称性 tool + Session nspin=2 装配原语）。"""
    config = prepare_input(
        scf_si_input(kmesh=[3, 3, 3], nspin=2, initial_magnetization=AFM_SEED)
    )
    async with Client(build_server()) as client:
        bridge = Bridge(client)
        await bridge.listing()
        ops_record = await bridge.call(
            "calc_symmetry_ops",
            cell=config["cell"].tolist(),
            positions=config["atom_positions"].tolist(),
            symbols=list(config["symbols"]),
            magnetization=AFM_SEED,
        )
        assert "error" not in ops_record, ops_record.get("error")
        ops_handle = str(ops_record["handles"]["artifact"])
        ir_record = await bridge.call(
            "calc_ir_kpoints",
            kmesh=[3, 3, 3],
            cell=config["cell"].tolist(),
            symmetry_ops=ops_handle,
        )
        assert "error" not in ir_record, ir_record.get("error")
        ir_kpoints = prep_book().get(str(ir_record["handles"]["artifact"]))
        # 产品面 ir-k dict 喂装配（setup 的 k_cart/weights 来自同一 9 键 dict）
        monkeypatch.setattr(
            reference_loop, "make_mp_kmesh", lambda cell, kmesh: (ir_kpoints, None)
        )
        opened = await bridge.call("init_session", backend="threads", n_threads=1)
        assert "error" not in opened, opened.get("error")
        session_id = str(opened["context"]["session_id"])
        session = default_registry().get(session_id)
        try:
            staged = reference_loop._stage(
                session,
                config,
                energy_tolerance=DEFAULT_ENERGY_TOLERANCE,
                residual_tolerance=DEFAULT_RESIDUAL_TOLERANCE,
                max_eigen_iterations=DEFAULT_MAX_ITERATIONS,
                expansion_factor=DEFAULT_EXPANSION_FACTOR,
                use_nlcc=True,
                smearing_sigma=0.0,
                smearing_method="fermi-dirac",
                nband=None,
                nband_smearing_factor=DEFAULT_NBAND_SMEARING_FACTOR,
            )
            pws = staged["pws"]
            grid_shape = tuple(int(value) for value in pws["grid_shape"])
            npt = int(pws["npt"])
            volume_per_point = float(session.volume) / float(npt)
            n_electrons = float(staged["number_of_electrons"])
            rho_grid = np.asarray(staged["rho_grid"], dtype=np.float64)
            history: list = []
            history_spin: list = []
            previous_free: float | None = None
            wfc_start = None
            generation: dict = {}
            converged = False
            n_iter = 0
            symmetry_calls = 0
            for iteration in range(1, int(TIGHT["max_iter"]) + 1):
                n_iter = iteration
                generation = reference_spin._run_generation_spin(
                    session, staged, rho_grid, wfc_start
                )
                rho_total_new, moment_new = _split_total_and_magnetization(generation["rho_new"])
                rho_total_in, moment_in = _split_total_and_magnetization(rho_grid)
                pair = np.stack(
                    [
                        fft_grid_to_g(rho_total_new, grid_shape),
                        fft_grid_to_g(moment_new, grid_shape),
                    ],
                    axis=-1,
                )
                pair_handle = materialise(session_id, "rho_pair_g", pair)
                sym_record = await bridge.call(
                    "symmetrize_rho_g",
                    session_id=session_id,
                    symmetry_ops=ops_handle,
                    rho_g=pair_handle,
                    write_back=False,
                )
                assert "error" not in sym_record, sym_record.get("error")
                symmetry_calls += 1
                slot = np.asarray(
                    resolve_array(sym_record["handles"]["rho_g_sym"], session_id),
                    dtype=np.complex128,
                )
                rho_total_sym = np.real(fft_g_to_grid(slot[:, 0], grid_shape))
                moment_sym = np.real(fft_g_to_grid(slot[:, 1], grid_shape))
                drho = _calc_spin_drho(
                    rho_total_sym - rho_total_in,
                    moment_sym - moment_in,
                    volume_per_point,
                    n_electrons,
                )
                free_energy = float(generation["terms"]["free_energy"])
                converged = check_rho_e_conv(
                    drho,
                    free_energy,
                    previous_free,
                    float(TIGHT["tol_drho"]),
                    float(TIGHT["tol_energy"]),
                )
                previous_free = free_energy
                if converged:
                    break
                total_next, history = mix_rho(
                    rho_total_sym, rho_total_in, history, "pulay", 0.4, 8
                )
                moment_next, history_spin = mix_rho(
                    moment_sym, moment_in, history_spin, "pulay", 0.4, 8
                )
                rho_grid = _split_density_by_magnetization(total_next, moment_next, 2)
                wfc_start = generation["wfc"]
            raw_forces = reference_loop._calc_forces(session, staged, generation)
            force_record = await bridge.call(
                "symmetrize_forces",
                session_id=session_id,
                symmetry_ops=ops_handle,
                forces=np.asarray(raw_forces, dtype=np.float64).tolist(),
                write_back=True,
            )
            assert "error" not in force_record, force_record.get("error")
            forces = np.asarray(force_record["data"]["forces"], dtype=np.float64)
            forces_sym_slot = np.asarray(
                resolve_array(force_record["handles"]["forces_sym"], session_id),
                dtype=np.float64,
            )
            rho_total_final = np.asarray(rho_grid, dtype=np.float64).sum(axis=-1)
            charge = float(volume_per_point * np.sum(rho_total_final))
            return {
                "ops_record": ops_record,
                "ir_record": ir_record,
                "energy": float(generation["terms"]["energy"]),
                "free_energy": float(generation["terms"]["free_energy"]),
                "charge": charge,
                "forces": forces,
                "forces_sym_slot": forces_sym_slot,
                "session_id": session_id,
                "raw_forces": np.asarray(raw_forces, dtype=np.float64),
                "converged": bool(converged),
                "iterations": n_iter,
                "symmetry_calls": symmetry_calls,
                "force_record": force_record,
                "nk": int(len(ir_kpoints["k_cart"])),
                "weights_sum": float(np.sum(ir_kpoints["weights"])),
                "orbit_sizes": sorted(int(v) for v in ir_kpoints["orbit_sizes"]),
            }
        finally:
            await bridge.call("close", session_id=session_id)


# --------------------------------------------------------------------- 慢门全链

@pytest.mark.slow
@needs_libxc
def test_product_afm_magnetic_ir_k_chain_matches_driver_s2_oracle(monkeypatch) -> None:
    """产品面 nspin=2 磁群 ir-k 全链 vs driver S2 oracle（容差对照，非逐位）。"""
    product = asyncio.run(_product_chain(monkeypatch))

    # 1) 磁群 ops + ir-k dict 对 driver oracle ``_setup_kpoints`` 逐位一致
    config = prepare_input(
        scf_si_input(kmesh=[3, 3, 3], nspin=2, initial_magnetization=AFM_SEED)
    )
    pws = enumerate_planewaves(config["cell"], float(config["cutoff_hartree"]))
    oracle_kpoints, oracle_ops = _setup_kpoints(config, pws, True, 1e-5)
    ops_record = product["ops_record"]
    assert ops_record["diagnostics"]["magnetic"] is True
    assert ops_record["diagnostics"]["uni_number"] == AFM_UNI_NUMBER
    assert ops_record["diagnostics"]["bns_number"] == AFM_BNS_NUMBER
    assert ops_record["diagnostics"]["n_time_reversal"] == AFM_THETA1
    ops = _ops_from_record(ops_record)
    for key in ("rotations", "translations", "time_reversal"):
        assert np.array_equal(ops[key], np.asarray(oracle_ops[key])), key
    ir_artifact = prep_book().get(str(product["ir_record"]["handles"]["artifact"]))
    _kpoints_equal(ir_artifact, oracle_kpoints)
    _kpoints_equal(product["ir_record"]["data"], oracle_kpoints)
    expected_ir = ir_kpoints_primitive(
        (3, 3, 3),
        2.0 * np.pi * np.linalg.inv(config["cell"]).T,
        ops_primitive(
            config["cell"],
            config["atom_positions"],
            list(config["symbols"]),
            magnetization=AFM_SEED,
        ),
    )
    _kpoints_equal(ir_artifact, expected_ir)

    # 2) ir-k 契约：5 k、orbit_sizes [1,4,4,6,12]、Σw=1
    assert product["nk"] == 5
    assert product["orbit_sizes"] == AFM_ORBIT_SIZES
    assert product["weights_sum"] == pytest.approx(1.0, abs=1e-14)
    assert product["converged"] is True, (
        f"产品面 AFM ir-k SCF 未收敛（{product['iterations']} 代）"
    )
    assert product["symmetry_calls"] == product["iterations"], (
        "每代 SCF 必须恰好调一次 symmetrize_rho_g（(ρ_total,m) 对称化；禁融合）"
    )

    # 3) driver S2 oracle（ir 腿 + 全网格腿）
    oracle_ir = run(
        scf_si_input(kmesh=[3, 3, 3], nspin=2, initial_magnetization=AFM_SEED),
        use_symmetry=True,
        **TIGHT,
    )
    oracle_full = run(
        scf_si_input(kmesh=[3, 3, 3], nspin=2, initial_magnetization=AFM_SEED),
        use_symmetry=False,
        **TIGHT,
    )
    assert oracle_ir["converged"] is True and oracle_full["converged"] is True
    assert oracle_ir["kpoints"]["nk"] == 5 and oracle_full["kpoints"]["nk"] == 27
    assert sorted(int(v) for v in oracle_ir["kpoints"]["orbit_sizes"]) == AFM_ORBIT_SIZES

    # 4) 容差对照（非逐位）：产品面全链 vs driver ir oracle（house norm）
    assert_close(
        product["energy"],
        oracle_ir["energy"],
        atol=ORACLE_TOL,
        rtol=ORACLE_RTOL,
        label="product AFM ir-k chain vs driver ir oracle energy",
    )
    assert_close(
        product["free_energy"],
        oracle_ir["free_energy"],
        atol=ORACLE_TOL,
        rtol=ORACLE_RTOL,
        label="product AFM ir-k chain vs driver ir oracle free_energy",
    )
    assert_close(
        product["charge"],
        oracle_ir["charge"],
        atol=ORACLE_TOL,
        rtol=ORACLE_RTOL,
        label="product AFM ir-k chain vs driver ir oracle charge",
    )
    assert abs(product["charge"] - 8.0) < 1e-8

    # 5) ir vs 全网格非逐位量级（ΔE ≈ 2.14e-10 Ha；容差口径 < 1e-9）
    delta_oracle = abs(float(oracle_ir["energy"]) - float(oracle_full["energy"]))
    delta_product = abs(product["energy"] - float(oracle_full["energy"]))
    assert delta_oracle < IR_FULL_DELTA, (
        f"driver ir vs 全网格 ΔE = {delta_oracle:.3e} Ha 超出 {IR_FULL_DELTA:.0e}"
    )
    assert delta_product < IR_FULL_DELTA, (
        f"产品面 ir vs 全网格 ΔE = {delta_product:.3e} Ha 超出 {IR_FULL_DELTA:.0e}"
    )

    # 6) 力投影：投影前理想位假力非零、投影后残力 < 1e-9 eV/Å（磁群 op 集；symmetrize_forces tool）
    raw_eV = float(np.abs(product["raw_forces"]).max()) * HA_BOHR_TO_EV_ANGSTROM
    projected_eV = float(np.abs(product["forces"]).max()) * HA_BOHR_TO_EV_ANGSTROM
    print(
        f"[si-2 afm full chain] E_product={product['energy']:.12f} "
        f"E_oracle_ir={float(oracle_ir['energy']):.12f} "
        f"delta_ir_full={delta_oracle:.3e} delta_prod_full={delta_product:.3e} "
        f"iterations={product['iterations']} raw_F={raw_eV:.3e} eV/A "
        f"proj_F={projected_eV:.3e} eV/A"
    )
    assert raw_eV > 1e-6, (
        f"投影前力已近零（{raw_eV:.3e} eV/Å）⇒ 力投影断言没有区分度"
    )
    assert projected_eV < 1e-9, f"力投影后理想位残力 {projected_eV:.3e} eV/Å 应 < 1e-9"
    assert projected_eV < raw_eV * 1e-5
    force_record = product["force_record"]
    assert force_record["diagnostics"]["n_operations"] == 48
    assert str(force_record["diagnostics"]["write_back"]).startswith(
        "caller-owned 槽 forces_sym"
    )
    assert np.array_equal(product["forces_sym_slot"], product["forces"])
    assert force_record["handles"]["forces_sym"] == (
        f"buf://session/{product['session_id']}/forces_sym"
    )
