"""SI-1 线程轨真轨数值门：agent 逐轮编排 ir-k SCF 对 driver oracle（ADR-0081 D11 本卡部分）。

慢门（``slow``）：tools/call 逐轮跑通 3×3×3 ir-k SCF（kpoints/weights 来自 ``calc_ir_kpoints``
tool），对同算法 driver oracle 容差一致；并钉 driver ir-k vs 全网格 ΔE 口径（实测 ~2.11e-10 Ha，
**非逐位**）与键集（ir 9 / full 5）。与快门 ``test_mcp_server_ir_k.py`` 同一 helper 与口径；
两文件共享的模块内常量在此重列（测试模块禁跨模块 import sibling 裸名，见 ``mcp_cases`` docstring）。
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
pytest.importorskip("spglib", reason="ir-k 折叠需要 spglib（可选依赖，缺包显式跳过）")

from adm.mcp._prep_cache import clear_prep_cache  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.scf import run  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions  # noqa: E402
from test_scf.conftest import si_input as scf_si_input  # noqa: E402
from test_session.test_reference.conftest import assert_close  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

#: ir-k 9 键 vs 完整 MP 网格 5 键（D2/D9 键集契约）。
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

#: 参考环容差口径（house norm 定档在 test_session/test_reference/conftest.py）。
ORACLE_TOL = 1e-8
ORACLE_RTOL = 1e-6
#: 3×3×3 ir-k vs 全网格的已知能量差量级（S1-acceptance，实测 2.1099e-10 Ha）。
IR_FULL_ENERGY_DELTA = 1e-9


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例起止清 prep 缓存与句柄表（缓存跨用例会抹掉重探测区分度）。"""
    clear_prep_cache()
    yield
    close_all_sessions()
    clear_prep_cache()


def _run(coroutine_factory):
    """跑一段 in-process MCP 场景（独立 event loop；server 生命周期随 client 走）。"""
    return asyncio.run(coroutine_factory())


@pytest.mark.slow
def test_ir_k_product_agent_scf_threads_matches_driver_oracle(monkeypatch) -> None:
    """线程轨真轨：agent 逐轮编排（tools/call）跑通 ir-k SCF，对 driver oracle 容差一致 + ΔE 口径。

    密度逐代对称化当前无产品面 C-order 桥（属 SI-2/SI-3 范围：symmetrize_rho_g 是驻留 G 空间
    工具），故本测试把 driver oracle 的**同一步**（``_symmetrize_density``）在测试内设为恒等，
    形成与产品面同算法的 oracle；产品面 ir-k kpoints/weights 已由上一测试对其默认对称路逐位钉住。
    """
    import adm.scf.driver._symmetry as driver_symmetry  # noqa: PLC0415

    async def agent_scf() -> dict:
        config = prepare_input(scf_si_input(kmesh=[3, 3, 3]))
        cell = np.asarray(config["cell"], dtype=np.float64)
        positions = np.asarray(config["atom_positions"], dtype=np.float64)
        species_index = np.asarray(config["species_index"], dtype=np.int32)
        cutoff = float(config["cutoff_hartree"])
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            upf = await bridge.call("read_upf", path=str(config["pp_paths"][0]))
            artifact = str(upf["handles"]["artifact"])
            species = upf["diagnostics"]
            positions_list = positions.tolist()
            ops_record = await bridge.call(
                "calc_symmetry_ops",
                cell=cell.tolist(),
                positions=positions_list,
                symbols=list(config["symbols"]),
            )
            ir_record = await bridge.call(
                "calc_ir_kpoints",
                kmesh=[3, 3, 3],
                cell=cell.tolist(),
                symmetry_ops=str(ops_record["handles"]["artifact"]),
            )
            k_cart = ir_record["data"]["k_cart"]
            kweights = [float(value) for value in ir_record["data"]["weights"]]
            charges = [float(species["z_valence"])] * int(positions.shape[0])
            electrons = float(sum(charges))
            await bridge.call(
                "generate_gbas_k", cell=cell.tolist(), cutoff_hartree=cutoff, k_cart=k_cart
            )
            plan = await bridge.call("estimate_nbands", number_of_electrons=electrons)
            nband = int(plan["data"]["nband"])
            vnn = await bridge.call(
                "calc_vnn",
                cell=cell.tolist(),
                atom_positions=positions_list,
                charges=charges,
                cutoff_rho_hartree=4.0 * cutoff,
            )
            ewald = float(vnn["data"])
            angular = [int(value) for value in species["angular_momenta"]]
            angular_by_species = [angular]
            angular_all = angular * int(positions.shape[0])
            presence = [1 if species["has_nlcc"] else 0]
            opened = await bridge.call("init_session", backend="threads", n_threads=1)
            session_id = str(opened["context"]["session_id"])
            try:
                await bridge.call(
                    "setup",
                    session_id=session_id,
                    lattice=cell.ravel().tolist(),
                    cutoff=cutoff,
                    k_cart=k_cart,
                )
                await bridge.call(
                    "allocate_eigensolve", session_id=session_id, nband=nband, expansion_factor=2
                )
                await bridge.call(
                    "allocate_kb", session_id=session_id, angular_momenta=angular_all, natom=1
                )
                await bridge.call("allocate_rho", session_id=session_id)
                await bridge.call("allocate_potential", session_id=session_id)
                await bridge.call(
                    "allocate_forces",
                    session_id=session_id,
                    natom=int(positions.shape[0]),
                    angular_by_species=angular_by_species,
                    radial_sizes=[int(species["mesh_size"])],
                    presence=presence,
                    species_index=species_index.tolist(),
                    cutoff_rho_hartree=4.0 * cutoff,
                )
                await bridge.call(
                    "set_positions_charges",
                    session_id=session_id,
                    positions=positions_list,
                    charges=charges,
                )
                await bridge.call(
                    "init_kbproj_vloc_core_tables",
                    session_id=session_id,
                    pseudopotential=artifact,
                )
                await bridge.call(
                    "init_gplusk_ekin_kb",
                    session_id=session_id,
                    pseudopotential=artifact,
                    species_index=species_index.tolist(),
                    positions=positions_list,
                    k_cart=k_cart,
                )
                atomic = await bridge.call(
                    "init_rho_from_atomic",
                    session_id=session_id,
                    pseudopotential=artifact,
                    species_index=species_index.tolist(),
                    positions=positions_list,
                )
                rho_in = str(atomic["handles"]["rho_in"])
                core = atomic["handles"].get("rho_core_grid")
                rho_core = None if core is None else str(core)
                nk = len(k_cart)
                for ik in range(nk):
                    await bridge.call("init_wfc", session_id=session_id, ik=ik, nband=nband)
                previous: float | None = None
                terms: dict = {}
                occupation_charge = 0.0
                converged = False
                iterations = 0
                for iteration in range(1, 201):
                    iterations = iteration
                    await bridge.call(
                        "calc_vh_vloc_vxc",
                        session_id=session_id,
                        rho_val_grid=rho_in,
                        pseudopotential=artifact,
                        species_index=species_index.tolist(),
                        positions=positions_list,
                        rho_core_grid=rho_core,
                    )
                    await bridge.call("potential_grid", session_id=session_id)
                    evals_by_k = []
                    for ik in range(nk):
                        evaluation = await bridge.call(
                            "solve_warm", session_id=session_id, ik=ik, nband=nband
                        )
                        assert "error" not in evaluation, evaluation.get("error")
                        evals_by_k.append(evaluation["data"]["evals"])
                    occupation = await bridge.call(
                        "calc_occupation",
                        session_id=session_id,
                        kweights=kweights,
                        n_electrons=electrons,
                        sigma=0.0,
                        evals_by_k=evals_by_k,
                        method="fermi-dirac",
                    )
                    assert "error" not in occupation, occupation.get("error")
                    occupation_charge = float(
                        sum(
                            weight * float(np.sum(bands))
                            for weight, bands in zip(
                                kweights, occupation["data"]["occupations"]
                            )
                        )
                    )
                    occupation_ref = str(occupation["handles"]["occupation"])
                    accumulated = await bridge.call(
                        "accumulate_rho",
                        session_id=session_id,
                        occupations_by_k=occupation_ref,
                        kweights=kweights,
                    )
                    rho_out = str(accumulated["handles"]["rho_out"])
                    terms = await bridge.call(
                        "calc_energy",
                        session_id=session_id,
                        occupations_by_k=occupation_ref,
                        kweights=kweights,
                        ewald_energy=ewald,
                        entropy=float(occupation["data"]["entropy"]),
                        smearing_sigma=0.0,
                        rho_val_grid=rho_in,
                        rho_core_grid=rho_core,
                        number_of_bands=occupation["data"]["number_of_bands"],
                    )
                    assert "error" not in terms, terms.get("error")
                    free_energy = float(terms["data"]["free_energy"])
                    residual = await bridge.call(
                        "calc_drho",
                        session_id=session_id,
                        rho_new=rho_out,
                        rho_old=rho_in,
                        number_of_electrons=electrons,
                    )
                    verdict = await bridge.call(
                        "check_rho_e_conv",
                        drho=float(residual["data"]["drho"]),
                        free_energy=free_energy,
                        previous_free_energy=previous,
                        tol_drho=1e-8,
                        tol_energy=1e-8,
                    )
                    previous = free_energy
                    if verdict["data"]["converged"]:
                        converged = True
                        break
                    mixed = await bridge.call(
                        "mix_rho",
                        session_id=session_id,
                        rho_out=rho_out,
                        rho_in=rho_in,
                        method="pulay",
                        alpha=0.4,
                        history_size=8,
                    )
                    rho_in = str(mixed["handles"]["rho_in"])
                return {
                    "converged": converged,
                    "iterations": iterations,
                    "energy": float(terms["data"]["energy"]),
                    "free_energy": float(terms["data"]["free_energy"]),
                    "occupation_charge": occupation_charge,
                    "electrons": electrons,
                    "kweights": kweights,
                    "nk": nk,
                }
            finally:
                await bridge.call("close", session_id=session_id)

    agent = _run(agent_scf)
    assert agent["converged"] is True, f"ir-k agent SCF 未收敛（{agent['iterations']} 代）"
    assert agent["nk"] == 4
    assert sum(agent["kweights"]) == pytest.approx(1.0, abs=1e-14)
    assert agent["occupation_charge"] == pytest.approx(agent["electrons"], abs=1e-8), (
        "Σ_k w_k Σ_n f_nk 必须等于 N_e（电荷守恒是占据求根内在约束）"
    )

    # 同算法 driver oracle（ir-k 折叠 + 每代密度对称化在测试内置恒等，见 docstring）
    monkeypatch.setattr(driver_symmetry, "_symmetrize_density", lambda rho, ops, triples, shape: rho)
    oracle = run(
        scf_si_input(kmesh=[3, 3, 3]),
        use_symmetry=True,
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
    )
    assert oracle["converged"] is True
    assert oracle["kpoints"]["nk"] == 4
    assert_close(
        agent["energy"], oracle["energy"], atol=ORACLE_TOL, rtol=ORACLE_RTOL,
        label="threads ir-k agent vs driver",
    )
    assert_close(
        agent["free_energy"], oracle["free_energy"], atol=ORACLE_TOL, rtol=ORACLE_RTOL,
        label="threads ir-k agent vs driver free_energy",
    )

    # 容差口径（紧收敛）：driver ir-k vs 完整 MP 网格 ΔE ~2.11e-10 Ha（非逐位；键集 ir 9 / full 5）
    monkeypatch.undo()
    tight = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-12}
    folded = run(scf_si_input(kmesh=[3, 3, 3]), use_symmetry=True, **tight)
    full = run(scf_si_input(kmesh=[3, 3, 3]), use_symmetry=False, **tight)
    assert set(folded["kpoints"]) == set(IR_KEYS)
    assert set(full["kpoints"]) == set(FULL_GRID_KEYS)
    assert folded["kpoints"]["nk"] == 4 and full["kpoints"]["nk"] == 27
    assert float(np.sum(folded["kpoints"]["weights"])) == pytest.approx(1.0, abs=1e-14)
    delta = abs(float(folded["energy"]) - float(full["energy"]))
    assert delta < IR_FULL_ENERGY_DELTA, (
        f"ir-k vs 全网格 ΔE = {delta:.3e} Ha 超出容差口径 {IR_FULL_ENERGY_DELTA:.0e}"
    )
