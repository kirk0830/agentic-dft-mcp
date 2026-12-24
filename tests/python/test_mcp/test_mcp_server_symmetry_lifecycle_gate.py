"""SI-3 D11-c：产品面对称性生命周期计数门（三轨；计数法，禁计时断言）。

**全部判据是调用计数（ADR-0065／ADR-0075 D6：禁计时断言）**，在 ``threads`` / ``mpi-{1,2,4}`` /
``gpu`` 三轨会话上钉三件事（ADR-0081 D11-c）：

1. ``@cached_prep`` 探测/折叠命中零重算：同几何第二次 ``calc_symmetry_ops`` / ``calc_ir_kpoints``
   命中缓存、**原语调用计数不增**；几何位移 ⇒ 参数变 ⇒ 自然失效重探测一次（SI-1 快门的计数
   门在 MPI/GPU 轨巩固）。
2. **每代恰一次群平均（禁融合）**：nspin=2 磁群 ir-k 全链（AFM 种子 [0.5,−0.5]，3×3×3 → 5 ir-k）
   每代 SCF 恰好调**一次**产品面 ``symmetrize_rho_g``（A 基 (ρ_total, m)），其内恰好**两次**群平均
   核（``_calc_group_average``：channel 0 total ＋ channel 1 m）——不融合、不跳过；
   收敛能量/自由能/电荷与力投影对 threads 容差对照（house norm，非逐位）。
3. **setup 一次跨 SCF 步驻留**（ADR-0056 §11）：整条链（数十代）期间 ops 探测 / ir-k 折叠各恰好
   **1 次**（无冗余重建）；链后再取同几何 ⇒ 命中缓存（hits+2、misses 不增）。

**期望值来源（不是实现自证）**：数值参照＝threads 轨同一产品面链（``assert_close``，house norm
容差）；计数期望是结构量（探测 1 / 折叠 1 / 每代群平均恰 1 次 tool 调用与 2 次核调用）。
链内装配腿复用 Session facade 的 nspin=2 原语（MCP 数值 tool 是 nspin=1 形态，SI-2 已登记偏离）
——**对称性步骤全走产品面 tool**（观测种子→ir-k 折叠→每代 ``symmetrize_rho_g``→收敛后
``symmetrize_forces``）。不可用轨道显式 skip，绝不假装通过。

运行（abk-py 覆盖 threads＋MPI；abk-gpu 覆盖 GPU 真轨；slow 门）：

    python -m pytest tests/python/test_mcp/test_mcp_server_symmetry_lifecycle_gate.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001  （必须先于 adm；见 mcp_cases 模块 docstring）

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
    REPO_ROOT / "tests" / "python" / "test_mpi_session",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("spglib", reason="对称性探测/群平均需要 spglib（可选依赖，缺包显式跳过）")

from adm.mcp._prep_cache import cache_stats  # noqa: E402
from adm.scf import libxc  # noqa: E402
from symmetry_track_cases import (  # noqa: E402
    CUBIC_CELL,
    CUBIC_POSITIONS,
    HA_BOHR_TO_EV_ANGSTROM,
    OTHER_TRACKS,
    TRACKS,
    close_all_tracks,
    fold_ir,
    install_counters,
    opened_track,
    probe_ops,
    reset_books,
    run_afm_chain,
)
from test_session.test_reference.conftest import assert_close  # noqa: E402

#: 单原子沿 z 位移 0.02 Bohr（破缺立方对称 ⇒ 探测参数变、缓存自然失效；SI-1 快门同口径）。
DISPLACED_POSITIONS = CUBIC_POSITIONS + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.02]])

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：全链用例跳过
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")


@pytest.fixture(autouse=True)
def _release_state():
    """每用例起止清 prep 缓存/槽表并收掉会话（计数门要求冷缓存起算）。"""
    reset_books()
    yield
    close_all_tracks()
    reset_books()


@pytest.fixture(scope="module")
def threads_chain() -> dict:
    """threads 轨参照 AFM 全链（模块级一份；数值参照 ＋ 它自己的计数门证据）。"""
    with pytest.MonkeyPatch.context() as patch:
        return run_afm_chain("threads", patch)


@pytest.mark.parametrize("track", TRACKS)
def test_cached_prep_probe_and_fold_hit_zero_recompute(
    track: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同几何二次探测/折叠命中缓存（原语零重算 ＋ cache_stats）；几何位移 ⇒ 自然失效。"""
    counts = install_counters(monkeypatch)
    with opened_track(track):
        first = probe_ops(CUBIC_CELL, CUBIC_POSITIONS)
        second = probe_ops(CUBIC_CELL, CUBIC_POSITIONS)
        fold_first = fold_ir(CUBIC_CELL, str(first["handles"]["artifact"]))
        fold_second = fold_ir(CUBIC_CELL, str(second["handles"]["artifact"]))
        assert counts["probe"] == 1, "同几何二次探测必须命中缓存（零重算）"
        assert counts["fold"] == 1, "同几何二次折叠必须命中缓存（零重算）"
        assert second["data"] == first["data"]
        assert fold_second["data"] == fold_first["data"]
        stats = cache_stats()
        assert (stats["misses"], stats["hits"], stats["size"]) == (2, 2, 2), stats
        assert first["diagnostics"]["n_operations"] == 48
        assert fold_first["data"]["nk"] == 4 and fold_first["data"]["nk_full"] == 27
        assert float(np.sum(fold_first["data"]["weights"])) == pytest.approx(1.0, abs=1e-14)
        displaced = probe_ops(CUBIC_CELL, DISPLACED_POSITIONS)
        assert counts["probe"] == 2, "几何位移 ⇒ 参数变 ⇒ 自然失效（重探测一次）"
        assert displaced["diagnostics"]["n_operations"] < 48


@pytest.mark.slow
@needs_libxc
@pytest.mark.parametrize("track", OTHER_TRACKS)
def test_afm_chain_count_gate_matches_threads(
    track: str, monkeypatch: pytest.MonkeyPatch, threads_chain: dict
) -> None:
    """每代恰一次群平均（禁融合）＋ setup 一次跨 SCF 步驻留：三轨对 threads 容差数值门。"""
    chain = run_afm_chain(track, monkeypatch)
    for label, measured in (("threads", threads_chain), (track, chain)):
        assert measured["converged"] is True, label
        assert measured["symmetry_calls"] == measured["iterations"], (
            f"{label}: 每代 SCF 须恰一次 symmetrize_rho_g（禁融合/禁跳过）"
        )
        assert measured["counts"]["group_average"] == 2 * measured["iterations"], (
            f"{label}: 每代恰两次群平均核（total ＋ m 两 character）"
        )
        assert measured["counts"]["probe"] == 1 and measured["counts"]["fold"] == 1, (
            f"{label}: ops 探测 / ir-k 折叠 setup 一次（跨 SCF 步零重建）"
        )
        ops_diagnostics = measured["ops_record"]["diagnostics"]
        assert ops_diagnostics["magnetic"] is True, label
        assert ops_diagnostics["n_operations"] == 48, label
        assert ops_diagnostics["n_time_reversal"] == 24, label
        assert ops_diagnostics["bns_number"] == "227.130", label
        ir_diagnostics = measured["ir_record"]["diagnostics"]
        assert ir_diagnostics["nk"] == 5 and ir_diagnostics["nk_full"] == 27, label
        weights = np.asarray(measured["ir_kpoints"]["weights"], dtype=np.float64)
        assert float(np.sum(weights)) == pytest.approx(1.0, abs=1e-14), label
        residual = float(np.abs(measured["forces"]).max()) * HA_BOHR_TO_EV_ANGSTROM
        assert residual < 1e-9, f"{label}: 磁群力投影理想位残力 {residual:.3e} eV/Å 应 < 1e-9"
        assert measured["raw_force_eV"] > 1e-6, f"{label}: 投影前力须非零（否则断言无区分度）"
        assert measured["forces_record"]["diagnostics"]["n_operations"] == 48, label
    # 链后（跨 SCF 步窗口）再取同几何：命中缓存（零重算；hits+2、misses 不增）
    ops_again = probe_ops(CUBIC_CELL, CUBIC_POSITIONS, seed=True)
    fold_ir(CUBIC_CELL, str(ops_again["handles"]["artifact"]))
    assert chain["counts"]["probe"] == 1 and chain["counts"]["fold"] == 1
    stats = cache_stats()
    assert (stats["misses"], stats["hits"], stats["size"]) == (2, 2, 2), stats
    # 三轨数值对照（house norm 容差，非逐位）：收敛能量/自由能/电荷/投影力
    for key in ("energy", "free_energy", "charge"):
        assert_close(chain[key], threads_chain[key], label=f"{track} AFM chain {key}")
    assert abs(chain["charge"] - 8.0) < 1e-8
    assert_close(chain["forces"], threads_chain["forces"], label=f"{track} projected forces")
