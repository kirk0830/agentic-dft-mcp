"""wave-23/C15（ADR-0076）：非立方 slab↔C-order 布局桥方向合同回归（B18 缺陷见证升门）。

canonical 合同（数学唯一）：槽 = C++ density-slab flat 偏移 ``z*nx*ny + y*nx + x``（x 最快）；
C-order ``(nx,ny,nz)`` 行 ``i=(x*ny+y)*nz+z``；``density_rows[i] = g_index_grid[i]`` 是该 C-order
行在 slab 的 flat 偏移。故读 slab→C-order = ``gather_rows(slot, rows)``（零拷等价
``slot.reshape(nz,ny,nx).transpose(2,1,0)``，B17 已证）；写 C-order→slab =
``scatter_rows(C_order, rows, npt)``。G 空间桥（``density_g_rows``/``wave_rows``）方向相反且
自洽，不改。

本文件覆盖 B18 两个核心入口（accumulate_rho、push_field/bridge_to_layout）；其余受影响入口
见 ``test_noncubic_bridge_consumers.py``。非立方正交格 diag(8,10,14)→9×13×17（npt 1989 ≤ 32768）
对独立 NumPy 参考 max_abs/rel ≤ 1e-12（ADR-0069 D2/D6，不放宽）；立方 9³ 上 ``g_index_grid`` 为
对合，生产方向与修正前方向逐位（不回归判据）；正确 C-order 写→读回逐位复原。测试侧 NumPy 场/
标记为合法非热点显式 oracle，调用期释放；不新增 FFT/owner/fallback。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.mcp import default_registry  # noqa: E402
from adm.mcp._tools_data import push_field as tool_push_field  # noqa: E402
from adm.mcp._values import book  # noqa: E402
from adm.scf import calc_rho_from_wfc  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    accumulate_rho,
    gather_rows,
    scatter_rows,
    wave_rows,
)
from noncubic_bridge_cases import (  # noqa: E402
    CELLS,
    SI_UPF,
    assert_ref,
    is_involution,
    prepare_cell,
    resident_rows_grid,
    seed_wfc,
)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(SI_UPF)


@pytest.mark.parametrize("cell", CELLS)
def test_accumulate_rho_direction_matches_independent_numpy(
    si_upf: dict, cell: np.ndarray
) -> None:
    """accumulate_rho（_reduce.py:102/109）：非立方须匹配独立 NumPy；立方逐位不回归。"""
    session = Session()
    try:
        prepare_cell(session, si_upf, cell)
        rows, _, npt, shape = resident_rows_grid(session)
        assert npt <= 32768
        ng = int(session.wave_count(0))
        seed_wfc(session, ng, 20261222)
        occupations = np.array([1.25, 0.75], dtype=np.float64)
        kweights = np.array([1.0], dtype=np.float64)

        total_production = np.asarray(
            accumulate_rho(session, [occupations], kweights), dtype=np.float64
        )
        involution = is_involution(rows, npt)
        assert (not involution) if shape[0] != shape[1] or shape[1] != shape[2] else involution

        # 独立 NumPy 参考：Σ_k w_k · scatter_rows(wfc_row, wave_rows) → fft_g_to_grid → |·|²
        wfc_rows = np.asarray(session.wfc(0), dtype=np.complex128)[: occupations.size]
        wave_idx = np.asarray(wave_rows(session, 0), dtype=np.int64)
        full_coefficients = np.stack(
            [scatter_rows(wfc_rows[band], wave_idx, npt) for band in range(occupations.size)],
            axis=0,
        )
        reference = np.asarray(
            calc_rho_from_wfc(full_coefficients, occupations, float(session.volume), shape),
            dtype=np.float64,
        ).reshape(-1) * float(kweights[0])

        # 修正前方向（scatter 读 slab）与修正后方向（gather 读 slab）：立方对合下逐位相同。
        slab = np.asarray(session.rho_grid(), dtype=np.float64)
        corrected = np.asarray(gather_rows(slab, rows), dtype=np.float64) * float(kweights[0])
        legacy = np.asarray(scatter_rows(slab, rows, npt), dtype=np.float64) * float(kweights[0])

        assert_ref(total_production, reference, "accumulate_rho")
        assert total_production.tobytes() == corrected.tobytes()
        if involution:
            assert total_production.tobytes() == legacy.tobytes()
    finally:
        session.close()


@pytest.mark.parametrize("cell", CELLS)
def test_push_field_bridge_to_layout_roundtrip(si_upf: dict, cell: np.ndarray) -> None:
    """push_field 会话槽句柄（_values.py:203/207）：C-order→slab 写向 scatter + 往返逐位。"""
    session = Session()
    session_id = ""
    try:
        prepare_cell(session, si_upf, cell)
        rows, _, npt, _shape = resident_rows_grid(session)
        assert npt <= 32768
        involution = is_involution(rows, npt)
        marker = np.arange(npt, dtype=np.float64) * 0.5 + 1.0
        session_id = default_registry().adopt(session)
        handle = book().put(session_id, "c15_marker", marker)
        correct_slab = np.asarray(scatter_rows(marker, rows, npt), dtype=np.float64)
        legacy_slab = np.asarray(gather_rows(marker, rows), dtype=np.float64)
        for field in ("rho_grid", "vxc_grid"):
            pushed = tool_push_field(session_id, field, handle)
            assert "error" not in pushed, pushed.get("error")
            reader = getattr(session, field)
            resident = np.asarray(reader(), dtype=np.float64).reshape(-1)
            # 正确写向逐位；正确读回（gather）逐位复原独立标记场。
            assert resident.tobytes() == correct_slab.tobytes(), field
            roundtrip = np.asarray(gather_rows(resident, rows), dtype=np.float64)
            assert roundtrip.tobytes() == marker.tobytes(), field
            if involution:
                assert resident.tobytes() == legacy_slab.tobytes(), field
    finally:
        if session_id:
            book().slots(session_id).pop("c15_marker", None)
            default_registry().close(session_id)
        else:
            session.close()
