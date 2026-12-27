"""W6-4（ADR-0085 A3.5.1）：非内置原子中心算子纯 MCP 积木仿写硬门（threads / MPI / GPU）。

算符定义、独立 numpy 参考与积木装配在 ``range_sep_imitation_cases.py``（本文件只放硬门用例）。
会话建立与全部数值调用只经公开入口：零 ``adm.session._*`` 私有导入、零 ``session._impl``。
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm.mcp._tools_generic_ops import (  # noqa: E402
    field_form_factor_force,
    quadratic_form_contract,
    quadratic_form_value,
)
from adm.mcp._tools_grid import integrate_boxes  # noqa: E402
from adm.mcp._tools_point_stencil import (  # noqa: E402
    build_point_stencil,
    point_stencil_tables,
    radial_basis_table,
    stencil_gather_points,
    stencil_scatter_points,
)
from range_sep_imitation_cases import (  # noqa: E402
    ALPHA,
    ALPHA_ALT,
    angular_y00,
    BAND_WEIGHTS,
    BAND_WEIGHTS_ALT,
    D_BLOCKS,
    D_BLOCKS_ALT,
    NATOM,
    NBAND,
    POSITIONS,
    RC,
    RC_ALT,
    _payload,
    basis_tables,
    gather_points,
    grid_shape,
    gpu_skip_reason,
    mpi_skip_reason,
    point_cloud,
    radial_analytic,
    reference_gradient_projection,
    reference_lr,
    reference_projection,
    reference_sr,
    run_custom_operator,
    total_energy_at,
    track_session,
    wave_seed,
)
# --------------------------------------------------------------------------- 硬门测试


def test_gb_tables_match_analytic_reference() -> None:
    """G-B 值与梯度表对独立解析 ``f(r)``/``f'(r)``（样条精度），且第二组参数同样成立。"""
    points, _, _ = point_cloud(POSITIONS)
    with track_session("threads") as session_id:
        for angles, cutoff in ((ALPHA, RC), (ALPHA_ALT, RC_ALT)):
            values_tables = basis_tables(
                session_id, points, POSITIONS, angles=angles, cutoff=cutoff, quantity="values"
            )
            gradient_tables = basis_tables(
                session_id, points, POSITIONS, angles=angles, cutoff=cutoff, quantity="gradient"
            )
            for atom in range(NATOM):
                offsets = points - POSITIONS[atom]
                radius = np.linalg.norm(offsets, axis=1)
                reference_values, reference_slopes = radial_analytic(radius, angles, cutoff)
                safe = np.where(radius > 0.0, radius, 1.0)
                unit = offsets / safe[:, None]
                value_error = float(
                    np.max(np.abs(values_tables[atom] - reference_values * angular_y00()))
                )
                assert value_error <= 1e-6
                # 独立解析梯度参考：∇_r(f_c·Y_00) = Y_00·f_c'(r)·û（行 = 3·channel + comp）
                gradient_error = 0.0
                scale = 1.0
                for channel in range(2):
                    dchi = (reference_slopes[channel] * angular_y00())[:, None] * unit
                    for component in range(3):
                        row = 3 * channel + component
                        expected = dchi[:, component]
                        scale = max(scale, float(np.max(np.abs(expected))))
                        gradient_error = max(
                            gradient_error,
                            float(np.max(np.abs(gradient_tables[atom][row] - expected))),
                        )
                assert gradient_error <= 1e-5 * scale
                print(
                    f"\n[gb] angles={angles} cutoff={cutoff} atom={atom} "
                    f"value_err={value_error:.3e} gradient_err={gradient_error:.3e}"
                )


def test_ga_adjoint_and_projection_integrate_pairs_numpy() -> None:
    """G-A 互伴 ``<Wψ,φ>=<ψ,Wᵀφ>`` ≤1e-12；``integrate_boxes`` 投影 == numpy 点求积。"""
    psi_g = wave_seed()
    points, atom_of_point, weights = point_cloud(POSITIONS)
    with track_session("threads") as session_id:
        token, psi_points = gather_points(session_id, points, atom_of_point, psi_g)
        tables = point_stencil_tables(session_id, stencil=token)
        assert "error" not in tables
        assert np.asarray(tables["data"]["weights"]).shape == (points.shape[0], 24)
        tables_record = build_point_stencil(
            session_id, points=points, atom_of_point=atom_of_point.tolist()
        )
        descriptor = tables_record["data"]["stencil"]
        assert descriptor["resident_bytes"] == points.shape[0] * 27 * 8
        shape = grid_shape(session_id)
        npt = int(np.prod(np.asarray(shape)))
        generator = np.random.default_rng(4242)
        phi = generator.normal(size=(NBAND, points.shape[0])) + 1j * generator.normal(
            size=(NBAND, points.shape[0])
        )
        scattered = stencil_scatter_points(
            session_id, stencil=token, point_values=phi, ik=0, output_space="g"
        )
        assert "error" not in scattered, scattered.get("error")
        adjoint = _payload(scattered["data"]["result"])
        left = np.vdot(psi_points, phi)
        right = np.vdot(psi_g, adjoint)
        assert abs(left - right) <= 1e-12 * max(1.0, abs(left))
        scaled = stencil_scatter_points(
            session_id, stencil=token, point_values=phi, ik=0, output_space="g", scale=1.0
        )
        assert "error" not in scaled
        assert np.max(np.abs(adjoint - float(npt) * _payload(scaled["data"]["result"]))) <= (
            1e-12 * max(1.0, float(np.max(np.abs(adjoint))))
        )
        # integrate_boxes（逐盒 ⟨f|g⟩=Σ conj(f)·g·w）与 numpy 点求积一致（单盒装全部点）
        value_tables = basis_tables(
            session_id, points, POSITIONS, angles=ALPHA, cutoff=RC, quantity="values"
        )
        chi = np.vstack([value_tables[atom] for atom in range(NATOM)])  # (4, npt)
        for band in range(NBAND):
            record = integrate_boxes(
                session_id,
                points=[points],
                weights=[weights],
                f_values=[chi[0]],
                g_values=[np.asarray(psi_points[band])],
            )
            assert "error" not in record, record.get("error")
            got = complex(_payload(record["data"]["box_integrals"]).reshape(-1)[0])
            expected = complex(np.sum(weights * chi[0] * psi_points[band]))
            assert abs(got - expected) <= 1e-12 * max(1.0, abs(expected))
            print(f"\n[ga] band={band} adjoint_identity={abs(left - right):.3e}")


def test_threads_custom_operator_reference_and_fd() -> None:
    """threads 轨：与独立解析参考 + 离散总能量位置 FD + 第二组参数。"""
    psi_g = wave_seed()
    _, atom_of_point, _ = point_cloud(POSITIONS)
    with track_session("threads") as session_id:
        for tag, angles, cutoff, blocks, band_weights in (
            ("primary", ALPHA, RC, D_BLOCKS, BAND_WEIGHTS),
            ("alt", ALPHA_ALT, RC_ALT, D_BLOCKS_ALT, BAND_WEIGHTS_ALT),
        ):
            result = run_custom_operator(
                session_id,
                POSITIONS,
                psi_g,
                angles=angles,
                cutoff=cutoff,
                blocks=blocks,
                band_weights=band_weights,
            )
            points = result["points"]
            weights = result["weights"]
            psi_points = result["psi_points"]
            projection_ref = reference_projection(
                points, POSITIONS, weights, psi_points, angles=angles, cutoff=cutoff
            )
            gradient_ref = reference_gradient_projection(
                points, POSITIONS, weights, psi_points, angles=angles, cutoff=cutoff
            )
            energy_ref, force_ref = reference_sr(
                projection_ref, gradient_ref, blocks=blocks, band_weights=band_weights
            )
            energy_lr_ref, force_lr_ref = reference_lr(POSITIONS, result["g_cart"])
            assert abs(result["energy_sr"] - energy_ref) <= 1e-6 * max(1.0, abs(energy_ref))
            assert np.max(np.abs(result["force_sr"] - force_ref)) <= 1e-5 * max(
                1.0, float(np.max(np.abs(force_ref)))
            )
            assert abs(result["energy_lr"] - energy_lr_ref) <= 1e-12 * max(1.0, abs(energy_lr_ref))
            assert np.max(np.abs(result["force_lr"] - force_lr_ref)) <= 1e-12 * max(
                1.0, float(np.max(np.abs(force_lr_ref)))
            )
            # 非全零（防单原子对称假象：两原子构型非对称，解析力/能均非零）
            assert float(np.max(np.abs(force_ref))) > 1e-4
            assert float(np.max(np.abs(force_lr_ref))) > 1e-4
            # 两级 FD：对离散总能量 E_sr(R)+E_lr(R) 做中心差分 vs 解析力之和
            delta = 1e-5
            analytic_total = result["force_sr"] + result["force_lr"]
            numeric_total = np.zeros_like(analytic_total)
            for atom in range(NATOM):
                for component in range(3):
                    shift = np.zeros(3)
                    shift[component] = delta
                    plus = total_energy_at(
                        session_id,
                        points,
                        weights,
                        POSITIONS + _single_shift(atom, shift),
                        psi_g,
                        psi_points,
                        angles=angles,
                        cutoff=cutoff,
                        blocks=blocks,
                        band_weights=band_weights,
                    )
                    minus = total_energy_at(
                        session_id,
                        points,
                        weights,
                        POSITIONS - _single_shift(atom, shift),
                        psi_g,
                        psi_points,
                        angles=angles,
                        cutoff=cutoff,
                        blocks=blocks,
                        band_weights=band_weights,
                    )
                    numeric_total[atom, component] = -(plus - minus) / (2.0 * delta)
            fd_error = float(
                np.max(np.abs(numeric_total - analytic_total))
                / max(1.0, float(np.max(np.abs(analytic_total))))
            )
            assert fd_error <= 1e-5, f"{tag} FD 相对误差 {fd_error:.3e}"
            print(
                f"\n[custom:{tag}] E_sr_err={abs(result['energy_sr'] - energy_ref):.3e} "
                f"F_sr_rel={np.max(np.abs(result['force_sr'] - force_ref)) / max(1.0, np.max(np.abs(force_ref))):.3e} "
                f"E_lr_err={abs(result['energy_lr'] - energy_lr_ref):.3e} "
                f"F_lr_err={np.max(np.abs(result['force_lr'] - force_lr_ref)):.3e} "
                f"fd_rel={fd_error:.3e}"
            )


def _single_shift(atom: int, shift: np.ndarray) -> np.ndarray:
    """只位移第 ``atom`` 个原子的增量矩阵（其他原子不动）。"""
    matrix = np.zeros_like(POSITIONS)
    matrix[atom] = shift
    return matrix


def _cross_track_compare(backend: str, ranks: int = 1) -> None:
    """threads 基准 vs 目标轨：G-A/G-B/G-C/G-D 全量对拍 + 目标轨参考/互伴/FD 闭环。"""
    psi_g = wave_seed()
    points, atom_of_point, weights = point_cloud(POSITIONS)
    with track_session("threads") as cpu_id:
        cpu = run_custom_operator(cpu_id, POSITIONS, psi_g)
        cpu_tables = basis_tables(
            cpu_id, points, POSITIONS, angles=ALPHA, cutoff=RC, quantity="gradient"
        )
        generator = np.random.default_rng(777)
        phi = generator.normal(size=(NBAND, points.shape[0])) + 1j * generator.normal(
            size=(NBAND, points.shape[0])
        )
    with track_session(backend, ranks) as session_id:
        result = run_custom_operator(session_id, POSITIONS, psi_g)
        tables = basis_tables(
            session_id, points, POSITIONS, angles=ALPHA, cutoff=RC, quantity="gradient"
        )
        # G-A 互伴（目标轨内部）
        scattered = stencil_scatter_points(
            session_id,
            stencil=result["token"],
            point_values=phi,
            ik=0,
            output_space="g",
        )
        assert "error" not in scattered, scattered.get("error")
        adjoint = _payload(scattered["data"]["result"])
        left = np.vdot(result["psi_points"], phi)
        right = np.vdot(psi_g, adjoint)
        assert abs(left - right) <= 1e-12 * max(1.0, abs(left))
        # G-B 表跨轨
        for produced, reference in zip(tables, cpu_tables):
            scale = max(1.0, float(np.max(np.abs(reference))))
            assert np.max(np.abs(produced - reference)) <= 1e-12 * scale
        # G-A 点值 / 投影 / 导数投影 / G-C / G-D 跨轨
        assert np.max(np.abs(result["psi_points"] - cpu["psi_points"])) <= 1e-12
        assert np.max(np.abs(result["projection"] - cpu["projection"])) <= 1e-12
        assert np.max(np.abs(result["gradient"] - cpu["gradient"])) <= 1e-12
        assert abs(result["energy_sr"] - cpu["energy_sr"]) <= 1e-12 * max(
            1.0, abs(cpu["energy_sr"])
        )
        assert np.max(np.abs(result["force_sr"] - cpu["force_sr"])) <= 1e-12 * max(
            1.0, float(np.max(np.abs(cpu["force_sr"])))
        )
        assert abs(result["energy_lr"] - cpu["energy_lr"]) <= 1e-12 * max(
            1.0, abs(cpu["energy_lr"])
        )
        assert np.max(np.abs(result["force_lr"] - cpu["force_lr"])) <= 1e-12 * max(
            1.0, float(np.max(np.abs(cpu["force_lr"])))
        )
        # 目标轨独立参考（同一解析公式）
        projection_ref = reference_projection(
            points, POSITIONS, weights, result["psi_points"], angles=ALPHA, cutoff=RC
        )
        gradient_ref = reference_gradient_projection(
            points, POSITIONS, weights, result["psi_points"], angles=ALPHA, cutoff=RC
        )
        energy_ref, force_ref = reference_sr(
            projection_ref, gradient_ref, blocks=D_BLOCKS, band_weights=BAND_WEIGHTS
        )
        energy_lr_ref, force_lr_ref = reference_lr(POSITIONS, result["g_cart"])
        assert abs(result["energy_sr"] - energy_ref) <= 1e-6 * max(1.0, abs(energy_ref))
        assert np.max(np.abs(result["force_sr"] - force_ref)) <= 1e-5 * max(
            1.0, float(np.max(np.abs(force_ref)))
        )
        assert abs(result["energy_lr"] - energy_lr_ref) <= 1e-12 * max(1.0, abs(energy_lr_ref))
        assert np.max(np.abs(result["force_lr"] - force_lr_ref)) <= 1e-12 * max(
            1.0, float(np.max(np.abs(force_lr_ref)))
        )
        print(
            f"\n[{backend}:{ranks}] cross_track max|dA|="
            f"{np.max(np.abs(result['projection'] - cpu['projection'])):.3e} "
            f"max|dF_sr|={np.max(np.abs(result['force_sr'] - cpu['force_sr'])):.3e} "
            f"max|dF_lr|={np.max(np.abs(result['force_lr'] - cpu['force_lr'])):.3e} "
            f"adjoint={abs(left - right):.3e}"
        )


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_matches_threads(ranks: int) -> None:
    """纯 ``$D`` MPI 环境（``ADM_SERVER_BIN`` 就绪）r1/r2：G-A..G-D 跨轨 ≤1e-12。"""
    reason = mpi_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    if ranks > 1 and shutil.which("mpirun") is None:
        pytest.skip("多 rank 需要 mpirun")
    _cross_track_compare("mpi", ranks)


def test_gpu_matches_threads() -> None:
    """GPU 轨：G-A..G-D 跨轨 ≤1e-12（cupy 不可用才 skip；abk-gpu 下不 skip）。"""
    reason = gpu_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    _cross_track_compare("gpu", 1)
