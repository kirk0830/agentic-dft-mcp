"""wave-25/G2：GPU 盒缓存（S1 样条 + S2 七表 + ∇βY）cupy device 建表与指纹失效。

覆盖硬门：

1. **cupy vs C++ 表数值对照**（同后端同代数容差 ≤1e-12，实测记录）：S1 样条系数/求值
   （vs ``adm.math.CubicSpline1D``）、S2 七表、∇βY 梯度（vs threads C++ 驻留值）。
2. **指纹失效两路**（计数见证，禁计时）：S1 赝势/rc/eta 变重建、positions 变不重建；
   S2 positions/几何变重建；``box_beta_y_spherical`` 独立内容键（普通离子步不重建、
   直改球格点必重建）；同值重入不 bump。
3. **显存 descriptor 入账**：``box_cache_bytes`` = S1+S2+gradient device 槽精确字节
   （O(nbox·boxpoints·rows)，非 ``ng×ng``）＋ ``vram_bytes`` / ``peak_vram_bytes`` / scratch。
4. **显式数据面**：七表读（device 快照）与 ``push_box_beta_y_*`` 写回。
5. **G1 漂移修复见证**：``box_beta_y_gradient`` 已在 GPU 公开面（含数值）。

阶段 A：正交胞 + Γ-only + nspin1 + LDA-PZ + 单物种（Si.pz-n-nc.UPF）。导入顺序：numpy 先于 adm。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

from adm import _core
from adm.io import read_upf
from adm.math.spline import CubicSpline1D
from adm.session import Session, init_box_cache, init_pwproj_tables, set_positions_charges
from adm.session._boxes.geometry import mask_radial_table
from adm.session._gpu.box_spline import build_beta_radial_spline, evaluate_spline

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
CHARGES = np.array([4.0], dtype=np.float64)
ORDERS = (6, 7)
TOL = 1e-12
TABLES = (
    "box_beta_y_uniform",
    "box_beta_y_spherical",
    "box_short_values",
    "box_short_gradient",
    "box_points",
    "box_upload_weights",
    "box_upload_offsets",
    "spherical_upload_weights",
    "spherical_upload_offsets",
)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    """Si LDA-PZ UPF 解析袋（单物种，phase A 输入）。"""
    return read_upf(str(DATA))


def _prepare(session: Session, upf: dict, *, spherical: bool, refine: int | None = None) -> None:
    """套餐 A 前置链：setup + eigensolve + kb + forces + positions + pwproj 表 + 盒声明。"""
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), CHARGES)
    init_pwproj_tables(session, [upf])
    extra: dict[str, object] = (
        {} if refine is None else {"box_refine_by_species": np.array([refine], dtype=np.int64)}
    )
    if spherical:
        extra |= {"spherical_radial_order": ORDERS[0], "spherical_angular_order": ORDERS[1]}
    session.allocate_boxes(np.array([RC]), eta=ETA, **extra)
    init_box_cache(session, [upf])


def _max_diff(left: np.ndarray, right: np.ndarray) -> float:
    """两表最大逐点绝对差（形状须同；空表 0）。"""
    assert left.shape == right.shape, (left.shape, right.shape)
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def _within_tol(left: np.ndarray, right: np.ndarray) -> bool:
    """容差级判据 ``max|Δ| ≤ TOL·max(1, max|right|)``（ADR-0069 相对容差口径）。

    wave-38/RS-C1：投影子梯度表含 spline 导数（对节点值差的 1/h 放大），实测绝对差
    4.97e-12 而最大幅值 7.67 ⇒ 相对 6.5e-13 ≤ TOL；单纯绝对门会把量级差判红。
    """
    scale = max(1.0, float(np.max(np.abs(right)))) if right.size else 1.0
    return _max_diff(left, right) <= TOL * scale


@pytest.mark.parametrize("refine", [None, 2])
def test_gpu_box_cache_tables_match_cpu(si_upf: dict, refine: int | None) -> None:
    """S2 四张 uniform 族表 + 描述符 device 字节入账（同后端容差 ≤1e-12）。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, spherical=False, refine=refine)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, spherical=False, refine=refine)
            for name in (
                "box_beta_y_uniform",
                "box_beta_y_uniform_gradient",
                "box_short_values",
                "box_short_gradient",
                "box_points",
                "box_upload_weights",
                "box_upload_offsets",
            ):
                left = np.asarray(getattr(cpu, name)())
                right = np.asarray(getattr(gpu, name)())
                diff = _max_diff(left, right)
                assert _within_tol(left, right), f"{name} 容差超限：{diff}"
            descriptor = gpu.box_cache_descriptor()
            nmesh = int(np.asarray(si_upf["mesh"]["r"]).size)
            channels = len(si_upf["nonlocal"]["beta"])
            # wave-38/RS-C1：box_beta_spline 槽 = 掩模带限投影子样条（节点 {0} ∪ mask_nodes，
            # 区间数 = mask 节点数 200）；U1 收尾：box_short_spline + box_short_nodes 均走统一
            # C++ v_sr 构建器的均匀 sr 网格（与 threads box_short_nodes_ 同源）。
            mask_nodes, mask_values = mask_radial_table(ETA, RC)
            mask_count = int(mask_nodes.size)
            sr_result = _core.pw.build_short_radial_spline(
                np.asarray(si_upf["mesh"]["r"], dtype=np.float64),
                np.asarray(si_upf["local"], dtype=np.float64),
                np.ascontiguousarray(mask_nodes, dtype=np.float64),
                np.ascontiguousarray(mask_values, dtype=np.float64),
                "mask", 0.0, RC, 20.0, 0.5, 0.0, 0.02,
            )
            sr_count = int(np.asarray(sr_result["nodes"]).size)
            spline_bytes = 8 * (4 * channels * mask_count + 4 * (sr_count - 1) + sr_count)
            points = int(descriptor["vloc_sr_point_count"])
            uniform = int(descriptor["beta_y_uniform_offsets"][-1])
            spherical = int(descriptor["beta_y_spherical_offsets"][-1])
            s_stencil = int(descriptor["spherical_stencil_entry_count"])
            # wave-39/W3I 紧凑张量积：权 24·S + 基下标 3·S（S = s_stencil // 24）。
            s_bases = s_stencil // 8
            # ADR-0085 D4：∇v_sr 盒点梯度表与固定盒点各 (Σnb,3) = 3·points 个 f64 同批驻留。
            # ADR-0085 D4：uniform β·Y 梯度表 3·uniform 个 f64 同批驻留（盒力新表）。
            expected = spline_bytes + 8 * (
                uniform + 3 * uniform + 3 * spherical + points + 3 * points + 3 * points
                + 2 * 64 * points + s_stencil + s_bases
            )
            assert descriptor["box_cache_bytes"] == expected
            assert descriptor["box_cache_bytes"] < 8 * int(descriptor["stencil_grid_npt"]) * 8192
            assert descriptor["vram_bytes"] >= descriptor["box_cache_bytes"] > 0
            assert descriptor["peak_vram_bytes"] >= descriptor["vram_bytes"]
            assert descriptor["box_cache_build_scratch_bytes"] > 0
    finally:
        cpu.close()


def test_gpu_box_cache_spherical_and_gradient_match_cpu(si_upf: dict) -> None:
    """球格点 β·Y + ∇βY 梯度 + 球 stencil 权/偏移 vs threads C++（含 G1 漂移修复）。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, spherical=True)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, spherical=True)
            for name in (
                "box_beta_y_spherical",
                "box_beta_y_gradient",
                "spherical_upload_weights",
                "spherical_upload_offsets",
                "box_spherical_points",
                "box_spherical_weights",
            ):
                left = np.asarray(getattr(cpu, name)())
                right = np.asarray(getattr(gpu, name)())
                diff = _max_diff(left, right)
                assert _within_tol(left, right), f"{name} 容差超限：{diff}"
            descriptor = gpu.box_cache_descriptor()
            rows = int(descriptor["beta_y_spherical_offsets"][-1])
            assert np.asarray(gpu.box_beta_y_gradient()).size == 3 * rows
            assert descriptor["spherical_table_build_count"] == 1
    finally:
        cpu.close()


def test_gpu_box_cache_s1_spline_matches_cpp(si_upf: dict) -> None:
    """S1 样条系数/求值（β 族 + v_sr）vs C++ ``CubicSpline1D``（NOT_A_KNOT，含外推）。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=False)
        workspace = gpu._impl._open_workspace()
        cupy = workspace.cupy
        nodes = np.asarray(cupy.asnumpy(workspace.array("pwproj_grid_radius", 0)))
        channels = len(si_upf["nonlocal"]["beta"])
        radial = np.asarray(cupy.asnumpy(workspace.array("pwproj_radial", 0))).reshape(
            channels, nodes.size
        )
        queries = np.concatenate(
            [[-0.01, 0.0, nodes[nodes.size // 2]], nodes[::53], [nodes[-1] + 0.25]]
        )
        if nodes[0] != 0.0:
            beta_values = radial / nodes[None, :]
        else:  # r[0] = 0 首点按 l'Hôpital β(0) = f'(0)（同 C++ build_beta_radial_spline）
            raw = CubicSpline1D.vector_valued(nodes, list(radial), boundary="not_a_knot")
            raw_at_neg = raw.evaluate_vector_batch(np.array([-1.0]))
            zero = radial[:, 0] - np.array([item[0] for item in raw_at_neg])
            beta_values = np.concatenate(
                [zero[:, None], radial[:, 1:] / nodes[1:][None, :]], axis=1
            )
        beta_ref = CubicSpline1D.vector_valued(nodes, list(beta_values), boundary="not_a_knot")
        beta_coeff = build_beta_radial_spline(cupy, cupy.asarray(nodes), cupy.asarray(radial))
        beta_gpu = cupy.asnumpy(
            evaluate_spline(cupy, beta_coeff, cupy.asarray(nodes), cupy.asarray(queries))
        )
        beta_cpu = np.stack(beta_ref.evaluate_vector_batch(queries), axis=0)
        assert _max_diff(beta_gpu, beta_cpu) <= TOL
        # box_beta_spline 槽（wave-38/RS-C1）= 掩模带限投影子样条：节点 {0} ∪ mask_nodes，
        # 形状 (channels, 4, len(mask_nodes))；块有限（与 C++ 表由上一用例对拍）。
        mask_nodes_check, _mask_values_check = mask_radial_table(ETA, RC)
        projector = cupy.asnumpy(workspace.array("box_beta_spline", 0))
        assert projector.shape == (channels, 4, int(mask_nodes_check.size))
        assert np.all(np.isfinite(projector))

        local = np.asarray(si_upf["local"], dtype=np.float64).reshape(-1)
        mask_nodes, mask_values = mask_radial_table(ETA, RC)
        # U1 收尾（机制 G 单轨红线）：GPU 的 v_sr 直接消费统一 C++ 构建器产物，
        # 节点 = box_short_nodes 槽（均匀 sr 网格），旧 V_loc·m 公式已删除。
        short_result = _core.pw.build_short_radial_spline(
            nodes, local,
            np.ascontiguousarray(mask_nodes, dtype=np.float64),
            np.ascontiguousarray(mask_values, dtype=np.float64),
            "mask", 0.0, RC, 20.0, 0.5, 0.0, 0.02,
        )
        sr_nodes = np.asarray(short_result["nodes"], dtype=np.float64)
        sr_values = np.asarray(short_result["values"], dtype=np.float64)
        assert np.array_equal(
            np.asarray(cupy.asnumpy(workspace.array("box_short_nodes", 0))), sr_nodes
        )
        short_ref = CubicSpline1D(sr_nodes, sr_values, boundary="not_a_knot")
        short_gpu = cupy.asnumpy(
            evaluate_spline(
                cupy, workspace.array("box_short_spline", 0), cupy.asarray(sr_nodes),
                cupy.asarray(queries),
            )
        )
        assert _max_diff(short_gpu[0], short_ref.evaluate(queries)) <= TOL


def test_gpu_box_cache_fingerprint_rebuild_counts(si_upf: dict) -> None:
    """指纹失效两路 + H2 独立球表键 + 直改球格点重建（计数见证，禁计时）。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=True)

        def counts() -> tuple[int, int, int]:
            descriptor = gpu.box_cache_descriptor()
            return (
                int(descriptor["spline_build_count"]),
                int(descriptor["table_build_count"]),
                int(descriptor["spherical_table_build_count"]),
            )

        assert counts() == (2, 1, 1)
        init_box_cache(gpu, [si_upf])  # 同值重入：零重建（同值写不 bump 计数）
        assert counts() == (2, 1, 1)
        extra = {"spherical_radial_order": ORDERS[0], "spherical_angular_order": ORDERS[1]}

        # positions 变：s1_key 不变 ⇒ S1 不重建；S2 重建；球表键含 positions 指纹（D4 相对位移
        # 随原子离锚变）⇒ 球表也重建。
        set_positions_charges(gpu, POSITIONS + np.array([[0.3, 0.0, 0.0]]), CHARGES)
        gpu.allocate_boxes(np.array([RC]), eta=ETA, **extra)
        init_box_cache(gpu, [si_upf])
        assert counts() == (2, 2, 2)

        # 盒几何变（refine，positions 不变）：S1 不重建；S2 重建；球表内容键不变（不重建）。
        gpu.allocate_boxes(
            np.array([RC]), eta=ETA, box_refine_by_species=np.array([2], dtype=np.int64), **extra
        )
        init_box_cache(gpu, [si_upf])
        assert counts() == (2, 3, 2)

        # rc 变（S1 声明）：S1 / S2 / 球表全部重建。
        gpu.allocate_boxes(np.array([RC + 0.25]), eta=ETA, **extra)
        init_box_cache(gpu, [si_upf])
        assert counts() == (4, 4, 3)

        # 直改球格点两表（sphere_version bump）⇒ 仅球表重建（S2/S1 键不变）。
        points = np.asarray(gpu.box_spherical_points()).copy()
        points[0, 0] += 0.01
        gpu.push_box_spherical_points(points)
        init_box_cache(gpu, [si_upf])
        assert counts() == (4, 4, 4)

        # 显式数据面：七表读（device 快照）+ push 写回。
        values = np.asarray(gpu.box_beta_y_uniform()).copy()
        values[0] += 1.0
        gpu.push_box_beta_y_uniform(values)
        assert np.array_equal(np.asarray(gpu.box_beta_y_uniform()), values)
        for name in (
            "box_short_values",
            "box_short_gradient",
            "box_points",
            "box_upload_weights",
            "box_upload_offsets",
            "spherical_upload_weights",
            "spherical_upload_offsets",
        ):
            assert np.asarray(getattr(gpu, name)()).size > 0, name


def test_gpu_box_cache_guards_point_to_init(si_upf: dict) -> None:
    """缺缓存消费显式指路 init_box_cache；init 后 GPU 面完整（含 gradient）。"""
    with gpu_session() as gpu:
        angular = np.asarray(
            [int(beta["angular_momentum"]) for beta in si_upf["nonlocal"]["beta"]], dtype=np.int32
        )
        nmesh = int(np.asarray(si_upf["mesh"]["r"]).size)
        gpu.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        gpu.allocate_eigensolve(2, 2)
        gpu.allocate_kb(angular, 1)
        gpu.allocate_forces(
            1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
        )
        set_positions_charges(gpu, POSITIONS.copy(), CHARGES)
        init_pwproj_tables(gpu, [si_upf])
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            init_box_cache(gpu, [si_upf])
        gpu.allocate_boxes(np.array([RC]), eta=ETA)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            gpu.box_beta_y_uniform()
        init_box_cache(gpu, [si_upf])
        assert gpu.box_cache_ready is True
        assert gpu.box_beta_y_gradient().size == 0  # 未 setup 球格点 ⇒ 空表
