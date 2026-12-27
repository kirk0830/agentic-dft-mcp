"""W6-3b（ADR-0085 A3.3 G-A / G-B）threads 轨硬门：紧凑表 / 节点退化 / 互伴 / 解析参考 / FD。

覆盖：紧凑表字节账与无 512 平铺大表；混合点集（节点＋非节点）节点退化（单轴单非零权、格点值
复现 ≤1e-13）；grid 空间与 g 空间 ``W``/``Wᵀ`` 精确互伴（无权重内积 ≤1e-12）；解析场插值精度；
G-B 纯径向与 l=1 通道值/梯度独立解析对拍；原子位置 FD 链式法则（``∂/∂R_a = −∇_r``）；超截断
严格 0。
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm.scf.planewave import fft_grid_to_g  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    build_point_stencil,
    point_stencil_tables,
    radial_basis_table,
    stencil_gather_points,
    stencil_scatter_points,
    wave_rows,
)
from point_stencil_cases import (  # noqa: E402
    CELL,
    CUTOFF,
    K_CART,
    RADIAL_CUTOFF,
    YOUNG,
    analytic_field,
    grid_points,
    interior_points,
    l1_gradient_reference,
    l1_values_reference,
    mixed_points,
    radial_derivative,
    radial_nodes,
    radial_value,
)


@pytest.fixture
def session():
    handle = Session(backend="threads")
    handle.setup(CELL.ravel(), CUTOFF, K_CART)
    try:
        yield handle
    finally:
        handle.close()


def _shape(session: Session) -> tuple[int, int, int]:
    return (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))


def test_compact_table_size_and_node_degeneracy(session: Session) -> None:
    shape = _shape(session)
    points, node_ids = mixed_points(shape)
    descriptor = build_point_stencil(session, points)
    assert descriptor["npoints"] == points.shape[0]
    assert descriptor["axis_nodes"] == 8
    assert descriptor["weights_shape"] == [points.shape[0], 24]
    assert descriptor["offsets_shape"] == [points.shape[0], 3]
    assert descriptor["resident_bytes"] == points.shape[0] * 27 * 8
    weights, bases = point_stencil_tables(session, descriptor["token"])
    assert weights.shape == (points.shape[0], 24) and bases.shape == (points.shape[0], 3)
    assert weights.nbytes + bases.nbytes == descriptor["resident_bytes"]

    # 网格节点退化：恰在节点上的点每轴恰一个非零权（紧凑表 3 个非零元，展开权乘积 = 1）
    for point in node_ids:
        lx = weights[point, 0:8]
        ly = weights[point, 8:16]
        lz = weights[point, 16:24]
        for axis in (lx, ly, lz):
            assert int(np.count_nonzero(axis)) == 1
        nonzero = weights[point][weights[point] != 0.0]
        assert abs(float(np.prod(nonzero)) - 1.0) <= 1e-15
    # 非节点点：每轴 8 个权全非零（非退化）
    off_node = int(node_ids.size)
    assert int(np.count_nonzero(weights[off_node])) == 24

    grid = np.zeros((2, int(np.prod(np.asarray(shape)))), dtype=np.complex128)
    generator = np.random.default_rng(11)
    grid[0] = generator.normal(size=grid.shape[1]) + 1j * generator.normal(size=grid.shape[1])
    grid[1] = grid[0] * 2.0
    node_values = stencil_gather_points(
        session, descriptor["token"], grid, input_space="grid"
    )
    flat_index = [(int(b[0]) * shape[1] + int(b[1])) * shape[2] + int(b[2]) for b in bases[node_ids]]
    assert np.max(np.abs(node_values[:, node_ids] - grid[:, flat_index])) <= 1e-13


def test_grid_space_adjoint(session: Session) -> None:
    shape = _shape(session)
    points, _ = mixed_points(shape, seed=4129)
    descriptor = build_point_stencil(session, points)
    generator = np.random.default_rng(22)
    npt = int(np.prod(np.asarray(shape)))
    grid = generator.normal(size=(2, npt)) + 1j * generator.normal(size=(2, npt))
    phi = generator.normal(size=(2, points.shape[0])) + 1j * generator.normal(
        size=(2, points.shape[0])
    )
    values = stencil_gather_points(session, descriptor["token"], grid, input_space="grid")
    lhs = np.vdot(values, phi)
    grid_t = stencil_scatter_points(
        session, descriptor["token"], phi, output_space="grid"
    )
    rhs = np.vdot(grid, grid_t)
    assert abs(lhs - rhs) <= 1e-12 * max(1.0, abs(lhs))


def test_g_space_adjoint_and_fft_chain(session: Session) -> None:
    shape = _shape(session)
    points, _ = mixed_points(shape, seed=77123)
    descriptor = build_point_stencil(session, points)
    rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
    generator = np.random.default_rng(37)
    nband, ng = 2, int(rows.size)
    psi = generator.normal(size=(nband, ng)) + 1j * generator.normal(size=(nband, ng))
    phi = generator.normal(size=(nband, points.shape[0])) + 1j * generator.normal(
        size=(nband, points.shape[0])
    )
    values = stencil_gather_points(session, descriptor["token"], psi, input_space="g")
    lhs = np.vdot(values, phi)
    adjoint = stencil_scatter_points(session, descriptor["token"], phi, output_space="g")
    assert adjoint.shape == (nband, ng)
    rhs = np.vdot(psi, adjoint)
    assert abs(lhs - rhs) <= 1e-12 * max(1.0, abs(lhs))
    # scale=1.0 档 = w_adjoint_box_to_g 同口径（省 npt 因子）
    scaled = stencil_scatter_points(
        session, descriptor["token"], phi, output_space="g", scale=1.0
    )
    npt = float(np.prod(np.asarray(shape)))
    assert np.max(np.abs(adjoint - npt * scaled)) <= 1e-12 * max(1.0, np.max(np.abs(adjoint)))

    # g 档与 grid 档同源：ψ_G 经既有 FFT 上盒后再 gather == g 档结果
    npt_int = int(np.prod(np.asarray(shape)))
    field_g = np.zeros((nband, npt_int), dtype=np.complex128)
    field_g[:, rows] = psi
    from adm.scf.planewave import fft_g_to_grid  # noqa: PLC0415

    field_r = np.asarray(fft_g_to_grid(field_g, shape), dtype=np.complex128)
    from_grid = stencil_gather_points(
        session, descriptor["token"], field_r, input_space="grid"
    )
    assert np.max(np.abs(from_grid - values)) <= 1e-13


def _interpolation_error(cutoff: float) -> tuple[float, tuple[int, int, int]]:
    handle = Session(backend="threads")
    try:
        handle.setup(CELL.ravel(), cutoff, K_CART)
        shape = _shape(handle)
        points = interior_points(shape)
        descriptor = build_point_stencil(handle, points)
        field = np.asarray(analytic_field(grid_points(shape)), dtype=np.float64)
        values = stencil_gather_points(
            handle,
            descriptor["token"],
            np.ascontiguousarray(field[None, :], dtype=np.complex128),
            input_space="grid",
        )
        return float(np.max(np.abs(values[0].real - analytic_field(points)))), shape
    finally:
        handle.close()


def test_interpolation_accuracy_and_grid_convergence() -> None:
    """8 节点 Lagrange 在胞内点上的插值误差（实测报告）且随网格加密单调下降（h^8 档）。"""
    coarse_error, coarse_shape = _interpolation_error(3.0)
    fine_error, fine_shape = _interpolation_error(12.0)
    assert fine_shape[0] > coarse_shape[0]
    assert fine_error < coarse_error / 8.0, (
        f"网格加密后插值误差未按高阶收敛：coarse={coarse_error:.3e} fine={fine_error:.3e}"
    )
    assert fine_error <= 1e-4, f"加密网格插值误差 {fine_error:.3e} 超出 1e-4"


def test_gb_radial_values_and_gradient(session: Session) -> None:
    nodes = radial_nodes()
    values = radial_value(nodes)
    radii = np.linspace(0.35, 3.6, 23)
    direction = np.random.default_rng(5).normal(size=(radii.size, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    offsets = radii[:, None] * direction

    value_table = radial_basis_table(
        session, nodes, values, cutoff_radius=RADIAL_CUTOFF, quantity="values", offsets=offsets
    )
    assert value_table.shape == (1, radii.size)
    assert np.max(np.abs(value_table[0] - radial_value(radii))) <= 1e-6
    gradient_table = radial_basis_table(
        session, nodes, values, cutoff_radius=RADIAL_CUTOFF, quantity="gradient", offsets=offsets
    )
    assert gradient_table.shape == (3, radii.size)
    reference = (radial_derivative(radii)[:, None] * direction).T
    scale = float(np.max(np.abs(reference)))
    assert np.max(np.abs(gradient_table - reference)) <= 1e-5 * scale


def test_gb_channel_values_and_gradient(session: Session) -> None:
    nodes = radial_nodes()
    values = radial_value(nodes)
    radii = np.linspace(0.4, 3.5, 17)
    direction = np.random.default_rng(6).normal(size=(radii.size, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    value_table = radial_basis_table(
        session,
        nodes,
        values,
        channel_angular=[0, 1],
        cutoff_radius=RADIAL_CUTOFF,
        quantity="values",
        radii=radii,
        unit=direction,
    )
    assert value_table.shape == (4, radii.size)
    assert np.max(np.abs(value_table[0] - radial_value(radii) / np.sqrt(4.0 * np.pi))) <= 1e-6
    assert np.max(np.abs(value_table[1:] - l1_values_reference(radii, direction))) <= 1e-6
    gradient_table = radial_basis_table(
        session,
        nodes,
        values,
        channel_angular=[0, 1],
        cutoff_radius=RADIAL_CUTOFF,
        quantity="gradient",
        radii=radii,
        unit=direction,
    )
    assert gradient_table.shape == (12, radii.size)
    # l=0 行（行 0..2）= Y_00·df/dr·unit（基表 = f(r)·Y_lm，l=0 带 1/√(4π) 常数因子）
    radial_gradient = YOUNG * (radial_derivative(radii)[:, None] * direction).T
    assert np.max(np.abs(gradient_table[0:3] - radial_gradient)) <= 1e-5 * float(
        np.max(np.abs(radial_gradient))
    )
    reference = l1_gradient_reference(radii, direction)
    assert np.max(np.abs(gradient_table[3:] - reference)) <= 1e-4 * float(
        np.max(np.abs(reference))
    )
    assert int(np.count_nonzero(gradient_table[3:])) > 0


def test_gb_position_fd_chain_rule(session: Session) -> None:
    nodes = radial_nodes()
    values = radial_value(nodes)
    rng = np.random.default_rng(13)
    point_cloud = np.array([1.2, 0.7, 0.9]) + rng.uniform(-0.6, 0.6, size=(9, 3))
    anchor = np.array([0.35, -0.25, 0.15])
    delta = 1e-6
    gradient = radial_basis_table(
        session,
        nodes,
        values,
        channel_angular=[0, 1],
        cutoff_radius=RADIAL_CUTOFF,
        quantity="gradient",
        offsets=point_cloud - anchor,
    )
    rows = gradient.shape[0] // 3
    assert gradient.shape[0] == 3 * rows
    for component in range(3):
        shift = np.zeros(3)
        shift[component] = delta
        plus = radial_basis_table(
            session,
            nodes,
            values,
            channel_angular=[0, 1],
            cutoff_radius=RADIAL_CUTOFF,
            quantity="values",
            offsets=point_cloud - (anchor + shift),
        )
        minus = radial_basis_table(
            session,
            nodes,
            values,
            channel_angular=[0, 1],
            cutoff_radius=RADIAL_CUTOFF,
            quantity="values",
            offsets=point_cloud - (anchor - shift),
        )
        # 链式法则 ∂/∂R_{a,c} f(r_p − R_a) = −∇_r f 的 c 分量 ⇒ 与梯度表行 3·row + c 逐行对拍
        numeric = -(plus - minus) / (2.0 * delta)
        target = gradient.reshape(rows, 3, -1)[:, component, :]
        scale = float(np.max(np.abs(target)))
        assert np.max(np.abs(numeric - target)) <= 1e-5 * scale


def test_gb_cutoff_strict_zero(session: Session) -> None:
    nodes = radial_nodes()
    values = radial_value(nodes)
    radii = np.array([RADIAL_CUTOFF + 0.4, RADIAL_CUTOFF + 1.2])
    direction = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    for quantity in ("values", "gradient"):
        table = radial_basis_table(
            session,
            nodes,
            values,
            channel_angular=[0, 1],
            cutoff_radius=RADIAL_CUTOFF,
            quantity=quantity,
            radii=radii,
            unit=direction,
        )
        assert float(np.max(np.abs(table))) == 0.0
        scalar = radial_basis_table(
            session,
            nodes,
            values,
            cutoff_radius=RADIAL_CUTOFF,
            quantity=quantity,
            radii=radii,
            unit=direction,
        )
        assert float(np.max(np.abs(scalar))) == 0.0


def test_errors_on_bad_arguments(session: Session) -> None:
    shape = _shape(session)
    with pytest.raises(ValueError):
        build_point_stencil(session, np.full((3, 3), np.nan))
    with pytest.raises(ValueError):
        build_point_stencil(session, np.zeros((3, 2)))
    with pytest.raises(ValueError):
        build_point_stencil(session, np.zeros((4, 3)), mode="select")
    with pytest.raises(ValueError):
        build_point_stencil(session, np.zeros((4, 3)), grid_shape=(7, 7, 7))
    tiny = Session(backend="threads")
    try:
        tiny.setup(np.diag([2.0, 2.0, 2.0]).ravel(), 0.2, K_CART)
        with pytest.raises(ValueError):
            build_point_stencil(tiny, np.zeros((4, 3)))
    finally:
        tiny.close()
    descriptor = build_point_stencil(session, np.zeros((4, 3)), mode="lagrange8")
    with pytest.raises(ValueError):
        stencil_gather_points(session, descriptor["token"], np.zeros((1, 4)), input_space="k")
    with pytest.raises(ValueError):
        stencil_gather_points(session, "ps-unknown", np.zeros((1, 4)))
    # 节点吸附：恰在零节点附近（容差内）仍退化为单权 1
    node = (np.array([[1.0, 2.0, 3.0]]) / np.asarray(shape, dtype=np.float64)) @ CELL
    near = build_point_stencil(session, node)
    weights, _ = point_stencil_tables(session, near["token"])
    assert int(np.count_nonzero(weights)) == 3
    grid = np.zeros((1, int(np.prod(np.asarray(shape)))), dtype=np.complex128)
    grid[0, (1 * shape[1] + 2) * shape[2] + 3] = 2.5 - 1.5j
    value = stencil_gather_points(session, near["token"], grid, input_space="grid")
    assert abs(value[0, 0] - grid[0, (1 * shape[1] + 2) * shape[2] + 3]) <= 1e-13


def test_grid_space_w_matches_direct_fft_rows(session: Session) -> None:
    shape = _shape(session)
    points, _ = mixed_points(shape, seed=333)
    descriptor = build_point_stencil(session, points)
    rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
    generator = np.random.default_rng(101)
    psi = generator.normal(size=(1, rows.size)) + 1j * generator.normal(size=(1, rows.size))
    npt = int(np.prod(np.asarray(shape)))
    field_g = np.zeros((1, npt), dtype=np.complex128)
    field_g[0, rows] = psi[0]
    from adm.scf.planewave import fft_g_to_grid  # noqa: PLC0415

    field_r = np.asarray(fft_g_to_grid(field_g, shape), dtype=np.complex128)
    direct = stencil_gather_points(
        session, descriptor["token"], field_r, input_space="grid"
    )
    space_g = stencil_gather_points(session, descriptor["token"], psi, input_space="g")
    assert np.max(np.abs(direct - space_g)) <= 1e-13
    # 反向：scatter(g) 与 fft_grid_to_g(scatter(grid)) 行一致
    phi = generator.normal(size=(1, points.shape[0])) + 1j * generator.normal(
        size=(1, points.shape[0])
    )
    grid_scatter = stencil_scatter_points(session, descriptor["token"], phi, output_space="grid")
    expected = np.asarray(fft_grid_to_g(grid_scatter, shape), dtype=np.complex128) * npt
    applied = stencil_scatter_points(session, descriptor["token"], phi, output_space="g")
    assert np.max(np.abs(applied - expected[:, rows])) <= 1e-12
