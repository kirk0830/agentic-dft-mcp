"""wave-8/19d 单元门：``symmetrize_channels`` 的群平均性质 + ``density_g_triples`` 布局桥 +
``push_rho_g`` 三轨往返（MPI 见 ``tests/python/test_mpi_session`` 的 PUSH_CASES，不在此重复）。

被测：
- :func:`adm.session.symmetrize_channels`（逐通道群平均 + 诊断；数值核仍是
  :func:`adm.scf.symmetry.calc_symmetrized_rho_g`，本层只加通道轴与诊断）；
- :func:`adm.session.density_g_triples`（驻留 ``rho_g`` 行序 → C-order 展平网格对齐的 Miller
  三元组；"禁假设行序"的布局桥）；
- 三轨 ``push_rho_g`` 写入口（threads / gpu；mpi 由 PUSH_CASES 覆盖）。

期望值来源（**不是实现自证**）：
- **幂等 / 不动点**：群平均是投影算子（``P² = P``），故"对称化两次 == 一次"、已对称输入不变；
  这是投影的定义，与公式写法无关。输入取**带限**密度（``|G|²/2 ≤ 2·cutoff``，即两条
  ``|G+k| ≤ G_max`` 波函数之积的支撑）——带限是 FFT 网格上 ``P² = P`` 精确成立的前提。
- **G=0 电荷守恒**：``G = 0`` 项在群平均下相位恒 1、像仍是 ``G = 0``，故 ``ρ(0)`` 不变（浮点上
  只差群平均那一层舍入）。
- **布局桥**：``density_g_triples`` 必须逐位等于 ``enumerate_planewaves`` 的 ``integer_triples``
  （C-order 展平网格的唯一权威定义）；行序"同步置换"是 C++ 线性化的自由度，桥对它是**不变**的
  （这也是"禁假设行序"的机械表述）。
- **push 往返**：写入口是布局行序的直写/直读，不同轨的视图语义差异不应改变逐位值。

运行（abk-py 环境；GPU 腿在无 GPU 环境显式 skip）：

    micromamba run -n abk-py python -m pytest tests/python/test_session/test_symmetrize_primitive.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 test_session/conftest.py 的数值契约说明)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("spglib", reason="群平均需要 spglib 探测空间群操作（可选依赖，缺包显式跳过）")

from adm.scf import enumerate_planewaves, fft_grid_to_g  # noqa: E402
from adm.scf.symmetry import (  # noqa: E402
    calc_symmetrized_magnetization_g,
    calc_symmetrized_rho_g,
    calc_symmetry_ops,
)
from adm.session import (  # noqa: E402
    Session,
    density_g_rows,
    density_g_triples,
    gather_rows,
    scatter_rows,
    symmetrize_channels,
)
from si_fixtures import (  # noqa: E402
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_K_CART,
    SI_POSITIONS_BOHR,
    make_session,
)

#: 金刚石 Fd-3m 的原胞阶（test_symmetry.py 的独立推导：192/4 = 48）。
DIAMOND_OPERATIONS = 48
DIAMOND_NUMBER = 227
DIAMOND_INTERNATIONAL = "Fd-3m"

#: 群平均是投影算子 ⇒ 幂等/不动点只差浮点舍入。
PROJECTION_TOL = 1e-12
#: ``G = 0`` 分量在群平均下不变（电荷守恒）。
CHARGE_TOL = 1e-12

SYMBOLS = ("Si", "Si")


class _DensityMap:
    """假 ``map_density()``：只带 ``g_miller_index``（``density_g_*`` 的输入）。"""

    def __init__(self, miller: np.ndarray) -> None:
        self.g_miller_index = np.asarray(miller, dtype=np.int64).reshape(-1, 3)


class _RowOrderSession:
    """假 session：``density_g_triples`` / ``density_g_rows`` 需要的三个网格边长 + map。"""

    def __init__(self, miller: np.ndarray, grid_shape: tuple[int, int, int]) -> None:
        self.ngrid_x, self.ngrid_y, self.ngrid_z = (int(value) for value in grid_shape)
        self._map = _DensityMap(miller)

    def map_density(self) -> _DensityMap:
        return self._map


@pytest.fixture(scope="module")
def si_pws() -> dict:
    """Si 金刚石 Γ 球与 padded FFT 网格（C-order 展平下标与三元组的权威来源）。"""
    return enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)


@pytest.fixture(scope="module")
def si_ops() -> dict:
    """spglib 空间群操作；顺带钉住金刚石 227 / Fd-3m / 48 操作（操作表非平凡）。"""
    ops = calc_symmetry_ops(SI_CELL_BOHR, SI_POSITIONS_BOHR, list(SYMBOLS))
    assert np.asarray(ops["rotations"]).shape == (DIAMOND_OPERATIONS, 3, 3)
    assert int(ops["number"]) == DIAMOND_NUMBER
    assert str(ops["international"]) == DIAMOND_INTERNATIONAL
    return ops


@pytest.fixture(scope="module")
def band_limited_density(si_pws: dict) -> np.ndarray:
    """复随机**带限**密度（``|G|²/2 ≤ 2·cutoff``，即密度物理支撑；网格四角为零）。"""
    rng = np.random.default_rng(1927)
    support = np.asarray(si_pws["kinetic"], dtype=np.float64) <= 2.0 * SI_CUTOFF_HARTREE * (
        1.0 + 1e-12
    )
    density = np.zeros(int(si_pws["npt"]), dtype=np.complex128)
    count = int(support.sum())
    density[support] = rng.standard_normal(count) + 1j * rng.standard_normal(count)
    return density


def test_group_average_is_idempotent_and_keeps_symmetric_input(
    si_pws: dict, si_ops: dict, band_limited_density: np.ndarray
) -> None:
    """``P² = P``：对称化两次 == 一次；已对称（= 一次的输出）输入是不动点。"""
    grid_shape = tuple(int(value) for value in si_pws["grid_shape"])
    triples = np.asarray(si_pws["integer_triples"], dtype=np.int64)
    symmetric, diagnostics = symmetrize_channels(
        band_limited_density, si_ops, triples, grid_shape
    )
    assert int(diagnostics["channels"]) == 1
    assert int(diagnostics["n_operations"]) == DIAMOND_OPERATIONS
    again, _ = symmetrize_channels(symmetric, si_ops, triples, grid_shape)
    deviation = float(np.max(np.abs(again - symmetric)))
    print(f"[idempotence] max|P(Pρ) − Pρ| = {deviation:.3e}")
    assert deviation <= PROJECTION_TOL, (
        f"群平均不是投影：max|P²ρ − Pρ| = {deviation:.3e} > {PROJECTION_TOL:.0e}"
        "（先查输入是否带限 / 三元组是否与网格对齐）"
    )


def test_group_average_preserves_zero_component_and_reports_delta(
    si_pws: dict, si_ops: dict, band_limited_density: np.ndarray
) -> None:
    """``G = 0`` 分量（∝ 电子数）不变，诊断自洽（``max_delta_rho_g`` = 实际改变量）。"""
    grid_shape = tuple(int(value) for value in si_pws["grid_shape"])
    triples = np.asarray(si_pws["integer_triples"], dtype=np.int64)
    symmetric, diagnostics = symmetrize_channels(
        band_limited_density, si_ops, triples, grid_shape
    )
    zero = int(np.flatnonzero(np.all(triples == 0, axis=1))[0])
    assert abs(float(np.imag(band_limited_density[zero]))) > 0.0, (
        "输入 G=0 虚部恒零 ⇒ 下方『虚部不变』断言没有区分度"
    )
    assert abs(symmetric[zero] - band_limited_density[zero]) <= CHARGE_TOL
    assert abs(float(diagnostics["charge_delta"])) <= CHARGE_TOL
    assert abs(float(diagnostics["zero_imag_after"]) - float(diagnostics["zero_imag_before"])) <= (
        CHARGE_TOL
    )
    measured = float(np.max(np.abs(symmetric - band_limited_density)))
    assert abs(measured - float(diagnostics["max_delta_rho_g"])) <= CHARGE_TOL
    assert measured > 0.0, "输入已对称 ⇒ 本用例没有区分度（应使用随机带限密度）"


def test_density_g_triples_matches_c_order_grid(si_pws: dict) -> None:
    """布局桥逐位等于 ``enumerate_planewaves`` 的三元组，且 scatter/gather 是逐位置换。"""
    session = make_session()
    try:
        triples = density_g_triples(session)
        npt = int(si_pws["npt"])
        assert np.array_equal(triples, np.asarray(si_pws["integer_triples"], dtype=np.int64)), (
            "驻留 rho_g 行序的 Miller 三元组与 C-order 展平网格不一致：群平均会把密度搬到错误的 G"
        )
        rows = density_g_rows(session)
        assert rows.size == npt and np.unique(rows).size == npt
        values = np.arange(npt, dtype=np.complex128) * (1.0 + 0.5j)
        row_order = gather_rows(values, rows)
        assert np.array_equal(scatter_rows(row_order, rows, npt), values)
    finally:
        session.clean()


def test_layout_bridge_is_invariant_to_row_order_permutation(
    si_pws: dict, si_ops: dict, band_limited_density: np.ndarray
) -> None:
    """行序同步置换（C++ 线性化的自由度）不改变桥给出的 C-order 密度与三元组。

    只断言**桥**不变：``symmetrize_channels`` 的输出按 C-order 位置解释，故它的输入必须是
    已经过桥的 C-order 数组——把行序数组直接当 C-order 用正是要防的错（"禁假设行序"）。
    """
    grid_shape = tuple(int(value) for value in si_pws["grid_shape"])
    triples = np.asarray(si_pws["integer_triples"], dtype=np.int64)
    rows = density_g_rows(make_session())
    # 行序 = Miller 三元组的某个排列：按 rows 把 C-order 表翻成"行序表"再随机置换它。
    row_triples = triples[rows]
    assert np.array_equal(scatter_rows(row_triples, rows, int(si_pws["npt"])), triples)

    rng = np.random.default_rng(19)
    permutation = rng.permutation(int(si_pws["npt"]))
    base_session = _RowOrderSession(row_triples, grid_shape)
    permuted_session = _RowOrderSession(row_triples[permutation], grid_shape)
    assert np.array_equal(
        density_g_triples(base_session), density_g_triples(permuted_session)
    ), "行序置换后布局桥给出不同的 C-order 三元组：桥依赖了行位置而不是 (行序, 三元组) 配对"

    row_density = band_limited_density[rows]
    base_grid = scatter_rows(row_density, density_g_rows(base_session), int(si_pws["npt"]))
    permuted_rows = density_g_rows(permuted_session)
    permuted_grid = scatter_rows(row_density[permutation], permuted_rows, int(si_pws["npt"]))
    assert np.array_equal(base_grid, permuted_grid)
    assert np.array_equal(base_grid, band_limited_density)
    # 桥的产物可直接喂群平均：与 C-order 三元组逐行对齐（否则会静默搬到错误的 G）。
    symmetric, diagnostics = symmetrize_channels(base_grid, si_ops, triples, grid_shape)
    assert float(diagnostics["max_delta_rho_g"]) > 0.0
    assert np.all(np.isfinite(symmetric))


def test_push_rho_g_threads_round_trip_bitwise() -> None:
    """threads 轨：``push_rho_g`` 写什么读什么（布局行序直写/直读）。"""
    session = make_session()
    try:
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        values = np.arange(npt, dtype=np.complex128) * (0.5 - 0.25j)
        written = session.push_rho_g(values)
        assert np.array_equal(written, values)
        assert np.array_equal(np.asarray(session.rho_g()), values)
    finally:
        session.clean()


def test_push_rho_g_gpu_round_trip_bitwise() -> None:
    """gpu 轨：``push_rho_g`` 经 device 槽往返逐位（``_refresh`` 不应改值）。"""
    from gpu_cases import gpu_unavailable_reason

    reason = gpu_unavailable_reason()
    if reason is not None:
        pytest.skip(reason)
    session = Session(backend="gpu", n_threads=1)
    try:
        session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, SI_K_CART)
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        values = np.arange(npt, dtype=np.complex128) * (0.5 - 0.25j)
        session.push_rho_g(values)
        assert np.array_equal(np.asarray(session.rho_g()), values)
    finally:
        session.clean()

# --------------------------------------------------------------------- 统一密度对称化 A (ρ_total, m) 基

#: 逐通道 character 口径（A (ρ_total, m) 对角基：total / magnetization）。
CHANNEL_CHARACTERS = ("total", "magnetization")


def _magnetic_ops(magnetization):
    """磁群 ops（种子磁矩由 calc_symmetry_ops 的 magnetization 入参决定探测哪个群）。"""
    return calc_symmetry_ops(
        SI_CELL_BOHR, SI_POSITIONS_BOHR, list(SYMBOLS), magnetization=magnetization
    )


@pytest.fixture(scope="module")
def afm_ops() -> dict:
    """AFM 种子 [0.5, -0.5]：48 op、24 个带 Θ（磁群 227.130，θ 是群同态）。"""
    ops = _magnetic_ops([0.5, -0.5])
    assert int(np.asarray(ops["time_reversal"], dtype=bool).sum()) == 24
    return ops


@pytest.fixture(scope="module")
def fm_ops() -> dict:
    """FM 种子 [1.0, 1.0]：48 op、θ 全 0（无时间反演 op）。"""
    ops = _magnetic_ops([1.0, 1.0])
    assert int(np.asarray(ops["time_reversal"], dtype=bool).sum()) == 0
    return ops


def _band_limited(seed: int, npt: int, support: np.ndarray) -> np.ndarray:
    """复随机带限场（球掩模到物理支撑；群平均幂等只在带限上精确成立）。"""
    rng = np.random.default_rng(seed)
    values = np.zeros(npt, dtype=np.complex128)
    count = int(support.sum())
    values[support] = rng.standard_normal(count) + 1j * rng.standard_normal(count)
    return values


def _hermitian_band_limited(
    seed: int, npt: int, grid_shape: tuple[int, ...], support: np.ndarray
) -> np.ndarray:
    """实空间实噪声 → G 空间带限场（保厄米 ρ(−G)=conj(ρ(G))；实空间物理量）。"""
    rng = np.random.default_rng(seed)
    values = fft_grid_to_g(rng.standard_normal(npt), grid_shape)
    return np.where(support, values, 0.0)


def test_symmetrize_channels_scalar_total_bitwise_unchanged(si_pws: dict, si_ops: dict) -> None:
    """nspin=1 标量路逐位不变：默认 characters（全 total）== calc_symmetrized_rho_g；characters=["total"] 同值。"""
    grid_shape = tuple(int(value) for value in si_pws["grid_shape"])
    triples = np.asarray(si_pws["integer_triples"], dtype=np.int64)
    support = np.asarray(si_pws["kinetic"], dtype=np.float64) <= 2.0 * SI_CUTOFF_HARTREE * (
        1.0 + 1e-12
    )
    density = _band_limited(11, int(si_pws["npt"]), support)
    reference = calc_symmetrized_rho_g(density, si_ops, triples, grid_shape)
    default, default_diag = symmetrize_channels(density, si_ops, triples, grid_shape)
    explicit, explicit_diag = symmetrize_channels(
        density, si_ops, triples, grid_shape, characters=("total",)
    )
    assert np.array_equal(default, reference), "nspin=1 标量路径与 calc_symmetrized_rho_g 不逐位"
    assert np.array_equal(explicit, reference)
    for diagnostics in (default_diag, explicit_diag):
        assert diagnostics["characters"] == ["total"]
        assert diagnostics["channels"] == 1
        assert diagnostics["grey_group"] is True
        assert diagnostics["moment_max_abs_after"] == 0.0
        assert len(diagnostics["per_channel"]) == 1
    # 库层向后兼容：characters=None 对多通道仍全标量（全 total）；A 基 character 由调用方显式给。
    other = _band_limited(12, int(si_pws["npt"]), support)
    scalar_pair = np.stack([density, other], axis=-1)
    both_default, both_diag = symmetrize_channels(scalar_pair, si_ops, triples, grid_shape)
    assert both_diag["characters"] == ["total", "total"]
    for channel, source in enumerate((density, other)):
        assert np.array_equal(
            both_default[:, channel], calc_symmetrized_rho_g(source, si_ops, triples, grid_shape)
        )


@pytest.mark.parametrize("container", ["afm_ops", "fm_ops"])
def test_symmetrize_channels_per_channel_character_bitwise(
    container: str, si_pws: dict, afm_ops: dict, fm_ops: dict
) -> None:
    """逐通道 character：total 逐位 == calc_symmetrized_rho_g；m 逐位 == calc_symmetrized_magnetization_g。

    ``symmetrize_channels`` 现状逐通道全标量（磁群下 m 通道漏 (−1)^θ）是缺陷，本测试钉住修复后
    的逐位口径（total / m 两个 character 各走既有群平均核，共享 _calc_group_average）。
    """
    ops = {"afm_ops": afm_ops, "fm_ops": fm_ops}[container]
    grid_shape = tuple(int(value) for value in si_pws["grid_shape"])
    triples = np.asarray(si_pws["integer_triples"], dtype=np.int64)
    npt = int(si_pws["npt"])
    support = np.asarray(si_pws["kinetic"], dtype=np.float64) <= 2.0 * SI_CUTOFF_HARTREE * (
        1.0 + 1e-12
    )
    total = _hermitian_band_limited(21, npt, grid_shape, support)
    moment = _hermitian_band_limited(22, npt, grid_shape, support)
    combined = np.stack([total, moment], axis=-1)

    symmetric, diagnostics = symmetrize_channels(
        combined, ops, triples, grid_shape, characters=CHANNEL_CHARACTERS
    )
    reference_total = calc_symmetrized_rho_g(total, ops, triples, grid_shape)
    reference_moment = calc_symmetrized_magnetization_g(moment, ops, triples, grid_shape)
    assert np.array_equal(symmetric[:, 0], reference_total), (
        f"{container}: total 通道与 calc_symmetrized_rho_g 不逐位"
    )
    assert np.array_equal(symmetric[:, 1], reference_moment), (
        f"{container}: m 通道与 calc_symmetrized_magnetization_g 不逐位（漏 (−1)^θ？）"
    )
    assert diagnostics["characters"] == ["total", "magnetization"]
    assert diagnostics["channels"] == 2
    assert diagnostics["grey_group"] is False
    assert diagnostics["moment_max_abs_after"] == float(np.abs(reference_moment).max())
    assert len(diagnostics["per_channel"]) == 2
    assert diagnostics["per_channel"][0]["character"] == "total"
    assert diagnostics["per_channel"][1]["character"] == "magnetization"

    # 投影性质（m 通道在磁群下是带符号群平均 ⇒ P²=P、带符号群不变）
    again, _ = symmetrize_channels(
        symmetric, ops, triples, grid_shape, characters=CHANNEL_CHARACTERS
    )
    scale = np.abs(symmetric).max()
    assert scale > 0.0
    assert np.abs(again - symmetric).max() <= PROJECTION_TOL * scale, "统一群平均必须幂等"
    moment_scale = np.abs(reference_moment).max()
    shape = np.asarray(grid_shape)
    half = np.abs(triples).max(axis=0)
    for rotation, translation, reversed_sign in zip(
        ops["rotations"], ops["translations"], np.asarray(ops["time_reversal"], dtype=bool)
    ):
        mapped = triples @ rotation
        representable = np.all(np.abs(mapped) <= half, axis=1)
        flat = np.ravel_multi_index(np.mod(mapped, shape).T, tuple(shape))
        sign = -1.0 if reversed_sign else 1.0
        phase = sign * np.exp(-2j * np.pi * (triples @ translation))
        moved = np.where(representable, reference_moment[flat] * phase, 0.0)
        inside = representable & support
        assert np.abs(moved[inside] - reference_moment[inside]).max() <= 1e-11 * moment_scale
    # 保厄米：m::(−G) = conj(m(G))（实空间 m 仍为实；与 calc_symmetrized_magnetization_g 逐位承接）
    position_of = {tuple(row): index for index, row in enumerate(triples.tolist())}
    for index, row in enumerate(triples.tolist()):
        opposite = position_of.get(tuple(-np.asarray(row)))
        if opposite is not None:
            assert reference_moment[index] == pytest.approx(
                np.conj(reference_moment[opposite]), abs=1e-11 * moment_scale
            )


def test_symmetrize_channels_grey_group_projects_magnetization_to_zero(
    si_pws: dict, si_ops: dict
) -> None:
    """灰群（非磁紧凑编码，time_reversal 全 True）：m 通道投影恒 0（m_sym ≡ 0 逐位）。"""
    grid_shape = tuple(int(value) for value in si_pws["grid_shape"])
    triples = np.asarray(si_pws["integer_triples"], dtype=np.int64)
    npt = int(si_pws["npt"])
    support = np.asarray(si_pws["kinetic"], dtype=np.float64) <= 2.0 * SI_CUTOFF_HARTREE * (
        1.0 + 1e-12
    )
    total = _band_limited(31, npt, support)
    moment = _band_limited(32, npt, support)
    assert np.abs(moment).max() > 0.0, "输入 m 非零 ⇒ 下方全零断言有区分度"
    symmetric, diagnostics = symmetrize_channels(
        np.stack([total, moment], axis=-1),
        si_ops,
        triples,
        grid_shape,
        characters=CHANNEL_CHARACTERS,
    )
    assert np.all(symmetric[:, 1] == 0.0), "灰群含纯 Θ ⇒ 磁化通道不变子空间只有 0"
    assert np.array_equal(
        symmetric[:, 0], calc_symmetrized_rho_g(total, si_ops, triples, grid_shape)
    )
    assert diagnostics["grey_group"] is True
    assert diagnostics["moment_max_abs_after"] == 0.0
    assert diagnostics["moment_after"] == 0.0
    assert diagnostics["per_channel"][1]["character"] == "magnetization"


def test_symmetrize_channels_character_validation(si_pws: dict, si_ops: dict) -> None:
    """character 长度/取值不自洽显式报错（不静默按全标量处理）。"""
    grid_shape = tuple(int(value) for value in si_pws["grid_shape"])
    triples = np.asarray(si_pws["integer_triples"], dtype=np.int64)
    npt = int(si_pws["npt"])
    combined = np.zeros((npt, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="characters"):
        symmetrize_channels(combined, si_ops, triples, grid_shape, characters=("total",))
    with pytest.raises(ValueError, match="character"):
        symmetrize_channels(
            combined, si_ops, triples, grid_shape, characters=("total", "unknown")
        )
