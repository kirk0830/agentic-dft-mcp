"""25f-1：AtomicRadialFlattenedMapping 双射 / 列序投影 / 构建校验单测（纯加法，零消费方改动）。

钉住五件事（ADR-0055 D1，任务卡 25f-1 验收标准 2）：

1. 双射往返：小体系全域枚举 + 随机生成参数 fuzz；
2. rank 与 kb_column_rank 公式一致（纯公式 + threads session 的 C++ ``kb_rank`` 对照）；
3. 两套既有列序投影逐位对照：用 threads session 在 Si / H 多投影子 / Si+H 多物种上，
   读 C++ ``kb_p(ik)`` 与 ``pwproj_p(ik)``（只读消费现有接口）——既直接验证
   ``kb_p == pwproj_p[:, mapping.pwproj_column_indices()]`` 逐位（位拷贝），又从两矩阵列
   向量逐位相等**反读出** binding 驻留的置换表（25f-2 起由 mapping 投影小表下行，
   ``prepare_kb_from_pwproj(columns)`` 消费）与映射投影逐位一致；同时对照 pwproj 列块
   总长 / 通道 (l,ζ) 布局；
4. 构建期/查询期错误路径（乱序 l / nrdl=0 / iat 归属不符 / m 越界 / 冻结不可变）；
5. species_index 与 per-type nat 前缀和聚簇前提一致性（含缺省等价）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.session import (  # noqa: E402
    AtomicRadialFlattenedMapping,
    Session,
    fill_forces_staging,
    init_gplusk_ekin_kb,
)
from adm.session._reference import _flat_angular  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data"
SI_PATH = DATA_DIR / "Si.pz-n-nc.UPF"
H_PATH = DATA_DIR / "H.LDA.UPF"


def _generation_params(
    species_bag: list[dict[str, Any]],
) -> tuple[tuple[tuple[int, ...], ...], tuple[dict[int, int], ...]]:
    """从 UPF β 袋推出 mapping 生成参数（l 升序去重 + 每 (l) 计数）。"""
    angular_per_type: list[tuple[int, ...]] = []
    counts_per_type: list[dict[int, int]] = []
    for pseudopotential in species_bag:
        counts: dict[int, int] = {}
        for beta in pseudopotential["nonlocal"]["beta"]:
            angular = int(beta["angular_momentum"])
            counts[angular] = counts.get(angular, 0) + 1
        angular_per_type.append(tuple(sorted(counts)))
        counts_per_type.append(counts)
    return tuple(angular_per_type), tuple(counts_per_type)


def _session_channels(species_bag: list[dict[str, Any]]) -> list[np.ndarray]:
    """逐物种通道 l 表（按 (l, ζ) 升序，与 _staging._pwproj_channels 同规则）。"""
    channels: list[np.ndarray] = []
    for pseudopotential in species_bag:
        parsed: list[tuple[int, int]] = []
        zeta_by_l: dict[int, int] = {}
        for beta in pseudopotential["nonlocal"]["beta"]:
            angular = int(beta["angular_momentum"])
            zeta = zeta_by_l.get(angular, 0)
            zeta_by_l[angular] = zeta + 1
            parsed.append((angular, zeta))
        parsed.sort()
        channels.append(np.asarray([angular for angular, _ in parsed], dtype=np.int32))
    return channels


def _build_threads_session(
    species_bag: list[dict[str, Any]],
    labels: np.ndarray,
    positions: np.ndarray,
    k_cart: np.ndarray,
    *,
    cell_size: float = 16.0,
    cutoff: float = 8.0,
) -> Session:
    """setup + allocate_* + 备料 + 驻留算 P（填好 pwproj_p(ik) 与 kb_p(ik)）。"""
    natom = int(positions.shape[0])
    angular_by_species = _session_channels(species_bag)
    radial_sizes = [int(np.asarray(pp["mesh"]["r"]).size) for pp in species_bag]
    presence = np.zeros(len(species_bag), dtype=np.uint8)
    session = Session()
    session.setup(np.ravel(cell_size * np.eye(3), order="C"), cutoff, k_cart)
    session.allocate_eigensolve(6, 2)
    session.allocate_kb(_flat_angular(_mapping_from_bag(species_bag, labels)), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(natom, angular_by_species, radial_sizes, presence, labels, 4.0 * cutoff)
    fill_forces_staging(session, species_bag, labels, positions)
    init_gplusk_ekin_kb(session, species_bag, labels, positions, k_cart)
    return session


def _mapping_from_bag(
    species_bag: list[dict[str, Any]], labels: np.ndarray
) -> AtomicRadialFlattenedMapping:
    angular_per_type, counts_per_type = _generation_params(species_bag)
    atoms_per_type = tuple(int(np.sum(labels == kappa)) for kappa in range(len(species_bag)))
    return AtomicRadialFlattenedMapping(
        atoms_per_type, angular_per_type, counts_per_type, species_index=labels
    )


def _assert_session_reference(
    species_bag: list[dict[str, Any]],
    labels: list[int],
    positions: list[list[float]],
    k_cart: list[list[float]],
    *,
    cell_size: float = 16.0,
    cutoff: float = 8.0,
) -> None:
    """threads session 只读参照：rank / pwproj 布局 / C++ 置换表逐位对照 + 反读校验。"""
    labels_array = np.asarray(labels, dtype=np.int32)
    positions_array = np.asarray(positions, dtype=np.float64)
    k_array = np.asarray(k_cart, dtype=np.float64)
    mapping = _mapping_from_bag(species_bag, labels_array)
    session = _build_threads_session(
        species_bag, labels_array, positions_array, k_array, cell_size=cell_size, cutoff=cutoff
    )
    try:
        assert mapping.rank == int(session.kb_rank)
        assert mapping.pwproj_column_total == int(session.pwproj_column_total)
        expected_pwproj_axis = 0
        for ityp in range(mapping.ntyp):
            momenta = [int(value) for value in session.pwproj_angular_momenta(ityp)]
            indices = [int(value) for value in session.pwproj_radial_indices(ityp)]
            expected_channels = [
                (angular, irdl)
                for angular in mapping.angular_momenta_per_type[ityp]
                for irdl in range(int(mapping.radial_counts_per_type[ityp][angular]))
            ]
            assert list(zip(momenta, indices)) == expected_channels
            species_axis = mapping.natom * sum(
                int(mapping.radial_counts_per_type[ityp][angular]) * (2 * angular + 1)
                for angular in mapping.angular_momenta_per_type[ityp]
            )
            assert int(session.pwproj_columns(ityp)) == species_axis
            expected_pwproj_axis += species_axis
        assert expected_pwproj_axis == mapping.pwproj_column_total
        assert session.pwproj_column_total == mapping.pwproj_column_total
        mapping_columns = mapping.pwproj_column_indices()
        assert np.unique(mapping_columns).size == mapping.rank
        assert mapping_columns.min() >= 0 and mapping_columns.max() < mapping.pwproj_column_total
        for ik in range(int(session.nk)):
            pwproj = np.array(session.pwproj_p(ik))
            kb_projectors = np.array(session.kb_p(ik))
            assert kb_projectors.shape == (pwproj.shape[0], mapping.rank)
            assert pwproj.shape[1] == mapping.pwproj_column_total
            # ① 直接逐位：KB 列 = pwproj 源列位拷贝（C++ kb_from_pwproj 契约）。
            assert np.array_equal(kb_projectors, pwproj[:, mapping_columns])
            # ② 反读 binding 驻留的置换表（列向量逐位唯一匹配；不改任何现有接口）。
            columns_as_bytes = [pwproj[:, column].tobytes() for column in range(pwproj.shape[1])]
            assert len(set(columns_as_bytes)) == len(columns_as_bytes), "pwproj 列向量须互异以反读"
            lookup = {blob: column for column, blob in enumerate(columns_as_bytes)}
            recovered = np.asarray(
                [lookup[kb_projectors[:, kb_column].tobytes()] for kb_column in range(mapping.rank)],
                dtype=np.int64,
            )
            assert np.array_equal(recovered, mapping_columns)
    finally:
        session.clean()


def test_si_matches_threads_cpp_reference() -> None:
    """Si（l=[0,1]，natom=3）多 k：rank/pwproj 布局/C++ 置换表逐位一致。"""
    silicon = read_upf(str(SI_PATH))
    _assert_session_reference(
        [silicon],
        [0, 0, 0],
        [[0.2, 0.3, 0.4], [3.1, 2.7, 1.9], [5.4, 1.2, 6.3]],
        [[0.0, 0.0, 0.0], [0.11, -0.07, 0.05], [0.23, 0.13, -0.09]],
    )


def test_h_multiprojector_matches_threads_cpp_reference() -> None:
    """H 三投影子（l=0 nrdl=2 + l=1 nrdl=1，natom=2）：同 l 多 irdl 列序逐位一致。"""
    hydrogen = read_upf(str(H_PATH))
    _assert_session_reference(
        [hydrogen],
        [0, 0],
        [[0.3, 0.4, 0.5], [5.1, 4.7, 3.9]],
        [[0.07, -0.03, 0.11], [-0.13, 0.09, -0.05]],
        cutoff=10.0,
    )


def test_multispecies_matches_threads_cpp_reference() -> None:
    """Si+H 多物种袋（labels [0,0,1]，物种块首尾相接 + 块内全部 natom 原子）：逐位一致。"""
    silicon = read_upf(str(SI_PATH))
    hydrogen = read_upf(str(H_PATH))
    _assert_session_reference(
        [silicon, hydrogen],
        [0, 0, 1],
        [[0.0, 0.0, 0.0], [2.7, 2.7, 2.7], [1.3, -0.7, 2.1]],
        [[0.0, 0.0, 0.0], [0.31, -0.47, 0.23]],
    )


def _small_mapping() -> AtomicRadialFlattenedMapping:
    return AtomicRadialFlattenedMapping(
        (2, 1),
        ((0, 1), (0, 1, 2)),
        ({0: 2, 1: 1}, {0: 1, 1: 2, 2: 1}),
    )


def test_full_bijection_and_canonical_order() -> None:
    """全域枚举：双向互逆、唯一覆盖、规范序 = KB 列序（l→m→atom→irdl）、m 序 −l..+l。"""
    mapping = _small_mapping()
    expected_rank = 2 * (1 * 2 + 3 * 1) + 1 * (1 * 1 + 3 * 2 + 5 * 1)
    assert mapping.rank == expected_rank
    assert mapping.type_column_offsets == (0, 10, 22)
    assert mapping.channel_column_counts[(0, 0)] == 4
    assert mapping.channel_column_counts[(1, 2)] == 5
    tuples = [mapping.tuple_of(index) for index in range(mapping.rank)]
    assert len(set(tuples)) == mapping.rank
    for index, key in enumerate(tuples):
        assert mapping.index_of(*key) == index
    kb_walk = sorted(
        tuples,
        key=lambda key: (key[0], key[2], key[4], key[1], key[3]),
    )
    assert tuples == kb_walk
    # m 固定 −l..+l：固定 (ityp,iat,l,irdl) 后 index 随 m 单调递增。
    for ityp, atom, angular, radial in [(0, 0, 1, 0), (0, 1, 0, 1), (1, 2, 2, 0)]:
        ordered = [
            mapping.index_of(ityp, atom, angular, radial, magnetic)
            for magnetic in range(-angular, angular + 1)
        ]
        assert ordered == sorted(ordered)
    assert np.array_equal(mapping.kb_column_indices(), np.arange(mapping.rank))
    assert np.array_equal(
        mapping.select_indices(ityp=0), np.arange(mapping.type_column_offsets[0], 10)
    )
    expected_atom_two = np.asarray(
        sorted(
            mapping.index_of(1, 2, angular, irdl, magnetic)
            for angular in (0, 1, 2)
            for irdl in range(int(mapping.radial_counts_per_type[1][angular]))
            for magnetic in range(-angular, angular + 1)
        ),
        dtype=np.int64,
    )
    assert np.array_equal(mapping.select_indices(iat=2), expected_atom_two)
    assert mapping.select_indices(l=2).size == 5
    assert mapping.select_indices(ityp=0, l=1).size == 6


def test_projection_shape_and_injective() -> None:
    """小体系：pwproj 投影值域合法、单射、与公式/块偏移一致。"""
    mapping = _small_mapping()
    columns = mapping.pwproj_column_indices()
    assertion_flags = columns.flags.writeable
    assert assertion_flags is False
    assert columns.shape == (mapping.rank,)
    assert np.unique(columns).size == mapping.rank
    assert mapping.pwproj_column_total == 3 * (2 * 1 + 1 * 3) + 3 * (1 * 1 + 2 * 3 + 1 * 5)
    assert columns.min() >= 0 and columns.max() < mapping.pwproj_column_total
    # 物种 1 的 pwproj 块偏移 = 物种 0 块长 = natom * (1*2 + 3*1) = 3*5 = 15。
    species_one_columns = columns[mapping.type_column_offsets[1] :]
    assert np.all(species_one_columns >= 15)
    assert np.all(species_one_columns < mapping.pwproj_column_total)


def test_default_species_index_matches_explicit() -> None:
    """缺省 species_index = per-type nat 前缀和聚簇序；显式一致时结果同。"""
    default = AtomicRadialFlattenedMapping(
        (2, 1), ((0, 1), (0,)), ({0: 2, 1: 1}, {0: 1})
    )
    explicit = AtomicRadialFlattenedMapping(
        (2, 1),
        ((0, 1), (0,)),
        ({0: 2, 1: 1}, {0: 1}),
        species_index=np.asarray([0, 0, 1], dtype=np.int32),
    )
    assert default.rank == explicit.rank
    assert np.array_equal(
        default.pwproj_column_indices(), explicit.pwproj_column_indices()
    )
    for index in range(default.rank):
        assert default.tuple_of(index) == explicit.tuple_of(index)


def test_random_generation_fuzz() -> None:
    """随机生成参数 fuzz：双射往返、rank 公式、投影单射与切片一致。"""
    generator = np.random.default_rng(20261215)
    for _ in range(25):
        ntyp = int(generator.integers(1, 5))
        atoms = tuple(int(value) for value in generator.integers(1, 4, size=ntyp))
        momenta = []
        counts = []
        for _ in range(ntyp):
            size = int(generator.integers(1, 4))
            angular = tuple(sorted(int(value) for value in generator.choice(4, size=size, replace=False)))
            momenta.append(angular)
            counts.append({l_value: int(generator.integers(1, 4)) for l_value in angular})
        labels = np.concatenate(
            [np.full(count, ityp, dtype=np.int32) for ityp, count in enumerate(atoms)]
        )
        mapping = AtomicRadialFlattenedMapping(
            atoms, tuple(momenta), tuple(counts), species_index=labels
        )
        formula_rank = sum(
            atoms[ityp] * sum(counts[ityp][angular] * (2 * angular + 1) for angular in momenta[ityp])
            for ityp in range(ntyp)
        )
        assert mapping.rank == formula_rank
        assert mapping.type_column_offsets[-1] == formula_rank
        for index in range(mapping.rank):
            key = mapping.tuple_of(index)
            assert mapping.index_of(*key) == index
        columns = mapping.pwproj_column_indices()
        assert np.unique(columns).size == mapping.rank
        assert int(columns.min()) >= 0 and int(columns.max()) < mapping.pwproj_column_total
        sample = generator.choice(mapping.rank, size=min(8, mapping.rank), replace=False)
        for index in map(int, sample):
            ityp, iat, angular, _, _ = mapping.tuple_of(index)
            chosen = mapping.select_indices(ityp=ityp, iat=iat, l=angular)
            assert index in chosen
            for chosen_index in map(int, chosen):
                c_ityp, c_iat, c_angular, _, _ = mapping.tuple_of(chosen_index)
                assert (c_ityp, c_iat, c_angular) == (ityp, iat, angular)


def test_exposes_only_expected_surface() -> None:
    """冻结与只读契约：外部赋值/删属性拒绝；投影返回副本改不动内部。"""
    mapping = _small_mapping()
    with pytest.raises(AttributeError):
        mapping.rank = 1  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del mapping.rank  # type: ignore[misc]
    columns = mapping.pwproj_column_indices()
    original = mapping.pwproj_column_indices()
    with pytest.raises(ValueError):
        columns[0] = -1
    columns.setflags(write=True)
    columns[:] = -1
    assert np.array_equal(mapping.pwproj_column_indices(), original)
    assert mapping.kb_column_indices().flags.writeable is False
    assert mapping.pwproj_column_indices().flags.writeable is False


def test_construction_rejects_invalid_generation() -> None:
    """构建期错误路径：空/零原子、乱序/重复 l、空 l 表、nrdl=0、键不匹配、聚簇不符。"""
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((), (), ())
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((0,), ((0,),), ({0: 1},))
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((1,), ((1, 0),), ({0: 1, 1: 1},))
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((1,), ((0, 0),), ({0: 2},))
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((1,), (), ())
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((1,), ((-1,),), ({-1: 1},))
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((1,), ((0,),), ({0: 0},))
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((1,), ((0,),), ({},))
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((1,), ((0,),), ({0: 1, 1: 1},))
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((1,), ((0,),), ({0: 1},), species_index=[0, 1])
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((1,), ((0,),), ({0: 1},), species_index=[1])
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((2, 1), ((0,), (0,)), ({0: 1}, {0: 1}), species_index=[1, 0, 0])
    with pytest.raises(ValueError):
        AtomicRadialFlattenedMapping((2, 1), ((0,), (0,)), ({0: 1}, {0: 1}), species_index=[0, 0, 0])


def test_query_rejects_invalid_arguments() -> None:
    """查询期错误路径：ityp/iat 归属不符、l/irdl/m 越界、非整型、索引越界。"""
    mapping = _small_mapping()
    with pytest.raises(ValueError):
        mapping.index_of(1, 0, 0, 0, 0)  # iat=0 属物种 0
    with pytest.raises(ValueError):
        mapping.index_of(0, 2, 0, 0, 0)
    with pytest.raises(ValueError):
        mapping.index_of(0, 0, 2, 0, 0)  # 物种 0 无 l=2
    with pytest.raises(ValueError):
        mapping.index_of(0, 0, 0, 2, 0)
    with pytest.raises(ValueError):
        mapping.index_of(0, 0, 1, 0, 2)
    with pytest.raises(ValueError):
        mapping.index_of(0, 0, 1, 0, -2)
    with pytest.raises(ValueError):
        mapping.index_of(0, 0, 0, 0, 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mapping.tuple_of(-1)
    with pytest.raises(ValueError):
        mapping.tuple_of(mapping.rank)
    with pytest.raises(ValueError):
        mapping.select_indices(ityp=1, iat=0)
    with pytest.raises(ValueError):
        mapping.select_indices(ityp=0, l=2)
    with pytest.raises(ValueError):
        mapping.select_indices(l=5)
    with pytest.raises(ValueError):
        mapping.select_indices(l=-1)


def test_pwproj_p_coverage_predicate_shared_by_read_and_discovery() -> None:
    """共享覆盖判据：未建 mapping/多物种/长度不符/重复列 ⇒ 未覆盖；单物种非恒等 ⇒ 可读。"""
    from types import SimpleNamespace  # noqa: PLC0415 - 局部导入只为该定点测试

    from adm.session._pwproj import (  # noqa: PLC0415
        pwproj_p_covered_columns,
        pwproj_p_readable,
    )

    single = AtomicRadialFlattenedMapping((2,), ((0, 1),), ({0: 2, 1: 1},))
    columns = single.pwproj_column_indices()
    assert single.pwproj_column_total == single.rank == columns.size
    assert not np.array_equal(columns, np.arange(single.rank)), "该单物种例须为非恒等逆排"
    covered = pwproj_p_covered_columns(single, single.rank)
    assert covered is not None and np.array_equal(covered, columns)

    multi = _small_mapping()
    assert multi.pwproj_column_total > multi.rank
    assert pwproj_p_covered_columns(multi, multi.rank) is None

    assert pwproj_p_covered_columns(None, 3) is None
    assert pwproj_p_readable(SimpleNamespace(kb_rank=3, _atomic_radial_mapping=None)) is False
    assert (
        pwproj_p_readable(SimpleNamespace(kb_rank=single.rank, _atomic_radial_mapping=single))
        is True
    )
    assert (
        pwproj_p_readable(SimpleNamespace(kb_rank=multi.rank, _atomic_radial_mapping=multi))
        is False
    )

    class _FakeMapping:
        def __init__(self, cols: list[int], total: int) -> None:
            self._cols = np.asarray(cols, dtype=np.int64)
            self.pwproj_column_total = int(total)

        def pwproj_column_indices(self) -> np.ndarray:
            return self._cols

    assert pwproj_p_covered_columns(_FakeMapping([0, 1], 3), 3) is None  # 长度 != rank
    assert pwproj_p_covered_columns(_FakeMapping([0, 0, 1], 3), 3) is None  # 有重复
    assert pwproj_p_covered_columns(_FakeMapping([0, 1, 2], 3), 3) is not None
