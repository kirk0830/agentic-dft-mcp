"""CpuCalculationContext 的 KB 序投影子 P **就地算**（wave-14/25d-1，pwproj → 列序置换 → kb_p）。

钉住四件事：

1. ``prepare_kb_from_pwproj`` 备料后的置换表可用（``kb_from_pwproj_ready``）；
2. ``kb_from_pwproj(ik)`` 写的 ``kb_p(ik)`` 对 Python oracle
   ``adm.scf.hamiltonian.calc_kb_factorization`` **逐列**一致（单物种 Si 真 β natom=2 多 k 含 Γ、
   H 同 l 多投影子 [0,0,1] natom=2、多物种袋 Si+H 逐物种块首尾相接）；
3. ``G+k = 0`` 行的 l ≥ 1 列精确 0（内核契约经置换原样透出）；
4. 错误口径（25f-2 新签名：置换表由 mapping.pwproj_column_indices() 下行）：未备料调用 /
   置换表长度/值域/单射/形状/dtype 不符 → ``RuntimeError`` / ``ValueError`` / ``TypeError``；
   耦合块 ``kb_c_block`` 不被本原语触碰（25f-4 起耦合走块存储；25e-3b 全矩阵面已删）。

数据流（ADR-0053）：径向小表经 staging 下行、P 在 C++ 驻留侧就地算并驻留；本测试不搬运 G 规模
数据（oracle 对照在测试侧进行）。
"""

from pathlib import Path

import numpy as np
import pytest

import adm
from adm.io import read_upf
from adm.scf.hamiltonian import calc_kb_factorization
from adm.session import AtomicRadialFlattenedMapping

#: 本文件直接构造绑定对象 ⇒ 需要 C++ 扩展 adm._core（未构建时整模块 skip，循仓库既有口径）。
pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SI_PATH = DATA_DIR / "Si.pz-n-nc.UPF"
H_PATH = DATA_DIR / "H.LDA.UPF"

LATTICE = np.ravel(8.0 * np.eye(3), order="C").astype(np.float64)


def _channels(pseudopotential):
    """UPF β → (l 表, ζ 表, r·β 串联表)，按 (l, ζ) 升序（与 session._staging 同规则）。"""
    beta = pseudopotential["nonlocal"]["beta"]
    zeta_by_l: dict[int, int] = {}
    parsed = []
    for item in beta:
        angular = int(item["angular_momentum"])
        zeta = zeta_by_l.get(angular, 0)
        zeta_by_l[angular] = zeta + 1
        parsed.append((angular, zeta, np.asarray(item["radial"], dtype=np.float64)))
    parsed.sort(key=lambda entry: (entry[0], entry[1]))
    return (
        np.array([entry[0] for entry in parsed], dtype=np.int32),
        np.array([entry[1] for entry in parsed], dtype=np.int32),
        np.concatenate([entry[2] for entry in parsed]),
    )


class Case:
    """一次驻留备料 + 所有 oracle 需要的同源事实。"""

    def __init__(self, pseudopotentials, labels, positions, k_cart, cutoff=4.0):
        self.pseudopotentials = pseudopotentials
        self.labels = np.asarray(labels, dtype=np.int32)
        self.positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        self.k_cart = np.asarray(k_cart, dtype=np.float64).reshape(-1, 3)
        self.natom = self.positions.shape[0]
        self.nspecies = len(pseudopotentials)
        self.channels = [_channels(pseudopotential) for pseudopotential in pseudopotentials]
        self.mesh = [pseudopotential["mesh"] for pseudopotential in pseudopotentials]

        context = adm.binding.CpuCalculationContext()
        context.init(1)
        context.setup(LATTICE, cutoff, self.k_cart)
        context.prepare_eigensolve(1, 2)
        flat = np.concatenate([self.channels[kappa][0] for kappa in self.labels])
        context.prepare_kb(flat, 1)
        angular_by_species = [channel[0] for channel in self.channels]
        context.prepare_forces(
            self.natom,
            angular_by_species,
            [int(mesh["r"].size) for mesh in self.mesh],
            np.zeros(self.nspecies, dtype=np.uint8),
            self.labels,
            4.0,
        )
        context.prepare_pwproj(
            self.natom,
            angular_by_species,
            [channel[1] for channel in self.channels],
            [int(mesh["r"].size) for mesh in self.mesh],
        )
        for kappa in range(self.nspecies):
            # 内部写句柄：绑定层对外递出只读（ADR-0072 D5），测试夹具经 writeable=True 供 staging。
            context.pwproj_radial(kappa, writeable=True)[:] = self.channels[kappa][2]
            context.pwproj_grid_radius(kappa, writeable=True)[:] = np.asarray(
                self.mesh[kappa]["r"]
            )
            context.pwproj_grid_weights(kappa, writeable=True)[:] = np.asarray(
                self.mesh[kappa]["rab"]
            )
        context.positions(writeable=True)[:] = self.positions
        self.columns = self._mapping_columns()
        context.prepare_kb_from_pwproj(self.columns)
        self.context = context

    def _mapping_columns(self):
        """按 25f-1 mapping 生成参数推出 pwproj 列序投影表（25f-2 绑定消费的契约入参）。"""
        angular_per_type = []
        counts_per_type = []
        for pseudopotential in self.pseudopotentials:
            counts = {}
            for beta in pseudopotential["nonlocal"]["beta"]:
                angular = int(beta["angular_momentum"])
                counts[angular] = counts.get(angular, 0) + 1
            angular_per_type.append(tuple(sorted(counts)))
            counts_per_type.append(counts)
        atoms_per_type = tuple(
            int(np.sum(self.labels == kappa)) for kappa in range(self.nspecies)
        )
        mapping = AtomicRadialFlattenedMapping(
            atoms_per_type,
            tuple(angular_per_type),
            tuple(counts_per_type),
            species_index=self.labels,
        )
        return mapping.pwproj_column_indices()

    def fill_shifted(self, ik):
        """G+k = G(本 rank 球内行) + k（G 由 Miller 三元组 × 倒格矢给出）。"""
        triples = np.asarray(self.context.map_wave(ik).g_miller_index, dtype=np.float64)
        reciprocal = np.asarray(self.context.reciprocal(), dtype=np.float64).reshape(3, 3)
        self.context.g_shifted(ik, writeable=True)[:] = (
            triples.reshape(-1, 3) @ reciprocal + self.k_cart[ik]
        )
        return np.array(self.context.g_shifted(ik))

    def oracle(self, ik, shifted):
        """Python oracle：逐物种 ``calc_kb_factorization`` 列块首尾相接（物种升序）。"""
        blocks = []
        for kappa, pseudopotential in enumerate(self.pseudopotentials):
            projectors, _ = calc_kb_factorization(
                pseudopotential["nonlocal"]["beta"],
                pseudopotential["nonlocal"]["dij"],
                self.positions[self.labels == kappa],
                shifted.reshape(-1, 3),
                self.mesh[kappa]["r"],
                self.mesh[kappa]["rab"],
            )
            blocks.append(projectors)
        return np.hstack(blocks)


def read_pair():
    return read_upf(str(SI_PATH)), read_upf(str(H_PATH))


def test_single_species_si_matches_oracle():
    silicon, _ = read_pair()
    case = Case([silicon], [0, 0], [[0.0, 0.0, 0.0], [2.7, 2.7, 2.7]],
                [[0.0, 0.0, 0.0], [0.31, -0.47, 0.23]])
    assert case.context.kb_rank == 8
    assert case.context.kb_from_pwproj_ready
    for ik in range(int(case.context.nk)):
        shifted = case.fill_shifted(ik)
        case.context.kb_from_pwproj(ik)
        projection = np.array(case.context.kb_p(ik))
        expected = case.oracle(ik, shifted)
        assert projection.shape == expected.shape
        np.testing.assert_allclose(projection, expected, rtol=1e-12, atol=1e-12)


def test_h_multi_projector_matches_oracle():
    _, hydrogen = read_pair()
    case = Case([hydrogen], [0, 0], [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], [[0.21, 0.13, -0.37]])
    assert case.context.kb_rank == 10  # 每原子 2 个 s + 1 个 p → 5 列
    shifted = case.fill_shifted(0)
    case.context.kb_from_pwproj(0)
    expected = case.oracle(0, shifted)
    np.testing.assert_allclose(np.array(case.context.kb_p(0)), expected, rtol=1e-12, atol=1e-12)


def test_multi_species_bag_matches_blockwise_oracle():
    silicon, hydrogen = read_pair()
    case = Case([silicon, hydrogen], [0, 0, 1],
                [[0.0, 0.0, 0.0], [2.7, 2.7, 2.7], [1.3, -0.7, 2.1]],
                [[0.0, 0.0, 0.0], [0.31, -0.47, 0.23]])
    assert case.context.kb_rank == 2 * 4 + 1 * 5
    assert case.context.pwproj_column_total == 3 * 4 + 3 * 5
    for ik in range(int(case.context.nk)):
        shifted = case.fill_shifted(ik)
        case.context.kb_from_pwproj(ik)
        expected = case.oracle(ik, shifted)
        assert np.array(case.context.kb_p(ik)).shape == expected.shape
        np.testing.assert_allclose(np.array(case.context.kb_p(ik)), expected, rtol=1e-12, atol=1e-12)


def test_zero_vector_rows_are_exact_for_l_positive():
    silicon, _ = read_pair()
    case = Case([silicon], [0, 0], [[0.0, 0.0, 0.0], [2.7, 2.7, 2.7]], [[0.0, 0.0, 0.0]])
    case.fill_shifted(0)
    case.context.g_shifted(0, writeable=True)[0, :] = 0.0  # 强制一行 G+k = 0
    case.context.kb_from_pwproj(0)
    row = np.array(case.context.kb_p(0)).reshape(-1, case.context.kb_rank)[0]
    # KB 列序 l=0 块在前（每原子 1 列 × 2 原子 = 2 列），l=1 块 6 列必须精确 0。
    assert np.all(np.isfinite(row[:2].real))
    assert np.all(row[2:] == 0.0)


def test_kb_coupling_untouched_and_runtime_error_when_unprepared():
    silicon, _ = read_pair()
    case = Case([silicon], [0], [[0.0, 0.0, 0.0]], [[0.11, 0.0, 0.0]])
    rank = int(case.context.kb_rank)
    case.context.push_kb_c_block(0, np.full(rank * rank, -7.0, dtype=np.float64))
    case.fill_shifted(0)
    case.context.kb_from_pwproj(0)
    assert np.all(np.array(case.context.kb_c_block(0)) == -7.0)

    context = adm.binding.CpuCalculationContext()
    context.init(1)
    context.setup(LATTICE, 4.0, np.array([[0.11, 0.0, 0.0]], dtype=np.float64))
    context.prepare_eigensolve(1, 2)
    context.prepare_kb(np.array([0], dtype=np.int32), 1)
    with pytest.raises(RuntimeError):
        context.kb_from_pwproj(0)
    with pytest.raises(RuntimeError):
        context.prepare_kb_from_pwproj(np.zeros(0, dtype=np.int64))


def test_prepare_rejects_invalid_columns():
    silicon, _ = read_pair()
    case = Case([silicon], [0], [[0.0, 0.0, 0.0]], [[0.11, 0.0, 0.0]])
    context = case.context
    # 置换表长度不符（kb_rank）。
    with pytest.raises(ValueError):
        context.prepare_kb_from_pwproj(np.asarray(case.columns[:-1], dtype=np.int64))
    with pytest.raises(ValueError):
        context.prepare_kb_from_pwproj(
            np.concatenate([np.asarray(case.columns, dtype=np.int64), [0]])
        )
    # 值域越界（>= pwproj_column_total）与负值。
    beyond = np.array(case.columns, dtype=np.int64, copy=True)
    beyond[-1] = context.pwproj_column_total
    with pytest.raises(ValueError):
        context.prepare_kb_from_pwproj(beyond)
    negative = np.array(case.columns, dtype=np.int64, copy=True)
    negative[0] = -1
    with pytest.raises(ValueError):
        context.prepare_kb_from_pwproj(negative)
    # 非单射（同一 pwproj 源列被重复引用）。
    duplicated = np.array(case.columns, dtype=np.int64, copy=True)
    duplicated[1] = duplicated[0]
    with pytest.raises(ValueError):
        context.prepare_kb_from_pwproj(duplicated)
    # dtype / ndim 不符。
    with pytest.raises(TypeError):
        context.prepare_kb_from_pwproj(np.asarray(case.columns, dtype=np.int32))
    with pytest.raises(ValueError):
        context.prepare_kb_from_pwproj(case.columns.reshape(1, -1))
    # 秩不符（kb 备 1 列、pwproj 通道族 l=[0,1] natom=1 ⇒ 置换表长度不符）。
    narrow = adm.binding.CpuCalculationContext()
    narrow.init(1)
    narrow.setup(LATTICE, 4.0, np.array([[0.11, 0.0, 0.0]], dtype=np.float64))
    narrow.prepare_eigensolve(1, 2)
    narrow.prepare_kb(np.array([0], dtype=np.int32), 1)
    angular = np.array([0, 1], dtype=np.int32)
    indices = np.array([0, 0], dtype=np.int32)
    narrow.prepare_forces(1, [angular], [8], np.zeros(1, dtype=np.uint8),
                          np.zeros(0, dtype=np.int32), 4.0)
    narrow.prepare_pwproj(1, [angular], [indices], [8])
    with pytest.raises(ValueError):
        narrow.prepare_kb_from_pwproj(np.asarray(case.columns, dtype=np.int64))
    assert not narrow.kb_from_pwproj_ready


def test_prepare_kb_rejects_species_rank_mismatch_at_allocate_time():
    """MS-C1 失败时机门：forces 已备料且物种偏移总秩 != kb rank ⇒ prepare_kb 当场 ValueError。

    旧实现静默退化为单块，错误延后到 ``push_kb_c_block`` 才炸；新实现失败提前且不动状态。
    """
    silicon, hydrogen = read_pair()
    case = Case([silicon, hydrogen], [0, 0, 1],
                [[0.0, 0.0, 0.0], [2.7, 2.7, 2.7], [1.3, -0.7, 2.1]],
                [[0.0, 0.0, 0.0]])
    context = case.context
    assert int(context.kb_rank) == 13
    assert int(context.kb_c_block_count) == 2
    with pytest.raises(ValueError, match="不一致"):
        context.prepare_kb(np.array([0], dtype=np.int32), 1)
    # 失败路径不动既有状态：kb_rank / 逐物种块布局保持原样。
    assert int(context.kb_rank) == 13
    assert int(context.kb_c_block_count) == 2
    assert np.asarray(context.kb_c_block(0)).shape == (8, 8)
    assert np.asarray(context.kb_c_block(1)).shape == (5, 5)
    # 匹配秩重入（多物种平铺 natom=1）不报错且保持逐物种块划分（内容清零）。
    context.prepare_kb(np.array([0, 1, 0, 1, 0, 0, 1], dtype=np.int32), 1)
    assert int(context.kb_c_block_count) == 2
    assert np.asarray(context.kb_c_block(0)).shape == (8, 8)
    assert np.asarray(context.kb_c_block(1)).shape == (5, 5)
