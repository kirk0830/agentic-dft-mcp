"""AO-P04 纯 Python 组合逻辑测试（python-pure 档，零 adm._core 依赖）。

用显式合成数据面 mock 会话验证：G 行对齐、g_cut 截断、V_SR+V_LR 相加、
AO-P03 回积组合、多 k 共享一次 V(r_g)、公开重组一致性与非法输入可恢复错误。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from adm.ao import (
    assemble_vloc_k_blocks,
    assemble_vloc_matrix_blocks,
    eval_vloc_on_points,
    fold_to_k,
    integrate_field_matrix_blocks,
)
from adm.ao import vloc as vloc_module
from adm.ao.sparse import calc_dense
from adm.scf import eval_g_field_on_points
from .conftest import gaussian_basis

CELL = 10.0
LATTICE = np.eye(3) * CELL
POSITIONS = np.array([[2.0, 2.0, 2.0], [7.0, 7.0, 7.0]])
MAPPING = np.zeros(2, dtype=np.int64)
POINTS = np.array([[4.0, 4.0, 4.0], [3.1, 2.4, 5.2], [6.8, 6.5, 6.1], [1.0, 6.0, 3.0]])
WEIGHTS = np.array([0.7, 0.9, 0.5, 1.1])
STEP = 2.0 * np.pi / CELL
TRIPLES = np.stack(
    np.meshgrid(np.arange(-3, 4), np.arange(-3, 4), np.arange(-3, 4), indexing="ij"),
    axis=-1,
).reshape(-1, 3)
G_CART = TRIPLES * STEP
FIELD_G = (np.exp(-0.05 * np.linalg.norm(G_CART, axis=1) ** 2) *
           (1.0 + 0.2j * np.sin(G_CART[:, 0]))).astype(np.complex128)


class _MockSession:
    """显式数据面 stub：只暴露公开 G 行映射与驻留场读取接口，不触碰 _core。"""

    def __init__(self, field_g: np.ndarray, g_cart: np.ndarray):
        self.ngrid_x = self.ngrid_y = self.ngrid_z = 7
        self._field_g = np.asarray(field_g, dtype=np.complex128).copy()
        self._g_cart = np.asarray(g_cart, dtype=np.float64).copy()
        self.init_calls = 0

    def map_density(self):
        return SimpleNamespace(g_miller_index=self._g_cart / STEP)

    def reciprocal(self):
        return (STEP * np.eye(3)).ravel()

    def vloc_lr_g(self):
        return self._field_g

    def eval_vloc_sr_on_points(self, points):
        coords = np.asarray(points, dtype=np.float64)
        return 0.13 * np.exp(-0.2 * np.sum(coords**2, axis=1))

    def init_vloc_lr_g(self, *args, **kwargs):
        self.init_calls += 1
        return {"method": "erf"}


@pytest.fixture
def mock_session(monkeypatch):
    """注入公开守卫的轻会话，避免构造 C++ 驻留上下文。"""
    monkeypatch.setattr(
        vloc_module, "require_vloc_lr_g",
        lambda session: {"method": "erf"},
    )
    return _MockSession(FIELD_G, G_CART)


def test_eval_vloc_on_points_alignment_and_g_cut(mock_session) -> None:
    """V_tot = V_SR + V_LR，g_cut 与驻留行一一对应；公开原语重组逐位一致。"""
    result = eval_vloc_on_points(mock_session, POINTS, initialize=False, g_cut_bohr_inv=2.0)
    mask = np.linalg.norm(G_CART, axis=1) <= 2.0
    expected_lr = eval_g_field_on_points(G_CART[mask], FIELD_G[mask], POINTS, prefactor=1.0)
    expected_sr = mock_session.eval_vloc_sr_on_points(POINTS)
    assert result["n_g_lr"] == int(np.sum(mask))
    assert result["g_cut_bohr_inv"] == 2.0
    assert result["method"] == "erf"
    assert np.allclose(result["v_lr"], expected_lr, rtol=0, atol=1e-13)
    assert np.allclose(result["v_sr"], expected_sr, rtol=0, atol=1e-13)
    assert np.allclose(result["v_total"], expected_sr + expected_lr, rtol=0, atol=1e-13)
    full = eval_vloc_on_points(mock_session, POINTS, initialize=False)
    assert full["n_g_lr"] == G_CART.shape[0]
    assert full["g_cut_bohr_inv"] is None
    assert mock_session.init_calls == 0


def test_matrix_and_k_blocks_composition(mock_session, tmp_path, monkeypatch) -> None:
    """矩阵块只组合 V_tot × point_weights；多 k 共享一次 V(r_g)。"""
    basis = gaussian_basis(tmp_path / "pure-basis.npz", [0, 1], rcut=5.0, step=0.05)
    bases = [basis]
    offsets = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int64)
    kwargs = dict(initialize=False, g_cut_bohr_inv=2.5)
    field = eval_vloc_on_points(mock_session, POINTS, **kwargs)["v_total"]
    expected = integrate_field_matrix_blocks(
        field, WEIGHTS, bases, MAPPING, POSITIONS, LATTICE, offsets, points=POINTS
    )
    blocks = assemble_vloc_matrix_blocks(
        mock_session, POINTS, WEIGHTS, bases, MAPPING, POSITIONS, LATTICE, offsets, **kwargs
    )
    assert set(blocks) == set(expected)
    assert max(np.max(np.abs(blocks[key] - expected[key])) for key in blocks) < 1e-13

    calls = {"n": 0}
    original = vloc_module.eval_vloc_on_points

    def counted(*args, **inner_kwargs):
        calls["n"] += 1
        return original(*args, **inner_kwargs)

    monkeypatch.setattr(vloc_module, "eval_vloc_on_points", counted)
    k_points = np.array([[0.0, 0.0, 0.0], [0.12, -0.2, 0.3], [-0.3, 0.1, 0.05]])
    k_blocks = assemble_vloc_k_blocks(
        mock_session, k_points, POINTS, WEIGHTS, bases, MAPPING, POSITIONS, LATTICE, offsets, **kwargs
    )
    assert calls["n"] == 1
    assert set(k_blocks) == {tuple(float(v) for v in k) for k in k_points}
    direct = fold_to_k({"vloc": blocks}, LATTICE, k_points[1], bases, MAPPING)["vloc"]
    assert np.max(np.abs(
        calc_dense(k_blocks[tuple(float(v) for v in k_points[1])]) - calc_dense(direct)
    )) < 1e-13


def test_validation_errors(mock_session) -> None:
    """非法输入抛可恢复 ValueError，不崩进程。"""
    with pytest.raises(ValueError, match="points"):
        eval_vloc_on_points(mock_session, np.zeros((3, 2)), initialize=False)
    with pytest.raises(ValueError, match="points"):
        eval_vloc_on_points(mock_session, np.array([[1.0, np.inf, 2.0]]), initialize=False)
    with pytest.raises(ValueError, match="g_cut_bohr_inv"):
        eval_vloc_on_points(mock_session, POINTS, initialize=False, g_cut_bohr_inv=0.0)
