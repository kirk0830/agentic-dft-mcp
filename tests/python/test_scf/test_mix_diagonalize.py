"""密度混合（linear / Pulay）与（广义）对角化。

原 ``test_scf.py`` "混合 / 对角化" 节的纯搬移；共享夹具见包级 :mod:`conftest`。
"""

import numpy as np
import pytest

from adm.scf import diagonalize, mix_linear, mix_pulay, mix_rho


# --------------------------------------------------------------------------- 混合 / 对角化


def test_mix_linear_and_pulay(si_planewaves):
    rng = np.random.default_rng(7)
    rho_in = rng.normal(size=64)
    rho_out = rng.normal(size=64)
    assert np.allclose(mix_linear(rho_out, rho_in, 0.3), rho_in + 0.3 * (rho_out - rho_in))

    # 无历史 → 降级为线性
    assert np.allclose(mix_pulay(rho_out, rho_in, [], 0.4), mix_linear(rho_out, rho_in, 0.4))
    assert np.allclose(mix_rho(rho_out, rho_in, None, "linear", 0.4),
                       mix_linear(rho_out, rho_in, 0.4))

    # 有历史时权重和为 1，且 Pulay 结果落在历史输出的凸包（仿射组合）内
    history = [(rho_in + 0.2 * np.ones(64), 0.2 * np.ones(64)),
               (rho_in + 0.1 * np.ones(64), 0.1 * np.ones(64))]
    mixed = mix_pulay(rho_out, rho_in, history, 0.4)
    assert mixed.shape == rho_out.shape
    assert np.all(np.isfinite(mixed))
    assert not np.allclose(mixed, mix_linear(rho_out, rho_in, 0.4))

    with pytest.raises(ValueError):
        mix_rho(rho_out, rho_in, None, "broyden", 0.4)


def test_diagonalize_plain_and_generalized():
    hamiltonian = np.array([[1.0, 0.2, 0.0], [0.2, 2.0, 0.1], [0.0, 0.1, 3.0]])
    evals, evecs = diagonalize(hamiltonian)
    assert np.allclose(evals, np.linalg.eigh(hamiltonian)[0])
    assert np.allclose(hamiltonian @ evecs, evecs * evals[None, :])

    overlap = np.array([[2.0, 0.3, 0.0], [0.3, 1.5, 0.1], [0.0, 0.1, 1.2]])
    evals, evecs = diagonalize(hamiltonian, overlap)
    assert np.all(evals > 0.0)  # 非正交基下本征值仍为实数且升序
    assert np.all(np.diff(evals) >= -1e-14)
    assert np.allclose(hamiltonian @ evecs, overlap @ evecs * evals[None, :], atol=1e-12)
    assert np.allclose(evecs.conj().T @ overlap @ evecs, np.eye(3), atol=1e-12)

    with pytest.raises(ValueError):
        diagonalize(hamiltonian, np.zeros((3, 3)))
