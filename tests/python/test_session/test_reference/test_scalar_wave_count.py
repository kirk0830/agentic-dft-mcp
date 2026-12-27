"""参考环容量查询的标量入口与容量守卫小例。

钉住三件事：``_stage`` 的逐 k 容量查询走统一 ``Session.wave_count``（窗口内不直接构造
map）；显式 ``nband`` / ``nband_smearing_factor`` 的容量守卫分支；不等球长多 k 配置的
逐 k 长度与 oracle 容差对照。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from adm.scf import run
from adm.scf.input import prepare_input
from adm.session import Session, _reference
from adm.session._prep import generate_gbas_k, make_mp_kmesh
from test_scf.conftest import si_input

from .conftest import (
    MULTIK_EXPECTED_NK,
    SCF_KWARGS,
    THREADING_FORCES_ATOL,
    assert_matches_oracle,
    multik_input,
    run_reference,
)


def test_stage_capacity_query_uses_wave_count(monkeypatch) -> None:
    """_stage 容量窗口内 wave_count 被调 nk 次，且不直接调用公开 map_wave。"""
    calls = {"wave_count": [], "direct_map": []}
    borrowed = {"depth": 0}
    original_wave_count = Session.wave_count
    original_map_wave = Session.map_wave
    original_estimate_nbands = _reference.estimate_nbands
    window = {}

    def counting_wave_count(session, ik):
        calls["wave_count"].append(int(ik))
        borrowed["depth"] += 1
        try:
            return original_wave_count(session, ik)
        finally:
            borrowed["depth"] -= 1

    def counting_map_wave(session, ik):
        if borrowed["depth"] == 0:
            calls["direct_map"].append(int(ik))
        return original_map_wave(session, ik)

    def observing_estimate_nbands(*args, **kwargs):
        # 窗口 = _stage 入口到容量消费点；其后的 init_wfc 等合法 map 调用不在此窗口内。
        window["wave_count"] = len(calls["wave_count"])
        window["direct_map"] = len(calls["direct_map"])
        return original_estimate_nbands(*args, **kwargs)

    monkeypatch.setattr(Session, "wave_count", counting_wave_count)
    monkeypatch.setattr(Session, "map_wave", counting_map_wave)
    monkeypatch.setattr(_reference, "estimate_nbands", observing_estimate_nbands)

    run_reference(multik_input(), max_iter=1)
    assert window["wave_count"] == MULTIK_EXPECTED_NK
    assert window["direct_map"] == 0


def test_explicit_nband_and_smearing_factor_capacity_guard() -> None:
    """显式 nband / nband_smearing_factor 走容量守卫分支，越界带数被拒绝。"""
    data = si_input()
    config = prepare_input(data)
    kpoints, _ = make_mp_kmesh(config["cell"], config["kmesh"])
    ng = [int(value) for value in generate_gbas_k(
        config["cell"], config["cutoff_hartree"], kpoints["k_cart"]
    )[0]["ng"]]
    min_ng = min(ng)
    occupied = 4  # Si 8 价电子、nspin=1

    explicit = run_reference(data, max_iter=1, nband=occupied + 2)
    assert np.asarray(explicit["evals"]).shape == (occupied + 2,)

    factor_result = run_reference(
        data,
        max_iter=1,
        nband_smearing_factor=2.5,
        smearing_sigma=0.02,
    )
    expected_smearing = int(math.ceil(2.5 * occupied))
    assert expected_smearing <= min_ng
    assert np.asarray(factor_result["evals"]).shape == (expected_smearing,)

    with pytest.raises(ValueError):
        run_reference(data, max_iter=1, nband=min_ng + 1)
    with pytest.raises(ValueError):
        run_reference(data, max_iter=1, nband=occupied - 1)


def test_unequal_sphere_lengths_multik_matches_oracle() -> None:
    """非对称 k 网格产生不等球长；逐 k ng 正确且收敛量对 oracle 同容差。"""
    data = si_input(kmesh=[2, 1, 2])
    config = prepare_input(data)
    kpoints, _ = make_mp_kmesh(config["cell"], config["kmesh"])
    gbas, _ = generate_gbas_k(config["cell"], config["cutoff_hartree"], kpoints["k_cart"])
    expected_ng = [int(value) for value in gbas["ng"]]
    assert len(expected_ng) == 4
    assert len(set(expected_ng)) > 1

    session = Session()
    try:
        session.setup(
            np.asarray(config["cell"]).ravel(),
            config["cutoff_hartree"],
            kpoints["k_cart"],
        )
        assert [int(session.wave_count(ik)) for ik in range(int(session.nk))] == expected_ng
    finally:
        session.clean()

    reference = run_reference(data, **SCF_KWARGS)
    # oracle 显式全网格（与 reference_scf 同 k 集；S1 翻转后 driver 默认 ir-k 会 4 k → 2 k）。
    oracle = run(data, **SCF_KWARGS, use_symmetry=False)
    assert_matches_oracle(
        reference, oracle, atol_overrides={"forces": THREADING_FORCES_ATOL}
    )
    assert reference["kpoints"]["nk"] == 4
