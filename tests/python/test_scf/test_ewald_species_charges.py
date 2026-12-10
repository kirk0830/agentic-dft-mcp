"""Ewald 逐原子电荷 ``Z[species_index]`` + 电子数 ``ΣZ``（任务卡 backlog/MS-05，ADR-0033 决策8）。

被测（只改调用方，数值 kernel 一字不改）：

- ``run_scf._setup._setup_ewald``：从 PP 袋读逐物种价电子数 ``z_per_species``，按边界派生的
  ``species_index`` 取逐原子电荷 ``atom_charges = z_per_species[species_index]``，再喂
  :func:`adm.scf.ewald.calc_ewald_energy`。``nspecies == 1`` 时逐位等于原 ``np.full(natom, z)``
  （退化由构造，决策3）。
- driver：``number_of_electrons = float(atom_charges.sum())``（Σ_a Z_κ(a)）；带数函数
  ``_check_occupied_bands`` / ``_calc_number_of_bands`` **不改**，消费 ``N_e = ΣZ`` 自然随之。

Ewald kernel（``calc_ewald_energy`` / ``_calc_reciprocal_sum`` / ``_calc_real_sum`` /
``_select_alpha``）签名与算法本卡零改：charges 本就逐原子（``S_Z`` = Σ_a Z_a e^{iG·τ_a}、
``np.outer(charges, charges)`` 逐对、``Σ charges²`` 自能），本卡只让调用方给逐原子电荷。

全链路 ``nspecies == 1`` 逐位硬门（``run_scf`` vs ``git show HEAD`` 版）在
:mod:`test_pp_species_bag`；本文件覆盖 helper 级多物种电荷/电子数/Ewald 能锚点与单物种逐位退化。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_ewald_species_charges.py
"""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import calc_ewald_energy, prepare_input  # noqa: E402
from adm.scf.run_scf._setup import (  # noqa: E402
    _calc_number_of_bands,
    _check_occupied_bands,
    _setup_ewald,
)

from .conftest import H_PP_PATH, PP_PATH, h_input, si_input  # noqa: E402
from .test_input_contract import hsi_input  # noqa: E402  (MS-01 的 H+Si 输入 helper)


def _bag(data):
    """归一化输入 + PP 袋（``read_upf`` 原样，袋序 == ``species_symbols`` 序）。"""
    config = prepare_input(data)
    species = [read_upf(path) for path in config["pp_paths"]]
    return config, species


def _setup_ewald_from(data):
    """跑被测 helper（喂袋 + ``species_index``），返回 ``(config, species, energy, charges)``。"""
    config, species = _bag(data)
    energy, charges = _setup_ewald(
        config,
        config["atom_positions"],
        species,
        config["species_index"],
        calc_ewald_energy,
    )
    return config, species, energy, charges


def _hsi_data():
    """H+Si 异核（ADR-0033 决策9 锚点）：H 在原点、Si 在 1/4 处。"""
    return hsi_input(pp_path=[str(H_PP_PATH), str(PP_PATH)])


def _si_h_si_data():
    """混合胞 ``[Si, H, Si]``：``species_symbols`` = ``["Si", "H"]``、``species_index`` = ``[0, 1, 0]``。"""
    return si_input(
        atoms={
            "symbols": ["Si", "H", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]],
            "fractional": True,
        },
        pp_path={"H": str(H_PP_PATH), "Si": str(PP_PATH)},
    )


# ------------------------------------------------- ② helper 级多物种逐原子电荷（Z[species_index]）


def test_h_plus_si_atom_charges_follow_species_index():
    """``[H, Si]`` 袋 + ``species_index=[0,1]`` ⇒ ``atom_charges == [1.0, 4.0]``（逐位）。"""
    config, species, _, charges = _setup_ewald_from(_hsi_data())
    assert len(species) == 2
    assert config["species_symbols"] == ["H", "Si"]
    assert np.array_equal(config["species_index"], np.array([0, 1], dtype=np.int64))
    assert charges.shape == (2,)
    assert charges.dtype == np.float64
    assert np.array_equal(charges, np.array([1.0, 4.0]))


def test_mixed_cell_atom_charges_are_per_atom_not_per_species():
    """``[Si, H, Si]`` 混合胞 ⇒ ``[4, 1, 4]``（逐原子查表，不是逐物种广播或平均）。"""
    config, _, _, charges = _setup_ewald_from(_si_h_si_data())
    assert config["species_symbols"] == ["Si", "H"]
    assert np.array_equal(config["species_index"], np.array([0, 1, 0], dtype=np.int64))
    assert np.array_equal(charges, np.array([4.0, 1.0, 4.0]))


# ------------------------------------------------------------ ③ 电子数 ΣZ + 电荷中性


def test_electron_count_is_sum_of_atom_charges():
    """``N_e = Σ_a Z_κ(a)``：H+Si ``5.0``、``[Si,H,Si]`` ``9.0``；``Σ atom_charges == N_e``（中性）。"""
    _, _, _, hsi_charges = _setup_ewald_from(_hsi_data())
    _, _, _, mixed_charges = _setup_ewald_from(_si_h_si_data())
    assert float(hsi_charges.sum()) == 5.0
    assert float(mixed_charges.sum()) == 9.0
    # 电荷中性：电子数就是离子总电荷（同一 ΣZ 口径，驱动层直接用 atom_charges.sum()）。
    assert float(mixed_charges.sum()) == float(np.sum(np.array([4.0, 1.0, 4.0])))


def test_nspecies1_electron_count_is_bitwise_z_times_natom():
    """``nspecies == 1``：``ΣZ == z·natom`` 逐位（Si 4·2 = 8、H 1·1 = 1）。"""
    for data, expected in ((si_input(), 8.0), (h_input(), 1.0)):
        config, species, _, charges = _setup_ewald_from(data)
        assert float(charges.sum()) == expected
        assert expected == float(species[0]["header"]["z_valence"]) * len(config["symbols"])


# ------------------------------------------------- ④ Ewald 能 == 显式逐原子 charges kernel


def test_ewald_energy_matches_explicit_kernel_call():
    """多物种 Ewald 能 == 显式 ``calc_ewald_energy(cell, positions, [1,4], 4×cutoff)``（kernel 零改）。

    同一 kernel、同一 ``(cell, positions, charges, cutoff)`` 调用 ⇒ 逐位相同（求和序未变）。
    """
    config, _, energy, _ = _setup_ewald_from(_hsi_data())
    explicit = calc_ewald_energy(
        config["cell"],
        config["atom_positions"],
        np.array([1.0, 4.0]),
        4.0 * config["cutoff_hartree"],
    )
    assert energy == explicit


def test_mixed_cell_ewald_energy_matches_explicit_kernel_call():
    config, _, energy, _ = _setup_ewald_from(_si_h_si_data())
    explicit = calc_ewald_energy(
        config["cell"],
        config["atom_positions"],
        np.array([4.0, 1.0, 4.0]),
        4.0 * config["cutoff_hartree"],
    )
    assert energy == explicit


# --------------------------------------------------------------- ④ 抗变异（np.full 残留 / 漏 Z）


def _explicit_energy(config, charges):
    return calc_ewald_energy(
        config["cell"],
        config["atom_positions"],
        charges,
        4.0 * config["cutoff_hartree"],
    )


def test_ewald_energy_rejects_np_full_or_average_charge_mutation():
    """变异防线：``np.full(natom, z)`` 残留 / 平均电荷 / 漏物种 Z 都会给出显著不同的 Ewald 能。"""
    config, _, energy, charges = _setup_ewald_from(_hsi_data())
    natom = len(charges)
    mutations = {
        "np_full_z_Si": np.full(natom, 4.0),
        "np_full_z_H": np.full(natom, 1.0),
        "average": np.full(natom, float(charges.mean())),
    }
    for label, mutated in mutations.items():
        mutated_energy = _explicit_energy(config, mutated)
        assert abs(mutated_energy - energy) > 1e-6, label


def test_ewald_energy_depends_on_species_identity_in_mixed_cell():
    """``[Si,H,Si]``：把 H 的 Z 漏成 0（漏物种）或换成 Si 的 4 都改变 Ewald 能。"""
    config, _, energy, charges = _setup_ewald_from(_si_h_si_data())
    dropped = charges.copy()
    dropped[1] = 0.0
    promoted = charges.copy()
    promoted[1] = 4.0
    assert abs(_explicit_energy(config, dropped) - energy) > 1e-6
    assert abs(_explicit_energy(config, promoted) - energy) > 1e-6


# ------------------------------------------------- ⑤ nspecies == 1 helper 逐位退化（pre-MS-05 序列）


@pytest.mark.parametrize("data", [si_input(), h_input()], ids=["si", "h"])
def test_nspecies1_helper_is_bitwise_identical_to_broadcast_charges(data):
    """单物种：``atom_charges == np.full(natom, z)``（array_equal）+ Ewald 能逐位等于原调用。"""
    config, species, energy, charges = _setup_ewald_from(data)
    z_valence = float(species[0]["header"]["z_valence"])
    broadcast = np.full(len(config["symbols"]), z_valence)
    assert np.array_equal(charges, broadcast)
    reference = calc_ewald_energy(
        config["cell"], config["atom_positions"], broadcast, 4.0 * config["cutoff_hartree"]
    )
    assert energy == reference


# --------------------------------------------- ⑥ 带数自然随之（消费 N_e = ΣZ，不改带数函数）


def test_band_counts_follow_multi_species_electron_count():
    """``N_e = ΣZ`` 后占据带/请求带数自然随之（``_check_occupied_bands`` / ``_calc_number_of_bands`` 零改）。"""
    k_bases = [{"ng": 64}]
    kpoints = {"k_cart": np.zeros((1, 3))}
    # H+Si: N_e = 5（开壳层，nspin=2 每通道 ceil(5/2) = 3 个占据带）。
    assert _check_occupied_bands(5.0, k_bases, kpoints, 2, 0.01) == 3
    assert _calc_number_of_bands(5.0, 0.0, nspin=2) == 3
    # [Si,H,Si]: N_e = 9 ⇒ 每通道 ceil(9/2) = 5。
    assert _check_occupied_bands(9.0, k_bases, kpoints, 2, 0.01) == 5
    assert _calc_number_of_bands(9.0, 0.0, nspin=2) == 5
    # nspecies == 1 的 Si（N_e = 8）：闭壳层 4 带（逐位恢复旧行为）。
    assert _check_occupied_bands(8.0, k_bases, kpoints) == 4
    assert _calc_number_of_bands(8.0, 0.0) == 4


# --------------------------------------------------------------- ⑦ 新/改函数 typing（RULES §4）


def test_setup_ewald_has_full_typing_annotations():
    """``_setup_ewald`` 形参 + 返回都有 type 注释（本卡改动的函数，RULES §4 强制）。"""
    signature = inspect.signature(_setup_ewald)
    assert signature.return_annotation is not inspect.Signature.empty
    for name, parameter in signature.parameters.items():
        assert parameter.annotation is not inspect.Parameter.empty, name
