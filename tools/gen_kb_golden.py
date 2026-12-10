"""生成 KB 矩阵自由分解内核的 **Python 对照基准**（任务卡 wave-3/09）。

被测实现：``include/adm/scf/kb.h::calc_kb_factorization``
（Kleinman-Bylander 非局域算符的矩阵自由分解 ``H_KB = (1/Ω)·P·C·P†``：投影子 P ``(ng, rank)`` +
耦合 C ``(rank, rank)``，**内核不构造 ng×ng**）。

对照基线是 **Python 串行参考** ``python/adm/scf/hamiltonian_gpu.py::calc_kb_factorization``
（矩阵自由路径的权威实现），即任务卡硬门「C++ == Python ~1e-12」；Python 侧不因本卡改动。

额外的稠密交叉（``dense <条目>``）：``python/adm/scf/kb.py::calc_kb_operator`` 给出稠密
``(ng, ng)`` 的 ``⟨G|V_NL|G'⟩``（**已含 1/Ω**）。测试侧展开 ``(1/Ω)·P·C·P†`` 必须逐点等于它，
这就是「矩阵自由 == 稠密」的同物理证据。稠密条目只在 **ng 很小**的用例上生成（本脚本里
``si_diamond_dense`` 的 cutoff = 1 Ha → ng ≈ 15），否则 ng² 会把基准文件撑爆。

径向数据来自真实 UPF：Si 用例用 ``tests/data/Si.pz-n-nc.UPF``（s + p，l 各异 ⇒ rank 4/原子），
同 l 多投影子用例用 ``tests/data/H.LDA.UPF``（ONCV，``l = [0, 0, 1]``，两个 s + 一个 p ⇒
rank 5/原子）。``adm.io.read_upf`` 产 ``nonlocal.beta[i].radial`` = r·β(r)（文件原样）、
``nonlocal.dij``（Hartree）、``mesh.r`` / ``mesh.rab``。rank 由 Python 的实际列数给出
（``projectors.shape[1]``）——它是「同 l 多投影子每 (l,m,atom,projector) 各一列」的权威计数，
C++ 侧 ``kb_column_rank`` 必须与之相等。

**与 rank 无关**：KB 是 per-k 量（``g_shifted = G + k`` 全球球内），本内核**无通信**，
故文件内容不随 P 变化。三个 P 的基准文件逐位相同——脚本在每个 P 下各跑一遍并用
allgather 断言各 rank 的 P/C 指纹一致，把「无通信」变成可核验的事实。

用法（每个 P 各跑一次；文件名后缀必须与 ``-n`` 一致）::

    for P in 1 2 4; do
      micromamba run -n abk-mpi mpiexec -n $P python tools/gen_kb_golden.py
    done

输出数值 ``%.17g`` 落盘，可精确回读。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf import BOHR_PER_ANGSTROM  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import planewave as pw  # noqa: E402
from adm.scf.hamiltonian_gpu import calc_kb_factorization  # noqa: E402
from adm.scf.kb import calc_kb_operator  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "kb"
#: wave-1 解析出的 Si 赝势（beta/dij 是真实数据：s 与 p 两个投影子，l 各异）。
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
#: ONCV 的 H 赝势：**同 l 多投影子**（l = [0, 0, 1]，两个 s + 一个 p）⇒ rank = 5/原子。
#: 这是 KB 列秩缺陷（rank 漏乘 channel_projectors_l）的暴露用例。
H_UPF_PATH = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"


def cell_si_fcc():
    """真实体系：Si 金刚石（a = 5.43 Å）的 fcc 原胞。"""
    half = 5.43 / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM


def cell_cubic():
    """简单立方 8 Bohr：倒格矢解析（2π/8），便于人工核对 G+k 与相位。"""
    return 8.0 * np.eye(3)


def cell_triclinic():
    """非对称三斜 cell：抓 G·R 相位的转置约定与一般取向（对称 cell 抓不到）。"""
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def positions_si_diamond(cell):
    """金刚石两原子：分数坐标 [0,0,0] 与 [1/4,1/4,1/4] → rank = 2·(1+3) = 8。"""
    return np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell


def positions_single_at_origin(_cell):
    """单原子 R = 0：逐原子相位恒为 1（P 列 = 4π(−i)^l Y_lm β̃，相位路径的对照）。"""
    return np.zeros((1, 3))


def positions_triclinic_asym(cell):
    """三个一般位置（分数坐标非对称、非有理简单比）→ rank = 3·(1+3) = 12。"""
    fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
    return fractional @ cell


def positions_h_dimer(cell):
    """H 二聚体两原子（分数坐标 [0,0,0] 与 [1/4,1/4,1/4]）。

    配真实 H 的 l = [0, 0, 1]（两个 s + 一个 p）→ rank = 2·(2·1 + 1·3) = 10。两原子同时钉住
    「同 l 多投影子 × 逐原子相位」的列走查（单原子会掩盖 rank 漏乘的越界）。
    """
    return np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell


#: 波矢：``k = 0`` 钉住 Γ 球；一般 k 钉住 **g_shifted = G + k（不是 G）**；
#: ``−b1`` 让球内出现 G+k = 0 的行（专测 l ≥ 1 置零分支）。
WAVEVECTOR_ZERO = ("k0", np.zeros(3))
WAVEVECTOR_GENERAL = ("k_general", np.array([0.31, -0.47, 0.23]))
WAVEVECTOR_GENERAL_TRICLINIC = ("k_general", np.array([0.23, 0.41, -0.19]))
WAVEVECTOR_MINUS_FIRST_RECIPROCAL = ("k_minus_b1", np.array([-(2.0 * np.pi / 8.0), 0.0, 0.0]))

#: (名字, cell 构造器, 截断 Hartree, 位置构造器, 波矢集合, 是否存稠密 ng×ng, UPF 路径)。
#: 稠密只在小 ng（``si_diamond_dense``：cutoff 1 Ha → ng ≈ 15）——ng² 是把基准文件撑爆的量。
CASES = (
    (
        "si_diamond",
        cell_si_fcc,
        4.0,
        positions_si_diamond,
        (WAVEVECTOR_ZERO, WAVEVECTOR_GENERAL),
        False,
        UPF_PATH,
    ),
    (
        "si_diamond_dense",
        cell_si_fcc,
        1.0,
        positions_si_diamond,
        (WAVEVECTOR_GENERAL,),
        True,
        UPF_PATH,
    ),
    (
        "single_at_origin",
        cell_cubic,
        2.0,
        positions_single_at_origin,
        (WAVEVECTOR_GENERAL,),
        False,
        UPF_PATH,
    ),
    (
        "triclinic_general",
        cell_triclinic,
        8.0,
        positions_triclinic_asym,
        (WAVEVECTOR_GENERAL_TRICLINIC,),
        False,
        UPF_PATH,
    ),
    (
        "g_shifted_zero",
        cell_cubic,
        2.0,
        positions_single_at_origin,
        (WAVEVECTOR_MINUS_FIRST_RECIPROCAL,),
        False,
        UPF_PATH,
    ),
    # 同 l 多投影子（真实 H 的 l = [0, 0, 1]）：rank = 2·5 = 10，Γ 球 + 一般 k。
    (
        "h_multi_projector",
        cell_cubic,
        4.0,
        positions_h_dimer,
        (WAVEVECTOR_ZERO, WAVEVECTOR_GENERAL),
        False,
        H_UPF_PATH,
    ),
    # 同 l 多投影子的「矩阵自由 == 稠密」交叉：小 ng（cutoff 1 Ha）才存 ng×ng。
    (
        "h_multi_projector_dense",
        cell_cubic,
        1.0,
        positions_h_dimer,
        (WAVEVECTOR_GENERAL,),
        True,
        H_UPF_PATH,
    ),
)


def _format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def _format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def _read_nonlocal(upf_path):
    """UPF 的非局域数据：beta 径向表（r·β）+ l、D_ij（Hartree）、径向网格。"""
    pseudopotential = read_upf(upf_path)
    nonlocal_data = pseudopotential["nonlocal"]
    beta_radial = np.stack(
        [np.asarray(entry["radial"], dtype=np.float64) for entry in nonlocal_data["beta"]], axis=0
    )
    angular_momenta = np.array(
        [int(entry["angular_momentum"]) for entry in nonlocal_data["beta"]], dtype=np.int64
    )
    coupling = np.asarray(nonlocal_data["dij"], dtype=np.float64)
    return (
        beta_radial,
        angular_momenta,
        coupling,
        np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64),
        np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64),
    )


def run_case(name, cell_builder, cutoff, position_builder, wavevectors, store_dense, upf_path, comm):
    beta_radial, angular_momenta, coupling, grid_radius, grid_weights = _read_nonlocal(upf_path)
    cell = np.asarray(cell_builder(), dtype=np.float64)
    atom_positions = np.asarray(position_builder(cell), dtype=np.float64)
    pws = pw.enumerate_planewaves(cell, cutoff)
    volume = float(pws["volume"])
    betas = [
        {"radial": beta_radial[index], "angular_momentum": int(angular_momenta[index])}
        for index in range(angular_momenta.size)
    ]

    entries = []
    for label, wavevector in wavevectors:
        sphere = pw.enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], cutoff, np.asarray(wavevector, dtype=np.float64)
        )
        g_shifted = np.asarray(sphere["gk_cart"], dtype=np.float64)
        projectors, channel_coupling = calc_kb_factorization(
            betas, coupling, atom_positions, g_shifted, grid_radius, grid_weights
        )
        entry = {
            "label": label,
            "k_cart": np.asarray(wavevector, dtype=np.float64),
            "ng": int(g_shifted.shape[0]),
            "rank": int(projectors.shape[1]),
            "g_shifted": g_shifted,
            "projectors": np.asarray(projectors, dtype=np.complex128),
            "channel_coupling": np.asarray(channel_coupling, dtype=np.float64),
            "dense": None,
        }
        if store_dense:
            entry["dense"] = np.asarray(
                calc_kb_operator(
                    betas, coupling, atom_positions, g_shifted, grid_radius, grid_weights, volume
                ),
                dtype=np.complex128,
            )
        entries.append(entry)

    # 无通信的核验：各 rank 独立算出同一份 P/C（指纹必须逐位相等），随后 rank 0 落盘。
    fingerprint = [
        float(np.sum(np.abs(entry["projectors"])) + np.sum(np.abs(entry["channel_coupling"])))
        for entry in entries
    ]
    gathered = comm.gather(fingerprint, root=0)
    comm.Barrier()
    if comm.Get_rank() != 0:
        return 0
    for reference in gathered[1:]:
        if reference != gathered[0]:
            raise RuntimeError(f"{name}: 各 rank 的 P/C 指纹不一致（内核不应通信）：{gathered}")

    lines = [
        "version 1",
        f"case {name}",
        "reference python_calc_kb_factorization",
        f"nrank {comm.Get_size()}",
        f"number_of_proj {angular_momenta.size}",
        f"angular_momenta {angular_momenta.size} "
        + " ".join(str(int(value)) for value in angular_momenta),
        f"natom {atom_positions.shape[0]}",
        f"volume {volume:.17g}",
        f"cutoff {cutoff:.17g}",
        "cell " + _format_double(cell),
        f"atom_positions {atom_positions.size} " + _format_double(atom_positions),
        f"nmesh {grid_radius.size}",
        f"grid_radius {grid_radius.size} " + _format_double(grid_radius),
        f"grid_weights {grid_weights.size} " + _format_double(grid_weights),
        f"beta_radial {beta_radial.size} " + _format_double(beta_radial),
        f"projector_coupling {coupling.size} " + _format_double(coupling),
    ]
    for entry in entries:
        lines.append(f"wavevector {entry['label']}")
        lines.append("k_cart " + _format_double(entry["k_cart"]))
        lines.append(f"ng {entry['ng']}")
        lines.append(f"rank {entry['rank']}")
        lines.append(f"g_shifted {entry['g_shifted'].size} " + _format_double(entry["g_shifted"]))
        lines.append(
            f"projectors {entry['projectors'].size} " + _format_complex(entry["projectors"])
        )
        lines.append(
            f"channel_coupling {entry['channel_coupling'].size} "
            + _format_double(entry["channel_coupling"])
        )
        if entry["dense"] is None:
            lines.append("dense 0")
        else:
            lines.append(f"dense {entry['dense'].size} " + _format_complex(entry["dense"]))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}_p{comm.Get_size()}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    return 0


def main():
    comm = MPI.COMM_WORLD
    for name, cell_builder, cutoff, position_builder, wavevectors, store_dense, upf_path in CASES:
        run_case(
            name,
            cell_builder,
            cutoff,
            position_builder,
            wavevectors,
            store_dense,
            upf_path,
            comm,
        )
        comm.Barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
