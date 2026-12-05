"""生成 C++ 矩阵自由 ``hpsi`` 内核的 **Python 对照基准**（任务卡 wave-3/10）。

被测实现：``include/abk/pw/hpsi.h``（``hpsi`` / ``hpsi_kinetic`` / ``hpsi_potential`` / ``hpsi_kb``，
三项算符和，禁 ng×ng）。对照基线是 **Python 参考** ``python/abk/scf/hamiltonian.py``
（wave-4/01 已验收、生产矩阵自由路径的权威实现），即任务卡硬门「C++ hpsi == Python hpsi ~1e-12」，
且**分项**分别对 ``hpsi_kinetic`` / ``hpsi_potential`` / ``hpsi_kb``。

势的表示（C++ 接口裁决见 ``include/abk/pw/hpsi.h`` 的注释）：C++ 收**实空间** ``V(r)``
（k 无关、周期；G→R 属势装配），Python 参考收 ``V(G)`` 全网格。故本脚本对同一份 ``V(G)``
两路产出：``potential_grid = fft_g_to_grid(V_g, grid_shape)``（= Σ_G V(G)e^{iG·r}，与 02 FFT 的
逆变换同口径）喂 C++，``V_g`` 喂 Python——两边乘的是**同一个** ``V(r)``（同一个 numpy 函数），
故对照只差 C++ 3-pass FFT 与 pocketfft 的舍入。

势的物理来源（生产装配 ``run_scf/_potential._assemble_potential`` 的三项）：
``vloc`` = UPF PP_LOCAL（``calc_vloc``）、``vh`` = 4πρ/|G|²（初始原子赝密度 ``calc_rho_from_atomic``）、
``vxc`` = LDA-PZ 实空间 v_xc 的倒空间像。三份**分开**给（ML 注入粒度），另给合并的总势。

索引序与分布（同 ``gen_rho_golden.py``）：Python 串行 reshape(nx,ny,nz) C 序 z 最快，C++ slab
``[iz][iy][ix]`` x 最快，实空间量按存储序换序后按 rank 的 z 区间切 slab；倒空间量按
``decompose_sticks`` 的本地系数序（本地棒升序 × iz）切片，测试侧只按 ``g_index_fft`` 读。

用法（每个 rank 数各跑一次；文件名后缀必须与 ``-n`` 一致）::

    for P in 1 2 4; do
      micromamba run -n abk-mpi mpiexec -n $P python tools/gen_hpsi_golden.py
    done

输出：``tests/data/hpsi/<case>_p<P>.txt``（``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _load_numeric_scf():
    """导入 ``abk.scf`` 的**数值子模块**，跳过该包的 ``__init__``。

    为什么：``abk/scf/__init__.py`` 把 SCF 驱动（run_scf / stress / occupation）一并导入，
    而 ``occupation.py`` 用 ``scipy.optimize.brentq``（wave-4/04 引入），本脚本却必须在带
    mpi4py 的解释器里跑（golden 要按 MPI 分布切系数）——该 env 没有 scipy，装包属共享环境
    变更（禁）。本脚本只用 numpy 数值子模块（hamiltonian / potential / kb / planewave /
    density），故登记一个只带 ``__path__`` 的轻量 ``abk.scf`` 包对象即可让 ``abk.scf.*``
    正常解析；**不伪造任何数值**（scipy 只被 scf 驱动器用到，这里一概不碰）。
    """
    import abk

    package_name = "abk.scf"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(Path(abk.__file__).resolve().parent / "scf")]
        package.__package__ = package_name
        sys.modules[package_name] = package
        setattr(abk, "scf", package)
    return package_name


_LOAD_SCF = _load_numeric_scf()

from abk.io import read_upf  # noqa: E402
from abk.scf.density import calc_rho_from_atomic  # noqa: E402
from abk.scf.hamiltonian import (  # noqa: E402
    calc_kb_factorization,
    hpsi,
    hpsi_kb,
    hpsi_kinetic,
    hpsi_potential,
)
from abk.scf.input import BOHR_PER_ANGSTROM  # noqa: E402
from abk.scf.kb import calc_kb_operator  # noqa: E402
from abk.scf.planewave import fft_g_to_grid, fft_grid_to_g  # noqa: E402
from abk.scf.potential import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)

pw = importlib.import_module(f"{_LOAD_SCF}.planewave")
pwm = importlib.import_module(f"{_LOAD_SCF}.planewave_mpi")

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "hpsi"
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
#: 波函数系数种子（与 rank 无关；各 rank 只取自己那几列 ⇒ 合起来是同一物理波函数）。
SEED = 20251206


def cell_si_fcc():
    """真实体系：Si 金刚石（a = 5.43 Å）的 fcc 原胞。"""
    half = 5.43 / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM


def cell_si_cubic():
    """同一体系的立方惯用胞（三轴等长）：抓 z 切段均匀时的索引序。"""
    return 5.43 * np.eye(3) * BOHR_PER_ANGSTROM


def cell_triclinic():
    """非对称三斜 cell：三轴长度全不同（抓 x 最快 / z 最快混淆与一般取向）。"""
    return np.array([[4.4, 0.0, 0.0], [0.7, 5.3, 0.0], [0.3, 0.5, 6.7]])


def positions_si_diamond(cell):
    """金刚石两原子：[0,0,0] 与 [1/4,1/4,1/4] → KB rank = 2·(1+3) = 8。"""
    return np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell


def positions_single(cell):
    """单原子（R = 0）：KB 逐原子相位恒 1，rank = 4。"""
    return np.array([[0.1, 0.2, 0.3]]) @ cell


#: 波矢：``k = 0`` 钉住 Γ 球（波函数球 = 势球的 k 无关特例）；一般 k 钉住 |G+k|²/2 与
#: 「势项无 k 相位」；三斜一般 k 抓取向。
WAVEVECTOR_ZERO = np.zeros(3)
WAVEVECTOR_GENERAL = np.array([0.31, -0.47, 0.23])
WAVEVECTOR_TRICLINIC = np.array([0.23, 0.41, -0.19])

#: (名字, cell 构造器, 截断 Hartree, 位置构造器, 波矢, nband, 是否存稠密交叉)。
#: 稠密交叉只在小 ng 用例上做（ng² 是把基准文件撑爆的量；生产禁 ng×ng 不受影响）。
CASES = (
    ("si_gamma", cell_si_fcc, 1.5, positions_si_diamond, WAVEVECTOR_ZERO, 3, False),
    ("si_k", cell_si_fcc, 1.5, positions_si_diamond, WAVEVECTOR_GENERAL, 3, False),
    ("si_cubic_k", cell_si_cubic, 1.5, positions_single, WAVEVECTOR_GENERAL, 2, False),
    ("triclinic_k", cell_triclinic, 1.5, positions_single, WAVEVECTOR_TRICLINIC, 2, False),
    ("dense_small", cell_si_cubic, 0.8, positions_si_diamond, WAVEVECTOR_GENERAL, 2, True),
)


def _format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def _format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def _format_int(values):
    return " ".join(str(int(value)) for value in np.asarray(values).ravel())


def _read_pseudopotential():
    pseudopotential = read_upf(UPF_PATH)
    nonlocal_data = pseudopotential["nonlocal"]
    betas = [
        {"radial": np.asarray(entry["radial"], dtype=np.float64),
         "angular_momentum": int(entry["angular_momentum"])}
        for entry in nonlocal_data["beta"]
    ]
    mesh = pseudopotential["mesh"]
    return {
        "betas": betas,
        "dij": np.asarray(nonlocal_data["dij"], dtype=np.float64),
        "radius": np.asarray(mesh["r"], dtype=np.float64),
        "weights": np.asarray(mesh["rab"], dtype=np.float64),
        "local": np.asarray(pseudopotential["local"], dtype=np.float64),
        "rhoatom": np.asarray(pseudopotential["rhoatom"], dtype=np.float64),
        "z_valence": float(pseudopotential["header"]["z_valence"]),
    }


def _sticks_layout(pws):
    """球内棒升序的 (stick_len, stick_columns)；与 C++ 侧 T005 输入同一读法。"""
    nx, ny, nz = pws["grid_shape"]
    istick = (np.asarray(pws["sphere_index"], dtype=np.int64) // nz) % (nx * ny)
    counts = np.bincount(istick, minlength=nx * ny)
    active = np.flatnonzero(counts > 0)
    columns = np.stack([active // ny, active % ny], axis=1)
    return counts[active].astype(np.int64), columns.astype(np.int64)


def _local_tables(pws, sticks):
    """本 rank 的 T003 索引表（本地系数序 = 本地棒升序 × iz，与 Python 参考同一索引空间）。"""
    idx = np.asarray(sticks["ig2npt"], dtype=np.int64)
    nx, ny, nz = pws["grid_shape"]
    ix, iy, iz = np.unravel_index(idx, pws["grid_shape"])
    sphere = np.asarray(pws["sphere_index"], dtype=np.int64)
    return {
        "g_index_fft": np.asarray(sticks["ig2isz"], dtype=np.int64),
        "g_index_grid": np.asarray((iz * ny + iy) * nx + ix, dtype=np.int64),
        "g_index_glb": np.searchsorted(sphere, idx).astype(np.int64),
        "g_miller_index": np.stack([ix, iy, iz], axis=1).astype(np.int64).ravel(),
    }


def _to_slab_order(serial_values, ngrid):
    """串行 C 序 ``(nx,ny,nz)`` 展平 → slab 序 ``[iz][iy][ix]``（x 最快）。"""
    values = np.reshape(np.asarray(serial_values), tuple(ngrid))
    return np.ascontiguousarray(values.transpose(2, 1, 0)).ravel()


def _potentials(pws, pseudopotential, atom_positions):
    """生产口径的三份 V(G)（各 npt）+ 合并总势，全网格。

    ``vloc`` 走 UPF 局域赝势的 erf 尾解析扣除；``vh`` 来自初始原子赝密度的 4πρ/|G|²（G=0 中性化）；
    ``vxc`` 是 LDA-PZ 实空间 v_xc 的倒空间像。三份分开即 ML 注入粒度（ADR-0023 决策 5）。
    """
    volume = float(pws["volume"])
    structure_factor = calc_structure_factor(pws["g_cart"], atom_positions)
    vloc_g = np.asarray(
        calc_vloc(
            pws["g_cart"],
            structure_factor,
            pseudopotential["radius"],
            pseudopotential["weights"],
            pseudopotential["local"],
            volume,
            pseudopotential["z_valence"],
        ),
        dtype=np.complex128,
    )
    rho_g = calc_rho_from_atomic(
        np.linalg.norm(pws["g_cart"], axis=1),
        structure_factor,
        pseudopotential["radius"],
        pseudopotential["weights"],
        pseudopotential["rhoatom"],
        volume,
    )
    vh_g = np.asarray(calc_vhartree(rho_g, pws["g2"]), dtype=np.complex128)
    rho_grid = np.real(fft_g_to_grid(rho_g, pws["grid_shape"]))
    _, vxc_grid = calc_exc_vxc_lda_pz(rho_grid)
    vxc_g = np.asarray(fft_grid_to_g(vxc_grid, pws["grid_shape"]), dtype=np.complex128)
    return vloc_g, vh_g, vxc_g


def run_case(name, cell_builder, cutoff, position_builder, wavevector, nband, store_dense, comm,
             pseudopotential):
    cell = np.asarray(cell_builder(), dtype=np.float64)
    atom_positions = np.asarray(position_builder(cell), dtype=np.float64)
    pws = pw.enumerate_planewaves(cell, cutoff)
    ngrid = pws["grid_shape"]
    npt = int(pws["npt"])
    volume = float(pws["volume"])
    basis = pw.enumerate_planewaves_at_k(
        pws["integer_triples"], pws["g_cart"], cutoff, np.asarray(wavevector, dtype=np.float64)
    )
    sphere = np.asarray(basis["sphere_index"], dtype=np.int64)
    ng_glb = int(sphere.size)
    slab = pwm.decompose_slab(ngrid, comm)
    pws_k = dict(pws, sphere_index=sphere, ng=ng_glb)
    sticks = pwm.decompose_sticks(pws_k, comm)

    # 势：三份 + 合并（同一个 V(G) 两路产出：V_g 喂 Python，V(r) 喂 C++）
    vloc_g, vh_g, vxc_g = _potentials(pws, pseudopotential, atom_positions)
    total_g = vloc_g + vh_g + vxc_g
    potential_grid = _to_slab_order(fft_g_to_grid(total_g, ngrid), ngrid)
    potential_terms = [
        _to_slab_order(fft_g_to_grid(term_g, ngrid), ngrid) for term_g in (vloc_g, vh_g, vxc_g)
    ]

    # 全局球内系数（种子与 rank 无关）与 KB 分解（per-k 全球量）
    rng = np.random.default_rng(SEED)
    wavefunction = rng.normal(size=(nband, ng_glb)) + 1j * rng.normal(size=(nband, ng_glb))
    projectors, channel_coupling = calc_kb_factorization(
        pseudopotential["betas"],
        pseudopotential["dij"],
        atom_positions,
        np.asarray(basis["gk_cart"], dtype=np.float64),
        pseudopotential["radius"],
        pseudopotential["weights"],
    )
    projectors = np.asarray(projectors, dtype=np.complex128)
    channel_coupling = np.asarray(channel_coupling, dtype=np.float64)
    kb_rank = int(projectors.shape[1])

    # Python 参考：总 / 分项（全网格 V(G)；系数是球内 (nband, ng) 行主序）
    reference = {
        "hpsi": hpsi(wavefunction, basis, total_g, projectors, channel_coupling, ngrid, volume),
        "kinetic": hpsi_kinetic(wavefunction, basis["kinetic"]),
        "potential": hpsi_potential(wavefunction, total_g, sphere, ngrid),
        "kb": hpsi_kb(wavefunction, projectors, channel_coupling, volume),
    }
    dense = None
    if store_dense:
        dense = np.asarray(
            calc_kb_operator(
                pseudopotential["betas"],
                pseudopotential["dij"],
                atom_positions,
                np.asarray(basis["gk_cart"], dtype=np.float64),
                pseudopotential["radius"],
                pseudopotential["weights"],
                volume,
            ),
            dtype=np.complex128,
        )
        dense = dense + np.diag(np.asarray(basis["kinetic"], dtype=np.float64))
        sphere_triples = np.asarray(basis["sphere_triples"], dtype=np.int64)
        difference = (
            sphere_triples[:, None, :] - sphere_triples[None, :, :]
        ) % np.asarray(ngrid, dtype=np.int64)
        flat = np.ravel_multi_index(
            tuple(difference[..., axis] for axis in range(3)), tuple(ngrid)
        )
        dense = dense + np.asarray(total_g)[flat].reshape(ng_glb, ng_glb)
        dense_error = float(np.max(np.abs(dense @ wavefunction.T - reference["hpsi"].T)))

    tables = _local_tables(pws_k, sticks)
    selection = tables["g_index_glb"]
    npt_plane = slab["npt_plane"]
    local_plane = slice(
        slab["zstart_loc"] * npt_plane,
        (slab["zstart_loc"] + slab["nplane_loc"]) * npt_plane,
    )
    item = {
        "npt_loc": int(slab["npt_loc"]),
        "ng": int(sticks["ng"]),
        "g_index_fft": np.asarray(tables["g_index_fft"], dtype=np.int64),
        "g_index_glb": np.asarray(selection, dtype=np.int64),
        "g_shifted": np.ascontiguousarray(np.asarray(basis["gk_cart"])[selection]),
        "coefficients": np.ascontiguousarray(wavefunction[:, selection]),
        "potential_grid": np.ascontiguousarray(potential_grid[local_plane]),
        "potential_terms": [np.ascontiguousarray(term[local_plane]) for term in potential_terms],
        "projectors": np.ascontiguousarray(projectors[selection]),
        "channel_coupling": channel_coupling,
        "kb_rank": kb_rank,
    }
    for key, values in reference.items():
        item[f"out_{key}"] = np.ascontiguousarray(np.asarray(values)[:, selection])
    payload = {"owner": np.asarray(sticks["owner"], dtype=np.int64),
               "ranks": comm.gather(item, root=0)}
    comm.Barrier()
    if comm.Get_rank() != 0:
        return 0

    stick_len, stick_columns = _sticks_layout(pws_k)
    active = np.flatnonzero(payload["owner"] >= 0)
    lines = [
        "version 1",
        f"case {name}",
        "reference python_hpsi",
        "ngrid {} {} {}".format(*ngrid),
        f"nrank {slab['nrank']}",
        f"ns_total {stick_len.size}",
        "stick_len " + _format_int(stick_len),
        "stick_columns " + _format_int(stick_columns),
        "owner " + _format_int(payload["owner"][active]),
        "nplane " + _format_int(slab["nplane"]),
        f"volume {volume:.17g}",
        f"nband {nband}",
        f"ng_global {ng_glb}",
        f"k_cart {_format_double(wavevector)}",
        f"dense {0 if dense is None else dense.size}",
    ]
    if dense is not None:
        lines.append(f"dense_matrix {dense.size} " + _format_complex(dense))
        lines.append(f"wavefunction {wavefunction.size} " + _format_complex(wavefunction))
        print(f"{name}: 稠密 H@ψ 与 Python hpsi 的最大差 {dense_error:.3e}", flush=True)
    for rank, entry in enumerate(payload["ranks"]):
        lines.append(f"rank {rank}")
        lines.append(f"npt_loc {entry['npt_loc']}")
        lines.append(f"ng {entry['ng']}")
        lines.append(f"kb_rank {entry['kb_rank']}")
        lines.append(f"g_index_fft {entry['g_index_fft'].size} " + _format_int(entry["g_index_fft"]))
        lines.append(
            f"g_index_glb {entry['g_index_glb'].size} " + _format_int(entry["g_index_glb"])
        )
        lines.append(f"g_shifted {entry['g_shifted'].size} " + _format_double(entry["g_shifted"]))
        lines.append(
            f"coefficients {entry['coefficients'].size} " + _format_complex(entry["coefficients"])
        )
        lines.append(
            f"potential_grid {entry['potential_grid'].size} "
            + _format_complex(entry["potential_grid"])
        )
        for label, term in zip(("vloc", "vh", "vxc"), entry["potential_terms"]):
            lines.append(f"potential_{label} {term.size} " + _format_complex(term))
        lines.append(
            f"projectors {entry['projectors'].size} " + _format_complex(entry["projectors"])
        )
        lines.append(
            f"channel_coupling {entry['channel_coupling'].size} "
            + _format_double(entry["channel_coupling"])
        )
        for key in ("kinetic", "potential", "kb", "hpsi"):
            values = entry[f"out_{key}"]
            lines.append(f"out_{key} {values.size} " + _format_complex(values))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}_p{comm.Get_size()}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    return 0


def main():
    comm = MPI.COMM_WORLD
    pseudopotential = _read_pseudopotential()
    for name, cell_builder, cutoff, position_builder, wavevector, nband, store_dense in CASES:
        run_case(
            name,
            cell_builder,
            cutoff,
            position_builder,
            wavevector,
            nband,
            store_dense,
            comm,
            pseudopotential,
        )
        comm.Barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
