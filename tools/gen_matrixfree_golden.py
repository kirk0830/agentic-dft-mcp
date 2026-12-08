"""生成 wave-3/16a-6f「hpsi → DavidsonApplier 适配桥」的**独立 numpy 本征基准**。

被测：``include/abk/scf/matrixfree.h::make_hpsi_applier`` 返回的闭包 + 既有 C++ ``davidson``。
基准：在**同一 PW 哈密顿量**上（小 ng）用 Python 参考 ``abk.scf.hamiltonian.hpsi`` 作用于单位矢
装配 ``ng × ng`` 稠密 H，再 ``numpy.linalg.eigh`` 取最低 ``nband`` 个本征对。它独立于 C++
``davidson`` 与适配桥本身（ADR-0023：稠密 H 只作小 ng 测试 golden，PW 生产永不物化）。

势是解析定义的周期势 ``V(r) = v0 + 2·v1·Σ_i cos(2π·x_i/n_i)``（``x_i`` 为网格整数坐标，``n_i`` 网格
尺寸）：它在倒空间只有 ``G = 0`` 与 ``G = ±b_i`` 三个非零分量（FFT 频率序恰好是 ±1 的整数三元组），
故 C++ 测试侧能逐格点求值出**同一个** ``V(r)`` 而无需任何装配数据。KB 的 UPF 派生表
（``beta_radial``/``angular_momenta``/``projector_coupling``/``grid_radius``/``grid_weights``）与
原子位置直接读既有 KB golden（``tests/data/kb/*_p1.txt``，只读，不改）。

用法（abk-py 环境，串行即可；输出内容与进程数无关）::

    micromamba run -n abk-py python tools/gen_matrixfree_golden.py

输出：``tests/data/matrixfree/<case>.txt``（``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _load_numeric_scf():
    """导入 ``abk.scf`` 数值子模块，跳过拉入 scipy 的包 ``__init__``（同 gen_hpsi_golden）。"""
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
from abk.scf.hamiltonian import calc_kb_factorization, hpsi  # noqa: E402

pw = importlib.import_module(f"{_LOAD_SCF}.planewave")

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "matrixfree"
KB_DIR = REPO_ROOT / "tests" / "data" / "kb"
#: KB 表名的 UPF 来源（径向表/dij 是 cell 无关的原子数据，与 KB golden 同源）。
UPF_PATHS = {
    "h_multi_projector": REPO_ROOT / "tests" / "data" / "H.LDA.UPF",
    "si_diamond": REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF",
}

#: 解析周期势：V(r) = v0 + 2·v1·Σ_i cos(2π x_i/n_i)（Hartree）。
POTENTIAL_OFFSET = 0.25
POTENTIAL_AMPLITUDE = 0.05

#: 一般（非 Γ）波矢：与既有 hpsi golden 同一取值，钉 |G+k|²/2 与 KB 的 g_shifted。
WAVEVECTOR = np.array([0.31, -0.47, 0.23])

#: (case 名, cell, cutoff Hartree, KB golden 表名, nband)。
#: H：真实多投影子 l=[0,0,1]（rank 5/原子，双原子 rank 10）；Si：l=[0,1]（rank 4/原子）。
#: tri_sparse：三斜小网格 + 少量棒（C++ 侧 P4 会出现零棒/零行 rank），供集合语义门。
CASES = (
    (
        "h_cubic",
        np.array([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]),
        1.0,
        "h_multi_projector",
        3,
    ),
    (
        "si_diamond",
        None,  # 取 KB golden 的 fcc cell（与 UPF 表同源）
        1.0,
        "si_diamond",
        3,
    ),
    (
        "tri_sparse",
        np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]]),
        1.0,
        "h_multi_projector",
        2,
    ),
)


def _read_kb_tables(name):
    """只读既有 KB golden 的 UPF 派生表与原子位置（语义见 tests/data/kb/README.md）。"""
    words = (KB_DIR / f"{name}_p1.txt").read_text(encoding="utf-8").split()
    cursor = 0

    def take():
        nonlocal cursor
        cursor += 1
        return words[cursor - 1]

    tables = {}
    while cursor < len(words):
        key = take()
        if key in {"version", "case", "reference"}:
            take()
        elif key in {"nrank", "cutoff", "volume"}:
            take()
        elif key == "number_of_proj":
            tables["number_of_projectors"] = int(take())
        elif key == "angular_momenta":
            count = int(take())
            tables["angular_momenta"] = np.array([int(take()) for _ in range(count)], dtype=int)
        elif key == "natom":
            tables["natom"] = int(take())
        elif key == "cell":
            tables["cell"] = np.array([float(take()) for _ in range(9)], dtype=float).reshape(3, 3)
        elif key == "atom_positions":
            count = int(take())
            tables["atom_positions"] = np.array(
                [float(take()) for _ in range(count)], dtype=float
            ).reshape(-1, 3)
        elif key == "nmesh":
            tables["nmesh"] = int(take())
        elif key == "grid_radius":
            count = int(take())
            tables["grid_radius"] = np.array([float(take()) for _ in range(count)], dtype=float)
        elif key == "grid_weights":
            count = int(take())
            tables["grid_weights"] = np.array([float(take()) for _ in range(count)], dtype=float)
        elif key == "beta_radial":
            count = int(take())
            tables["beta_radial"] = np.array([float(take()) for _ in range(count)], dtype=float)
        elif key == "projector_coupling":
            count = int(take())
            for _ in range(count):
                take()
        elif key == "wavevector":
            take()
        elif key == "k_cart":
            take()
            take()
            take()
        elif key in {"g_shifted", "channel_coupling"}:
            count = int(take())
            for _ in range(count):
                take()
        elif key == "projectors":
            count = int(take())
            for _ in range(2 * count):
                take()
        elif key in {"ng", "rank"}:
            take()
        elif key == "dense":
            count = int(take())
            for _ in range(count):
                take()
        else:
            raise RuntimeError(f"KB golden 未知 key {key}")
    radial = tables["beta_radial"].reshape(tables["number_of_projectors"], tables["nmesh"])
    tables["beta_radial"] = radial
    return tables


def _read_upf_tables(upf_path):
    """UPF 的 KB 原子表：r·β(r)、角动量、dij（Hartree）、径向网格与权重。"""
    pseudopotential = read_upf(upf_path)
    betas = [
        {
            "radial": np.asarray(entry["radial"], dtype=float),
            "angular_momentum": int(entry["angular_momentum"]),
        }
        for entry in pseudopotential["nonlocal"]["beta"]
    ]
    return {
        "betas": betas,
        "dij": np.asarray(pseudopotential["nonlocal"]["dij"], dtype=float),
        "radius": np.asarray(pseudopotential["mesh"]["r"], dtype=float),
        "weights": np.asarray(pseudopotential["mesh"]["rab"], dtype=float),
    }


def _analytic_potential_g(grid_shape):
    """解析势的 ``V(G)``（全网格，FFT 频率序展平，Hartree）。"""
    values = np.zeros(int(np.prod(grid_shape)), dtype=np.complex128)
    values[0] = POTENTIAL_OFFSET
    for axis in range(3):
        triple = np.zeros(3, dtype=int)
        triple[axis] = 1
        values[np.ravel_multi_index(tuple(triple), tuple(grid_shape))] = POTENTIAL_AMPLITUDE
        triple[axis] = -1
        values[np.ravel_multi_index(tuple(triple % np.asarray(grid_shape)), tuple(grid_shape))] = (
            POTENTIAL_AMPLITUDE
        )
    return values


def _format(values, complex_values=False):
    flat = np.asarray(values).ravel()
    if complex_values:
        return " ".join(f"{v.real:.17g} {v.imag:.17g}" for v in flat)
    return " ".join(f"{float(v):.17g}" for v in flat)


def run_case(name, cell, cutoff, kb_name, nband):
    tables = _read_kb_tables(kb_name)
    upf = _read_upf_tables(UPF_PATHS[kb_name])
    if cell is None:
        cell = tables["cell"]
    cell = np.asarray(cell, dtype=float)
    atom_positions = tables["atom_positions"]

    pws = pw.enumerate_planewaves(cell, cutoff)
    grid_shape = pws["grid_shape"]
    volume = float(pws["volume"])
    basis = pw.enumerate_planewaves_at_k(
        pws["integer_triples"], pws["g_cart"], cutoff, WAVEVECTOR
    )
    sphere_index = np.asarray(basis["sphere_index"], dtype=np.int64)
    ng = int(sphere_index.size)
    triples = np.asarray(pws["integer_triples"], dtype=np.int64)[sphere_index]
    kinetic = np.asarray(basis["kinetic"], dtype=float)

    projectors, coupling = calc_kb_factorization(
        upf["betas"],
        upf["dij"],
        atom_positions,
        np.asarray(basis["gk_cart"], dtype=float),
        upf["radius"],
        upf["weights"],
    )
    projectors = np.asarray(projectors, dtype=np.complex128)
    coupling = np.asarray(coupling, dtype=float)

    potential_g = _analytic_potential_g(grid_shape)
    identity = np.eye(ng, dtype=np.complex128)
    dense = np.asarray(
        hpsi(identity, basis, potential_g, projectors, coupling, grid_shape, volume)
    ).T
    hermitian_error = float(np.max(np.abs(dense - dense.conj().T)))
    dense = 0.5 * (dense + dense.conj().T)
    evals, eigenvectors = np.linalg.eigh(dense)
    evals = evals[:nband]
    psi = np.ascontiguousarray(eigenvectors[:, :nband].T)

    gaps = np.diff(evals)
    if gaps.size and float(np.min(gaps)) < 1e-6:
        raise RuntimeError(f"{name}: 最低 {nband} 个本征值太近（{evals}），矢量对照会随简并漂移")

    psi_init_index = np.argsort(kinetic, kind="stable")[:nband]

    lines = [
        "version 1",
        f"case {name}",
        "reference numpy_dense_eigh_python_hpsi",
        f"ngrid {grid_shape[0]} {grid_shape[1]} {grid_shape[2]}",
        f"ng_global {ng}",
        f"nband {nband}",
        f"cutoff {cutoff:.17g}",
        f"volume {volume:.17g}",
        "k_cart " + _format(WAVEVECTOR),
        f"potential {POTENTIAL_OFFSET:.17g} {POTENTIAL_AMPLITUDE:.17g}",
        "cell " + _format(cell),
        f"projector_source {kb_name}",
        f"hermitian_error {hermitian_error:.17g}",
        f"sphere_flat {ng} " + " ".join(str(int(v)) for v in sphere_index),
        f"sphere_miller {3 * ng} " + " ".join(str(int(v)) for v in triples.ravel()),
        f"psi_init_index {nband} " + " ".join(str(int(v)) for v in psi_init_index),
        f"evals {nband} " + _format(evals),
        f"psi {psi.size} " + _format(psi, complex_values=True),
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}: ng={ng} rank={projectors.shape[1]} "
          f"evals={evals} herm={hermitian_error:.2e}", flush=True)


def main():
    for name, cell, cutoff, kb_name, nband in CASES:
        run_case(name, cell, cutoff, kb_name, nband)
    return 0


if __name__ == "__main__":
    sys.exit(main())
