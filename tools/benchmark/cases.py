"""benchmark 负载定义（16a-7-T6）。

复用 profiling 五案（A_Γ / B_222 / C_333 / D_sup222）+ SiC 多物种 + 轻量多步复用案。
输入一律是 ``adm.scf.run_scf`` 的裸输入 dict（Å），参考环经 ``prepare_input`` 归一化。
数值取自 ``docs/tasks/wave-3/16a-7-t6-benchmark.md``（profiling case 定义），赝势用 tests/data。
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "tests" / "data"
SI_PP = str(DATA_DIR / "Si.pz-n-nc.UPF")
C_PP = str(DATA_DIR / "C.LDA.UPF")

#: Si 金刚石实验晶格常数（Å）。
SI_LATTICE = 5.43
#: Si 参考流程截断（Hartree，profiling 五案同一值）。
SI_CUTOFF = 8.0
#: SiC zincblende 截断（Hartree，T5b 验收口径）。
SIC_LATTICE = 4.36
SIC_CUTOFF = 20.0

_SCF_KWARGS = {"max_iter": 200, "tol_drho": 1e-8, "tol_energy": 1e-8}
_SIC_SCF_KWARGS = {"max_iter": 300, "tol_drho": 1e-10, "tol_energy": 1e-10}


def diamond_cell(length_angstrom: float) -> list[list[float]]:
    """金刚石 fcc 原胞（行是晶格矢量，Å）。"""
    half = 0.5 * length_angstrom
    return [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]


def si_input(
    *, kmesh: tuple[int, int, int] = (1, 1, 1), cutoff: float = SI_CUTOFF
) -> dict:
    """Si 金刚石原胞（2 原子）输入 dict。"""
    return {
        "cell": diamond_cell(SI_LATTICE),
        "atoms": {
            "symbols": ["Si", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": list(kmesh),
        "cutoff": cutoff,
        "xc": "lda_pz",
        "pp_path": SI_PP,
    }


def si_supercell(scale: int = 2, *, cutoff: float = SI_CUTOFF) -> dict:
    """Si 金刚石 ``scale³`` 超胞（scale=2 → 16 原子，Γ-only）。"""
    half = 0.5 * SI_LATTICE * scale
    basis = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
    positions: list[list[float]] = []
    symbols: list[str] = []
    for i in range(scale):
        for j in range(scale):
            for k in range(scale):
                for point in basis:
                    positions.append(
                        [(point[0] + i) / scale, (point[1] + j) / scale, (point[2] + k) / scale]
                    )
                    symbols.append("Si")
    return {
        "cell": [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        "atoms": {"symbols": symbols, "positions": positions, "fractional": True},
        "kmesh": [1, 1, 1],
        "cutoff": cutoff,
        "xc": "lda_pz",
        "pp_path": SI_PP,
    }


def sic_input() -> dict:
    """zincblende SiC（Si + C 两赝势，异核多物种，Γ-only）。"""
    return {
        "cell": diamond_cell(SIC_LATTICE),
        "atoms": {
            "symbols": ["Si", "C"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": SIC_CUTOFF,
        "xc": "lda_pz",
        "pp_path": [SI_PP, C_PP],
    }


#: 负载表：name → {data, scf_kwargs, reuse?, note}。
CASES: dict[str, dict] = {
    "A_Gamma": {
        "data": si_input(kmesh=(1, 1, 1)),
        "scf_kwargs": dict(_SCF_KWARGS),
        "note": "Si 原胞 Γ-only（小案，setup 占比高）",
        "reuse": True,
    },
    "B_222": {
        "data": si_input(kmesh=(2, 2, 2)),
        "scf_kwargs": dict(_SCF_KWARGS),
        "note": "Si 原胞 2x2x2 MP（8 k）",
    },
    "C_333": {
        "data": si_input(kmesh=(3, 3, 3)),
        "scf_kwargs": dict(_SCF_KWARGS),
        "note": "Si 原胞 3x3x3 MP（27 k，逐 k 固定开销案）",
    },
    "D_sup222": {
        "data": si_supercell(scale=2),
        "scf_kwargs": dict(_SCF_KWARGS),
        "note": "Si 2x2x2 超胞（16 原子，npt 68921，FFT 主导）",
    },
    "SiC": {
        "data": sic_input(),
        "scf_kwargs": dict(_SIC_SCF_KWARGS),
        "note": "SiC 多物种（10 Ha/20 Ha 截断，收敛门 1e-10）",
    },
}

#: 默认矩阵跑的负载序（小→大，失败早暴露便宜案）。
DEFAULT_CASE_ORDER = ("A_Gamma", "B_222", "C_333", "SiC", "D_sup222")


def get(name: str) -> dict:
    """取负载定义（未知名字立即报错，不静默回退）。"""
    if name not in CASES:
        raise KeyError(f"未知 benchmark 负载 {name!r}；可选：{sorted(CASES)}")
    return CASES[name]


def names() -> list[str]:
    return list(CASES)
