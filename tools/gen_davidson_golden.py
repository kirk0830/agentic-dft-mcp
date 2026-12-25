"""生成 C++ block Davidson 迭代本征求解器的 **Python 对照基准**（任务卡 wave-3/14）。

被测实现：``include/adm/scf/davidson.h::davidson``（矩阵自由子空间迭代：RR → 逐带收敛 →
残差（缓存）→ Teter 预条件 → Euclidean 归一（全局范数）→ 增量扩增 / 重启）。

对照基线是 **Python 参考** ``python/adm/scf/davidson.py::davidson``（wave-4/03 已验收），即任务卡
硬门「C++ == Python ~1e-10」。Python 侧不因本卡改动（ADR-0017）。

**算符怎么给**：基准的 ``apply_h`` 是**测试侧稠密算符**（Hermitian ``H`` 行主序，谱范数归一，
与 ``gen_rayleigh_ritz_golden.py`` 同一构造）——它扮演生产里 ``hamiltonian.hpsi`` 闭包的位置，
让 C++ 侧能在小 ``ng`` 上用同一份 ``H`` 复现同一段迭代（真算符不在本卡范围）。``apply_s`` 同理
用合成 SPD 重叠（USPP 的 ``S ≠ I`` 算符实装不在本卡范围）。稠密 ``H``/``S`` 一并落盘，C++ 侧
按 T003 规则切本地列复现分布作用（同一 k 球的 G 行切到各 rank）。

**为什么落 ``growth``/``applied``**：迭代轨迹（每轮子空间维数 = 重启/增量扩增的直接证据、每次
``apply_h`` 的行数 = 「只对新方向调算符」的直接证据）是纯**整数**序列，跨实现应逐位相同；把它们
落盘后 C++ 侧可精确对照，比"维数出现过下降"这种启发式判据强得多。``psi``/``hpsi`` 仍然只能
相位鲁棒对照（LAPACK ``zhegv`` vs numpy ``eigh`` 的本征矢相位是实现的自由度）。

用法（仓库根目录；纯 numpy，不需要 MPI）::

    MAMBA_ROOT_PREFIX=~/data/micromamba ~/soft/micromamba/2.10.0/bin/micromamba run \\
        -n abk-py python tools/gen_davidson_golden.py

输出：``tests/data/davidson/<case>.txt``（数值 ``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

#: 模块对象（``adm.scf.davidson`` 这个名字在包里已被同名 free function 覆盖，故用 importlib 取
#: 模块本体：它是被测对象，也是"抓 RR 子空间维 / apply_h 行数"的挂载点）。
davidson_module = importlib.import_module("adm.scf.davidson")

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "davidson"
#: 固定随机种子：生成即确定（重跑逐位相同）。
SEED = 314
COMPLEX128 = np.complex128


def _format_double(values) -> str:
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values).ravel())


def _format_complex(values) -> str:
    """复数按 ``re im`` 交替落盘（与 tests/data/rayleigh_ritz 的读法一致）。"""
    flat = np.asarray(values, dtype=COMPLEX128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def _format_int(values) -> str:
    return " ".join(str(int(value)) for value in np.asarray(values).ravel())


def random_hermitian(rng, dim, spectral_norm=3.0):
    """随机厄米算符（Hartree 量级），谱范数归一到 ``spectral_norm``（判据量纲统一）。"""
    dense = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    dense = (dense + dense.conj().T) / 2.0
    return dense * (spectral_norm / np.linalg.norm(dense, 2))


def orthonormal_vectors(rng, rows, columns):
    """行正交归一的随机猜测 ``(rows, columns)``：``psi.conj() @ psi.T = I``。"""
    raw = rng.normal(size=(columns, rows)) + 1j * rng.normal(size=(columns, rows))
    basis, _ = np.linalg.qr(raw)
    return np.ascontiguousarray(basis[:, :rows].T)


def near_solved_vectors(dense_h, nband, rng, perturbation=1e-8):
    """``nband−1`` 个近乎精确的本征矢（加 ``perturbation``）+ 1 个随机单位矢量。

    扰动让残差非零（**精确**本征基的残差 ~0 在 ADR-0083 D13 下首轮即判收敛，不再产生扩增方向）；
    扰动后的残差 ~1e-8：首轮不收敛（D13 首轮只接受残差 ~0），第二轮起余下那一带未收敛 ⇒
    子空间每轮只增 1 行（增量 ``notconv`` 扩增的直接证据，固定加倍会立刻破功）。
    """
    ng = dense_h.shape[0]
    _, evecs = np.linalg.eigh(dense_h)
    init = np.ascontiguousarray(evecs[:, : nband - 1].T)
    init = init + perturbation * (
        rng.normal(size=init.shape) + 1j * rng.normal(size=init.shape)
    )
    extra = rng.normal(size=(1, ng)) + 1j * rng.normal(size=(1, ng))
    return np.vstack([init, extra / np.sqrt(np.sum(np.abs(extra) ** 2))])


def spd_overlap(rng, dim, strength=0.4):
    """合成厄米正定重叠 ``S ⪰ I``（伪 USPP/NAO 的 ``S ≠ I`` 通路）。"""
    raw = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    kernel = raw @ raw.conj().T / dim
    kernel = kernel / np.max(np.abs(np.linalg.eigvalsh(kernel)))
    return np.eye(dim) + strength * kernel


def kinetic_axis(dim):
    """``|G+k|²/2``（Hartree）的合成取值：球内从 0 到 5 线性铺开（只影响预条件速率）。"""
    return np.linspace(0.0, 5.0, dim)


#: 逐带真残差范数阈值（Hartree，ADR-0083 D1/D10 = 可达档 1e-5；与 kernel 缺省同值）。
RESIDUAL_TOLERANCE = 1e-5

#: (名字, ng, nband, expansion_factor, energy_tolerance, max_iterations, 猜测方式, 是否 SPD 重叠,
#:  是否要求收敛, 抓什么)
CASES = (
    ("ncpp_main", 24, 4, 2, 1e-10, 150, "orthonormal", False, True, "主用例：随机猜测 + 重启"),
    ("ncpp_single_band", 10, 1, 2, 1e-10, 150, "orthonormal", False, True, "nband = 1（抓取错端）"),
    ("ncpp_near_solved", 20, 4, 2, 1e-10, 150, "near_solved", False, True, "增量扩增（每轮只补 1 行）"),
    ("ncpp_tiny", 3, 1, 2, 1e-10, 150, "orthonormal", False, True, "ng 很小（P=4 有零本地列 rank）"),
    ("ncpp_capped", 16, 3, 2, 1e-10, 3, "orthonormal", False, False, "达 max_iterations 未收敛（如实）"),
    ("spsi_scaled", 16, 3, 2, 1e-10, 150, "orthonormal", True, True, "apply_s（S ≠ I）广义通路"),
    ("ncpp_restart_large", 36, 5, 2, 1e-10, 150, "orthonormal", False, True, "规模 + 多轮重启"),
)


def run_case(spec, rng):
    name, ng, nband, expansion_factor, energy_tolerance, max_iterations = spec[:6]
    init_kind, with_overlap, expect_converged, note = spec[6:]
    operator = random_hermitian(rng, ng)
    overlap = spd_overlap(rng, ng) if with_overlap else None
    kinetic = kinetic_axis(ng)
    if init_kind == "near_solved":
        psi_init = near_solved_vectors(operator, nband, rng)
    else:
        psi_init = orthonormal_vectors(rng, nband, ng)

    applied_rows: list[int] = []
    growth: list[int] = []
    real_rayleigh_ritz = davidson_module.rayleigh_ritz

    def apply_h(vectors):
        applied_rows.append(int(vectors.shape[0]))
        return vectors @ operator.T

    def apply_s(vectors):
        return vectors @ overlap.T

    def spy_rayleigh_ritz(psi, hpsi, nband_local, spsi=None):
        growth.append(int(psi.shape[0]))
        return real_rayleigh_ritz(psi, hpsi, nband_local, spsi)

    davidson_module.rayleigh_ritz = spy_rayleigh_ritz
    try:
        evals, psi, hpsi, niter, converged, residual_norms = davidson_module.davidson(
            apply_h,
            psi_init,
            nband,
            kinetic,
            energy_tolerance=energy_tolerance,
            residual_tolerance=RESIDUAL_TOLERANCE,
            max_iterations=max_iterations,
            expansion_factor=expansion_factor,
            apply_s=None if overlap is None else apply_s,
        )
    finally:
        davidson_module.rayleigh_ritz = real_rayleigh_ritz

    evals = np.asarray(evals, dtype=np.float64)
    psi = np.asarray(psi, dtype=COMPLEX128)
    hpsi = np.asarray(hpsi, dtype=COMPLEX128)
    converged = np.asarray(converged, dtype=bool)
    residual_norms = np.asarray(residual_norms, dtype=np.float64)
    assert niter == len(growth), f"{name}: niter {niter} != RR 轮数 {len(growth)}"
    assert len(applied_rows) == len(growth), f"{name}: apply_h 次数 != RR 轮数（残差重调了算符？）"
    assert np.all(np.diff(evals) >= -1e-12), f"{name}: evals 非升序（取错端？）"
    if with_overlap:
        chol = np.linalg.cholesky(overlap)
        inverse = np.linalg.inv(chol)
        reference = np.linalg.eigh(inverse @ operator @ inverse.conj().T)[0]
    else:
        reference = np.linalg.eigh(operator)[0]
    spectrum_gap = float(np.min(np.abs(evals - reference[:nband])))
    if expect_converged:
        assert np.all(converged), f"{name}: 未收敛"
        assert niter < max_iterations, f"{name}: niter 顶到上限"
        scale = float(np.max(np.abs(reference[:nband])))
        assert spectrum_gap < 1e-8 * max(scale, 1.0), f"{name}: 与稠密谱差 {spectrum_gap:.3e}"
    else:
        assert not np.all(converged), f"{name}: 上限用例竟然收敛了（判据无鉴别力）"
        assert niter == max_iterations, f"{name}: niter {niter} != max_iterations"
    if with_overlap:
        spsi = psi @ overlap.T
        residual = hpsi - evals[:, None] * spsi
        gram = psi.conj() @ spsi.T
    else:
        residual = hpsi - evals[:, None] * psi
        gram = psi.conj() @ psi.T
    residual_max = float(np.max(np.abs(residual)))
    gram_max = float(np.max(np.abs(gram - np.eye(nband))))
    # 残差范数自洽：返回的逐带范数 == 末轮真残差 ‖(H−εS)ψ_Ritz‖；双门语义（ADR-0083 D1/D13）。
    independent_norms = np.sqrt(np.sum(np.abs(residual) ** 2, axis=1))
    assert np.allclose(residual_norms, independent_norms, rtol=1e-12, atol=1e-15), (
        f"{name}: 返回残差范数 {residual_norms} != 独立重算 {independent_norms}"
    )
    # 本表 7 例的末轮都在第二轮之后（首轮残差 O(1) 或 ~1e-8 ≫ 首轮精确档 1e-12），故掩码逐带
    # 等于残差门（此时 |Δε| 门已过）。
    assert np.array_equal(converged, residual_norms < RESIDUAL_TOLERANCE), (
        f"{name}: 收敛掩码未反映残差门（{converged} vs {residual_norms}）"
    )

    lines = [
        "version 2",
        f"case {name}",
        "reference python_davidson",
        f"ng {ng}",
        f"nband {nband}",
        f"expansion_factor {expansion_factor}",
        f"energy_tolerance {energy_tolerance:.17g}",
        f"residual_tolerance {RESIDUAL_TOLERANCE:.17g}",
        f"max_iterations {max_iterations}",
        f"has_overlap {1 if with_overlap else 0}",
        f"psi_init {_format_complex(psi_init)}",
        f"kinetic {_format_double(kinetic)}",
        f"operator {_format_complex(operator)}",
    ]
    if with_overlap:
        lines.append(f"overlap {_format_complex(overlap)}")
    lines.extend(
        [
            f"evals {_format_double(evals)}",
            f"psi {_format_complex(psi)}",
            f"hpsi {_format_complex(hpsi)}",
            f"converged {_format_int(converged)}",
            f"residual_norms {_format_double(residual_norms)}",
            f"niter {niter}",
            f"growth {_format_int(growth)}",
            f"applied {_format_int(applied_rows)}",
        ]
    )
    (OUTPUT_DIR / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"gen_davidson_golden: {name:20s} ng={ng:3d} nband={nband} nbase_x={expansion_factor * nband:2d}"
        f" niter={niter:3d} evals[0]={evals[0]:+.12f} Ha 残差 {residual_max:.2e}"
        f" Gram 偏离 {gram_max:.2e} 稠密谱差 {spectrum_gap:.2e}  applied={applied_rows} growth={growth}"
        f"  ({note})"
    )
    return 1


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    written = 0
    for spec in CASES:
        written += run_case(spec, rng)
    print(f"gen_davidson_golden: 写入 {written} 个用例至 {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
