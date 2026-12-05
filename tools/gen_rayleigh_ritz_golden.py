"""生成 C++ Rayleigh-Ritz 子空间对角化原语的 **Python 对照基准**（任务卡 wave-3/13）。

被测实现：``include/abk/scf/rayleigh_ritz.h::rayleigh_ritz``（一次子空间对角化：hcc/scc 组装 →
广义本征 → 旋转；``nstart × nstart`` 子空间量，**禁 ng×ng**，ADR-0023 决策 1）。

对照基线是 **Python 参考** ``python/abk/scf/rayleigh_ritz.py::rayleigh_ritz``（wave-4/02 已验收），
即任务卡硬门「C++ == Python ~1e-12」。Python 侧不因本卡改动（ADR-0017）。

**为什么 psi_rotated/vcc 必须相位鲁棒对照**：子空间本征矢的相位由实现自由选择（C++ 走 LAPACK
``zhegv``，Python 走 ``numpy.linalg.eigh`` 的 ``S^{-1/2}`` 路径），逐位比必然失败。故基准把输入
（``psi``/``hpsi``/``spsi``）与参考输出（``evals``/``psi_rotated``/``hpsi_rotated``/``vcc``）全部
落盘，测试侧用相位无关判据对照：``evals`` 逐元素；矢量**逐带相位对齐**后比（非简并，故相位是
唯一自由度）；另有 ``vcc† scc vcc = I``、``psi_rotated† psi_rotated = I``（NCPP）、Rayleigh 商
``diag(psi_rotated† hpsi_rotated) = evals``。基准同时落 ``hcc``/``scc``（Python 侧组装结果），
供测试侧核对 S-正交归一。

**G 分布的 rank 无关性**：本原语的输入是「每个 rank 持有一部分 G 列」，物理上这些列按 T003
（同一 k 球的行）切到各 rank；但**原语只对本地列求和**，与具体切法无关（数学上只要各 rank 的列
构成全局 G 集合的划分）。故基准文件与 rank 数无关（只有一份），测试侧按固定规则切列
（见 ``tests/rayleigh_ritz_test.cpp`` 的 ``local_columns``），P=1/2/4 共用同一份数据。

用法（仓库根目录；纯 numpy，不需要 MPI）::

    MAMBA_ROOT_PREFIX=~/data/micromamba ~/soft/micromamba/2.10.0/bin/micromamba run \\
        -n abk-py python tools/gen_rayleigh_ritz_golden.py

输出：``tests/data/rayleigh_ritz/<case>.txt``（数值 ``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf.rayleigh_ritz import rayleigh_ritz  # noqa: E402  (须在 sys.path 修正后导入)

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "rayleigh_ritz"
#: 固定随机种子：生成即确定（重跑逐位相同）。
SEED = 313

COMPLEX128 = np.complex128


def _format_double(values) -> str:
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values).ravel())


def _format_complex(values) -> str:
    """复数按 ``re im`` 交替落盘（与 tests/data/hpsi、diagonalize 的读法一致）。"""
    flat = np.asarray(values, dtype=COMPLEX128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def random_hermitian(rng, dim, spectral_norm=3.0):
    """随机厄米矩阵（Hψ 的物理量级：Hartree），谱范数归一到 ``spectral_norm``。

    归一化让判据有统一量纲：``|Δε|`` 的量级是 ``cond(S)·ε_machine·‖H‖``，各用例都在 1 Hartree
    量级上比 1e-12。
    """
    dense = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    dense = (dense + dense.conj().T) / 2.0
    return dense * (spectral_norm / np.linalg.norm(dense, 2))


def orthonormal_subspace(rng, nstart, ng):
    """随机**正交归一**子空间矢量 (nstart, ng)：行 = 矢量（``psi psi† = I``）。

    为什么必须正交归一：NCPP 下 ``scc = psi†psi``，正交归一使 ``cond(scc) ≈ 1``（良态广义问题，
    与 3/11 的良态用例同一数量级），且 ``psi_rotated† psi_rotated = vcc† scc vcc = I`` 这条判据
    才可读成「旋转保持正交归一」。非正交子空间（Davidson 扩增/重启）在数学上同样合法，但那时
    同一判据退化成 ``vcc† scc vcc = I``（测试侧仍逐用例检查它）。
    """
    raw = rng.normal(size=(nstart, ng)) + 1j * rng.normal(size=(nstart, ng))
    basis, _ = np.linalg.qr(raw.T)  # (ng, nstart)，列正交归一
    return np.ascontiguousarray(basis[:, :nstart].T)


def non_orthogonal_subspace(rng, nstart, ng):
    """随机**非正交**子空间矢量 (nstart, ng)：行 = 矢量，逐行单位范数但**不正交化**。

    为什么需要它：Davidson 扩增/重启得到的子空间本来就不正交，此时 NCPP 的
    ``scc = psi†psi`` **不是** I，而是带复数非对角元的 Gram 矩阵（随机单位矢量两两重叠
    ~``1/sqrt(ng)``）。``orthonormal_subspace`` 的 QR 让 ``scc = I`` ⇒
    「scc 组装漏掉共轭」在这份数据上是**数值恒等**（``conj(I) = I``，且实对称化对 ``I`` 不变），
    任何断言都抓不到。非正交输入让漏共轭变成 ``scc → conj(scc) = sccᵀ``（scc 厄米复数），
    即广义本征问题换成 ``Sᵀ``，谱随之改变 —— 可观测。

    ``cond(scc)`` 由 ``nstart/ng`` 决定（随机 Gram 的 Marchenko-Pastur 谱），取
    ``nstart/ng ≈ 0.5`` 时 ``cond ≈ 30``，远小于「良态」阈值 100，``zhegv`` 的 Cholesky
    稳定、~1e-12 判据可达。
    """
    raw = rng.normal(size=(nstart, ng)) + 1j * rng.normal(size=(nstart, ng))
    raw = raw / np.linalg.norm(raw, axis=1, keepdims=True)  # 逐行单位范数（不做正交化）
    return np.ascontiguousarray(raw)


#: (名字, ng, nstart, nband, 是否落稠密 H, spsi 缩放（None = NCPP S=I）, 是否非厄米作用,
#:  是否非正交子空间, 抓什么)
CASES = (
    # 主用例：nstart > nband（Davidson 扩增子空间），长方形状。
    ("ncpp_subspace", 24, 6, 4, False, None, False, False, "扩增子空间 + 长方形"),
    # nstart == nband：一次子空间对角化 / 重启（无余谱可丢）。
    ("ncpp_restart", 16, 4, 4, False, None, False, False, "重启：nstart == nband"),
    # nband = 1：只取最低一个能带（抓「取错端」）。
    ("ncpp_single_band", 12, 3, 1, False, None, False, False, "nband = 1"),
    # ng < rank 数（P=4 时出现「零本地列」的 rank）：抓零长度 gemm 与归约退化路径。
    ("ncpp_tiny", 3, 2, 1, False, None, False, False, "ng 很小（P=4 有零列 rank）"),
    # 子空间张满整个球（nstart == ng）：与稠密 H 的全谱 eigh 交叉（测试侧用 diagonalize 算）。
    ("ncpp_full_span", 5, 5, 3, True, None, False, False, "全空间子空间 + 稠密全谱交叉"),
    # 规模用例：抓 nstart=10 的 LAPACK 分块与工作区尺寸下限。
    ("ncpp_large", 64, 10, 5, False, None, False, False, "nstart=10 / ng=64"),
    # 非平凡 spsi（S = 1.5·I，接口位）：抓「spsi 被静默忽略」与广义路径的 ε 缩放。
    ("spsi_scaled", 12, 3, 2, False, 1.5, False, False, "spsi ≠ psi（S = 1.5·I）"),
    # **厄米对称化的可观测性用例**：让 ψ†Hψ 在 O(1) 尺度上非厄米（Hψ 由非厄米算符给）。
    # 物理上对应「调用方给的 hpsi 只在舍入内是某个厄米 H 的作用」；数学上它把「必须做
    # 0.5·(x + x†)」从「只在舍入层可观测」变成「谱差 O(1)」——内核若把非厄米矩阵直接交给
    # LAPACK（只读上三角），谱会错（漏对称化的可判据形式）。
    ("applied_not_hermitian", 10, 4, 3, False, None, True, False, "ψ†Hψ 非厄米 ⇒ 对称化可观测"),
    # **非正交子空间（Davidson 扩增/重启的真实输入）**：scc = ψ†ψ ≠ I，带复数非对角元
    # O(0.1~0.3)、cond(scc) ~ 30。这是「scc 组装漏共轭」唯一的可观测形式（漏共轭 ⇒
    # 广义问题用 Sᵀ 而非 S，谱改变），也是「旋转用共轭转置」在 scc ≠ I 下必然破坏
    # `psi_rotated† psi_rotated = I` 的用例（scc = I 时两者数值相同，天然不敏感）。
    ("ncpp_nonorthogonal", 12, 6, 4, False, None, False, True, "非正交子空间 scc ≠ I 复数非对角"),
)


def assemble_subspace(subspace, applied):
    """``hcc = psi.conj() @ applied.T`` 的厄米对称化（Python 参考的同一步，仅作落盘参考值）。"""
    dense = subspace.conj() @ applied.T
    return (dense + dense.conj().T) / 2.0


def run_case(name, ng, nstart, nband, store_dense, spsi_scale, non_hermitian, non_orthogonal, rng):
    hamiltonian = random_hermitian(rng, ng)
    if non_hermitian:
        # 非厄米作用算符：厄米部分 + 同量级的非厄米噪声（不是「改数学」——基准仍是 Python
        # `rayleigh_ritz` 对这份输入的输出，只是输入让对称化这一步在 O(1) 尺度上可观测）。
        noise = rng.normal(size=(ng, ng)) + 1j * rng.normal(size=(ng, ng))
        applied_matrix = hamiltonian + noise * (0.5 * np.linalg.norm(hamiltonian, 2) /
                                                np.linalg.norm(noise, 2))
    else:
        applied_matrix = hamiltonian
    if non_orthogonal:
        subspace = non_orthogonal_subspace(rng, nstart, ng)
    else:
        subspace = orthonormal_subspace(rng, nstart, ng)
    applied = np.ascontiguousarray(subspace @ applied_matrix.T)
    if spsi_scale is None:
        overlap_applied = subspace  # NCPP S = I ⇒ Sψ = ψ
        has_spsi = False
    else:
        overlap_applied = np.ascontiguousarray(spsi_scale * subspace)
        has_spsi = True

    evals, psi_rotated, hpsi_rotated, vcc = rayleigh_ritz(
        subspace, applied, nband, None if spsi_scale is None else overlap_applied
    )
    evals = np.asarray(evals, dtype=np.float64)
    psi_rotated = np.asarray(psi_rotated, dtype=COMPLEX128)
    hpsi_rotated = np.asarray(hpsi_rotated, dtype=COMPLEX128)
    vcc = np.asarray(vcc, dtype=COMPLEX128)
    hcc = assemble_subspace(subspace, applied)
    scc = assemble_subspace(subspace, overlap_applied)

    # 基准自检（相位无关判据）：基准不自洽，测试拿它比就没意义。
    gaps = np.diff(evals)
    assert gaps.size == 0 or float(np.min(gaps)) > 1e-3, f"{name}: 谱有近简并（相位不可比）"
    residual = np.linalg.norm(hcc @ vcc - scc @ vcc * evals)
    assert residual < 1e-10, f"{name}: 残差 {residual:.3e}"
    gram = vcc.conj().T @ scc @ vcc
    assert np.max(np.abs(gram - np.eye(nband))) < 1e-10, f"{name}: vcc†sccvcc != I"
    rayleigh = np.diag(psi_rotated.conj() @ hpsi_rotated.T)
    if not non_hermitian:
        # 非厄米作用时 hpsi_rotated 不是同一厄米算符的作用，Rayleigh 商不再等于 ε（预期行为）。
        assert np.max(np.abs(rayleigh - evals)) < 1e-10, f"{name}: Rayleigh 商 != evals"
    if not has_spsi:
        rotated_gram = psi_rotated.conj() @ psi_rotated.T
        assert np.max(np.abs(rotated_gram - np.eye(nband))) < 1e-10, f"{name}: psi_rotated 非正交归一"
    # 非正交用例的非空性自检：scc 必须带复数非对角元（否则「漏共轭」是数值恒等），
    # 且必须良态（cond 决定 zhegv 的精度，cond 大则 1e-12 判据不可达）。
    off_diagonal = scc - np.diag(np.diag(scc))
    off_diagonal_max = float(np.max(np.abs(off_diagonal)))
    scc_condition = float(np.linalg.cond(scc))
    if non_orthogonal:
        assert off_diagonal_max > 0.1, f"{name}: scc 非对角元 {off_diagonal_max:.3e} 太小（抓不到漏共轭）"
        assert scc_condition < 100.0, f"{name}: cond(scc) = {scc_condition:.1f} 太大（zhegv 精度不足）"

    lines = [
        "version 1",
        f"case {name}",
        "reference python_rayleigh_ritz",
        f"nstart {nstart}",
        f"ng {ng}",
        f"nband {nband}",
        f"has_spsi {1 if has_spsi else 0}",
        f"has_dense {1 if store_dense else 0}",
        f"psi {_format_complex(subspace)}",
        f"hpsi {_format_complex(applied)}",
    ]
    if has_spsi:
        lines.append(f"spsi {_format_complex(overlap_applied)}")
    if store_dense:
        lines.append(f"dense_matrix {_format_complex(hamiltonian)}")
    lines.extend(
        [
            f"hcc {_format_complex(hcc)}",
            f"scc {_format_complex(scc)}",
            f"evals {_format_double(evals)}",
            f"psi_rotated {_format_complex(psi_rotated)}",
            f"hpsi_rotated {_format_complex(hpsi_rotated)}",
            f"vcc {_format_complex(vcc)}",
        ]
    )
    path = OUTPUT_DIR / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"gen_rayleigh_ritz_golden: {name:18s} nstart={nstart:2d} ng={ng:3d} nband={nband} "
        f"evals[0]={evals[0]:+.12f} Ha  残差 {residual:.2e}  "
        f"scc 非对角 {off_diagonal_max:.2e} cond(scc) {scc_condition:6.1f}  -> {path.name}"
    )
    return 1


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    written = 0
    for (name, ng, nstart, nband, store_dense, spsi_scale, non_hermitian,
         non_orthogonal, _note) in CASES:
        written += run_case(name, ng, nstart, nband, store_dense, spsi_scale, non_hermitian,
                            non_orthogonal, rng)
    print(f"gen_rayleigh_ritz_golden: 写入 {written} 个用例至 {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
