# tests/data/xc_spin — 共线自旋极化 LDA XC 内核的 Python 基准值

本目录数据由 `tools/gen_xc_spin_golden.py` 生成，供 `tests/xc_spin_test.cpp`
（`calc_exc_vxc_spin` 的 golden/锚点/校验用例）对照。被测对象是 `include/adm/scf/potential.h`
的 `calc_exc_vxc_spin`（C++ 直调 libxc 7.2.1，`nspin = 2`、rho/vrho 按格点交错），验收见任务卡
`docs/tasks/backlog/BL-spin-01.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_xc_spin_golden.py`（本仓库），`reference` 恒为
  `python_calc_exc_vxc_lda_spin`。
- 参考实现：`python/adm/scf/potential.py::calc_exc_vxc_lda_spin`（ctypes 包**同一个**
  `libxc.so.15` 7.2.1，ADR-0031：`XC_LDA_X=1` + `XC_LDA_C_PZ=9`，`nspin = XC_POLARIZED = 2`）。
  故这是「Python libxc nspin=2 == C++ libxc nspin=2」的同源硬门，不引入版本差。
  版本锚 = ADR-0082 D8（全仓 5.2.3→7.2.1）；7.2.1 在 **ζ=±1 空通道** 上比 5.2.3 漂 ~1e-7
  （GB-X2 实测，唯一显著版本项），故全套基准已按 7.2.1 重生成。
- 总密度**不重新生成**：直接读 `tests/data/xc/<case>_p<P>.txt`（wave-3/05 硬编码 PZ 基准）
  的同一份逐 rank ρ slab（读前校验 `reference python_calc_exc_vxc_lda_pz`）。
- 生成命令（仓库根目录；串行、不需要 mpi4py）：

  ```
  micromamba run -n abk-py python tools/gen_xc_spin_golden.py
  ```

## 自旋劈分（ρ_up / ρ_down）

极化度 `ζ = (ρ_up − ρ_down)/(ρ_up + ρ_down)` 按 slab 内下标循环取固定模式
`(0, +1, −1, 0.5, −0.75, 0.25, 0.9, −0.1)`，并令 `ρ_down = ρ − ρ_up` 使总密度**逐位**等于
来源 slab 的 ρ（真空判据用总密度，必须逐位可控）。与 ρ 的既有特殊值（`0`、denormal、`1e-14`
及两侧 nextafter、高密度、`rs = 1` 邻域）交叉后，每份文件都覆盖：

| ζ | 物理区 |
|---|---|
| `0` | 退化到非极化（脚本自检对 `calc_exc_vxc_lda_libxc` 的实测最大绝对差：`spread4x3x5` 8.9e-16，`threshold2x2x4` 0） |
| `+1` / `−1` | 全极化（一个自旋通道恰为 0；libxc 的 ζ 插值端点） |
| 其它 | 中间极化（上下势不同，抓 vrho up/down 交换） |

## 用例清单

| 文件 | 网格 (nx×ny×nz) | npt | P |
|---|---|---|---|
| `spread4x3x5_spin_p{1,2,4}.txt` | 4×3×5 | 60 | 1/2/4 |
| `threshold2x2x4_spin_p{1,2,4}.txt` | 2×2×4 | 16 | 1/2/4 |

内核逐格点 elementwise、与 rank 无关：各 rank 只算自己的 z-slab（无通信），文件按 rank 存。

## 文件格式（token 流，空白分隔）

```
version 1
case <名字>_spin
reference python_calc_exc_vxc_lda_spin
ngrid <nx> <ny> <nz>
nrank <P>
nplane <每个 rank 分到的 z 平面数>
rank <r>
npt_loc <本 rank slab 长度>
rho_up <npt_loc> <double> ...              # ρ_up（Bohr⁻³），[iz][iy][ix] x 最快
rho_down <npt_loc> <double> ...            # ρ_down（Bohr⁻³）
exc <npt_loc> <double> ...                 # ε_xc = ε_x + ε_c（Hartree/电子，按总密度归一）
vxc_up <npt_loc> <double> ...              # ∂(ρε)/∂ρ_up（Hartree）
vxc_down <npt_loc> <double> ...            # ∂(ρε)/∂ρ_down（Hartree）
```

## 容差

判据 `max|Δ| / max(1, max|期望|) <= 1e-13`（`LIBXC_GOLDEN_TOL`）：本机两端调同一个
`libxc.so.15` 7.2.1 二进制，实测**逐位相同**；1e-13 是为吸收 CI 跨构建（另一份 7.2.1 源码
构建的 libm 差，ADR-0051 D5），仍远小于用错泛函/错布局的 O(1e-2..1e0) 偏离。

真空点（`ρ_up + ρ_down <= 1e-14`）的 `exc` / `vxc_up` / `vxc_down` 必须**精确**为 0：这是掩码
分支语义，不是近似。超差先怀疑交错排布（分块当交错）、nspin、泛函 id、总密度归一或掩码判据，
不得放宽容差。

## 与解析锚点的关系

本目录只钉「Python ↔ C++ 同源」。自旋物理的解析锚点（ζ=0 退化、交换自旋标度
`E_x[ρ_up,ρ_down] = ½(E_x[2ρ_up,0] + E_x[0,2ρ_down])`、ζ=±1 的 PZ81 全极化闭式、总密度真空
掩码、`nspin` 运行期校验）在 `tests/xc_spin_test.cpp` 与
`tests/python/test_scf/test_potential_spin.py` 里独立断言。
