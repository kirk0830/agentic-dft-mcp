# tests/data/xc_gga_spin — GGA PBE 共线自旋极化（nspin=2）XC 内核的 Python 基准值

本目录数据由 `tools/gen_xc_gga_spin_golden.py` 生成，供 `tests/gga_spin_test.cpp`
（`calc_exc_vxc_gga(nspin=2)` / `calc_gga_sigma_spin` / `calc_gga_flux_spin` /
`calc_vxc_gga_spin` 的 golden 用例）对照。被测对象见 `include/adm/scf/gga.h` 与
`include/adm/scf/potential.h`（C++ 直调 libxc 7.2.1，`nspin = 2`，rho/vrho 按格点交错、
sigma/vsigma 按格点交错三分量），验收见任务卡 `docs/tasks/backlog/BL-spin-02.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_xc_gga_spin_golden.py`（本仓库）。
- 参考实现：`python/adm/scf/potential.py::calc_exc_vxc_gga_spin_libxc` 与
  `python/adm/scf/libxc.py::calc_gga_exc_vxc_spin`（ctypes 包 libxc 7.2.1，
  ADR-0031：`XC_GGA_X_PBE=101` + `XC_GGA_C_PBE=130`，`nspin = XC_POLARIZED = 2`）。
- **前提勘误〔2026-12，ADR-0050 A1.2 / ADR-0051 D5〕**：本节原写「两边 ctypes 包**同一个**
  `libxc.so.15` 7.2.1 ⇒ 同源硬门，**不引入版本差**，并据此把 elementwise 判据钉成 1e-15。
  该「逐位相同」前提对**跨构建**不成立：C++ 侧 libxc 由**源码构建**（ADR-0051 D5），而这里的
  golden 由另一份构建（生成时的环境）产出 ⇒ 两侧的 libm/向量化/浮点求值顺序都不同。判据
  因此是 house norm 相对界 `max|Δ| / max(1, max|期望|) <= 1e-12`（见下「容差」节）；本机（同一
  7.2.1 二进制）实测逐位相同，但那只保证本机，不是跨机构建契约。**这是跨构建差异、不是归约序
  差异 ⇒ serial 与 MPI 档同值**（ADR-0050 A1.2，第三条账）。
- 生成命令（仓库根目录）：

  ```
  micromamba run -n abk-py python tools/gen_xc_gga_spin_golden.py
  ```

## 网格与布局

立方晶胞 a = 2π（Bohr）⇒ 倒格矢 = 整数频率（`reciprocal` 行为单位阵），5×5×5 网格、npt = 125。
数组按 `[iz][iy][ix]` 展平（x 最快），与 C++ slab 序一致，文件内容与 rank 数无关。

密度（光滑正，最小 ~0.27 Bohr⁻³，两个通道形状不同以保证上下势不对称）：

```
ρ_up   = 0.5 + 0.2·cos(x) + 0.1·cos(y+z)
ρ_down = 0.5 + 0.15·cos(z+0.7) − 0.08·sin(2y)
```

## 用例清单

| 文件 | 内容 | 判据 |
|---|---|---|
| `pbe_spin_cubic5.txt` | 整条管线（每自旋 ∇ρ → σ[3] → libxc nspin=2 → 交叉通量 → 每自旋散度 → v_up/v_down） | 1e-12（FFTW vs numpy pocketfft） |
| `pbe_spin_cubic5_vacuum.txt` | 同上，5 个格点**两通道**都压到 1e-15（总密度 2e-15 < 1e-14） | 1e-12 + 真空点精确 0 |
| `pbe_spin_elementwise.txt` | libxc GGA nspin=2 调用契约本身（含 0 / denormal / 阈值邻域 / 全极化点与合成 σ 扫描） | 1e-12（`ELEMENTWISE_TOL`；同一 7.2.1 libxc，本机逐位） |

## 文件格式（token 流，空白分隔）

管线文件（`reference python_calc_exc_vxc_gga_spin_libxc`）：

```
version 1
case <名字>
reference python_calc_exc_vxc_gga_spin_libxc
ngrid <nx> <ny> <nz>
reciprocal <9 个 double，行主序>
npt <npt>
rho_up <npt> <double> ...                  # Bohr⁻³
rho_down <npt> <double> ...
exc <npt> <double> ...                     # ε_xc（Hartree/电子，按总密度 ρ_up+ρ_down 归一）
vxc_up <npt> <double> ...                  # v_up = vrho_up − ∇·A_up（Hartree）
vxc_down <npt> <double> ...                # v_down = vrho_down − ∇·A_down
```

elementwise 文件（`reference python_calc_gga_exc_vxc_spin`）：

```
version 1
case pbe_spin_elementwise
reference python_calc_gga_exc_vxc_spin
npt <npt>
rho_up <npt> ...
rho_down <npt> ...
sigma <3·npt> ...                          # 每格点交错 [σ_uu, σ_ud, σ_dd]（Bohr⁻⁸）
exc <npt> ...
vrho_up <npt> ...                          # ∂(ρε)/∂ρ_up（掩码后）
vrho_down <npt> ...
vsigma <3·npt> ...                         # 每格点交错 [∂/∂σ_uu, ∂/∂σ_ud, ∂/∂σ_dd]
```

## 容差

- 管线：`max|Δ| / max(1, max|期望|) <= 1e-12`（FFTW 与 numpy pocketfft 的舍入差，非逐位）。
- elementwise：`<= 1e-12`（`ELEMENTWISE_TOL`；同一 `libxc.so.15` 7.2.1、同一输入，本机实测
  逐位相同；1e-12 吸收跨构建 libm 差，仍比漏项/错系数的 O(1e-2..1e0) 小 10 个数量级）。

真空点（`ρ_up + ρ_down <= 1e-14`）的 `exc` 与两个通道的 `vxc` 必须**精确** 0：这是掩码分支
语义，不是近似。超差先怀疑 σ 的交错排布（分块当交错）、交叉通量系数（σ_uu/σ_dd 的 2 与
σ_ud 的 1）、散度符号、总密度归一架空或掩码判据，不得放宽容差。

## 与解析锚点的关系

本目录只钉「Python ↔ C++ 同源」。自旋 GGA 物理的解析/数值锚点（2-channel FD
`δE_xc/δρ_up`、`δE_xc/δρ_down` 各自独立中心差分、ζ=0 退化到非极化 PBE、均匀气 σ=0 → LDA_X
自旋标度 + PW92 极化、ζ=1 端点、总密度真空掩码、`nspin` 运行期校验）在
`tests/gga_spin_test.cpp` 与 `tests/python/test_scf/test_potential_gga_spin.py` 里独立断言。
