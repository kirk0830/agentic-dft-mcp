# tests/data/stress_gga_spin — 自旋（nspin = 2 共线）GGA XC 应力的 FD + 解析双基准

本目录数据由 `tools/gen_stress_gga_spin_golden.py` 生成，供 `tests/stress_gga_spin_test.cpp`
使用。被测对象是 `include/adm/scf/stress.h` 的两个**加法**扩展（BL-stress-gga-02）：

    σ^xc,spin_ij = +δ_ij·(E_xc_total − Σ_s ∫ v_xc^s·ρ_s dr)/Ω
    σ^flux,spin_ij = −(1/npt)·Σ_grid [A_up,i·∂_jρ_up + A_down,i·∂_jρ_down]

其中 `v_xc^s = vrho_s − ∇·A_s` 是**完整** GGA 自旋势，`A_up/A_down` 复用
`gga.h::calc_gga_flux_spin` 的已 FD 验证输出（BL-spin-02）：

    A_up   = 2·vsigma_uu·∇ρ_up +   vsigma_ud·∇ρ_down
    A_down =   vsigma_ud·∇ρ_up + 2·vsigma_dd·∇ρ_down

交叉通道 `vsigma_ud` **无因子 2**。完整自旋 GGA XC 应力 6 矢量 = 对角项 **加** 通量项。
`calc_stress_xc` / `calc_stress_gga_flux` / `calc_stress_total` / `gga.h` / 势管线均**零改动**
（git 状态与 sha256 见任务验收记录）。

## 用例

| 文件 | 密度构型 | 用途 |
|---|---|---|
| `spin_zeta0_isotropic.txt` | ρ_up = ρ_down = ρ_total/2，立方对称（`cos x + cos y + cos z` + 小三次谐波） | ζ=0 退化锚点；非对角通量机器零 |
| `spin_zeta0_anisotropic.txt` | ρ_up = ρ_down，`cos(x+y) + cos(y+z) + sin(x+z) + cos(2z)` | ζ=0 退化 + 非零非对角；交叉通道无因子 2 的退化校验 |
| `spin_polarized_anisotropic.txt` | ρ_up ≠ ρ_down（各乘不同调制），同一各向异性构型 | 非零极化 + 非零非对角；符号/交叉通道/U8 FD 仲裁 |
| `spin_vacuum.txt` | 总密度在 z ∈ (1.5, 4.0) 挖真空洞（掩码按**总密度**） | 真空点 A 与 v_xc 逐位 0；总密度掩码口径 |
| `spin_uniform.txt` | 常密度且 ρ_up ≠ ρ_down | ∇ρ_s = 0 ⇒ 通量逐位 0 ⇒ 应力逐位 == 对角项 |

ζ=0 用例额外存 nspin=1 侧数组（`rho_total`、`vxc_total`、`gradient_total_x/y/z`、
`flux_total_x/y/z`、`exc_energy_total`），供未改动的 nspin=1 核交叉钉死（`SpinStressZetaZeroTest`）。

网格：立方胞 `a = 2π` Bohr，`6×6×6 = 216` 点（numpy C 序展平恰为 C++ 的 `[iz][iy][ix]`）。
数据文件含**全局**数组；C++ 测试按 `[npt·rank/nrank, npt·(rank+1)/nrank)` 块切分 slab，
一份文件服务 P = 1/2/4。

## FD 口径（与 stress-01/02、GGA-01 同源）

固定参考 G 集合，只做仿射变形 `G(ε) = (1+ε)^{-T}G`、`Ω(ε) = det(1+ε)Ω₀`、
`ρ_s(ε) = ρ_s/det`；梯度在同一谱算子上用变形 G 求。总能量函数为

    E_xc(ε) = [Ω·det/npt]·Σ_r ρ_tot,r(ε)·ε_xc(ρ_up(ε), ρ_down(ε),
                                             |∇_ερ_up|², ∇ρ_up·∇ρ_down, |∇_ερ_down|²)

中心差分 `h = 1e-5`，`i≠j` 时 `ε_ij = ε_ji = h/2`（ASE 半入口径，与 C++ 解析式同口径）。
密度掩码按**总密度** `ρ_up + ρ_down > 1e-14` 施加，与势管线一致（另设每通道阈值会与 v_xc
掩码不一致而破坏 FD）。

## 实测（生成器输出，`%.17g` 数据文件可复现）

- 解析 − FD（总 6 矢量）：
  - `spin_zeta0_isotropic`：`2.17e-11`
  - `spin_zeta0_anisotropic`：`1.61e-11`
  - `spin_polarized_anisotropic`：`2.27e-11`
  - `spin_vacuum`：`8.77e-12`
  - `spin_uniform`：`1.33e-11`（通量逐位 0）
- ζ=0 退化（本目录数据上按未改动 nspin=1 核公式独立复算）：
  - 对角差 `0.0`（逐位）；通量 6 分量最大差 `4.07e-20`（isotropic `3.81e-21`）。
  - 测试容差 `1e-12`，远低于反例量级。
- 交叉通道 vsigma_ud 指纹（`max|变体 − fd|`，阈值 `1e-6`）：
  - zeta0_anisotropic：漏交叉 `7.96e-5`、符号翻转 `1.59e-4`、错因子 2 `7.96e-5`
  - polarized_anisotropic：漏交叉 `8.03e-5`、符号翻转 `1.61e-4`、错因子 2 `8.03e-5`
  - vacuum：漏交叉 `3.42e-4`、符号翻转 `6.85e-4`、错因子 2 `3.42e-4`
- U8（对角错用 vrho 而非完整 v_xc）：`max|变体 − fd|` =
  `1.10e-5`（zeta0_iso）、`2.97e-4`（zeta0_aniso）、`3.00e-4`（polarized）、
  `7.92e-4`（vacuum）、`1.33e-11`（uniform，∇ρ=0 无从区分，如实记录）。
- 迹等式 `Trσ = trace_fd_xc`：差 `7.1e-11`（vacuum `2.2e-11`）。
- 掩码：真空点 A 与每通道 v_xc 逐位 0；人工每 3 点掩码改变结果（测试指纹）。

## 来源（provenance）

- 生成脚本：`tools/gen_stress_gga_spin_golden.py`（本仓库，串行 numpy；复用
  `adm.scf.planewave.calc_grid_gradient`、`adm.scf.libxc` 的 nspin=2 PBE 求值与
  `adm.scf.calc_exc_vxc_gga_spin_libxc`）。
- `A_up/A_down` 与 `vsigma_uu/ud/dd` 用与 `gga.h::calc_gga_flux_spin` **同源**的
  libxc nspin=2 求值 + 谱梯度直接构造；本仓库势管线（BL-spin-02）已把该组合 FD 钉死。
- 生成命令（仓库根目录）：

  ```
  micromamba run -n abk-py python tools/gen_stress_gga_spin_golden.py
  ```

  无随机数，浮点输出 `%.17g`，同环境逐字节可复现。

## sha256（可复现登记）

```
8cdf7c65df0bdc211d7e1650c7654273cc8c43cec5b171527cf000f3101f57b5  spin_polarized_anisotropic.txt
e29b3c3933e0459146c9f6ba4ebf33cd386f2eca5d5763cacd1480ad546a2b72  spin_uniform.txt
c2a89acd676154039f8407ce9985671ef079f039e412cc9f25c0f7957cdfbbe3  spin_vacuum.txt
9b41b75ef417a611cf7d9d4e1e058af73cb4a3d2fd179cac6034b6156fdbe533  spin_zeta0_anisotropic.txt
8a450947ce034c7c2f4cfb960b13e4852d28ff58b160ce393504014e8c2a426c  spin_zeta0_isotropic.txt
```
