# tests/data/stress_gga — GGA（PBE）XC 应力 vsigma 通量项的 FD + 解析双基准

本目录数据由 `tools/gen_stress_gga_golden.py` 生成，供 `tests/stress_gga_test.cpp` 使用。
被测对象是 `include/adm/scf/stress.h` 的 `calc_stress_gga_flux`（BL-stress-gga-01）：

    σ^flux_ij = −(1/Ω)·∫ A_i·(∂_jρ) dr = −(1/npt)·Σ_grid A_i·(∂_jρ),   A = 2·vsigma·∇ρ

完整 GGA XC 应力 6 矢量 = `calc_stress_xc`（对角，喂 GGA E_xc + **完整** v_xc = vrho − ∇·A
+ ρ_val）**加** 本通量 6 矢量。`calc_stress_xc` / `calc_stress_total` / `gga.h` 均**零改**。

## 用例

| 文件 | 密度构型 | 用途 |
|---|---|---|
| `pbe_isotropic.txt` | 立方对称（`cos x + cos y + cos z` + 小三次谐波） | 各向同性锚点；非对角通量机器零 |
| `pbe_anisotropic.txt` | `cos(x+y) + cos(y+z) + sin(x+z) + cos(2z)` | 非零非对角通量，符号/因子/U8 FD 仲裁 |
| `pbe_uniform.txt` | 常密度 | ∇ρ = 0 ⇒ 通量逐位 0 ⇒ GGA XC 应力逐位 == LDA |

网格：立方胞 `a = 2π` Bohr，`6×6×6 = 216` 点（numpy C 序展平恰为 C++ 的 `[iz][iy][ix]`）。
数据文件含**全局**数组；C++ 测试按 `[npt·rank/nrank, npt·(rank+1)/nrank)` 块切分 slab，
一份文件服务 P = 1/2/4。

## FD 口径（与 stress-01/02、NLCC/Ewald/KB 同源）

固定参考 G 集合，只做仿射变形 `G(ε) = (1+ε)^{-T}G`、`Ω(ε) = det(1+ε)Ω₀`、
`ρ(ε) = ρ/det`；梯度在同一谱算子上用变形 G 求（等价于 `(1+ε)^{-T}∇ρ/det`），故

    E_xc(ε) = [Ω·det/npt]·Σ_r ρ_r(ε)·ε_xc(ρ_r(ε), |∇_ερ_r(ε)|²)

是离散精确的能量函数。中心差分 `h = 1e-5`，`i≠j` 时 `ε_ij = ε_ji = h/2`（ASE 半入口径，
与 C++ 解析式同口径）。

## 实测（生成器输出，`pbe_anisotropic`）

- `max|analytic_total − fd| = 1.6e-11`（isotropic 2.2e-11，uniform 1.3e-11）；
- 符号/因子仲裁：`max|missing_flux − fd| = 7.96e-5`、`max|flipped_sign − fd| = 1.59e-4`、
  `max|double_flux − fd| = 7.96e-5`（C++ 测试以这些量级为永久指纹，阈值 1e-6）；
- U8（对角错用 vrho）：`max|total_vrho − fd| = 2.18e-4`（改用完整 v_xc 后 1.6e-11）；
- 对称性：`max|Σ A_i∂_jρ − Σ A_j∂_iρ| = 0`（isotropic 3e-23）；
- 掩码：A 每 3 点归零后结果改变 1.35e-5；全零 A ⇒ 逐位回到 LDA 对角。

## 来源（provenance）

- 生成脚本：`tools/gen_stress_gga_golden.py`（本仓库，串行 numpy；复用
  `adm.scf.planewave.calc_grid_gradient` 与 `adm.scf.libxc` 的 PBE X/C 求值）。
- 通量场 `A` 直接复用**本仓库 GGA 势管线**的 `2·vsigma·∇ρ`（已被 `gga_test` 的
  v_xc FD 硬门验证），不重新引入 vsigma 标量（绕开因子 2 语义陷阱）。
- `v_xc` 用 `adm.scf.calc_exc_vxc_gga_libxc` 的完整值（含谱散度 −∇·A 与占据掩码）；
  另存 `vrho` 仅用于 U8 反例测试。
- 生成命令（仓库根目录）：

  ```
  micromamba run -n abk-py python tools/gen_stress_gga_golden.py
  ```

  无随机数，浮点输出 `%.17g`，同环境逐字节可复现。

## sha256（可复现登记）

```
03859162f2a68ca29e144ca2c4c4eec711016732f508ade6620868505712e3c5  pbe_anisotropic.txt
288cf3affd4838f42e3884a4024baff307a4c7b7d30a849088dd4bb092c4ba32  pbe_isotropic.txt
697c0137145fd13d63c9c93d15cff32903de476f0138e07e5ae2e447e6e4d5f2  pbe_uniform.txt
```
