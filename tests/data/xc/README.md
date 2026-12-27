# tests/data/xc — 实空间 XC LDA PZ 内核的 Python 基准值

本目录数据由 `tools/gen_xc_golden.py` 生成，供 `tests/xc_test.cpp :: XcTest.MatchesPythonReference`
（及解析/分支/阈值用例）对照。被测对象是 `include/adm/scf/potential.h` 的 `calc_exc_vxc_pz`
（C++ 合规名；Python 参考仍名 `calc_exc_vxc_lda_pz`，见下 provenance），
验收见任务卡 `docs/tasks/wave-3/05-cpp-xc-lda-pz.md`。

## 来源（provenance）

- 生成脚本：`tools/gen_xc_golden.py`（本仓库），`reference` 恒为 `python_calc_exc_vxc_lda_pz`。
- 参考实现：`python/adm/scf/potential.py::calc_exc_vxc_lda_pz`（PZ1981 参数化；
  `occupied = ρ > 1e-14`、`rs = (3/(4πρ))^{1/3}`、`rs<1` 对数支 / `rs>=1` 有理支、
  真空 `ε_xc = v_xc = 0`）。Python 侧**不**因本卡改动。
- 生成命令（仓库根目录；纯串行，一次生成全部 P；生成器已切除 MPI 参考，串行再生可用，
  ADR-0061）：

  ```
  micromamba run -n abk-py python tools/gen_xc_golden.py
  ```
- 本内核是**逐格点 elementwise**、与 G 空间/FFT 无关，故基准只需一份实空间 ρ slab：整网格 ρ 按
  z-slab 划分（与 wave-3/02/03 同一份 T005 输入；划分数学来自 `adm.session._mpi.layout_math`，
  见 `tools/golden_partition.py`，`planewave_mpi` 已退休）切成各 rank 的 z 段，每个 rank
  拿到自己的 ρ / exc / vxc slab（同序 `[iz][iy][ix]`、x 最快）。各 rank 的输出互不影响，因此这份
  基准同时验证「无通信、各 rank 本地独立」。

## 用例清单

ρ 取值刻意覆盖三个物理区：真空/阈值（`0`、denormal、`1e-14` 本身及其两侧 nextafter）、
高密度 `ρ > 3/(4π)` ⇒ `rs < 1`（PZ 对数支）、低密度 ⇒ `rs >= 1`（PZ 有理支，含 `rs = 1` 精确点
与其两侧 nextafter）。

| 文件 | 网格 (nx×ny×nz) | npt | P | 覆盖点 |
|---|---|---|---|---|
| `spread4x3x5_p{1,2,4}.txt` | 4×3×5 | 60 | 1/2/4 | 三轴长度全不同（抓 x 最快序）；17 个特殊值 + 对数分布；`nz=5` 不被 P 整除（z 切段不均） |
| `threshold2x2x4_p{1,2,4}.txt` | 2×2×4 | 16 | 1/2/4 | 阈值/真空/`rs=1` 边界值占满整网格；P=4 时每 rank 1 层 z |

## 容差

判据相对差 `max|Δ| / max(1, max|期望|) <= 1e-12`（`GOLDEN_TOL`）。实测（P=1/2/4）：`exc` 最大绝对差
`<= 8.9e-16`、`vxc` 最大绝对差 `<= 1.8e-15`，即 ~1e-16 相对（numpy 的 `**` 与 C++ `std::cbrt`
舍入路径不同，不要求逐位）。超差说明 PZ 常数、`rs` 公式、`rs<1` 判据、`vc` 闭式或 `1e-14`
阈值有实质错误，应停止定位，不得放宽容差。

`rs = 1` 处两支**只有 ~3e-5 的近似连续**（PZ81 拟合本身的跳变，不是数值误差）：
`εc` 跳变 `(B+D) - γ/(1+β1+β2) ≈ 3.2e-5`、`vc` 跳变 `≈ 2.8e-5`。内核与 Python 逐字一致，
测试用「两支跳变 = 两个闭式在 rs=1 的差（1e-12）」验证分支判据，而不是假设它连续。

## libxc 基准（`*_libxc_p*.txt`，BL-gga-01）

同一批 ρ slab 的第二份参考：**由 C libxc 7.2.1 求值**（`XC_LDA_X=1` + `XC_LDA_C_PZ=9`，nspin=1，
两次 `xc_lda_exc_vxc` 后 `exc = εx + εc`、`vxc = vx + vc`），用于三方同源对拍
（ADR-0031：Python libxc ↔ 硬编码 PZ、C++ libxc ↔ 硬编码 PZ、Python libxc ↔ C++ libxc）。

- 生成脚本：`tools/gen_xc_libxc_golden.py`（**串行、不需 mpi4py**：直接读本目录 `*_p<P>.txt`
  里的既有 ρ slab 复核，读文件前先校验 `reference python_calc_exc_vxc_lda_pz`，防止拿错输入）。
- `reference` 记为 `python_calc_exc_vxc_lda_libxc`；文件格式与上表逐字相同（仅多了 libxc 后缀）。
- 用例与 P 覆盖同 PZ 表：`spread4x3x5_libxc_p{1,2,4}.txt`、`threshold2x2x4_libxc_p{1,2,4}.txt`。
- 对拍实测（`tests/xc_test.cpp`）：C++ libxc 对 Python libxc 基准用 house norm 相对界
  `max|Δ|/max(1, max|期望|) <= 1e-13`（`LIBXC_GOLDEN_TOL`；本机两端是同一个 7.2.1 二进制，
  实测逐位相同，1e-13 只为吸收 CI 跨构建的 libm 差，ADR-0051 D5）；libxc 对硬编码 PZ 本机
  7.2.1 重生成实测最大绝对差 `spread4x3x5 1.8e-15 / threshold2x2x4 4.4e-16`（同一 PZ81 拟合，
  只有求值路径不同），判据 `LIBXC_PZ_TOL = 1e-12`。若 libxc 侧超差，先怀疑泛函 id、nspin、
  单位（Hartree/Bohr）或 `dens_threshold` 被误设，而不是放宽容差。
- 版本锚（ADR-0082 D8）：全套 libxc 基准已由 **libxc 7.2.1**（5.2.3→7.2.1 升级卡 N3a）重生成；
  7.2.1 与 5.2.3 在 nspin1 X/PZ 上逐点差 <= 1.3e-15（GB-X2 实测）。

**libxc 的密度阈值陷阱（本目录基准的存在理由之一）**：`LDA_X` 对 `dens_threshold` 施加在
**自旋缩放后的密度 ρ/2** 上，而 `LDA_C_PZ` 施加在 ρ 上。若把本仓库的 `1e-14` 阈值复制给 libxc，
`ρ ∈ (1e-14, 2e-14]` 会丢交换能、产生 ~1.6e-5 的假差。故两端（Python ctypes 桥与 C++ 内核）都设
`dens_threshold = 0`，真空语义只由本仓库自己的掩码 `!(ρ > 1e-14)` 定义。

## 文件格式（token 流，空白分隔）

```
version 1
case <名字>
reference python_calc_exc_vxc_lda_pz
ngrid <nx> <ny> <nz>
nrank <P>
nplane <每个 rank 分到的 z 平面数>
rank <r>
npt_loc <本 rank slab 长度>
rho <npt_loc> <double> ...                 # ρ（Bohr⁻³），[iz][iy][ix] x 最快
exc <npt_loc> <double> ...                 # 参考 ε_xc（Hartree/电子）
vxc <npt_loc> <double> ...                 # 参考 v_xc（Hartree）
rank <r+1>
...
```
