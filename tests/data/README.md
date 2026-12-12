# tests/data — 测试数据

本目录只存**数据文件**，不含任何代码。数据仅供本仓库单元测试/参考值使用。

## 赝势文件清单

| 文件 | 大小 (bytes) | sha256 |
|---|---|---|
| `Si.pz-n-nc.UPF` | 252982 | `ff461ee59eaa5e4f417de32d24d064d89daeb4268a85f80c9603a391d4a1c1e0` |
| `Si_ONCV_PBE-1.0.upf` | 90021 | `481a5fae1167fd712d4e8e2e4df33f8bfc1e7d2abbc0565290d39fbba9dccb41` |
| `H.LDA.UPF` | 109983 | `6b210979d3bf6d83645e56eb992c37e162d8a238f77a2f15b5b4d8d6495f9dc9` |
| `C.LDA.UPF` | 169894 | `de91d36f563070ca871146b1a8e48ac8070a497d2b0c44aa67bbdc46450267ad` |
| `C_ONCV_PBE-1.0.upf` | 89982 | `e95d682a8b918557fb57e2e0ec11b2f48cf693cb72a11d078cf07ec489a8fa99` |

Si 两文件复制于 wave-1/06（依据 `docs/design/pp-data.md`、任务卡 `docs/tasks/wave-1/06-copy-si-upf.md`）。
复制为逐字节搬运，sha256 与源文件一致（已核对）。

`H.LDA.UPF` 循 wave-1/06 先例逐字节复制（`cp` + `sha256sum` 核对 + `cmp` 逐字节相同），
用户 2026-12-06 裁决采集（BL-spin-06b 自旋 SCF 真磁体系收敛门）。

`C.LDA.UPF` 循 wave-1/06 先例逐字节复制（`cp` + `cmp` 逐字节相同 + `sha256sum` 核对一致），
MS-12 采集（SiC 共价/极性键异核端到端验证）。出处/许可：生成器 **ONCVPSP v3.3.0 by D. R. Hamann**，
**GNU GPL**；引用 D. R. Hamann, PRB 88, 085117 (2013)。可再分发，注明出处与 GPL。

`C_ONCV_PBE-1.0.upf` 循 wave-1/06 先例逐字节复制（`cp` + `cmp` 逐字节相同 + `sha256sum` 核对一致），
wave-10/21d 采集（多物种 × PBE × 自旋应力 FD 格：与 `Si_ONCV_PBE-1.0.upf` 组成 C+Si 闪锌矿）。
**文件原始字节未做任何改动**。

## 格式事实（已 grep 校验）

公共项（Si 两文件）：UPF v2.0.1（根标签 `<UPF version="2.0.1">`，每文件各 1 处）、`pseudo_type="NC"`（模守恒）、
`z_valence` = 4（Si 3s²3p² 价电子；`zed` = 14 是核电荷，不是价电子）、单文件自包含
（PP_INFO / PP_HEADER / PP_MESH / PP_NONLOCAL / PP_PSWFC 同文件）。

| 文件 | 泛函 | 赝势族 | 用途 |
|---|---|---|---|
| `Si.pz-n-nc.UPF` | LDA（PZ 参数化） | NC（TM 型） | 里程碑 LDA XC 的默认配对赝势 |
| `Si_ONCV_PBE-1.0.upf` | PBE | NC-ONCV | UPF v2 解析参考；GGA 波次预留 |
| `H.LDA.UPF` | LDA（PWLDA） | NC | 自旋真磁体系（1 电子全极化 → moment≈1 μ_B）收敛门；配 LDA XC |
| `C.LDA.UPF` | LDA | NC-ONCV | SiC 共价/极性键异核端到端验证（配 Si.pz-n-nc.UPF + lda_pz） |
| `C_ONCV_PBE-1.0.upf` | PBE | NC-ONCV | 多物种 × PBE × 自旋应力 FD 格（配 Si_ONCV_PBE-1.0.upf，C+Si 闪锌矿） |

## 格式事实（H.LDA.UPF 单列）

UPF v2.0.1（`<UPF version="2.0.1">`）、`pseudo_type="NC"`（模守恒）、`relativistic="scalar"`（标量相对论）、
`element="H "`、`functional="PWLDA"`（= LDA）、`z_valence="    1.00"`（注意前导空白，解析须容忍，
见 `docs/design/pp-data.md` 解析器容差事实）。单文件自包含。

## 格式事实（C.LDA.UPF 单列）

UPF v2.0.1（`<UPF version="2.0.1">`）、`pseudo_type="NC"`（模守恒）、`relativistic="scalar"`（标量相对论）、
`element="C"`、`functional="LDA"`、`z_valence="4.00"`、`core_correction="T"`（PP_NLCC 有效/部分芯密度）。
生成器 ONCVPSP v3.3.0（D. R. Hamann），`l_max=1`、`number_of_proj=4`（s,s,p,p）。单文件自包含。

## 格式事实（C_ONCV_PBE-1.0.upf 单列）

UPF v2.0.1（`<UPF version="2.0.1">`）、`pseudo_type="NC"`（模守恒）、`relativistic="scalar"`（标量相对论）、
`element="C "`、`functional="PBE"`、`z_valence="    4.00"`、`core_correction="F"`（无 NLCC）。
生成器 ONCVPSP scalar-relativistic v2.1.1（D. R. Hamann），`l_max=1`、`number_of_proj=4`。
与 `Si_ONCV_PBE-1.0.upf` **同族**（同生成器版本、同伪势库、同表结构）。单文件自包含。

## 物理一致性

赝势的交换关联泛函必须与计算的 XC 泛函匹配，否则总能有系统偏差。

- 里程碑 XC 采用 **LDA-first**，因此默认使用 `Si.pz-n-nc.UPF`（LDA/PZ PP 配 LDA XC）。
- `Si_ONCV_PBE-1.0.upf` 是 PBE 赝势，**不要**在 LDA 里程碑的验收测试中使用；
  留待 GGA 波次，本阶段仅作 UPF v2 解析的样本数据。
- `H.LDA.UPF` 为 LDA（PWLDA）赝势，与 LDA XC 匹配；价电子恰为 1，全极化即满占据单一自旋通道
  （moment≈1 μ_B），用作 BL-spin-06b 自旋 SCF 真磁体系收敛门。Fe 无 LDA 赝势可用（现有均为 PBE），
  故由用户裁决改用 H。
- `C.LDA.UPF` 为 LDA 赝势，与 LDA XC 匹配；与 `Si.pz-n-nc.UPF` 组成 SiC（zincblende）的
  LDA/NC 异核对，用于 SiC 共价/极性键端到端验证（ΣZ=8 偶 ⇒ 闭壳层 nspin=1）。
- `C_ONCV_PBE-1.0.upf` 为 PBE 赝势，与 PBE XC 匹配；与 `Si_ONCV_PBE-1.0.upf` 组成 3C-SiC
  （zincblende）的 PBE/NC 异核对，用于多物种 × GGA × 自旋应力验证（ΣZ=8 偶 ⇒ 闭壳层 nspin=2 ζ=0）。

## License / 再分发注意

`C.LDA.UPF` 由 ONCVPSP v3.3.0（D. R. Hamann）生成，**GNU GPL**；引用 D. R. Hamann,
PRB 88, 085117 (2013)。可再分发，须注明出处与 GPL 条款。

`C_ONCV_PBE-1.0.upf` 与 `Si_ONCV_PBE-1.0.upf` 同属 **Schlipf-Gygi 模守恒赝势库**（生成器
ONCVPSP scalar-relativistic v2.1.1, 03/26/2014，D. R. Hamann），文件头载明：
Copyright 2015 The Regents of the University of California，
**Creative Commons Attribution-ShareAlike 4.0 International（CC BY-SA 4.0）**
（<http://creativecommons.org/licenses/by-sa/4.0/>）。再分发须保留署名与同许可（share-alike），
并建议引用 D. R. Hamann, PRB 88, 085117 (2013)；库的构造/测试引用见文件头（原文为占位符）。
两文件**同许可**（`Si_ONCV_PBE-1.0.upf` 许可已按本文件头确认，此前 README「尚未确认」一注作废）。

`H.LDA.UPF` 与 `Si.pz-n-nc.UPF` 的许可条款**尚未采集与确认**。当前仅作仓库内部测试数据使用；
在对外再分发、随包发布或公开镜像之前，必须先确认来源许可（或替换为已明确许可的赝势）。
