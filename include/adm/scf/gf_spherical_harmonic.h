#pragma once

#include <cstddef>
#include <span>

namespace adm {

// 一般 l 实球谐 y_lm(r̂)（gf 新模块，ADR-0052 D2/D3；与 kb.h 的 l≤1 实现并存，25d 迁移时统一）。
//
// **convention 唯一权威 = ADR-0052 D2**，与 Python `adm.scf.spherical_harmonic`
// （wave-14/25a 交付）逐式同构：
//
//   y_lm = √[(2l+1)/(4π)·(l−|m|)!/(l+|m|)!]·√(2−δ_m0)
//          ·P_l^{|m|}(cosθ)·{ cos(mφ)  m≥0 ; sin(|m|φ)  m<0 }
//
// - 无 Condon-Shortley 相位；`P_m^m = (2m−1)!!·sin^mθ` 起步爬 l 的稳定递推；
// - m>0 → cos(mφ)、m<0 → sin(|m|φ)，**系数全正**；m 升序 −l..+l 由调用方负责；
// - 正交归一 ∫y_lm·y_l'm' dΩ = δ_ll'δ_mm'；阶乘比用连乘，禁先算大阶乘。
//
// l≤1 与 `adm::calc_real_spherical_harmonic`（kb.h，只读交叉基准）逐值一致：
// l=0 → 1/√(4π)；l=1 (m=−1,0,+1) → √(3/4π)·(y,z,x)（全正号 comp 映射）。
// **kb.h/kb.cpp 一字不动**（D6 并存原则）；本函数仅新增 l≥2 支持。
//
// 参数：
//   angular_momentum  l ≥ 0（一般 l）；magnetic 须落在 −l..l，非法值 debug 断言失败
//   unit_vectors      (ng, 3) 行主序单位方向 r̂（**G+k 方向**，由调用方按 safe_norm 归一化）
//   harmonic          输出 (ng,) 实球谐值，caller-prealloc
//
// 零向量输入（G+k=0，取向无定义）：l≥1 → 0、l=0 → 各向同性常数（沿 kb.h:104-106 先例）。
//
// 内存/并行（ADR-0019/0033）：caller-prealloc、核内零堆分配、**无 comm 参数**（per-k 局部）。
//
// 注：函数名取 `calc_gf_spherical_harmonic`（3 段下划线）而非建议的
// `calc_gf_real_spherical_harmonic`（4 段），因 RULES §3 硬上限为 snake_case 下划线 ≤3
// （由 tools/lint_naming.py 机械执行）；"real" 约定由上文 D2 声明固定。
void calc_gf_spherical_harmonic(int angular_momentum, int magnetic,
                                std::span<const double> unit_vectors, std::span<double> harmonic);

} // namespace adm
