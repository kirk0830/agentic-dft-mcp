#pragma once

#include <complex>
#include <cstddef>
#include <span>

#include "adm/parallel/communication_domain.h"
#include "adm/scf/box_force.h"
#include "adm/scf/forces.h"

namespace adm {

//: 通用二次型能量核（ADR-0085 A3.3 G-C）：与 ``calc_quadratic_force_contraction`` 共享块乘法序
//: ``E = normalization · Σ_n f_n Re(A_n† D A_n)``；``projection`` 为 ``(nband, rank)`` complex128
//: 行主序；``blocks[k]`` 为 ``(w_k, w_k)`` 实块行主序，``block_offsets`` 长 ``nblocks+1``
//: （首 0、末 rank）；``band_weights`` 长 ``nband``；``normalization`` 为显式归一常数（含符号，
//: 不隐式乘 1/Ω 或 −2）；``energy_slot`` 为长度 1 的输出 span（覆盖写，纯本地零通信）。
BoxForceStatus calc_quadratic_form_value(
    std::span<const std::complex<double>> projection,
    std::span<const std::span<const double>> blocks, std::span<const std::size_t> block_offsets,
    std::span<const double> band_weights, double normalization, std::span<double> energy_slot);

//: 通用 G 空间形式因子能量与位置导数力薄封装（ADR-0085 A3.3 G-D）：力直接调既有
//: ``calc_form_factor_force``（结果乘 ``normalization``），能量按 FD 配对的
//: ``E = −normalization · volume · Re Σ_G conj(field_g[G])·form_factor[G]·Σ_a e^{−iG·R_a}``
//: 在相同 G 局部块上求和并 ``allreduce`` 1 个 double；``energy_slot`` 长 1、``force_result`` 长
//: ``3·natom``，均为覆盖写。``normalization`` 显式透传（缺省 1.0，不藏隐式因子）。
FormFactorForceStatus calc_field_form_factor(
    const CommunicationDomain& cd, std::span<const double> atom_positions,
    std::span<const double> g_cart, std::span<const std::complex<double>> field_g,
    std::span<const std::complex<double>> form_factor, double volume, double normalization,
    std::span<double> force_work, std::span<double> force_result, std::span<double> energy_slot);

} // namespace adm
