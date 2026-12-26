#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/rpc/codec.h"

namespace adm {

// wave-39/W2-B（ADR-0085 D7）：盒 Hψ 与盒 Davidson 的 server 端分发（由 dispatch_hot 转发）。
void dispatch_box_hpsi(CpuCalculationContext& context, std::span<const FieldValue> fields,
                       std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);
void dispatch_box_eigensolve(CpuCalculationContext& context, std::span<const FieldValue> fields,
                             std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);
void dispatch_box_domain_stats(CpuCalculationContext& context, std::span<const FieldValue> fields,
                               std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);
void dispatch_box_energy(CpuCalculationContext& context, std::span<const FieldValue> fields,
                         std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);
void dispatch_box_forces(CpuCalculationContext& context, std::span<const FieldValue> fields,
                         std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);
//: wave-39/W5（ADR-0085 D5）：盒应力三成分 server 分发（reply = 18 元素 float64 ARRAY）。
void dispatch_box_stress(CpuCalculationContext& context, std::span<const FieldValue> fields,
                         std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);

} // namespace adm
