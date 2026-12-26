#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/rpc/codec.h"

namespace adm {

// wave-39/W6-3a（ADR-0085 A3.3 G-C / G-D）：去算符语义通用原语 server 分发。
void dispatch_quadratic_contract(CpuCalculationContext& context, std::span<const FieldValue> fields,
                                 std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);
void dispatch_field_form_factor(CpuCalculationContext& context, std::span<const FieldValue> fields,
                                std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);

} // namespace adm
