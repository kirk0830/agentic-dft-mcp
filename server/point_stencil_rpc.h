#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/rpc/codec.h"

namespace adm {

// wave-39/W6-3b（ADR-0085 A3.3 G-A / G-B）：去算符语义通用点集 stencil 与径向基表 server 分发。
//   OP_POINT_STENCIL_STORE   `[npoints u32, weights ARRAY f64, base ARRAY i64]` → `[token u64]`
//   OP_POINT_STENCIL_GATHER  `[token u64, ik u32, nband u32, batch ARRAY c128]` → `[points c128]`
//   OP_POINT_STENCIL_SCATTER `[token u64, ik u32, nband u32, scale f64, points c128]` → `[applied c128]`
//   OP_RADIAL_BASIS_TABLE    replicated 输入 → `[table f64]`（server 端既有 C++ 核计算）
// 全 rank 同校验/同分派（SPMD 铁律）；紧凑表驻留本会话 context 的通用 token 槽，与内置盒/球
// 格点表完全独立（禁污染内置缓存）。
void dispatch_stencil_store(CpuCalculationContext& context, std::span<const FieldValue> fields,
                            std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);
void dispatch_stencil_gather(CpuCalculationContext& context, std::span<const FieldValue> fields,
                             std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);
void dispatch_stencil_scatter(CpuCalculationContext& context, std::span<const FieldValue> fields,
                              std::uint32_t& reply_op,
                              std::vector<std::uint8_t>& reply_payload);
void dispatch_radial_basis(CpuCalculationContext& context,
                           std::span<const FieldValue> fields, std::uint32_t& reply_op,
                           std::vector<std::uint8_t>& reply_payload);

} // namespace adm
