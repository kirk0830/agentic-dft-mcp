// wave-22/B6a-1b：server 侧小盒策略 act 协议骨架（`server/box_kernels.*`）单元测试。
//
// 钉住：四 op 的未就绪状态码（HOT_STATUS_NOT_READY=0x0100）、盒→rank 计划集体守卫
// （nrank != communicator size → 0x0101）、结构不符 fail-fast（RpcProtocolError：字段数/种类/
// dtype/负 u32/字节数/未登记 op），以及 reply 信封与 codec schema 一致（`status != 0` 回复
// 解为 `[status][message]`、无结果字段）。本文件只测协议骨架（无 act 数值，数值归 B6a-2/B6b）。
#include <complex>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <span>
#include <string>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/rpc/codec.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"

#include "server/box_kernels.h"
#include "server/dispatch_hot.h"

namespace {

using Complex = std::complex<double>;

adm::FieldValue uint32_field(std::uint64_t value) {
    adm::FieldValue field;
    field.kind = adm::FieldKind::U32;
    field.integer = static_cast<std::int64_t>(value);
    return field;
}

adm::FieldValue complex_field(std::span<const Complex> values,
                              std::span<const std::uint64_t> shape) {
    adm::ArrayBlock block;
    block.dtype_code = adm::DTYPE_COMPLEX128;
    block.flags = adm::ARRAY_FLAG_CONTIGUOUS;
    block.shape.assign(shape.begin(), shape.end());
    block.data.resize(values.size() * sizeof(Complex));
    if (!values.empty()) {
        std::memcpy(block.data.data(), values.data(), block.data.size());
    }
    adm::FieldValue field;
    field.kind = adm::FieldKind::ARRAY;
    field.present = true;
    field.array = std::move(block);
    return field;
}

adm::FieldValue int32_field(std::span<const std::int32_t> values,
                            std::span<const std::uint64_t> shape) {
    adm::ArrayBlock block;
    block.dtype_code = adm::DTYPE_INT32;
    block.flags = adm::ARRAY_FLAG_CONTIGUOUS;
    block.shape.assign(shape.begin(), shape.end());
    block.data.resize(values.size() * sizeof(std::int32_t));
    if (!values.empty()) {
        std::memcpy(block.data.data(), values.data(), block.data.size());
    }
    adm::FieldValue field;
    field.kind = adm::FieldKind::ARRAY;
    field.present = true;
    field.array = std::move(block);
    return field;
}

// 调用 dispatch_box_request 并解回复信封（要求 reply_op = reply_op(req)）。
struct Reply {
    std::uint32_t status = 0;
    std::string message;
    std::size_t fields = 0;
};

Reply call_box(adm::CpuCalculationContext& context, std::uint32_t op,
               std::span<const adm::FieldValue> fields) {
    std::uint32_t reply_op = 0;
    std::vector<std::uint8_t> payload;
    adm::dispatch_box_request(context, op, fields, reply_op, payload);
    EXPECT_EQ(reply_op, adm::reply_op(op));
    std::uint32_t status = 0;
    std::string message;
    const std::vector<adm::FieldValue> reply = adm::decode_reply(op, payload, status, message);
    return Reply{status, message, reply.size()};
}

void setup_context(adm::CpuCalculationContext& context) {
    context.init(1);
    const std::vector<double> lattice = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::vector<double> k_cart = {0.0, 0.0, 0.0};
    context.setup(lattice, 1.0, k_cart);
}

TEST(BoxKernelsSkeleton, NotReadyGuardsForFourOps) {
    adm::CpuCalculationContext context;
    // 未 SETUP：四 op 全落 NOT_READY（0x0100），可恢复且不崩。
    const std::vector<Complex> batch(1, Complex{0.0, 0.0});
    const std::uint64_t shape2[2] = {1, 1};
    const std::vector<std::int32_t> species;
    const std::uint64_t shape0[1] = {0};
    const std::vector<adm::FieldValue> vloc_sr{uint32_field(0), complex_field(batch, shape2)};
    const std::vector<adm::FieldValue> vloc_lr{uint32_field(0)};
    const std::vector<adm::FieldValue> kb{uint32_field(0), complex_field(batch, shape2),
                                          int32_field(species, shape0)};
    const std::vector<std::pair<std::uint32_t, std::span<const adm::FieldValue>>> cases = {
        {adm::OP_BOX_VLOC_SR, vloc_sr},
        {adm::OP_BOX_VLOC_LR, vloc_lr},
        {adm::OP_BOX_KB_UNIFORM, kb},
        {adm::OP_BOX_KB_SPHERICAL, kb},
    };
    for (const auto& [op, fields] : cases) {
        const Reply reply = call_box(context, op, fields);
        EXPECT_EQ(reply.status, adm::HOT_STATUS_NOT_READY);
        EXPECT_EQ(reply.fields, 0U);
        EXPECT_FALSE(reply.message.empty());
    }
}

TEST(BoxKernelsSkeleton, MalformedRequestsThrowProtocolError) {
    adm::CpuCalculationContext context;
    setup_context(context);
    std::uint32_t reply_op = 0;
    std::vector<std::uint8_t> payload;
    const std::vector<Complex> batch(1, Complex{0.0, 0.0});
    const std::uint64_t shape2[2] = {1, 1};

    // 字段数不符（VLOC_SR 期望 2）。
    const std::vector<adm::FieldValue> one_field{uint32_field(0)};
    EXPECT_THROW(adm::dispatch_box_request(context, adm::OP_BOX_VLOC_SR, one_field, reply_op,
                                           payload),
                 adm::RpcProtocolError);
    // 字段种类不符（VLOC_LR ik 须 U32）。
    adm::FieldValue wrong_kind;
    wrong_kind.kind = adm::FieldKind::F64;
    wrong_kind.real = 0.0;
    const std::vector<adm::FieldValue> wrong_ik{wrong_kind};
    EXPECT_THROW(adm::dispatch_box_request(context, adm::OP_BOX_VLOC_LR, wrong_ik, reply_op,
                                           payload),
                 adm::RpcProtocolError);
    // 负 u32。
    adm::FieldValue negative = uint32_field(0);
    negative.integer = -1;
    const std::vector<adm::FieldValue> negative_ik{negative};
    EXPECT_THROW(adm::dispatch_box_request(context, adm::OP_BOX_VLOC_LR, negative_ik, reply_op,
                                           payload),
                 adm::RpcProtocolError);
    // 数组 dtype 不符（batch 须 complex128）。
    adm::FieldValue int_batch = int32_field(std::vector<std::int32_t>{0}, shape2);
    const std::vector<adm::FieldValue> bad_dtype{uint32_field(0), int_batch};
    EXPECT_THROW(adm::dispatch_box_request(context, adm::OP_BOX_VLOC_SR, bad_dtype, reply_op,
                                           payload),
                 adm::RpcProtocolError);
    // 数组字节数与 dtype 不符（complex128 数组字节数非 16 倍数）。
    adm::FieldValue bad_bytes = complex_field(batch, shape2);
    bad_bytes.array.data.resize(3);
    const std::vector<adm::FieldValue> truncated{uint32_field(0), bad_bytes};
    EXPECT_THROW(adm::dispatch_box_request(context, adm::OP_BOX_VLOC_SR, truncated, reply_op,
                                           payload),
                 adm::RpcProtocolError);
    // 未登记 op。
    EXPECT_THROW(adm::dispatch_box_request(context, adm::OP_KB_FROM_PWPROJ, one_field, reply_op,
                                           payload),
                 adm::RpcProtocolError);
}

TEST(BoxKernelsSkeleton, PlanGuardAndCollectiveGuard) {
    adm::CpuCalculationContext context;
    setup_context(context);
    const std::vector<adm::FieldValue> vloc_lr{uint32_field(0)};
    // 缺 PREPARE_BOXES / PREPARE_BOX_RANK → NOT_READY。
    Reply reply = call_box(context, adm::OP_BOX_VLOC_LR, vloc_lr);
    EXPECT_EQ(reply.status, adm::HOT_STATUS_NOT_READY);
    EXPECT_NE(reply.message.find("PREPARE_BOXES"), std::string::npos);

    // 有盒几何槽但无计划 → NOT_READY（指路 PREPARE_BOX_RANK）。
    const std::vector<std::size_t> grid_offsets = {0U, 1U};
    context.prepare_boxes(grid_offsets);
    reply = call_box(context, adm::OP_BOX_VLOC_LR, vloc_lr);
    EXPECT_EQ(reply.status, adm::HOT_STATUS_NOT_READY);
    EXPECT_NE(reply.message.find("PREPARE_BOX_RANK"), std::string::npos);

    // 计划 nrank != communicator size → BAD_REQUEST（集体守卫）；计划槽本身合法（nbox=1）。
    const std::size_t wrong_nrank = static_cast<std::size_t>(context.comm().size()) + 1U;
    std::vector<std::size_t> wrong_ranges(2U * wrong_nrank, 0U);
    wrong_ranges[1] = 1U; // rank0 owned [0,1)，其余空区间
    for (std::size_t rank = 1; rank < wrong_nrank; ++rank) {
        wrong_ranges[2U * rank] = 1U;
        wrong_ranges[2U * rank + 1U] = 1U;
    }
    const std::vector<std::size_t> route = {0U};
    context.prepare_box_rank_plan(wrong_nrank, wrong_ranges, route, 11U, 12U);
    reply = call_box(context, adm::OP_BOX_VLOC_LR, vloc_lr);
    EXPECT_EQ(reply.status, adm::HOT_STATUS_BAD_REQUEST);
    EXPECT_NE(reply.message.find("集体守卫"), std::string::npos);

    // 正确 nrank 计划：过计划守卫后落纵深就绪门（VLOC_LR 需 BOX_CACHE/POTENTIAL/VLOC_LR）。
    const std::size_t nrank = static_cast<std::size_t>(context.comm().size());
    std::vector<std::size_t> ranges(2U * nrank, 0U);
    ranges[1] = 1U;
    for (std::size_t rank = 1; rank < nrank; ++rank) {
        ranges[2U * rank] = 1U;
        ranges[2U * rank + 1U] = 1U;
    }
    context.prepare_box_rank_plan(nrank, ranges, route, 13U, 14U);
    reply = call_box(context, adm::OP_BOX_VLOC_LR, vloc_lr);
    EXPECT_EQ(reply.status, adm::HOT_STATUS_NOT_READY);
    EXPECT_NE(reply.message.find("PREPARE_BOX_CACHE"), std::string::npos);
}

} // namespace
