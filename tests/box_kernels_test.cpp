// wave-21/W5a（ADR-0063 D1/D2，E4 停报闭合）：server 侧小盒策略 act 核（`server/box_kernels.cpp`，
// RPC op `OP_BOX_VLOC_SR` 0x0214 / `OP_BOX_VLOC_LR` 0x0215 / `OP_BOX_KB_UNIFORM` 0x0216 /
// `OP_BOX_KB_SPHERICAL` 0x0217）的 ctest：
//
// ① **核正确性对独立参照**（不消费生产 FFT/求积/球谐核之外的同一算式）：
//    - 小正交胞（L=4 Bohr、cutoff=1.5 Hartree → 9³ 网格、Γ 球 7 行）上以**解析平面波势**
//      `V(r)=1+0.5cos(bx)+0.2cos(by)+0.3sin(bz)` 与其**解析 G 系数**为驻留 `vloc_g`；
//    - 测试侧独立实现**直接 DFT/IDFT**（`exp(-iG·r)/npt` 与 `exp(+iG·r)`，与 planewave 口径同
//      而零调用生产核）作为 `vloc_lr`（`V_lr=V_loc−FFT[V_loc·m]`，全网格 npt）与 `vloc_sr`
//      （`FFT[(V_loc·m)·ψ]` 的球内行）参照；
//    - kb 两策略：l=0 + l=1 单通道（β=1 常数样条 → 投影子值 = 实球谐 y_1m 的**手写解析式**
//      `√(3/4π)·(y,z,x)`）→ 测试侧手算 `becp`（l>0 小盒求积 + l=0 倒空间 fold）与
//      `P·(D·becp)/Ω` 的稠密小矩阵式，对回复逐元素比对；
//    - 多 rank 下请求 batch 按 rank 序分段整块（与客户端 `_wave_operand` 同形），回复恒为
//      全局规范 G 行序 `(nband, ng_w)`。
// ② **计划校验负例**：盒通信计划 owner/offset 越界或负值 → 可恢复 `0x0101`；缺一张计划场 →
//    `0x0100`（与盒几何槽同守卫）。
// ③ **守卫负例**：缺 SETUP/`PREPARE_*` 组 → `0x0100`（四 op 各测）；阶段 A 边界（非 Γ / 非正交
//    胞）→ `0x0101`；batch 形状/元素数不符、`species_index` 长度/值域不符 → `0x0101`；字段数
//    不符 → 协议错误（`RpcProtocolError`）。
//
// 本测试可执行体直接链入 `server/box_kernels.cpp` 与 `server/field_io.cpp`（server 代码不在
// `adm_kernel` 库内）；MPI 构建下 2 rank 重跑同一二进制（`box_kernels_test_mpi2`），覆盖盒划分
// 并行与跨 rank 归约。
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <span>
#include <string>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/parallel/comm_ops.h"
#include "adm/rpc/codec.h"
#include "adm/rpc/ops.h"

#include "server/box_kernels.h"
#include "server/dispatch_hot.h"
#include "server/field_io.h"

namespace {

using adm::ArrayBlock;
using adm::CpuCalculationContext;
using adm::FieldKind;
using adm::FieldValue;
using Complex = std::complex<double>;

//: 2π（测试侧解析势/ DFT 参照的常数；勿依赖生产核）。
constexpr double TWO_PI = 6.283185307179586476925286766559;
constexpr double REAL_SPHERE_L1 = 0.4886025119029199; // √(3/(4π))
constexpr double CELL = 4.0;
constexpr double CUTOFF = 1.5;
constexpr double TEST_RADIUS = 1.1;
constexpr double TEST_TOL = 1e-10;

//: 测试胞（正交，行主序）。
constexpr std::array<double, 9> CELL_LATTICE = {CELL, 0.0, 0.0, 0.0, CELL, 0.0, 0.0, 0.0, CELL};
//: 非正交胞（只用于阶段 A 守卫负例：非对角元 0.3 > 1e-10）。
constexpr std::array<double, 9> TRICLINIC_LATTICE = {CELL, 0.3, 0.0, 0.0, CELL,
                                                     0.0,  0.0, 0.0, CELL};

// ---- wire 字段构造/调用助手（与 rpc codec 的 ArrayBlock 同形） ---------------------------

FieldValue unsigned_field(std::uint64_t value) {
    FieldValue field;
    field.kind = FieldKind::U32;
    field.integer = static_cast<std::int64_t>(value);
    field.present = true;
    return field;
}

FieldValue complex_field(const std::vector<std::uint64_t>& shape,
                         const std::vector<Complex>& values) {
    ArrayBlock block;
    block.dtype_code = adm::DTYPE_COMPLEX128;
    block.flags = adm::ARRAY_FLAG_CONTIGUOUS;
    block.shape = shape;
    block.data.resize(values.size() * sizeof(Complex));
    if (!values.empty()) {
        std::memcpy(block.data.data(), values.data(), block.data.size());
    }
    FieldValue field;
    field.kind = FieldKind::ARRAY;
    field.present = true;
    field.array = std::move(block);
    return field;
}

FieldValue int32_field(const std::vector<std::int32_t>& values) {
    ArrayBlock block;
    block.dtype_code = adm::DTYPE_INT32;
    block.flags = adm::ARRAY_FLAG_CONTIGUOUS;
    block.shape.assign(1U, static_cast<std::uint64_t>(values.size()));
    block.data.resize(values.size() * sizeof(std::int32_t));
    if (!values.empty()) {
        std::memcpy(block.data.data(), values.data(), block.data.size());
    }
    FieldValue field;
    field.kind = FieldKind::ARRAY;
    field.present = true;
    field.array = std::move(block);
    return field;
}

struct Outcome {
    std::uint32_t status = 0;
    std::string message;
    std::vector<FieldValue> fields;
};

//: 调 `dispatch_box_request`（全 rank 参与集体通信）并在 rank0 解回复信封；非 rank0 不解。
Outcome call_box(CpuCalculationContext& context, std::uint32_t op,
                 const std::vector<FieldValue>& fields) {
    std::uint32_t reply_op = 0;
    std::vector<std::uint8_t> reply_payload;
    adm::dispatch_box_request(context, op, fields, reply_op, reply_payload);
    Outcome outcome;
    if (context.comm().rank() != 0) {
        return outcome;
    }
    outcome.fields = adm::decode_reply(op, reply_payload, outcome.status, outcome.message);
    return outcome;
}

//: 回复第 0 字段（唯一 ARRAY）的逐元素值 + 形状校验。
std::vector<Complex> reply_complex(const Outcome& outcome,
                                   const std::vector<std::uint64_t>& shape) {
    EXPECT_EQ(outcome.fields.size(), 1U);
    const FieldValue& field = outcome.fields.at(0);
    EXPECT_EQ(field.kind, FieldKind::ARRAY);
    EXPECT_EQ(field.array.dtype_code, adm::DTYPE_COMPLEX128);
    EXPECT_EQ(field.array.shape, shape);
    std::vector<Complex> values(field.array.data.size() / sizeof(Complex));
    if (!values.empty()) {
        std::memcpy(values.data(), field.array.data.data(), field.array.data.size());
    }
    return values;
}

void expect_status(const CpuCalculationContext& context, const Outcome& outcome,
                   std::uint32_t status, const char* what) {
    if (context.comm().rank() != 0) {
        return;
    }
    EXPECT_EQ(outcome.status, status) << what << " message=" << outcome.message;
}

void expect_close(const std::vector<Complex>& actual, const std::vector<Complex>& expected,
                  double tolerance, const char* what) {
    ASSERT_EQ(actual.size(), expected.size()) << what;
    double magnitude = 0.0;
    double largest = 0.0;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        magnitude = std::max(magnitude, std::abs(expected[index]));
        largest = std::max(largest, std::abs(actual[index] - expected[index]));
    }
    EXPECT_LE(largest, tolerance * std::max(1.0, magnitude))
        << what << " largest=" << largest << " magnitude=" << magnitude;
}

// ---- 解析网格 / 球 / DFT 参照（独立实现；不调生产 FFT/求积/球谐核） ----------------------

double grid_frequency(std::size_t index, std::size_t sides, double reciprocal) {
    const std::int64_t signed_index =
        (index <= sides / 2U) ? static_cast<std::int64_t>(index)
                              : static_cast<std::int64_t>(index) - static_cast<std::int64_t>(sides);
    return static_cast<double>(signed_index) * reciprocal;
}

std::array<double, 3> grid_vector(std::int32_t flat, std::size_t sides, double reciprocal) {
    const std::size_t value = static_cast<std::size_t>(flat);
    const std::size_t index_x = value / (sides * sides);
    const std::size_t index_y = (value / sides) % sides;
    const std::size_t index_z = value % sides;
    return {grid_frequency(index_x, sides, reciprocal), grid_frequency(index_y, sides, reciprocal),
            grid_frequency(index_z, sides, reciprocal)};
}

std::array<double, 3> grid_point(std::int32_t flat, std::size_t sides, double spacing) {
    const std::size_t value = static_cast<std::size_t>(flat);
    const std::size_t index_x = value / (sides * sides);
    const std::size_t index_y = (value / sides) % sides;
    const std::size_t index_z = value % sides;
    return {static_cast<double>(index_x) * spacing, static_cast<double>(index_y) * spacing,
            static_cast<double>(index_z) * spacing};
}

//: Γ 球内行的规范升序表（C-order 展平下标，z 最快；与 `g_index_glb` 同索引空间）。
std::vector<std::int32_t> gamma_rows(std::size_t sides, double reciprocal, double cutoff) {
    std::vector<std::int32_t> rows;
    const double limit = cutoff * (1.0 + 1e-12);
    for (std::size_t index_x = 0; index_x < sides; ++index_x) {
        for (std::size_t index_y = 0; index_y < sides; ++index_y) {
            for (std::size_t index_z = 0; index_z < sides; ++index_z) {
                const double vector_x = grid_frequency(index_x, sides, reciprocal);
                const double vector_y = grid_frequency(index_y, sides, reciprocal);
                const double vector_z = grid_frequency(index_z, sides, reciprocal);
                if (0.5 * (vector_x * vector_x + vector_y * vector_y + vector_z * vector_z) <=
                    limit) {
                    rows.push_back(
                        static_cast<std::int32_t>((index_x * sides + index_y) * sides + index_z));
                }
            }
        }
    }
    return rows;
}

//: 全网格正变换 `F_G = (1/npt)·Σ_r f(r)e^{−iG·r}`（C 序平铺下标；与 planewave.fft_grid_to_g
//: 同式）。
std::vector<Complex> dft_forward(const std::vector<Complex>& field, std::size_t sides,
                                 double reciprocal, double spacing) {
    const std::size_t npt = sides * sides * sides;
    std::vector<Complex> transformed(npt, Complex{});
    for (std::size_t gflat = 0; gflat < npt; ++gflat) {
        const std::array<double, 3> g =
            grid_vector(static_cast<std::int32_t>(gflat), sides, reciprocal);
        Complex sum{};
        for (std::size_t rflat = 0; rflat < npt; ++rflat) {
            const std::array<double, 3> r =
                grid_point(static_cast<std::int32_t>(rflat), sides, spacing);
            const double phase = -(g[0] * r[0] + g[1] * r[1] + g[2] * r[2]);
            sum += field[rflat] * Complex(std::cos(phase), std::sin(phase));
        }
        transformed[gflat] = sum / static_cast<double>(npt);
    }
    return transformed;
}

//: 任意点 ψ(r) = Σ_pos c_pos e^{+i G_pos·r}（直接求和；参照平面波相位约定）。
Complex psi_at(const std::vector<Complex>& canonical, std::size_t band,
               const std::vector<std::array<double, 3>>& vectors,
               const std::array<double, 3>& point) {
    const std::size_t ng = vectors.size();
    Complex sum{};
    for (std::size_t position = 0; position < ng; ++position) {
        const double phase = vectors[position][0] * point[0] + vectors[position][1] * point[1] +
                             vectors[position][2] * point[2];
        sum += canonical[band * ng + position] * Complex(std::cos(phase), std::sin(phase));
    }
    return sum;
}

// ---- 测试夹具 ----------------------------------------------------------------------------

struct Geometry {
    CpuCalculationContext context;
    std::size_t sides = 0;
    std::size_t npt = 0;
    double spacing = 0.0;
    double reciprocal = 0.0;
    std::vector<std::int32_t> rows;             // 规范全局球内行（flat 下标升序）
    std::vector<std::int32_t> row_pos;          // flat → 规范行号（-1 = 非球内）
    std::vector<std::array<double, 3>> vectors; // 规范行 → G（Bohr⁻¹）
    std::vector<std::int32_t> box_indices;      // 盒格点（flat 下标升序）
    std::vector<double> box_weights;            // 逐点 ΔV
    std::vector<double> box_mask;               // 逐点 mask（合成）
    std::vector<std::vector<std::int32_t>> local_rows; // 逐 rank 本地球内行（flat 升序）
    std::array<double, 3> center{1.8, 2.1, 2.0};
};

//: 逐 rank 本地球内行（按 wave 划分 owner 复算：并集棒表列 → 全网格棒 → stick_owner）。
std::vector<std::vector<std::int32_t>> rows_by_rank(const CpuCalculationContext& context,
                                                    const std::vector<std::int32_t>& rows) {
    const auto& part = context.partition_wave();
    const std::size_t grid_x = context.ngrid_x();
    const std::size_t grid_y = context.ngrid_y();
    const std::size_t grid_z = context.ngrid_z();
    std::vector<std::size_t> stick_owner(grid_x * grid_y, part.nrank);
    const std::span<const std::int32_t> columns = context.stick_columns_wave();
    for (std::size_t stick = 0; stick < part.ns_total; ++stick) {
        const std::size_t index_x = static_cast<std::size_t>(columns[2U * stick]);
        const std::size_t index_y = static_cast<std::size_t>(columns[2U * stick + 1U]);
        stick_owner[index_x * grid_y + index_y] = static_cast<std::size_t>(part.stick_owner[stick]);
    }
    std::vector<std::vector<std::int32_t>> by_rank(part.nrank);
    for (const std::int32_t row : rows) {
        const std::size_t flag = static_cast<std::size_t>(row) / grid_z;
        const std::size_t rank = stick_owner[flag];
        if (rank < part.nrank) {
            by_rank[rank].push_back(row);
        }
    }
    return by_rank;
}

void base_setup(Geometry& geometry, const std::array<double, 9>& lattice, double cutoff,
                const std::vector<double>& k_cart) {
    geometry.context.init(1);
    geometry.context.setup(std::span<const double>(lattice), cutoff,
                           std::span<const double>(k_cart));
    geometry.sides = geometry.context.ngrid_x();
    geometry.npt = geometry.sides * geometry.sides * geometry.sides;
    geometry.spacing = geometry.context.lattice()[0] / static_cast<double>(geometry.sides);
    geometry.reciprocal = TWO_PI / geometry.context.lattice()[0];
    geometry.rows = gamma_rows(geometry.sides, geometry.reciprocal, cutoff);
    geometry.row_pos.assign(geometry.npt, -1);
    geometry.vectors.resize(geometry.rows.size());
    for (std::size_t position = 0; position < geometry.rows.size(); ++position) {
        geometry.row_pos[geometry.rows[position]] = static_cast<std::int32_t>(position);
        geometry.vectors[position] =
            grid_vector(geometry.rows[position], geometry.sides, geometry.reciprocal);
    }
    geometry.local_rows = rows_by_rank(geometry.context, geometry.rows);
    // 交叉校验：按划分复算的本地行 == 核 `map_wave(0)` 的本地行（逐项）。
    const auto& wave = geometry.context.map_wave(0);
    const std::size_t rank = static_cast<std::size_t>(geometry.context.comm().rank());
    ASSERT_EQ(geometry.local_rows[rank].size(), wave.ngmax);
    for (std::size_t row = 0; row < wave.ngmax; ++row) {
        ASSERT_EQ(geometry.local_rows[rank][row], wave.g_index_glb[row]);
    }
}

//: 单盒 = `center` 处半径 `radius` 球内的全部网格点（无序卷绕：center 远离胞界）。
void build_box(Geometry& geometry, double radius) {
    const std::size_t sides = geometry.sides;
    const double step = geometry.spacing;
    geometry.box_indices.clear();
    for (std::size_t flat = 0; flat < geometry.npt; ++flat) {
        const std::array<double, 3> point =
            grid_point(static_cast<std::int32_t>(flat), sides, step);
        const double delta_x = point[0] - geometry.center[0];
        const double delta_y = point[1] - geometry.center[1];
        const double delta_z = point[2] - geometry.center[2];
        if (std::sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z) < radius) {
            geometry.box_indices.push_back(static_cast<std::int32_t>(flat));
        }
    }
    geometry.box_weights.assign(geometry.box_indices.size(), step * step * step);
    geometry.box_mask.resize(geometry.box_indices.size());
    for (std::size_t point = 0; point < geometry.box_indices.size(); ++point) {
        geometry.box_mask[point] = 0.5 + 0.3 * std::sin(0.9 * static_cast<double>(point) + 0.4);
    }
}

struct PlanTables {
    std::vector<std::int32_t> owner;
    std::vector<std::int32_t> offset;
};

//: 由密度划分（z-slab）复算点表：owner = 持有该 z 层的 rank，offset = 其 slab 内局部偏移
//: （`plane_local·nx·ny + iy·nx + ix`，x 最快；与 `_mpi/box_comm` 同式）。
PlanTables build_plan(const CpuCalculationContext& context,
                      const std::vector<std::int32_t>& indices) {
    const auto& part = context.partition_density();
    const std::size_t grid_x = context.ngrid_x();
    const std::size_t grid_y = context.ngrid_y();
    const std::size_t grid_z = context.ngrid_z();
    PlanTables plan;
    plan.owner.resize(indices.size());
    plan.offset.resize(indices.size());
    for (std::size_t point = 0; point < indices.size(); ++point) {
        const std::size_t flat = static_cast<std::size_t>(indices[point]);
        const std::size_t index_z = flat % grid_z;
        const std::size_t rest = flat / grid_z;
        const std::size_t index_y = rest % grid_y;
        const std::size_t index_x = rest / grid_y;
        std::size_t owner = 0U;
        for (std::size_t rank = 0; rank < part.nrank; ++rank) {
            if (index_z >= part.plane_start[rank] &&
                index_z < part.plane_start[rank] + part.nplane_per_rank[rank]) {
                owner = rank;
            }
        }
        plan.owner[point] = static_cast<std::int32_t>(owner);
        plan.offset[point] = static_cast<std::int32_t>(
            (index_z - part.plane_start[owner]) * (grid_x * grid_y) + index_y * grid_x + index_x);
    }
    return plan;
}

//: 装盒几何四表 + 通信计划两表（plan 槽 `mark_box_plan` 两次 ⇒ 就绪；同 E3/E5 setup 下推语义）。
void install_boxes(Geometry& geometry) {
    const std::vector<std::size_t> offsets = {0U, geometry.box_indices.size()};
    // wave-22/B1：盒自有格点 offsets（本测试只消费 legacy 几何，给最小合法表）。
    const std::vector<std::size_t> grid_offsets = {0U, 1U};
    geometry.context.prepare_boxes(offsets, grid_offsets, 0U);
    const std::span<double> grid = geometry.context.box_grid_indices();
    const std::span<double> weights = geometry.context.box_quadrature_weights();
    const std::span<double> mask = geometry.context.box_mask();
    ASSERT_EQ(grid.size(), geometry.box_indices.size());
    for (std::size_t point = 0; point < geometry.box_indices.size(); ++point) {
        grid[point] = static_cast<double>(geometry.box_indices[point]);
        weights[point] = geometry.box_weights[point];
        mask[point] = geometry.box_mask[point];
    }
    const PlanTables plan = build_plan(geometry.context, geometry.box_indices);
    const std::span<double> owner = geometry.context.box_plan_owner();
    const std::span<double> offset = geometry.context.box_plan_offset();
    ASSERT_EQ(owner.size(), plan.owner.size());
    for (std::size_t point = 0; point < plan.owner.size(); ++point) {
        owner[point] = static_cast<double>(plan.owner[point]);
        offset[point] = static_cast<double>(plan.offset[point]);
    }
    geometry.context.mark_box_plan(false);
    geometry.context.mark_box_plan(true);
    ASSERT_TRUE(geometry.context.box_plan_ready());
}

//: 组装 batch 线形（P=1 ⇒ `(nband, ng)` 二维；P>1 ⇒ rank 序分段 1-D 整块；同 `_wave_operand`）。
struct BatchBlock {
    std::vector<std::uint64_t> shape;
    std::vector<Complex> values;
};

BatchBlock make_batch(const Geometry& geometry, const std::vector<Complex>& canonical,
                      std::size_t nband) {
    const std::size_t ng = geometry.rows.size();
    BatchBlock block;
    if (geometry.context.comm().size() == 1) {
        block.shape = {static_cast<std::uint64_t>(nband), static_cast<std::uint64_t>(ng)};
        block.values = canonical;
        return block;
    }
    block.shape.assign(1U, static_cast<std::uint64_t>(nband * ng));
    block.values.reserve(nband * ng);
    for (const std::vector<std::int32_t>& local : geometry.local_rows) {
        for (std::size_t band = 0; band < nband; ++band) {
            for (const std::int32_t row : local) {
                block.values.push_back(
                    canonical[band * ng + static_cast<std::size_t>(geometry.row_pos[row])]);
            }
        }
    }
    return block;
}

std::vector<Complex> make_wavefunction(std::size_t nband, std::size_t ng) {
    std::vector<Complex> values(nband * ng);
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t position = 0; position < ng; ++position) {
            const double phase =
                0.31 * static_cast<double>(position + 1) * static_cast<double>(band + 1);
            values[band * ng + position] =
                0.4 * Complex(std::cos(phase), std::sin(phase)) + 0.1 * Complex(1.0, -0.5);
        }
    }
    return values;
}

// ---- 1. vloc 两 act 核：独立参照 ---------------------------------------------------------

double vloc_real_value(const std::array<double, 3>& point, double reciprocal) {
    return 1.0 + 0.5 * std::cos(reciprocal * point[0]) + 0.2 * std::cos(reciprocal * point[1]) +
           0.3 * std::sin(reciprocal * point[2]);
}

//: V_loc(G) 的解析系数：`V(r)=1+0.5cos(bx)+0.2cos(by)+0.3sin(bz)`（b = 2π/L）。
std::vector<Complex> analytic_vloc_g(std::size_t npt, std::size_t sides) {
    std::vector<Complex> values(npt, Complex{});
    const auto flat_of = [sides](std::size_t index_x, std::size_t index_y, std::size_t index_z) {
        return (index_x * sides + index_y) * sides + index_z;
    };
    values[flat_of(0U, 0U, 0U)] = Complex(1.0, 0.0);
    values[flat_of(1U, 0U, 0U)] = Complex(0.25, 0.0);
    values[flat_of(sides - 1U, 0U, 0U)] = Complex(0.25, 0.0);
    values[flat_of(0U, 1U, 0U)] = Complex(0.1, 0.0);
    values[flat_of(0U, sides - 1U, 0U)] = Complex(0.1, 0.0);
    values[flat_of(0U, 0U, 1U)] = Complex(0.0, -0.15);
    values[flat_of(0U, 0U, sides - 1U)] = Complex(0.0, 0.15);
    return values;
}

TEST(BoxKernels, VlocShortAndLongMatchIndependentReference) {
    Geometry geometry;
    base_setup(geometry, CELL_LATTICE, CUTOFF, {0.0, 0.0, 0.0});
    ASSERT_EQ(geometry.npt, 729U);
    ASSERT_EQ(geometry.rows.size(), 7U);
    build_box(geometry, TEST_RADIUS);
    install_boxes(geometry);
    geometry.context.prepare_potential();

    const std::vector<Complex> vloc_g = analytic_vloc_g(geometry.npt, geometry.sides);
    {
        const std::span<const std::int32_t> glb = geometry.context.map_density().g_index_glb;
        const std::span<Complex> local = geometry.context.vloc_g();
        ASSERT_EQ(local.size(), glb.size());
        for (std::size_t row = 0; row < local.size(); ++row) {
            local[row] = vloc_g[static_cast<std::size_t>(glb[row])];
        }
    }
    std::vector<double> mask_full(geometry.npt, 0.0);
    for (std::size_t point = 0; point < geometry.box_indices.size(); ++point) {
        mask_full[static_cast<std::size_t>(geometry.box_indices[point])] = geometry.box_mask[point];
    }
    std::vector<double> real_full(geometry.npt, 0.0);
    for (std::size_t flat = 0; flat < geometry.npt; ++flat) {
        real_full[flat] = vloc_real_value(
            grid_point(static_cast<std::int32_t>(flat), geometry.sides, geometry.spacing),
            geometry.reciprocal);
    }

    // ---- VLOC_LR：`V_lr(G) = V_loc(G) − FFT[V_loc(r)·m(r)]`（全网格 C-order 展平） ----
    const Outcome long_outcome =
        call_box(geometry.context, adm::OP_BOX_VLOC_LR, {unsigned_field(0)});
    if (geometry.context.comm().rank() == 0) {
        ASSERT_EQ(long_outcome.status, 0U) << long_outcome.message;
        const std::vector<Complex> reply =
            reply_complex(long_outcome, {static_cast<std::uint64_t>(geometry.npt)});
        std::vector<Complex> short_field(geometry.npt, Complex{});
        for (std::size_t flat = 0; flat < geometry.npt; ++flat) {
            short_field[flat] = Complex(mask_full[flat] * real_full[flat], 0.0);
        }
        const std::vector<Complex> short_g =
            dft_forward(short_field, geometry.sides, geometry.reciprocal, geometry.spacing);
        std::vector<Complex> expected(geometry.npt, Complex{});
        for (std::size_t flat = 0; flat < geometry.npt; ++flat) {
            expected[flat] = vloc_g[flat] - short_g[flat];
        }
        expect_close(reply, expected, TEST_TOL, "VLOC_LR vs analytic split");
    }

    // ---- VLOC_SR：`(V_loc(r)·m(r))·ψ(r)` → FFT → 球内规范行序（nband=2） ----
    constexpr std::size_t NBAND = 2;
    const std::vector<Complex> canonical = make_wavefunction(NBAND, geometry.rows.size());
    const BatchBlock batch = make_batch(geometry, canonical, NBAND);
    const std::vector<FieldValue> fields = {unsigned_field(0),
                                            complex_field(batch.shape, batch.values)};
    const Outcome short_outcome = call_box(geometry.context, adm::OP_BOX_VLOC_SR, fields);
    if (geometry.context.comm().rank() == 0) {
        ASSERT_EQ(short_outcome.status, 0U) << short_outcome.message;
        const std::vector<Complex> reply =
            reply_complex(short_outcome, {static_cast<std::uint64_t>(NBAND),
                                          static_cast<std::uint64_t>(geometry.rows.size())});
        std::vector<Complex> expected(NBAND * geometry.rows.size(), Complex{});
        for (std::size_t band = 0; band < NBAND; ++band) {
            std::vector<Complex> field(geometry.npt, Complex{});
            for (std::size_t flat = 0; flat < geometry.npt; ++flat) {
                const std::array<double, 3> point =
                    grid_point(static_cast<std::int32_t>(flat), geometry.sides, geometry.spacing);
                const Complex psi_value = psi_at(canonical, band, geometry.vectors, point);
                field[flat] = Complex(mask_full[flat] * real_full[flat], 0.0) * psi_value;
            }
            const std::vector<Complex> field_g =
                dft_forward(field, geometry.sides, geometry.reciprocal, geometry.spacing);
            for (std::size_t position = 0; position < geometry.rows.size(); ++position) {
                expected[band * geometry.rows.size() + position] = field_g[geometry.rows[position]];
            }
        }
        expect_close(reply, expected, TEST_TOL, "VLOC_SR vs direct DFT reference");
    }
}

// ---- 2. kb 两 act 核：独立参照 -----------------------------------------------------------

//: 常数 β(r)=1（径向表 r·f(r) = 节点 r 自身 ⇒ 样条恒 1；不引入插值近似）。
constexpr std::size_t KB_RANK = 4;

struct KbProblem {
    Geometry geometry;
    std::vector<Complex> projectors; // (ng, KB_RANK) 全局行序（= 规范球内行序）
    std::vector<double> coupling;    // (KB_RANK, KB_RANK) 单物种
    std::array<double, 3> box_center{1.8, 2.1, 2.0};
    std::vector<std::array<double, 3>> spherical_offsets;
    std::vector<double> spherical_weights;
};

void install_kb_tables(KbProblem& problem,
                       const std::vector<double>& nodes = {0.25, 0.5, 0.75, 1.0}) {
    Geometry& geometry = problem.geometry;
    std::vector<std::vector<int>> angular_by_species = {{0, 1}};
    std::vector<std::vector<int>> radial_indices = {{0, 0}};
    std::vector<std::size_t> radial_sizes = {4U};
    std::vector<std::uint8_t> presence = {0U};
    std::vector<std::int32_t> species_index = {0};
    const std::vector<int> angular_flat = {0, 1};
    std::vector<std::span<const int>> angular_spans;
    std::vector<std::span<const int>> radial_spans;
    for (std::size_t kappa = 0; kappa < angular_by_species.size(); ++kappa) {
        angular_spans.emplace_back(angular_by_species[kappa]);
        radial_spans.emplace_back(radial_indices[kappa]);
    }
    geometry.context.prepare_eigensolve(1U, 2U);
    geometry.context.prepare_kb(std::span<const int>(angular_flat), 1U);
    geometry.context.prepare_forces(1U, angular_spans, radial_sizes, presence, species_index, 12.0);
    geometry.context.prepare_pwproj(1U, angular_spans, radial_spans, radial_sizes);
    ASSERT_EQ(geometry.context.kb_rank(), KB_RANK);
    // 位置
    const std::span<double> positions = geometry.context.positions();
    ASSERT_EQ(positions.size(), 3U);
    positions[0] = problem.box_center[0];
    positions[1] = problem.box_center[1];
    positions[2] = problem.box_center[2];
    // 径向表：β(r)=1 ⇒ 表存 r·1 = 节点 r 自身；节点 4 个 ≥ NOT_A_KNOT 下界。
    const std::span<double> radius_table = geometry.context.pwproj_grid_radius(0);
    const std::span<double> weight_table = geometry.context.pwproj_grid_weights(0);
    const std::span<double> radial_table = geometry.context.pwproj_radial(0);
    ASSERT_EQ(radius_table.size(), nodes.size());
    ASSERT_EQ(weight_table.size(), nodes.size());
    ASSERT_EQ(radial_table.size(), 2U * nodes.size());
    for (std::size_t node = 0; node < nodes.size(); ++node) {
        radius_table[node] = nodes[node];
        weight_table[node] = 0.25;
        for (std::size_t channel = 0; channel < 2U; ++channel) {
            radial_table[channel * nodes.size() + node] = nodes[node];
        }
    }
    // 耦合 D（单物种 4×4 小块；push 面直推）
    problem.coupling.assign(KB_RANK * KB_RANK, 0.0);
    for (std::size_t target = 0; target < KB_RANK; ++target) {
        for (std::size_t source = 0; source < KB_RANK; ++source) {
            problem.coupling[target * KB_RANK + source] =
                0.2 * (target == source ? 2.0 : 1.0) +
                0.05 * static_cast<double>((target * 3U + source) % 4U);
        }
    }
    geometry.context.push_kb_c_block(0U, std::span<const double>(problem.coupling));
    // 投影子 P（全局规范行序）与 g_shifted（本地行）
    const std::size_t ng = geometry.rows.size();
    problem.projectors.assign(ng * KB_RANK, Complex{});
    for (std::size_t position = 0; position < ng; ++position) {
        for (std::size_t column = 0; column < KB_RANK; ++column) {
            const double real = 0.4 * std::cos(0.3 * static_cast<double>(position) +
                                               0.7 * static_cast<double>(column));
            const double imaginary = 0.4 * std::sin(0.5 * static_cast<double>(position) -
                                                    0.2 * static_cast<double>(column));
            problem.projectors[position * KB_RANK + column] = Complex(real, imaginary);
        }
    }
    const std::span<Complex> kb_p = geometry.context.kb_p(0);
    const auto& wave = geometry.context.map_wave(0);
    ASSERT_EQ(kb_p.size(), wave.ngmax * KB_RANK);
    const std::span<double> shifted = geometry.context.g_shifted(0);
    ASSERT_EQ(shifted.size(), 3U * wave.ngmax);
    for (std::size_t row = 0; row < wave.ngmax; ++row) {
        const std::int32_t flat = wave.g_index_glb[row];
        const std::size_t position = static_cast<std::size_t>(geometry.row_pos[flat]);
        for (std::size_t column = 0; column < KB_RANK; ++column) {
            kb_p[row * KB_RANK + column] = problem.projectors[position * KB_RANK + column];
        }
        const std::array<double, 3> vector = grid_vector(flat, geometry.sides, geometry.reciprocal);
        shifted[3U * row + 0U] = vector[0];
        shifted[3U * row + 1U] = vector[1];
        shifted[3U * row + 2U] = vector[2];
    }
}

//: 实球谐 y_{1m} 的手写解析式（convention 见 spherical_harmonic.h：y_{1,−1,0,+1} = c·(y,z,x)）。
double real_harmonic(int magnetic, const std::array<double, 3>& unit) {
    if (magnetic == -1) {
        return REAL_SPHERE_L1 * unit[1];
    }
    if (magnetic == 0) {
        return REAL_SPHERE_L1 * unit[2];
    }
    return REAL_SPHERE_L1 * unit[0];
}

//: 稠密参照：`(1/Ω)·P·(D·becp)`；入参 becp 为 `(nband, KB_RANK)`。
std::vector<Complex> kb_dense_reference(const KbProblem& problem, std::size_t nband,
                                        const std::vector<Complex>& becp) {
    const std::size_t ng = problem.geometry.rows.size();
    std::vector<Complex> projected(nband * KB_RANK, Complex{});
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t target = 0; target < KB_RANK; ++target) {
            Complex sum{};
            for (std::size_t source = 0; source < KB_RANK; ++source) {
                sum += problem.coupling[target * KB_RANK + source] * becp[band * KB_RANK + source];
            }
            projected[band * KB_RANK + target] = sum;
        }
    }
    const double inverse_volume = 1.0 / problem.geometry.context.volume();
    std::vector<Complex> result(nband * ng, Complex{});
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t position = 0; position < ng; ++position) {
            Complex sum{};
            for (std::size_t target = 0; target < KB_RANK; ++target) {
                sum += problem.projectors[position * KB_RANK + target] *
                       projected[band * KB_RANK + target];
            }
            result[band * ng + position] = sum * inverse_volume;
        }
    }
    return result;
}

//: l=0 列倒空间 fold：`becp[:,0] = Σ_pos conj(P[pos,0])·ψ[pos]`（全 rank 一致）。
void fill_zero_column_becp(const KbProblem& problem, const std::vector<Complex>& canonical,
                           std::size_t nband, std::vector<Complex>& becp) {
    const std::size_t ng = problem.geometry.rows.size();
    for (std::size_t band = 0; band < nband; ++band) {
        Complex sum{};
        for (std::size_t position = 0; position < ng; ++position) {
            sum +=
                std::conj(problem.projectors[position * KB_RANK]) * canonical[band * ng + position];
        }
        becp[band * KB_RANK] = sum;
    }
}

void expect_kb_box_case(const std::vector<double>& nodes, const std::string& label) {
    KbProblem problem;
    base_setup(problem.geometry, CELL_LATTICE, CUTOFF, {0.0, 0.0, 0.0});
    build_box(problem.geometry, TEST_RADIUS);
    install_boxes(problem.geometry);
    install_kb_tables(problem, nodes);
    problem.spherical_offsets = {
        {0.4, 0.1, 0.2},
        {-0.3, 0.2, 0.5},
        {0.1, -0.4, 0.3},
    };
    problem.spherical_weights = {0.02, 0.03, 0.04};
    if (nodes.front() == 0.0) {
        // 球格点含原子中心（r=0）：直接检验 β 样条与球谐在 r=0 求值无 NaN。
        problem.spherical_offsets.push_back({0.0, 0.0, 0.0});
        problem.spherical_weights.push_back(0.05);
    }
    std::vector<double> spherical_points;
    spherical_points.reserve(3U * problem.spherical_offsets.size());
    for (const std::array<double, 3>& offset : problem.spherical_offsets) {
        spherical_points.push_back(offset[0]);
        spherical_points.push_back(offset[1]);
        spherical_points.push_back(offset[2]);
    }
    problem.geometry.context.prepare_box_spherical(spherical_points, problem.spherical_weights);
    ASSERT_TRUE(problem.geometry.context.box_spherical_ready());

    constexpr std::size_t NBAND = 2;
    const std::size_t ng = problem.geometry.rows.size();
    const std::vector<Complex> canonical = make_wavefunction(NBAND, ng);
    const BatchBlock batch = make_batch(problem.geometry, canonical, NBAND);
    const std::vector<std::int32_t> species_index = {0};
    const std::vector<FieldValue> fields = {
        unsigned_field(0), complex_field(batch.shape, batch.values), int32_field(species_index)};

    // ---- KB_UNIFORM：盒格点（全局 FFT 网格）上的 l=1 投影 + l=0 倒空间 fold ----
    const Outcome uniform_outcome =
        call_box(problem.geometry.context, adm::OP_BOX_KB_UNIFORM, fields);
    if (problem.geometry.context.comm().rank() == 0) {
        ASSERT_EQ(uniform_outcome.status, 0U) << uniform_outcome.message;
        const std::vector<Complex> reply = reply_complex(
            uniform_outcome, {static_cast<std::uint64_t>(NBAND), static_cast<std::uint64_t>(ng)});
        std::vector<Complex> becp(NBAND * KB_RANK, Complex{});
        fill_zero_column_becp(problem, canonical, NBAND, becp);
        for (std::size_t point = 0; point < problem.geometry.box_indices.size(); ++point) {
            const std::size_t flat = static_cast<std::size_t>(problem.geometry.box_indices[point]);
            const std::array<double, 3> point_coord = grid_point(
                static_cast<std::int32_t>(flat), problem.geometry.sides, problem.geometry.spacing);
            std::array<double, 3> delta = {point_coord[0] - problem.box_center[0],
                                           point_coord[1] - problem.box_center[1],
                                           point_coord[2] - problem.box_center[2]};
            const double radius =
                std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
            for (double& component : delta) {
                component = radius > 0.0 ? component / radius : 0.0;
            }
            const double weight = problem.geometry.box_weights[point];
            for (std::size_t band = 0; band < NBAND; ++band) {
                const Complex psi_value =
                    psi_at(canonical, band, problem.geometry.vectors, point_coord);
                for (int magnetic = -1; magnetic <= 1; ++magnetic) {
                    const double value = real_harmonic(magnetic, delta); // β≡1
                    const std::size_t column = 1U + static_cast<std::size_t>(magnetic + 1);
                    becp[band * KB_RANK + column] += Complex(value, 0.0) * psi_value * weight;
                }
            }
        }
        const std::vector<Complex> expected = kb_dense_reference(problem, NBAND, becp);
        const std::string name = label + " KB_UNIFORM vs dense reference";
        expect_close(reply, expected, 1e-9, name.c_str());
    }

    // ---- KB_SPHERICAL：球格点上的 l=1 投影 + l=0 倒空间 fold（ψ 用 W4 谱求和） ----
    const Outcome spherical_outcome =
        call_box(problem.geometry.context, adm::OP_BOX_KB_SPHERICAL, fields);
    if (problem.geometry.context.comm().rank() == 0) {
        ASSERT_EQ(spherical_outcome.status, 0U) << spherical_outcome.message;
        const std::vector<Complex> reply = reply_complex(
            spherical_outcome, {static_cast<std::uint64_t>(NBAND), static_cast<std::uint64_t>(ng)});
        std::vector<Complex> becp(NBAND * KB_RANK, Complex{});
        fill_zero_column_becp(problem, canonical, NBAND, becp);
        for (std::size_t point = 0; point < problem.spherical_offsets.size(); ++point) {
            const std::array<double, 3> offset = problem.spherical_offsets[point];
            const double radius =
                std::sqrt(offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]);
            const std::array<double, 3> unit = {
                radius > 0.0 ? offset[0] / radius : 0.0,
                radius > 0.0 ? offset[1] / radius : 0.0,
                radius > 0.0 ? offset[2] / radius : 0.0};
            const std::array<double, 3> point_coord = {offset[0] + problem.box_center[0],
                                                       offset[1] + problem.box_center[1],
                                                       offset[2] + problem.box_center[2]};
            const double weight = problem.spherical_weights[point];
            for (std::size_t band = 0; band < NBAND; ++band) {
                const Complex psi_value =
                    psi_at(canonical, band, problem.geometry.vectors, point_coord);
                for (int magnetic = -1; magnetic <= 1; ++magnetic) {
                    const double value = real_harmonic(magnetic, unit); // β≡1
                    const std::size_t column = 1U + static_cast<std::size_t>(magnetic + 1);
                    becp[band * KB_RANK + column] += Complex(value, 0.0) * psi_value * weight;
                }
            }
        }
        const std::vector<Complex> expected = kb_dense_reference(problem, NBAND, becp);
        const std::string name = label + " KB_SPHERICAL vs dense reference";
        expect_close(reply, expected, 1e-9, name.c_str());
    }
}

TEST(BoxKernels, KbUniformAndSphericalMatchIndependentReference) {
    expect_kb_box_case({0.25, 0.5, 0.75, 1.0}, "r[0]>0");
}

TEST(BoxKernels, KbUniformAndSphericalFiniteAndCorrectAtZeroFirstNode) {
    // r[0]=0（ONCV/PseudoDojo 合法网格）：f(r)=r 表首点 0/0 曾致整条样条 NaN；l'Hôpital 取
    // f'(0)=1 ⇒ β 样条恒 1，两策略须与同一解析参照（β≡1）一致且无 NaN。
    expect_kb_box_case({0.0, 0.25, 0.5, 0.75}, "r[0]=0");
}

// ---- 3. 计划校验负例 ---------------------------------------------------------------------

TEST(BoxKernels, PlanValidationRejectsInconsistentTables) {
    Geometry geometry;
    base_setup(geometry, CELL_LATTICE, CUTOFF, {0.0, 0.0, 0.0});
    build_box(geometry, TEST_RADIUS);
    install_boxes(geometry);
    geometry.context.prepare_potential();
    const std::size_t nrank = static_cast<std::size_t>(geometry.context.comm().size());

    // ① owner 越界（= nrank）→ 计划自洽校验失败（可恢复 0x0101）。
    {
        const std::span<double> owner = geometry.context.box_plan_owner();
        for (double& value : owner) {
            value = static_cast<double>(nrank);
        }
        const Outcome outcome =
            call_box(geometry.context, adm::OP_BOX_VLOC_LR, {unsigned_field(0)});
        expect_status(geometry.context, outcome, adm::HOT_STATUS_BAD_REQUEST,
                      "plan owner transformed of range");
    }
    // ② owner 为负 / 非整数 / 超 f64 精确整数上界 → 计划表内容自洽校验失败（0x0101）。
    {
        const std::span<double> owner = geometry.context.box_plan_owner();
        for (const double bad : {-1.0, 0.5, 1.0e300}) {
            owner[0] = bad;
            const Outcome outcome =
                call_box(geometry.context, adm::OP_BOX_VLOC_LR, {unsigned_field(0)});
            expect_status(geometry.context, outcome, adm::HOT_STATUS_BAD_REQUEST,
                          "plan negative or non-integer owner");
        }
        owner[0] = 0.0;
    }
    // ③ 缺一张计划场（重新 prepare_boxes 重置就绪位；只 mark owner 一张）→ 缺槽 0x0100。
    {
        const std::vector<std::size_t> offsets = {0U, geometry.box_indices.size()};
        const std::vector<std::size_t> grid_offsets = {0U, 1U};
        geometry.context.prepare_boxes(offsets, grid_offsets, 0U);
        ASSERT_FALSE(geometry.context.box_plan_ready());
        geometry.context.mark_box_plan(false);
        ASSERT_FALSE(geometry.context.box_plan_ready());
        const Outcome outcome =
            call_box(geometry.context, adm::OP_BOX_VLOC_LR, {unsigned_field(0)});
        expect_status(geometry.context, outcome, adm::HOT_STATUS_NOT_READY, "plan half pushed");
    }
}

// ---- 4. 守卫负例：缺失 SETUP / PREPARE_* 组 ---------------------------------------------

void guard_setup(CpuCalculationContext& context) {
    context.init(1);
    const std::vector<double> k_cart = {0.0, 0.0, 0.0};
    context.setup(std::span<const double>(CELL_LATTICE), CUTOFF, std::span<const double>(k_cart));
}

std::vector<FieldValue> minimal_fields(std::uint32_t op) {
    if (op == adm::OP_BOX_VLOC_LR) {
        return {unsigned_field(0)};
    }
    if (op == adm::OP_BOX_VLOC_SR) {
        return {unsigned_field(0), complex_field({0}, {})};
    }
    return {unsigned_field(0), complex_field({0}, {}), int32_field({})};
}

void expect_all_unready(CpuCalculationContext& context) {
    for (const std::uint32_t op : {adm::OP_BOX_VLOC_SR, adm::OP_BOX_VLOC_LR, adm::OP_BOX_KB_UNIFORM,
                                   adm::OP_BOX_KB_SPHERICAL}) {
        const Outcome outcome = call_box(context, op, minimal_fields(op));
        expect_status(context, outcome, adm::HOT_STATUS_NOT_READY, "missing prepare group");
    }
}

TEST(BoxKernels, NotReadyGuardsRejectBeforeResidentPrepared) {
    // ① 只有 SETUP：四 op 全部 0x0100。
    {
        CpuCalculationContext context;
        guard_setup(context);
        expect_all_unready(context);
    }
    // ② 只 prepare_potential（无盒槽/计划）→ vloc 两 op 仍 0x0100。
    {
        CpuCalculationContext context;
        guard_setup(context);
        context.prepare_potential();
        for (const std::uint32_t op : {adm::OP_BOX_VLOC_SR, adm::OP_BOX_VLOC_LR}) {
            const Outcome outcome = call_box(context, op, minimal_fields(op));
            expect_status(context, outcome, adm::HOT_STATUS_NOT_READY, "boxes slot missing");
        }
    }
    // ③ 盒几何槽 + 计划就绪但无 potential → vloc 两 op 0x0100。
    {
        Geometry geometry;
        base_setup(geometry, CELL_LATTICE, CUTOFF, {0.0, 0.0, 0.0});
        build_box(geometry, TEST_RADIUS);
        install_boxes(geometry);
        for (const std::uint32_t op : {adm::OP_BOX_VLOC_SR, adm::OP_BOX_VLOC_LR}) {
            const Outcome outcome = call_box(geometry.context, op, minimal_fields(op));
            expect_status(geometry.context, outcome, adm::HOT_STATUS_NOT_READY,
                          "potential missing");
        }
    }
    // ④ 只 prepare_eigensolve + prepare_kb（无 forces/pwproj/boxes）→ kb 两 op 0x0100。
    {
        CpuCalculationContext context;
        guard_setup(context);
        context.prepare_eigensolve(1U, 2U);
        const std::vector<int> angular = {0, 1};
        context.prepare_kb(std::span<const int>(angular), 1U);
        for (const std::uint32_t op : {adm::OP_BOX_KB_UNIFORM, adm::OP_BOX_KB_SPHERICAL}) {
            const Outcome outcome = call_box(context, op, minimal_fields(op));
            expect_status(context, outcome, adm::HOT_STATUS_NOT_READY, "forces/pwproj missing");
        }
    }
}

// ---- 5. 阶段 A 边界（非 Γ / 非正交胞）→ 0x0101 -----------------------------------------

void install_trivial_boxes(CpuCalculationContext& context) {
    const std::vector<std::size_t> offsets = {0U, 1U};
    const std::vector<std::size_t> grid_offsets = {0U, 1U};
    context.prepare_boxes(offsets, grid_offsets, 0U);
    context.box_grid_indices()[0] = 0.0;
    context.box_quadrature_weights()[0] = 1.0;
    context.box_mask()[0] = 1.0;
    context.box_plan_owner()[0] = 0.0;
    context.box_plan_offset()[0] = 0.0;
    context.mark_box_plan(false);
    context.mark_box_plan(true);
    context.prepare_potential();
}

TEST(BoxKernels, StageABoundaryRejectsNonGammaAndTriclinic) {
    // 非 Γ 点（nk=2）：stage_a 先于任何解码/几何计算拒绝。
    {
        CpuCalculationContext context;
        context.init(1);
        const std::vector<double> k_cart = {0.0, 0.0, 0.0, 0.05, 0.0, 0.0};
        context.setup(std::span<const double>(CELL_LATTICE), CUTOFF,
                      std::span<const double>(k_cart));
        install_trivial_boxes(context);
        for (const std::uint32_t op : {adm::OP_BOX_VLOC_SR, adm::OP_BOX_VLOC_LR}) {
            const Outcome outcome = call_box(context, op, minimal_fields(op));
            expect_status(context, outcome, adm::HOT_STATUS_BAD_REQUEST, "non-Gamma rejected");
        }
    }
    // 非正交胞（非对角元 0.3）：orthogonal_lattice 判据（容差 1e-10）拒绝。
    {
        CpuCalculationContext context;
        context.init(1);
        const std::vector<double> k_cart = {0.0, 0.0, 0.0};
        context.setup(std::span<const double>(TRICLINIC_LATTICE), CUTOFF,
                      std::span<const double>(k_cart));
        install_trivial_boxes(context);
        for (const std::uint32_t op : {adm::OP_BOX_VLOC_SR, adm::OP_BOX_VLOC_LR}) {
            const Outcome outcome = call_box(context, op, minimal_fields(op));
            expect_status(context, outcome, adm::HOT_STATUS_BAD_REQUEST, "triclinic rejected");
        }
    }
}

// ---- 6. 请求形状/类型负例 ---------------------------------------------------------------

TEST(BoxKernels, MalformedRequestsRejectedWithBadRequest) {
    Geometry geometry;
    base_setup(geometry, CELL_LATTICE, CUTOFF, {0.0, 0.0, 0.0});
    build_box(geometry, TEST_RADIUS);
    install_boxes(geometry);
    geometry.context.prepare_potential();
    const std::size_t ng = geometry.rows.size();

    // ① VLOC_SR batch 元素数不为全局球长整数倍（P=1 形状不符 / P>1 总数不符）→ 0x0101。
    {
        const std::vector<FieldValue> fields = {
            unsigned_field(0), complex_field({static_cast<std::uint64_t>(ng + 1U)},
                                             std::vector<Complex>(ng + 1U, Complex{}))};
        const Outcome outcome = call_box(geometry.context, adm::OP_BOX_VLOC_SR, fields);
        expect_status(geometry.context, outcome, adm::HOT_STATUS_BAD_REQUEST, "bad batch count");
    }
    // ② 空批（nband=0）显式拒绝（0x0101）。
    {
        const std::vector<FieldValue> fields = {
            unsigned_field(0), complex_field({0U, static_cast<std::uint64_t>(ng)}, {})};
        const Outcome outcome = call_box(geometry.context, adm::OP_BOX_VLOC_SR, fields);
        expect_status(geometry.context, outcome, adm::HOT_STATUS_BAD_REQUEST, "empty batch");
    }
    // 字段数不符属协议错误（抛 RpcProtocolError；全 rank 一致）。
    {
        const std::vector<FieldValue> fields = {unsigned_field(0)};
        EXPECT_THROW(call_box(geometry.context, adm::OP_BOX_VLOC_SR, fields),
                     adm::RpcProtocolError);
    }

    // KB 负例需要完整 kb 驻留面。
    KbProblem problem;
    base_setup(problem.geometry, CELL_LATTICE, CUTOFF, {0.0, 0.0, 0.0});
    build_box(problem.geometry, TEST_RADIUS);
    install_boxes(problem.geometry);
    install_kb_tables(problem);
    const std::vector<double> guard_points = {0.0, 0.0, 0.5};
    const std::vector<double> guard_weights = {0.1};
    problem.geometry.context.prepare_box_spherical(guard_points, guard_weights);
    constexpr std::size_t NBAND = 2;
    const std::vector<Complex> canonical = make_wavefunction(NBAND, ng);
    const BatchBlock batch = make_batch(problem.geometry, canonical, NBAND);
    const FieldValue batch_field = complex_field(batch.shape, batch.values);
    // ③ species_index 长度 ≠ natom → 0x0101。
    {
        const std::vector<FieldValue> fields = {unsigned_field(0), batch_field,
                                                int32_field({0, 0})};
        const Outcome outcome = call_box(problem.geometry.context, adm::OP_BOX_KB_UNIFORM, fields);
        expect_status(problem.geometry.context, outcome, adm::HOT_STATUS_BAD_REQUEST,
                      "species_index wrong length");
    }
    // ④ species_index 值域越界（natom=1、nspecies=1 → 标签 1 非法）→ 0x0101。
    {
        const std::vector<FieldValue> fields = {unsigned_field(0), batch_field, int32_field({1})};
        const Outcome outcome = call_box(problem.geometry.context, adm::OP_BOX_KB_UNIFORM, fields);
        expect_status(problem.geometry.context, outcome, adm::HOT_STATUS_BAD_REQUEST,
                      "species_index transformed of range");
    }
    // ⑤ 球格点未 setup 的 KB_SPHERICAL → 0x0100（缺球格点槽）。
    {
        KbProblem plain;
        base_setup(plain.geometry, CELL_LATTICE, CUTOFF, {0.0, 0.0, 0.0});
        build_box(plain.geometry, TEST_RADIUS);
        install_boxes(plain.geometry);
        install_kb_tables(plain);
        const std::vector<Complex> plain_canonical = make_wavefunction(NBAND, ng);
        const BatchBlock plain_batch = make_batch(plain.geometry, plain_canonical, NBAND);
        const std::vector<FieldValue> fields = {
            unsigned_field(0), complex_field(plain_batch.shape, plain_batch.values),
            int32_field({0})};
        const Outcome outcome = call_box(plain.geometry.context, adm::OP_BOX_KB_SPHERICAL, fields);
        expect_status(plain.geometry.context, outcome, adm::HOT_STATUS_NOT_READY,
                      "spherical slot missing");
    }
}

} // namespace
