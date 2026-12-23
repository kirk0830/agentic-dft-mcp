#include "adm/fft/fft_kernel.h"

#include <algorithm>
#include <cassert>
#include <limits>

#include "adm/fft/fft_transpose.h"

namespace adm {
namespace {

// plan 槽位（见头文件的排布说明）：0=正向平面内、1=正向 z、2=逆向平面内、3=逆向 z。
constexpr std::size_t PLAN_FORWARD_PLANE = 0;
constexpr std::size_t PLAN_FORWARD_Z = 1;
constexpr std::size_t PLAN_BACKWARD_PLANE = 2;
constexpr std::size_t PLAN_BACKWARD_Z = 3;

// FFTW 的长度/批次数/stride 都是 int：超限是硬边界（2^31 元素级网格），显式拒绝而非静默截断。
int checked_int(std::size_t value) noexcept {
    assert(value <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
    return static_cast<int>(value);
}

// 平面内 (x,y) 的批量 rank=2 plan：一个 batch = 一个 z 平面（nx·ny 连续元素，x 最快），
// dist = nx·ny 使批量沿 z 方向等差递进——这正是 rank=1 单批做不到的那一步（见头文件）。
// FFTW 的多维数组是行主序、**n[0] 最外层（变化最慢）**，故维度须按 {ny, nx} 传，
// 才能对上 slab 的 iy*nx+ix（x 最快）索引序；配上 istride=1 的自然嵌入即逐平面 fftn。
fftw_plan make_plane_plan(std::size_t ngrid_x, std::size_t ngrid_y, std::size_t nplane_local,
                          std::complex<double>* data, int sign) {
    if (ngrid_x == 0 || ngrid_y == 0 || nplane_local == 0 || data == nullptr) {
        return nullptr;
    }
    int length_int[2] = {checked_int(ngrid_y), checked_int(ngrid_x)};
    // std::complex<double> 与 fftw_complex(double[2]) 布局兼容（C++11 起有保证，FFTW 手册明确
    // 允许这种互转），故不引入第二套复数类型，Buffer 仍是唯一的存储类型（T006）。
    auto* buffer = reinterpret_cast<fftw_complex*>(data);
    const int batch_step = checked_int(ngrid_x * ngrid_y);
    return fftw_plan_many_dft(2, length_int, checked_int(nplane_local), buffer, nullptr, 1,
                              batch_step, buffer, nullptr, 1, batch_step, sign, FFTW_ESTIMATE);
}

// rank=1 的批量 1D plan（in/out 同一数组 = 原地变换；复数原地不需要 padding）。
// z 方向：n=nz、stride=1、dist=nz（stick 布局 [row][iz] 里 iz 连续）、howmany = ns_local，
// 块起点随棒递增 nz，是等差批，故 rank=1 单批够用。
fftw_plan make_stick_plan(std::size_t length, std::size_t howmany, std::complex<double>* data,
                          int sign) {
    if (length == 0 || howmany == 0 || data == nullptr) {
        return nullptr; // 该方向无数据可动（零棒 rank 的 z 方向）：槽位置空，变换处跳过
    }
    int length_int[1] = {checked_int(length)};
    auto* buffer = reinterpret_cast<fftw_complex*>(data);
    return fftw_plan_many_dft(1, length_int, checked_int(howmany), buffer, nullptr, 1,
                              checked_int(length), buffer, nullptr, 1, checked_int(length), sign,
                              FFTW_ESTIMATE);
}

// 两个变换共用的 debug 前置条件（转置层的 map/part/sticks 一致性由转置自己再查一遍）。
void assert_kernel_arguments(const CommunicationDomain& cd, const FftGridRankPartition& part,
                             const PlanewaveParallelMapping& map, std::size_t ngrid_x,
                             std::size_t ngrid_y, std::size_t ngrid_z,
                             std::span<std::size_t> count_scratch) {
    assert(cd.size() == static_cast<int>(part.nrank) && "通讯域大小必须等于划分的 rank 数");
    assert(cd.rank() == static_cast<int>(part.irank) && "实例视角必须是通讯域里的本 rank");
    assert(is_fft_kernel_valid(part, map, ngrid_x, ngrid_y, ngrid_z, count_scratch));
}

} // namespace

std::size_t fft_transpose_scratch_count(const FftGridRankPartition& part,
                                        std::size_t ngrid_z) noexcept {
    return std::max(part.ns_total * part.nplane_local, part.ns_local * ngrid_z);
}

bool is_fft_kernel_valid(const FftGridRankPartition& part, const PlanewaveParallelMapping& map,
                         std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                         std::span<std::size_t> count_scratch) noexcept {
    if (!is_fft_partition_valid(part, count_scratch) || !mapping_fits_partition(map, part)) {
        return false;
    }
    if (ngrid_x == 0 || ngrid_y == 0 || ngrid_z == 0) {
        return false;
    }
    // z-slab 连续切段要求每 rank 至少一层（与 Python 参考的 nrank > nz 拒绝一致）。
    if (part.nrank > ngrid_z || part.nplane_local == 0) {
        return false;
    }
    // 单带单 k：多 k 需要每 k 一份实空间流，归后续批量卡；nk==0 只在无本地系数时合法。
    if (map.nk > 1) {
        return false;
    }
    return map.nk == 1 || part.ng_local == 0;
}

void make_fft_plans(std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                    std::size_t nplane_local, std::size_t ns_local,
                    Buffer<std::complex<double>>& slab_work,
                    Buffer<std::complex<double>>& stick_work, Buffer<fftw_plan>& plans) {
    assert(plans.size() == FFT_PLAN_COUNT && "plan 缓存必须恰好 FFT_PLAN_COUNT 个槽位");
    assert(ngrid_x > 0 && ngrid_y > 0 && ngrid_z > 0);
    assert(nplane_local > 0 && "每 rank 至少一个 z 平面（nrank ≤ nz）");
    assert(slab_work.size() == nplane_local * ngrid_x * ngrid_y && "slab 工作缓冲长度不符");
    assert(stick_work.size() == ns_local * ngrid_z && "stick 工作缓冲长度不符");

    destroy_fft_plans(plans); // 同一 Buffer 重建：先释放旧 plan，不泄漏

    for (const int sign : {FFTW_FORWARD, FFTW_BACKWARD}) {
        const std::size_t plane_slot =
            sign == FFTW_FORWARD ? PLAN_FORWARD_PLANE : PLAN_BACKWARD_PLANE;
        const std::size_t z_slot = sign == FFTW_FORWARD ? PLAN_FORWARD_Z : PLAN_BACKWARD_Z;
        plans.data()[plane_slot] =
            make_plane_plan(ngrid_x, ngrid_y, nplane_local, slab_work.data(), sign);
        plans.data()[z_slot] = make_stick_plan(ngrid_z, ns_local, stick_work.data(), sign);
    }
    assert(plans.data()[PLAN_FORWARD_PLANE] != nullptr &&
           plans.data()[PLAN_BACKWARD_PLANE] != nullptr);
    assert((plans.data()[PLAN_FORWARD_Z] != nullptr) == (ns_local > 0));
    assert((plans.data()[PLAN_BACKWARD_Z] != nullptr) == (ns_local > 0));
}

void destroy_fft_plans(Buffer<fftw_plan>& plans) noexcept {
    for (std::size_t slot = 0; slot < plans.size(); ++slot) {
        if (plans.data()[slot] != nullptr) {
            fftw_destroy_plan(plans.data()[slot]);
            plans.data()[slot] = nullptr;
        }
    }
}

void fft_grid_to_g(const CommunicationDomain& cd, const FftGridRankPartition& part,
                   const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
                   std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
                   std::span<const std::complex<double>> field_grid,
                   std::span<std::complex<double>> field_g, Buffer<std::complex<double>>& slab_work,
                   Buffer<std::complex<double>>& stick_work, Buffer<std::complex<double>>& send_buf,
                   Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
                   std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
                   std::span<std::size_t> count_scratch) {
    assert_kernel_arguments(cd, part, map, ngrid_x, ngrid_y, ngrid_z, count_scratch);
    const std::size_t npt_plane = ngrid_x * ngrid_y;
    const std::size_t npt = npt_plane * ngrid_z;
    assert(field_grid.size() == part.nplane_local * npt_plane &&
           "输入 slab 长须为 nplane_local·nx·ny");
    assert(field_g.size() >= map.nk * map.ngmax && "输出系数缓冲须覆盖 [nk][ngmax]");
    assert(slab_work.size() == part.nplane_local * npt_plane && "slab 工作缓冲长度不符");
    assert(stick_work.size() == part.ns_local * ngrid_z && "stick 工作缓冲长度不符");
    assert(send_buf.size() >= fft_transpose_scratch_count(part, ngrid_z) && "send scratch 太小");
    assert(recv_buf.size() >= fft_transpose_scratch_count(part, ngrid_z) && "recv scratch 太小");
    assert(plans.size() == FFT_PLAN_COUNT && "plan 缓存槽位数不符");
    assert(plans.data()[PLAN_FORWARD_PLANE] != nullptr);
    assert((plans.data()[PLAN_FORWARD_Z] != nullptr) == (part.ns_local > 0));

    // 1) 输入拷进工作缓冲（plan 绑定工作缓冲的地址，故变换原地进行）。
    std::copy_n(field_grid.begin(), field_grid.size(), slab_work.data());
    // 2) 平面内 (x,y) 批量变换（本 rank 全平面，无通信；球外列一并变换，随后被丢弃）。
    fftw_execute(plans.data()[PLAN_FORWARD_PLANE]);
    // 3) 转置 slab→stick（每方向恰好一次 alltoallv；零棒 rank 也进集合）。
    transpose_slab_to_stick(
        cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
        std::span<const std::complex<double>>(slab_work.data(), slab_work.size()),
        std::span<std::complex<double>>(stick_work.data(), stick_work.size()), send_buf, recv_buf,
        taken_scratch, locals_scratch, count_scratch);
    // 4) z 批量 1D 正向（整条棒长 nz）。
    if (part.ns_local > 0) {
        fftw_execute(plans.data()[PLAN_FORWARD_Z]);
    }
    // 5) 球内系数散射到本地系数序并除以 npt（球外恒 0，不输出）。
    const double scale = 1.0 / static_cast<double>(npt);
    for (std::size_t ik = 0; ik < map.nk; ++ik) {
        const std::size_t row = pw_row_offset(map, ik);
        for (std::size_t ig = 0; ig < map.ng_per_k[ik]; ++ig) {
            const auto position = static_cast<std::size_t>(map.g_index_fft[row + ig]);
            field_g[row + ig] = stick_work.data()[position] * scale;
        }
    }
}

void fft_g_to_grid(const CommunicationDomain& cd, const FftGridRankPartition& part,
                   const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
                   std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
                   std::span<const std::complex<double>> field_g,
                   std::span<std::complex<double>> field_grid,
                   Buffer<std::complex<double>>& slab_work,
                   Buffer<std::complex<double>>& stick_work, Buffer<std::complex<double>>& send_buf,
                   Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
                   std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
                   std::span<std::size_t> count_scratch) {
    assert_kernel_arguments(cd, part, map, ngrid_x, ngrid_y, ngrid_z, count_scratch);
    const std::size_t npt_plane = ngrid_x * ngrid_y;
    assert(field_g.size() >= map.nk * map.ngmax && "输入系数缓冲须覆盖 [nk][ngmax]");
    assert(field_grid.size() == part.nplane_local * npt_plane &&
           "输出 slab 长须为 nplane_local·nx·ny");
    assert(slab_work.size() == part.nplane_local * npt_plane && "slab 工作缓冲长度不符");
    assert(stick_work.size() == part.ns_local * ngrid_z && "stick 工作缓冲长度不符");
    assert(send_buf.size() >= fft_transpose_scratch_count(part, ngrid_z) && "send scratch 太小");
    assert(recv_buf.size() >= fft_transpose_scratch_count(part, ngrid_z) && "recv scratch 太小");
    assert(plans.size() == FFT_PLAN_COUNT && "plan 缓存槽位数不符");
    assert(plans.data()[PLAN_BACKWARD_PLANE] != nullptr);
    assert((plans.data()[PLAN_BACKWARD_Z] != nullptr) == (part.ns_local > 0));

    // 1) stick 缓冲整块清零：球内系数随后散射进来，球外整列按基组约定恒 0（与串行语义一致）。
    std::fill_n(stick_work.data(), stick_work.size(), std::complex<double>{});
    for (std::size_t ik = 0; ik < map.nk; ++ik) {
        const std::size_t row = pw_row_offset(map, ik);
        for (std::size_t ig = 0; ig < map.ng_per_k[ik]; ++ig) {
            const auto position = static_cast<std::size_t>(map.g_index_fft[row + ig]);
            stick_work.data()[position] = field_g[row + ig];
        }
    }
    // 2) z 批量 1D 逆向（逆变换从这里开始，与正向镜像）。
    if (part.ns_local > 0) {
        fftw_execute(plans.data()[PLAN_BACKWARD_Z]);
    }
    // 3) 转置 stick→slab（球外整列回填 0，供平面内逆向变换消费）。
    transpose_stick_to_slab(
        cd, part, map, ngrid_x, ngrid_y, ngrid_z, stick_columns,
        std::span<const std::complex<double>>(stick_work.data(), stick_work.size()),
        std::span<std::complex<double>>(slab_work.data(), slab_work.size()), send_buf, recv_buf,
        taken_scratch, locals_scratch, count_scratch);
    // 4) 平面内 (x,y) 批量逆向；FFTW_BACKWARD 无归一 ⇒ 两次逆变换合起来就是 npt·ifftn，
    //    与 Python 参考的“ifftn 后乘 npt”逐字等价，故此处**不再乘 npt**。
    fftw_execute(plans.data()[PLAN_BACKWARD_PLANE]);
    // 5) 写回调用方（无额外缩放）。
    std::copy_n(slab_work.data(), field_grid.size(), field_grid.begin());
}

} // namespace adm
