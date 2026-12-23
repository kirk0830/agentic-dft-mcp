#include <complex>
#include <cstddef>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <span>
#include <string>
#include <vector>

#include "adm/parallel/box_exchange.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/parallel/mpi_request.h"

#include "array_bridge.h"
#include "bindings.h"
#include "span_bridge.h"

namespace py = pybind11;

namespace adm::binding {
namespace {

// 一维 int32 输入（小盒点 owner 表）→ 值向量；dtype/维度不符即 Python 异常（不做隐式拷贝）。
std::vector<std::int32_t> int32_values(const py::handle& object, const char* name) {
    py::array array = checked_array(object, py::dtype::of<std::int32_t>(), name);
    if (array.ndim() != 1) {
        throw py::value_error(std::string(name) + " 必须是一维数组");
    }
    const auto* data = static_cast<const std::int32_t*>(array.data());
    return std::vector<std::int32_t>(data, data + array.size());
}

// 一维 int64 非负输入（box_offsets / point_offset）→ size_t 向量（负值即 ValueError）。
std::vector<std::size_t> size_values(const py::handle& object, const char* name) {
    py::array array = checked_array(object, py::dtype::of<std::int64_t>(), name);
    if (array.ndim() != 1) {
        throw py::value_error(std::string(name) + " 必须是一维数组");
    }
    const auto* data = static_cast<const std::int64_t*>(array.data());
    std::vector<std::size_t> values(static_cast<std::size_t>(array.size()), 0U);
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (data[index] < 0) {
            throw py::value_error(std::string(name) + " 不能含负值");
        }
        values[index] = static_cast<std::size_t>(data[index]);
    }
    return values;
}

// 单 rank 的 density slab 元素数（= nplane_local · ns_total；与 box_exchange 前置契约同式）。
std::size_t slab_elements_of(const CommunicationDomain& comm,
                             const FftGridRankPartition& slab_part) {
    const std::size_t rank = static_cast<std::size_t>(comm.rank());
    if (rank >= slab_part.nrank || slab_part.nplane_per_rank.size() != slab_part.nrank ||
        slab_part.irank != rank || slab_part.nrank != static_cast<std::size_t>(comm.size())) {
        throw py::value_error("slab_part 与 comm 不自洽（nrank/irank 须等于 comm 的 size/rank，"
                              "且 nplane_per_rank 表宽 = nrank）");
    }
    return slab_part.nplane_per_rank[rank] * slab_part.ns_total;
}

// Python 直接绑定路径的运行时计划校验（release 构建也生效；复用既有 noexcept 校验 free function，
// 不另写一套）。box_exchange 内部只剩 assert；直接绑定必须在这里挡掉越界计划，而不是让
// wfn_slab[plan.point_offset[p]] 越界读写。
void require_valid_box_plan(const FftGridRankPartition& slab_part, const BoxCommunicationPlan& plan,
                            std::span<const std::size_t> box_offsets, const char* what) {
    if (!is_box_plan_valid(plan, slab_part, box_offsets)) {
        throw py::value_error(std::string(what) +
                              " 计划与密度划分不自洽（box_offsets 须为 0 起前缀和且末项等于点数；"
                              "point_owner 值域 [0, nrank)；point_offset 须小于 owner slab 长度）");
    }
}

// ADR-0079 D2：绑定路径的 plan 只有全局两表（Python __init__ 不知 nrank/irank），而 alltoallv
// 消费 setup 期 int 派生表 ⇒ 在 exchange/校验前按 slab_part 的 (nrank, irank) 派生一份副本
// （非热路径；C++ server 路径在 field_io 解析处一次性派生）。
BoxCommunicationPlan plan_with_int_tables(const BoxCommunicationPlan& plan,
                                          const FftGridRankPartition& slab_part) {
    if (slab_part.nrank == 0U || slab_part.irank >= slab_part.nrank) {
        throw py::value_error("slab_part 的 nrank/irank 非法（无法派生计划 int 表）");
    }
    BoxCommunicationPlan prepared = plan;
    if (!derive_box_int_tables(prepared, slab_part.nrank, slab_part.irank)) {
        throw py::value_error("计划 int 派生表构建失败（point_owner 超出 nrank 或两全局表不等长）");
    }
    return prepared;
}

} // namespace

void expose_parallel(py::module_& scope) {
    scope.attr("has_mpi") = false; // 本扩展只从 serial 构建产出（ADR-0014：Python 侧 comm 为 mock）

    // T004：通讯域 RAII 句柄（owned 析构 free / borrowed 不动）。
    py::class_<CommunicationDomain>(
        scope, "CommunicationDomain",
        "T004：MPI 通讯域的 RAII 资源句柄 + domain-local rank/size。"
        "非 MPI 构建（本扩展）内部 mock 为 serial 单 rank：rank=0、size=1，不依赖 mpi.h。"
        "句柄只 RAII + trivial 查询，通信操作是 comm_ops 的 free function（ADR-0009）。")
        .def(py::init<>(), "borrowed：serial 构建下为单 rank 域。")
        .def_property_readonly("rank", &CommunicationDomain::rank, "domain-local rank。")
        .def_property_readonly("size", &CommunicationDomain::size, "domain-local rank 数。")
        .def("__repr__", [](const CommunicationDomain& cd) {
            return "<adm.parallel.CommunicationDomain rank=" + std::to_string(cd.rank()) +
                   " size=" + std::to_string(cd.size()) + ">";
        });

    scope.def("split_comm", &split_comm, py::arg("parent"), py::arg("color"), py::arg("key"),
              "域划分（setup 期调用，产物 owned）。serial 构建退化为单 rank。");
    scope.def("duplicate_comm", &duplicate_comm, py::arg("parent"),
              "复制通讯域（产物 owned）。serial 构建退化为单 rank。");

    // T008：非阻塞请求 RAII 句柄（serial 构建下恒为空请求）。
    py::class_<MpiRequest>(scope, "MpiRequest",
                           "T008：非阻塞 MPI 请求的 RAII 句柄（仅所有权）。"
                           "serial 构建下 isend/irecv 立即完成，句柄恒为空。")
        .def(py::init<>(), "空请求（已完成）。")
        .def_property_readonly("is_active", &MpiRequest::is_active, "请求是否仍在飞。")
        .def("wait", &MpiRequest::wait, "等待完成并把句柄置空；重复调用安全。");

    // T005：跨 rank 划分数学（plain data；每网格角色一实例）。
    auto wrapper = py::class_<FftGridRankPartition>(
        scope, "FftGridRankPartition",
        "T005：跨 rank 的 FFT 网格划分数学（stick + z-slab 合一）。零方法 plain data 记录，"
        "表成员以零拷贝 numpy 视图暴露（可写共享内存；不提供整体赋值以免已导出视图悬垂）。"
        "表的构造走 setup free function build_fft_partition_*。");
    wrapper.def(py::init<>())
        .def_readwrite("ns_total", &FftGridRankPartition::ns_total, "全局 stick 数。")
        .def_readwrite("nrank", &FftGridRankPartition::nrank, "池内 rank 数（per-rank 表宽度）。")
        .def_readwrite("irank", &FftGridRankPartition::irank, "本实例视角的池内 rank。")
        .def_readwrite("ns_local", &FftGridRankPartition::ns_local, "本 rank stick 数。")
        .def_readwrite("ng_local", &FftGridRankPartition::ng_local, "本 rank 平面波数。")
        .def_readwrite("nplane_local", &FftGridRankPartition::nplane_local, "本 rank z 层数。");

    expose_vector_field(wrapper, "stick_owner", &FftGridRankPartition::stick_owner,
                        "stick → owner rank（int32，长 ns_total）。");
    expose_vector_field(wrapper, "ns_per_rank", &FftGridRankPartition::ns_per_rank,
                        "每 rank stick 数（长 nrank）。");
    expose_vector_field(wrapper, "ng_per_rank", &FftGridRankPartition::ng_per_rank,
                        "每 rank 平面波数（长 nrank）。");
    expose_vector_field(wrapper, "nplane_per_rank", &FftGridRankPartition::nplane_per_rank,
                        "每 rank z 层数（长 nrank）。");
    expose_vector_field(wrapper, "plane_start", &FftGridRankPartition::plane_start,
                        "z-slab 起点前缀和（长 nrank）。");
    expose_vector_field(wrapper, "send_count", &FftGridRankPartition::send_count,
                        "倒→实 Alltoallv 发送计数（长 nrank）。");
    expose_vector_field(wrapper, "send_start", &FftGridRankPartition::send_start,
                        "倒→实 Alltoallv 发送前缀和（长 nrank）。");
    expose_vector_field(wrapper, "recv_count", &FftGridRankPartition::recv_count,
                        "倒→实 Alltoallv 接收计数（长 nrank）。");
    expose_vector_field(wrapper, "recv_start", &FftGridRankPartition::recv_start,
                        "倒→实 Alltoallv 接收前缀和（长 nrank）。");

    scope.def("build_fft_partition_balanced", &build_fft_partition_balanced, py::arg("stick_len"),
              py::arg("ngrid_z"), py::arg("nrank"), py::arg("irank"),
              "负载感知贪心划分：stick 按长度降序，逐根交给当前累计平面波数最少的 rank。");
    scope.def("build_fft_partition_contiguous", &build_fft_partition_contiguous,
              py::arg("stick_len"), py::arg("ngrid_z"), py::arg("nrank"), py::arg("irank"),
              "连续切段划分：按 stick 原序均分（只均衡 stick 数）。");
    scope.def("build_fft_partition_inherit", &build_fft_partition_inherit, py::arg("stick_len"),
              py::arg("parent_stick"), py::arg("smooth"), py::arg("ngrid_z"), py::arg("nrank"),
              py::arg("irank"),
              "密集网格继承光滑网格 stick 映射（-1 表示光滑网格没有的新 stick）。");
    // ADR-0079 D3：C++ 校验函数收 caller-owned 工作区（热路径零分配；Python 侧非热路径，
    // 由适配 lambda 临时分配并保持 Python 可见签名/行为不变）。
    scope.def(
        "is_fft_partition_valid",
        [](const FftGridRankPartition& part) {
            std::vector<std::size_t> ns_counted(part.nrank, 0U);
            return is_fft_partition_valid(part, ns_counted);
        },
        py::arg("part"),
        "debug 校验：表宽、owner 值域、计数与前缀和、Alltoallv 公式、本地标量自洽。");

    // wave-18/B1（ADR-0058 D4 阶段 B）：原子小盒 ↔ 实空间 slab 交换（C++ free function 绑定）。
    // 计划表由 Python 侧 `build_box_communication_plan` 建（纯数据）；这里只是 marshal 入口
    // 与 free function 的零拷贝暴露（serial 构建下 comm 为单 rank mock ⇒ 平凡本地拷贝）。
    auto plan_wrapper = py::class_<BoxCommunicationPlan>(
        scope, "BoxCommunicationPlan",
        "小盒通信计划的 C++ 侧载体（rank 无关的全局两张表）：`point_owner`（每点 slab owner "
        "rank）与 `point_offset`（每点在 owner slab 内的局部偏移）。表以零拷贝 numpy 视图暴露；"
        "构造走 `__init__(point_owner, point_offset)`。ADR-0079 D2 的 alltoallv int 派生表由 "
        "C++ 在 exchange/校验前按 slab_part 的 (nrank, irank) 派生（不进 Python 可见面）。");
    expose_vector_field(plan_wrapper, "point_owner", &BoxCommunicationPlan::point_owner,
                        "每点的 slab owner rank（int32，长 npoint）。");
    expose_vector_field(plan_wrapper, "point_offset", &BoxCommunicationPlan::point_offset,
                        "每点在 owner slab 内的局部偏移（uint64，长 npoint）。");
    plan_wrapper.def(py::init([](const py::handle& point_owner, const py::handle& point_offset) {
                         BoxCommunicationPlan plan;
                         plan.point_owner = int32_values(point_owner, "point_owner");
                         plan.point_offset = size_values(point_offset, "point_offset");
                         return plan;
                     }),
                     py::arg("point_owner"), py::arg("point_offset"),
                     "按两张全局表构造计划（逐元素拷贝；dtype/维度不符即异常）。");

    scope.def(
        "is_box_plan_valid",
        [](const FftGridRankPartition& slab_part, const BoxCommunicationPlan& plan,
           const py::handle& box_offsets) {
            // 计划 int 派生表（ADR-0079 D2）不在 Python 可见面：校验前按 slab_part 派生。
            const BoxCommunicationPlan prepared = plan_with_int_tables(plan, slab_part);
            return is_box_plan_valid(prepared, slab_part, size_values(box_offsets, "box_offsets"));
        },
        py::arg("slab_part"), py::arg("plan"), py::arg("box_offsets"),
        "debug 校验：两表等长、box_offsets 前缀和自洽、owner 值域、offset 不超出 owner slab。");

    scope.def(
        "exchange_slab_to_box",
        [](const CommunicationDomain& comm, const FftGridRankPartition& slab_part,
           const BoxCommunicationPlan& plan, const py::handle& wfn_slab,
           const py::handle& box_buffer, const py::handle& box_offsets) {
            const std::size_t local = slab_elements_of(comm, slab_part);
            const std::span<const std::complex<double>> slab =
                const_flat_span<std::complex<double>>(wfn_slab, "wfn_slab", local);
            std::span<std::complex<double>> buffer = mutable_flat_span<std::complex<double>>(
                box_buffer, "box_buffer", plan.point_owner.size());
            const std::vector<std::size_t> offsets = size_values(box_offsets, "box_offsets");
            const BoxCommunicationPlan prepared = plan_with_int_tables(plan, slab_part);
            require_valid_box_plan(slab_part, prepared, offsets, "exchange_slab_to_box");
            // ADR-0079 P3：绑定路径非热路径 ⇒ cursor scratch 逐调用分配（沿 plan_with_int_tables
            // 先例披露；C++ server 路径用 context per-session 槽）。
            std::vector<std::size_t> cursor(slab_part.nrank, 0U);
            {
                py::gil_scoped_release release;
                exchange_slab_to_box(comm, slab_part, prepared, slab, buffer, offsets, cursor);
            }
        },
        py::arg("comm"), py::arg("slab_part"), py::arg("plan"), py::arg("wfn_slab"),
        py::arg("box_buffer"), py::arg("box_offsets"),
        "正向 slab→小盒：每 rank 取回全部盒的拼接值（`box_buffer` 须恰 npoint 元素）。"
        "内部只经 comm_ops 的 alltoallv；serial 构建退化为本地拷贝。");

    scope.def(
        "exchange_box_to_slab",
        [](const CommunicationDomain& comm, const FftGridRankPartition& slab_part,
           const BoxCommunicationPlan& plan, const py::handle& box_buffer,
           const py::handle& box_offsets, const py::handle& wfn_slab) {
            const std::vector<std::size_t> offsets = size_values(box_offsets, "box_offsets");
            const std::span<const std::complex<double>> buffer =
                const_flat_span<std::complex<double>>(box_buffer, "box_buffer",
                                                      plan.point_owner.size());
            const std::size_t local = slab_elements_of(comm, slab_part);
            std::span<std::complex<double>> slab =
                mutable_flat_span<std::complex<double>>(wfn_slab, "wfn_slab", local);
            const BoxCommunicationPlan prepared = plan_with_int_tables(plan, slab_part);
            require_valid_box_plan(slab_part, prepared, offsets, "exchange_box_to_slab");
            // ADR-0079 P3：绑定路径非热路径 ⇒ cursor scratch 逐调用分配（同
            // exchange_slab_to_box）。
            std::vector<std::size_t> cursor(slab_part.nrank, 0U);
            {
                py::gil_scoped_release release;
                exchange_box_to_slab(comm, slab_part, prepared, buffer, offsets, slab, cursor);
            }
        },
        py::arg("comm"), py::arg("slab_part"), py::arg("plan"), py::arg("box_buffer"),
        py::arg("box_offsets"), py::arg("wfn_slab"),
        "反向 小盒→slab（累加语义 +=）：把每盒值搬回 slab owner；重叠盒共享偏移自动累加。");
}

} // namespace adm::binding
