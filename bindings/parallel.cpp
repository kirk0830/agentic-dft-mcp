#include <cstddef>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>

#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/parallel/mpi_request.h"

#include "array_bridge.h"
#include "bindings.h"

namespace py = pybind11;

namespace adm::binding {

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
    scope.def("is_fft_partition_valid", &is_fft_partition_valid, py::arg("part"),
              "debug 校验：表宽、owner 值域、计数与前缀和、Alltoallv 公式、本地标量自洽。");
}

} // namespace adm::binding
