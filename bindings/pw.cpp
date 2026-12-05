#include <complex>
#include <cstddef>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "abk/core/buffer.h"
#include "abk/pw/planewave_parallel_mapping.h"

#include "array_bridge.h"
#include "bindings.h"

namespace py = pybind11;

namespace abk::binding {

void expose_pw(py::module_& scope) {
    // T003：每 k 点已枚举平面波索引集（纯索引/映射；不含物理量、不含划分）。
    auto wrapper = py::class_<PlanewaveParallelMapping>(
        scope, "PlanewaveParallelMapping",
        "T003：每 k 点截断内的已枚举索引集与本地映射。布局 [ik*ngmax + ig]（k 外、本地 G 连续），"
        "有效长度由 ng_per_k 标出，尾部 padding 不做变长偏移表。"
        "**只装索引**：不含动能对角 (G+k)²、不含 rank 划分（那是 T005）。");
    wrapper
        .def(py::init(
                 [](std::size_t nk, std::size_t ngmax, std::vector<std::size_t> ng_per_k,
                    std::vector<std::int32_t> g_miller_index, std::vector<std::int32_t> g_index_glb,
                    std::vector<std::int32_t> g_index_fft, std::vector<std::int32_t> g_index_grid) {
                     // 忠实聚合一填字段（表在构造期一次成形，之后只以零拷贝视图共享内存，
                     // 因此不存在"替换 vector 让已导出视图悬垂"的窗口）。
                     PlanewaveParallelMapping map;
                     map.nk = nk;
                     map.ngmax = ngmax;
                     map.ng_per_k = std::move(ng_per_k);
                     map.g_miller_index = std::move(g_miller_index);
                     map.g_index_glb = std::move(g_index_glb);
                     map.g_index_fft = std::move(g_index_fft);
                     map.g_index_grid = std::move(g_index_grid);
                     return map;
                 }),
             py::arg("nk") = 0, py::arg("ngmax") = 0, py::arg("ng_per_k") = py::tuple(),
             py::arg("g_miller_index") = py::tuple(), py::arg("g_index_glb") = py::tuple(),
             py::arg("g_index_fft") = py::tuple(), py::arg("g_index_grid") = py::tuple(),
             "按字段构造索引集（合法性请用 is_mapping_valid 校验）。")
        .def_readwrite("nk", &PlanewaveParallelMapping::nk, "k 点数。")
        .def_readwrite("ngmax", &PlanewaveParallelMapping::ngmax,
                       "每 k 行宽 = 本 rank 本地平面波数上界。");

    expose_vector_field(wrapper, "ng_per_k", &PlanewaveParallelMapping::ng_per_k,
                        "每 k 截断内本 rank 平面波数（长 nk）。");
    expose_vector_field(wrapper, "g_miller_index", &PlanewaveParallelMapping::g_miller_index,
                        "整数网格指标 (ix,iy,iz)，平铺长 nk*ngmax*3（可 reshape）。");
    expose_vector_field(wrapper, "g_index_glb", &PlanewaveParallelMapping::g_index_glb,
                        "本地 G → 全局 G 序号（int32，平铺长 nk*ngmax）。");
    expose_vector_field(wrapper, "g_index_fft", &PlanewaveParallelMapping::g_index_fft,
                        "本地 G → stick 内 FFT 位置 stick*ngrid_z+iz（平铺长 nk*ngmax）。");
    expose_vector_field(wrapper, "g_index_grid", &PlanewaveParallelMapping::g_index_grid,
                        "本地 G → 实空间网格线性位置（x 最快，平铺长 nk*ngmax）。");

    scope.def("pw_row_offset", &pw_row_offset, py::arg("map"), py::arg("ik"),
              "第 ik 个 k 的 per-k 表行起点（ik*ngmax）。");
    scope.def("is_mapping_valid", &is_mapping_valid, py::arg("map"),
              "debug 校验：表尺寸与 ng_per_k ≤ ngmax 等内部不变量。");
    scope.def("mapping_fits_partition", &mapping_fits_partition, py::arg("map"), py::arg("part"),
              "debug 校验：本 k 集本地平面波上界不超过划分给本 rank 的平面波数。");

    // buffer_covers_wfc 是模板 free function：按 ADR-0014 的两类标量各绑定一次，由参数类型分派。
    scope.def(
        "buffer_covers_wfc",
        [](const Buffer<double>& buf, const PlanewaveParallelMapping& map, std::size_t nb,
           std::size_t npol) { return buffer_covers_wfc(buf, map, nb, npol); },
        py::arg("buffer"), py::arg("map"), py::arg("nb"), py::arg("npol"),
        "系数 buffer 是否覆盖 [nk][nb][npol][ngmax] 布局（buffer/索引/划分三独立参数）；"
        "本重载接受 float64 buffer。");
    scope.def(
        "buffer_covers_wfc",
        [](const Buffer<std::complex<double>>& buf, const PlanewaveParallelMapping& map,
           std::size_t nb, std::size_t npol) { return buffer_covers_wfc(buf, map, nb, npol); },
        py::arg("buffer"), py::arg("map"), py::arg("nb"), py::arg("npol"),
        "同上；本重载接受 complex128 buffer（波函数系数）。");
}

} // namespace abk::binding
