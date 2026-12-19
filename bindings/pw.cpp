#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/math/cubic_spline.h"
#include "adm/parallel/communication_domain.h"
#include "adm/pw/box_cache.h"
#include "adm/pw/box_fft.h"
#include "adm/pw/box_spectral.h"
#include "adm/pw/box_quadrature.h"
#include "adm/pw/grid_interpolate.h"
#include "adm/pw/planewave_parallel_mapping.h"
#include "adm/pw/spectral_sum.h"

#include "array_bridge.h"
#include "bindings.h"
#include "span_bridge.h"

namespace py = pybind11;

namespace adm::binding {
namespace {

using Complex = std::complex<double>;

// 每盒点集：(npt, 3) C 连续 float64 → 平铺 span（3·npt）。零拷贝；逐项查维度/连续性。
std::vector<std::span<const double>> box_points(const py::handle& sequence, const char* name) {
    if (!py::isinstance<py::list>(sequence) && !py::isinstance<py::tuple>(sequence)) {
        throw py::type_error(std::string(name) +
                             " 必须是 list 或 tuple（逐项 (npt, 3) numpy 数组）");
    }
    const py::sequence items = py::reinterpret_borrow<py::sequence>(sequence);
    std::vector<std::span<const double>> spans;
    spans.reserve(static_cast<std::size_t>(items.size()));
    for (const py::handle& item : items) {
        py::array array = checked_array(item, py::dtype::of<double>(), name);
        if (array.ndim() != 2 || array.shape(1) != 3) {
            throw py::value_error(std::string(name) + " 的每一项必须是 (npt, 3) 二维数组");
        }
        spans.push_back(
            {static_cast<const double*>(array.data()), static_cast<std::size_t>(array.size())});
    }
    return spans;
}

// 标量档探测（dtype 单一维分派）：返回 0 = float64、1 = complex128、-1 = 空表（无标量可依）。
// 逐项校验由后续 const_flat_spans 完成；此处只看首项 dtype，拒绝隐式转换。
int sequence_scalar_kind(const py::handle& sequence, const char* name) {
    if (!py::isinstance<py::list>(sequence) && !py::isinstance<py::tuple>(sequence)) {
        throw py::type_error(std::string(name) + " 必须是 list 或 tuple（逐项 numpy 数组）");
    }
    const py::sequence items = py::reinterpret_borrow<py::sequence>(sequence);
    if (items.size() == 0) {
        return -1;
    }
    const py::handle first = items[0];
    if (!py::isinstance<py::array>(first)) {
        throw py::type_error(std::string(name) + " 的每一项必须是 numpy 数组");
    }
    const py::array array = py::reinterpret_borrow<py::array>(first);
    if (array.dtype().is(py::dtype::of<double>())) {
        return 0;
    }
    if (array.dtype().is(py::dtype::of<Complex>())) {
        return 1;
    }
    throw py::type_error(std::string(name) +
                         " 的 dtype 必须是 float64 或 complex128（不做隐式转换）");
}

// f_values 与 g_values 必须同标量档（float64 或 complex128）；两表皆空按 float64 档（空批）。
bool scalar_is_complex(const py::handle& f_values, const py::handle& g_values) {
    const int f_kind = sequence_scalar_kind(f_values, "f_values");
    const int g_kind = sequence_scalar_kind(g_values, "g_values");
    if (f_kind >= 0 && g_kind >= 0 && f_kind != g_kind) {
        throw py::type_error("f_values 与 g_values 的 dtype 必须一致（float64 或 complex128）");
    }
    return f_kind == 1 || g_kind == 1;
}

template <typename Scalar>
py::array_t<Scalar> integrate_scalar(const BoxQuadrature& quadrature, const py::handle& points,
                                     const py::handle& weights, const py::handle& f_values,
                                     const py::handle& g_values) {
    const std::vector<std::span<const double>> point_spans = box_points(points, "points");
    const std::vector<std::span<const double>> weight_spans =
        const_flat_spans<double>(weights, "weights");
    const std::vector<std::span<const Scalar>> f_spans =
        const_flat_spans<Scalar>(f_values, "f_values");
    const std::vector<std::span<const Scalar>> g_spans =
        const_flat_spans<Scalar>(g_values, "g_values");
    if (point_spans.size() != weight_spans.size() || f_spans.size() != weight_spans.size() ||
        g_spans.size() != weight_spans.size()) {
        throw py::value_error(
            "points/weights/f_values/g_values 的盒数必须一致（实际 " +
            std::to_string(point_spans.size()) + "/" + std::to_string(weight_spans.size()) + "/" +
            std::to_string(f_spans.size()) + "/" + std::to_string(g_spans.size()) + "）");
    }
    std::vector<BoxQuadratureView<Scalar>> boxes(weight_spans.size());
    for (std::size_t box_index = 0; box_index < boxes.size(); ++box_index) {
        boxes[box_index] =
            BoxQuadratureView<Scalar>{point_spans[box_index], weight_spans[box_index],
                                      f_spans[box_index], g_spans[box_index]};
    }
    py::array_t<Scalar> results = zeroed_array<Scalar>(boxes.size());
    const std::span<const BoxQuadratureView<Scalar>> box_span(boxes);
    const std::span<Scalar> result_span(results.mutable_data(), boxes.size());
    {
        py::gil_scoped_release release;
        integrate_boxes(quadrature, box_span, result_span);
    }
    return results;
}

// 3D 网格值入参（wave-21/W2）：(nx, ny, nz) C 连续 float64 或 complex128（零拷贝借用；
// dtype 单一维分派——不做隐式转换，list 一律拒绝，与 checked_array 同口径）。
struct GridValuesView {
    py::array array;
    //: 标量档：0 = float64（实场）、1 = complex128（复场）；由 values 的 dtype 导出（D10）。
    int scalar_kind = 0;
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
};

GridValuesView grid_values_view(const py::handle& object) {
    if (!py::isinstance<py::array>(object)) {
        throw py::type_error("values 必须是 numpy 数组（不接受 list，避免隐式拷贝）");
    }
    py::array array = py::reinterpret_borrow<py::array>(object);
    GridValuesView view;
    if (array.dtype().is(py::dtype::of<double>())) {
        view.scalar_kind = 0;
    } else if (array.dtype().is(py::dtype::of<Complex>())) {
        view.scalar_kind = 1;
    } else {
        throw py::type_error("values 的 dtype 必须是 float64 或 complex128（不做隐式转换）");
    }
    if ((array.flags() & py::array::c_style) == 0) {
        throw py::value_error("values 必须是 C 连续（零拷贝契约）");
    }
    if (array.ndim() != 3) {
        throw py::value_error("values 必须是 (nx, ny, nz) 三维数组");
    }
    view.ngrid_x = static_cast<std::size_t>(array.shape(0));
    view.ngrid_y = static_cast<std::size_t>(array.shape(1));
    view.ngrid_z = static_cast<std::size_t>(array.shape(2));
    view.array = std::move(array);
    return view;
}


// ---- wave-22/B3（ADR-0064 D6.3/D6.5）：盒局域 FFT / NUFFT 绑定的几何四表组装 ----------------
// 四表入参：origin/spacing/shape = (box_count·3,) C 连续 float64（shape 精确整数语义），
// offsets = (box_count+1,) C 连续 int64（前缀和）。零拷贝借用；offsets 拷成 size_t 小表（O(box_count)）。
struct BoxGridBinding {
    py::array origin;
    py::array spacing;
    py::array shape;
    py::array offsets;
    std::vector<std::size_t> offsets_vec;

    BoxGridSpec geometry() const {
        BoxGridSpec grids;
        grids.origin = {static_cast<const double*>(origin.data()),
                        static_cast<std::size_t>(origin.size())};
        grids.spacing = {static_cast<const double*>(spacing.data()),
                         static_cast<std::size_t>(spacing.size())};
        grids.shape = {static_cast<const double*>(shape.data()),
                       static_cast<std::size_t>(shape.size())};
        grids.offsets = {offsets_vec.data(), offsets_vec.size()};
        return grids;
    }
};

BoxGridBinding box_grid_binding(const py::handle& origin_handle, const py::handle& spacing_handle,
                                const py::handle& shape_handle, const py::handle& offsets_handle) {
    BoxGridBinding binding;
    binding.origin = checked_array(origin_handle, py::dtype::of<double>(), "origin");
    binding.spacing = checked_array(spacing_handle, py::dtype::of<double>(), "spacing");
    binding.shape = checked_array(shape_handle, py::dtype::of<double>(), "shape");
    binding.offsets = checked_array(offsets_handle, py::dtype::of<std::int64_t>(), "offsets");
    for (const py::array* table : {&binding.origin, &binding.spacing, &binding.shape,
                                   &binding.offsets}) {
        if (table->ndim() != 1) {
            throw py::value_error(
                "box grids: origin/spacing/shape/offsets 须为一维数组（展平 (box_count·3,) / (box_count+1,)）");
        }
    }
    if (binding.offsets.size() < 1) {
        throw py::value_error("box grids: offsets 至少 1 项（box_count+1）");
    }
    const std::size_t box_count = static_cast<std::size_t>(binding.offsets.size() - 1);
    for (const py::array* table : {&binding.origin, &binding.spacing, &binding.shape}) {
        if (static_cast<std::size_t>(table->size()) != box_count * 3U) {
            throw py::value_error("box grids: origin/spacing/shape 长度须为 box_count·3");
        }
    }
    const auto* input_offsets = static_cast<const std::int64_t*>(binding.offsets.data());
    binding.offsets_vec.resize(static_cast<std::size_t>(binding.offsets.size()));
    for (std::size_t index = 0; index < binding.offsets_vec.size(); ++index) {
        if (input_offsets[index] < 0) {
            throw py::value_error("box grids: offsets 不得含负值（前缀和）");
        }
        binding.offsets_vec[index] = static_cast<std::size_t>(input_offsets[index]);
    }
    return binding;
}

std::size_t box_grid_total_points(const BoxGridBinding& grids) {
    return grids.offsets_vec.back();
}

void require_flat_input(const py::array& array, const char* name, std::size_t rows,
                        std::size_t cols) {
    const std::size_t expected = rows * cols;
    if (static_cast<std::size_t>(array.size()) != expected) {
        throw py::value_error(std::string(name) + " 元素数须为 " + std::to_string(rows) + "×" +
                              std::to_string(cols) + "（收到 " +
                              std::to_string(array.size()) + "）");
    }
    if (array.ndim() == 1) {
        return;
    }
    if (array.ndim() == 2 && static_cast<std::size_t>(array.shape(0)) == rows &&
        static_cast<std::size_t>(array.shape(1)) == cols) {
        return;
    }
    throw py::value_error(std::string(name) + " 须为 (rows, cols) 二维或等元素数一维数组");
}

py::array_t<std::int64_t> padded_shapes_array(const BoxSpectral& spectral) {
    const std::span<const std::size_t> shapes = spectral.padded_shapes();
    const std::size_t box_count = spectral.box_count();
    py::array_t<std::int64_t> result(
        std::vector<py::ssize_t>{static_cast<py::ssize_t>(box_count), 3});
    std::int64_t* values = result.mutable_data();
    for (std::size_t index = 0; index < shapes.size(); ++index) {
        values[index] = static_cast<std::int64_t>(shapes[index]);
    }
    return result;
}


} // namespace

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

    // wave-21/W1（ADR-0060 D2/D11）：格点无关的批量加权内积核。Integrator 式句柄持通讯域引用
    // （keep_alive 保活）+ free function integrate_boxes；入参零拷贝、出参新数组、计算段放 GIL。
    py::class_<BoxQuadrature>(
        scope, "BoxQuadrature",
        "盒求积的 Integrator 式资源句柄（ADR-0060 D11）：只持 CommunicationDomain 引用"
        "（非拥有，keep_alive 保活），领域行为是 free function integrate_boxes。"
        "句柄不承诺跨 clean/重 setup 存活。")
        .def(
            py::init<const CommunicationDomain&>(), py::arg("comm"), py::keep_alive<1, 2>(),
            "用通讯域构造（serial 构建下为单 rank mock 域；被引用域须活过句柄，keep_alive 保证）。")
        .def_property_readonly("domain", &BoxQuadrature::domain,
                               py::return_value_policy::reference_internal,
                               "所持通讯域引用（非拥有；返回同一 Python 对象）。");

    scope.def(
        "integrate_boxes",
        [](const BoxQuadrature& quadrature, const py::handle& points, const py::handle& weights,
           const py::handle& f_values, const py::handle& g_values) -> py::object {
            if (scalar_is_complex(f_values, g_values)) {
                return integrate_scalar<Complex>(quadrature, points, weights, f_values, g_values);
            }
            return integrate_scalar<double>(quadrature, points, weights, f_values, g_values);
        },
        py::arg("quadrature"), py::arg("points"), py::arg("weights"), py::arg("f_values"),
        py::arg("g_values"),
        "格点无关的批量加权内积：results[box] = Σ conj(f)·g·w（**共轭第一参数**）。\n"
        "points = list[(npt, 3) float64]、weights = list[(npt,) float64]、f_values/g_values =\n"
        "list[(npt,) float64 或 complex128，两表同档]；四表盒数一致且逐盒点数一致（核内校验，\n"
        "不符 ValueError）。点坐标只做点数一致性校验（内积与坐标无关，格点构造归 setup）。\n"
        "入参零拷贝借用（checked_array：非 numpy / dtype 不符 / 非 C 连续即异常，不隐式拷贝）；\n"
        "返回**新分配**的 (box_count,) 数组（float64 或 complex128，与环境 rank 数无关：MPI 轨结果\n"
        "全 rank 可见）。计算段释放 GIL；主机线程按 OMP_NUM_THREADS（thread_policy 配额出口），\n"
        "不接受线程数形参。");

    // wave-21/W2（ADR-0060 D2/D10/D11）：周期均匀 3D 网格 → 任意目标点的批量插值核。
    // 构建/求值分离（句柄建样条一次、free function 反复求值）；入参零拷贝、出参新数组、
    // 计算段放 GIL（构造期建表与求值两处）；本地核（无 MPI 通信）。
    py::class_<PeriodicGridInterpolator>(
        scope, "PeriodicGridInterpolator",
        "周期均匀 3D 网格场的批量插值句柄（构建/求值分离）：构造期建一次 CubicSpline3D 系数表"
        "（pad+wrap 值周期 + NOT_A_KNOT），之后可反复交给 interpolate_points 求值。"
        "values 为 (nx, ny, nz) C 连续数组：float64 ⇒ 实场（1 张表），complex128 ⇒ 复场"
        "（实/虚部分别建表、分别插值再合成）。cell 为 (3,3) float64 C 连续（行 = 晶格矢，"
        "Bohr；frac = r·cell⁻¹ 规约 [0,1)）。每轴点数须 ≥ 3；形状/dtype/连续性不符即异常。"
        "句柄拥有自己的系数表（构造后改/删输入数组不影响句柄）；周期只作用在函数值上，"
        "缝处导数不连续（需要导数连续的调用方不得用本核）。本核无 MPI 通信。")
        .def(py::init([](const py::handle& values, const py::handle& cell) {
                 const GridValuesView view = grid_values_view(values);
                 const std::span<const double> cell_values =
                     const_matrix_span<double>(cell, "cell", 3U, 3U);
                 const std::size_t value_count = static_cast<std::size_t>(view.array.size());
                 std::unique_ptr<PeriodicGridInterpolator> interpolator;
                 if (view.scalar_kind == 1) {
                     const std::span<const Complex> complex_values(
                         static_cast<const Complex*>(view.array.data()), value_count);
                     {
                         py::gil_scoped_release release;
                         interpolator = std::make_unique<PeriodicGridInterpolator>(
                             complex_values, view.ngrid_x, view.ngrid_y, view.ngrid_z, cell_values);
                     }
                 } else {
                     const std::span<const double> real_values(
                         static_cast<const double*>(view.array.data()), value_count);
                     {
                         py::gil_scoped_release release;
                         interpolator = std::make_unique<PeriodicGridInterpolator>(
                             real_values, view.ngrid_x, view.ngrid_y, view.ngrid_z, cell_values);
                     }
                 }
                 return interpolator;
             }),
             py::arg("values"), py::arg("cell"),
             "按网格值与晶格矢构造（values (nx,ny,nz) float64/complex128 C 连续；cell (3,3) "
             "float64 C 连续，行 = 晶格矢 Bohr）。每轴点数 < 3 / 形状不符 / cell 奇异（det = 0）"
             "或含非有限分量 → ValueError；dtype 不符 / 非 numpy / 非 C 连续 → TypeError/"
             "ValueError（不隐式拷贝）。建表段释放 GIL。")
        .def_property_readonly("ngrid_x", &PeriodicGridInterpolator::ngrid_x, "x 轴网格点数。")
        .def_property_readonly("ngrid_y", &PeriodicGridInterpolator::ngrid_y, "y 轴网格点数。")
        .def_property_readonly("ngrid_z", &PeriodicGridInterpolator::ngrid_z, "z 轴网格点数。")
        .def_property_readonly("component_count", &PeriodicGridInterpolator::component_count,
                               "样条分量数：1 = 实场（float64 values），2 = 复场（complex128 "
                               "values，[实部, 虚部]）。");

    scope.def(
        "interpolate_points",
        [](const PeriodicGridInterpolator& interpolator, const py::handle& points) -> py::object {
            const py::array points_array = checked_array(points, py::dtype::of<double>(), "points");
            if (points_array.ndim() != 2 || points_array.shape(1) != 3) {
                throw py::value_error("points 必须是 (n, 3) 的二维 float64 数组");
            }
            const std::size_t point_count = static_cast<std::size_t>(points_array.shape(0));
            const std::span<const double> coordinates(
                static_cast<const double*>(points_array.data()), 3U * point_count);
            if (interpolator.component_count() == 2U) {
                py::array_t<Complex> results = zeroed_array<Complex>(point_count);
                const std::span<Complex> output(results.mutable_data(), point_count);
                {
                    py::gil_scoped_release release;
                    interpolate_points(interpolator, coordinates, output);
                }
                return results;
            }
            py::array_t<double> results = zeroed_array<double>(point_count);
            const std::span<double> output(results.mutable_data(), point_count);
            {
                py::gil_scoped_release release;
                interpolate_points(interpolator, coordinates, output);
            }
            return results;
        },
        py::arg("interpolator"), py::arg("points"),
        "批量插值：返回 (n,) 新分配数组，dtype 随句柄标量档（实场 float64 / 复场 complex128，"
        "复场 (n,) complex128 的内存布局即 (n,2) 实虚交错）。points 为 (n, 3) C 连续 float64 "
        "笛卡尔坐标（Bohr，零拷贝借用）；分数坐标 frac = r·cell⁻¹ 规约 [0,1)（值周期；缝处"
        "导数不连续）。n = 0 为空批；形状/dtype/连续性不符即异常。计算段释放 GIL；主机线程按 "
        "OMP_NUM_THREADS（thread_policy 配额出口），不接受线程数形参；本核无 MPI 通信。");

    // wave-22/B2a（ADR-0064 D6.5）：几何量插值 stencil（W2 Hermite 数学扩展；与 evaluate 共享
    // 同一 Hermite 基）。目标点集 → (n, 64) Hermite 权 + (n, 64) int64 pad+wrap 表节点偏移。
    scope.def(
        "build_interpolation_stencil",
        [](const py::handle& points, std::size_t ngrid_x, std::size_t ngrid_y,
           std::size_t ngrid_z, const py::handle& cell) -> py::tuple {
            py::array points_array = checked_array(points, py::dtype::of<double>(), "points");
            if (points_array.ndim() != 2 || points_array.shape(1) != 3) {
                throw py::value_error("points 必须是 (n, 3) 的二维 float64 数组（Bohr）");
            }
            const std::size_t point_count = static_cast<std::size_t>(points_array.shape(0));
            const std::span<const double> coordinates(
                static_cast<const double*>(points_array.data()), 3U * point_count);
            const std::span<const double> cell_values =
                const_matrix_span<double>(cell, "cell", 3U, 3U);
            const std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(point_count), 64};
            py::array_t<double> weights(shape);
            py::array_t<std::int64_t> offsets(shape);
            {
                py::gil_scoped_release release;
                build_interpolation_stencil(
                    coordinates, point_count, ngrid_x, ngrid_y, ngrid_z, cell_values,
                    std::span<double>(weights.mutable_data(), 64U * point_count),
                    std::span<std::int64_t>(offsets.mutable_data(), 64U * point_count));
            }
            return py::make_tuple(weights, offsets);
        },
        py::arg("points"), py::arg("ngrid_x"), py::arg("ngrid_y"), py::arg("ngrid_z"),
        py::arg("cell"),
        "目标点集 → 插值 stencil：返回 (weights (n, 64) float64, offsets (n, 64) int64)。\n"
        "points = (n, 3) C 连续 float64 笛卡尔坐标（Bohr）；cell = (3,3) float64 行主序（行 = 晶格矢）；\n"
        "ngrid_x/y/z = 网格每轴点数（≥ 3）。列序 k = node_slot·8 + table_index（见头文件\n"
        "grid_interpolate.h）；offsets 是 W2 pad+wrap 表（每轴 ngrid_axis + 1 节点）的 C-order 偏移；\n"
        "消费 = Σ_k weights[p,k]·table[k % 8][offsets[p,k]]（table = CubicSpline3D 的 Hermite 表），\n"
        "与 W2 interpolate_points 逐点一致（实测 ≤ 1e-15）。本地核（无 MPI 通信）；计算段释放 GIL；\n"
        "尺寸不符 / 每轴点数 < 3 / cell 奇异或非有限 ⇒ ValueError。");

    // wave-22/B2b（ADR-0064 D6.5 / 设计问 5.1）：短程径向势的径向傅里叶变换核（S1 v_sr 样条
    // 消费；setup 求积，禁每 act 求积）。v̂_sr(q) = 4π∫₀^{rc} v_sr(r)·sinc(qr)·r²dr。
    scope.def(
        "calc_short_radial_fourier",
        [](const CubicSpline1D& short_spline, const py::handle& nodes, double cutoff_radius,
           const py::handle& q_values) -> py::array_t<double> {
            py::array node_array = checked_array(nodes, py::dtype::of<double>(), "nodes");
            if (node_array.ndim() != 1) {
                throw py::value_error("nodes 须为一维 float64 数组（样条径向节点，Bohr）");
            }
            py::array q_array = checked_array(q_values, py::dtype::of<double>(), "q_values");
            if (q_array.ndim() != 1) {
                throw py::value_error("q_values 须为一维 float64 数组（Bohr⁻¹）");
            }
            const std::span<const double> node_span(
                static_cast<const double*>(node_array.data()),
                static_cast<std::size_t>(node_array.size()));
            const std::span<const double> q_span(static_cast<const double*>(q_array.data()),
                                                 static_cast<std::size_t>(q_array.size()));
            py::array_t<double> results = zeroed_array<double>(q_span.size());
            const std::span<double> output(results.mutable_data(), q_span.size());
            {
                py::gil_scoped_release release;
                calc_short_radial_fourier(short_spline, node_span, cutoff_radius, q_span, output);
            }
            return results;
        },
        py::arg("short_spline"), py::arg("nodes"), py::arg("cutoff_radius"), py::arg("q_values"),
        "短程径向势 v_sr 的径向傅里叶变换：v̂_sr(q) = 4π ∫₀^{rc} v_sr(r)·sinc(q·r)·r² dr\n"
        "（sinc(x) = sin(x)/x，sinc(0) = 1）。消费 S1 v_sr 三次样条（单通道 NOT_A_KNOT；nodes =\n"
        "其径向节点表）；积分按样条节点分面板、每面板 8 点 Gauss–Legendre（rc 落在节点之间则\n"
        "末面板裁到 rc）。返回与 q_values 同长的新分配 float64 数组。\n"
        "显式拒绝（ValueError）：样条非单通道 / nodes 长与样条节点数不符 / 节点数 < 4 /\n"
        "cutoff_radius 非有限或 ≤ 0 / 非一维数组。计算段释放 GIL；本地核（无 MPI 通信）。");

    // wave-21/W4（ADR-0063 D3、ADR-0060 D2/D10/D11）：任意点集波函数取值核
    // ψ(r_p)=Σ_G c_G·e^{iG·r}（无 1/√Ω）。入参零拷贝借用、出参新数组、计算段放 GIL；
    // 本地核（无 MPI 通信；OMP 点块并行、每点对 G 顺序归约 ⇒ 逐位与线程数无关）。
    // 校验顺序：先造参/校验（形状、dtype、连续性、ng 一致）再放 GIL；释放区内不触 Python 对象。
    scope.def(
        "spectral_sum",
        [](const py::handle& coefficients, const py::handle& g_vectors,
           const py::handle& points) -> py::array_t<Complex> {
            py::array coefficients_array =
                checked_array(coefficients, py::dtype::of<Complex>(), "coefficients");
            if (coefficients_array.ndim() != 2) {
                throw py::value_error("coefficients 必须是 (nbands, ng) 的二维 complex128 数组");
            }
            const std::size_t nbands = static_cast<std::size_t>(coefficients_array.shape(0));
            const std::size_t ng = static_cast<std::size_t>(coefficients_array.shape(1));
            py::array g_array = checked_array(g_vectors, py::dtype::of<double>(), "g_vectors");
            if (g_array.ndim() != 2 || g_array.shape(1) != 3) {
                throw py::value_error(
                    "g_vectors 必须是 (ng, 3) 的二维 float64 数组（G+k，Bohr⁻¹）");
            }
            if (static_cast<std::size_t>(g_array.shape(0)) != ng) {
                throw py::value_error("g_vectors 的行数须等于 coefficients 的 ng（实际 " +
                                      std::to_string(g_array.shape(0)) + " vs " +
                                      std::to_string(ng) + "）");
            }
            py::array points_array = checked_array(points, py::dtype::of<double>(), "points");
            if (points_array.ndim() != 2 || points_array.shape(1) != 3) {
                throw py::value_error("points 必须是 (n, 3) 的二维 float64 数组（Bohr）");
            }
            const std::size_t npoints = static_cast<std::size_t>(points_array.shape(0));
            py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, npoints);
            const std::span<const Complex> coefficient_span(
                static_cast<const Complex*>(coefficients_array.data()), nbands * ng);
            const std::span<const double> vector_span(static_cast<const double*>(g_array.data()),
                                                      3U * ng);
            const std::span<const double> point_span(
                static_cast<const double*>(points_array.data()), 3U * npoints);
            const std::span<Complex> result_span(results.mutable_data(), nbands * npoints);
            {
                py::gil_scoped_release release;
                spectral_sum(coefficient_span, nbands, ng, vector_span, point_span, npoints,
                             result_span);
            }
            return results;
        },
        py::arg("coefficients"), py::arg("g_vectors"), py::arg("points"),
        "任意点集波函数取值 ψ_b(r_p)=Σ_G c_{b,G}·exp(+i G·r_p)（无 1/√Ω；与 "
        "adm.scf.planewave.fft_g_to_grid 逆变换同相位约定）。\n"
        "coefficients = (nbands, ng) complex128、g_vectors = (ng, 3) float64（G+k 笛卡尔矢量，"
        "Bohr⁻¹，G 行序 = 调用方给定、核不重排）、points = (n, 3) float64（Bohr）；返回**新分配** "
        "(nbands, n) complex128 数组（results[b, p]）。\n"
        "入参零拷贝借用（checked_array：非 numpy / dtype 不符 / 非 C 连续即异常，不隐式拷贝；"
        "形状不符 ValueError）。空批语义：nbands = 0 或 n = 0 ⇒ 空数组；ng = 0 ⇒ 全零输出。\n"
        "核内按点块切分相位矩阵（块上限常量 ≈ 2e6 complex128 ≈ 32 MB，内存预算有界，禁无界"
        "临时大数组）；主机线程按 OMP_NUM_THREADS（thread_policy 配额出口），不接受线程数形参；"
        "点块并行 + 每点对 G 顺序归约 ⇒ 结果与线程数逐位无关。计算段释放 GIL；本核无 MPI 通信。");
    // ---- wave-22/B3（ADR-0064 D6.3/D6.5）：盒局域 3D FFT 核（BoxFft 句柄 + 批量正/逆变换）----
    // 复用既有 fft_kernel.h（唯一 FFT 机器）；plan 缓存 setup prepare 一次、同值重 prepare 不重建；
    // OMP 盒×带并行、逐位与线程数/rank 数无关；本核无 MPI 通信。
    py::class_<BoxFft>(
        scope, "BoxFft",
        "盒局域 3D FFT 的 Integrator 式 RAII 句柄（ADR-0060 D11）：持 CommunicationDomain 引用"
        "（非拥有，keep_alive 保活）+ 每盒 FFT plan 缓存（prepare 一次）。不持用户数据、无领域"
        "方法；plan/工作缓冲是不透明 C++ 对象，不进 Field 数据面。")
        .def(py::init<const CommunicationDomain&>(), py::arg("comm"), py::keep_alive<1, 2>(),
             "用通讯域构造（serial 构建下为单 rank mock 域；被引用域须活过句柄，keep_alive 保证）。")
        .def_property_readonly("domain", &BoxFft::domain,
                               py::return_value_policy::reference_internal,
                               "所持通讯域引用（非拥有；返回同一 Python 对象）。")
        .def(
            "prepare",
            [](BoxFft& box_fft, const py::handle& origin, const py::handle& spacing,
               const py::handle& shape, const py::handle& offsets) {
                const BoxGridBinding grids =
                    box_grid_binding(origin, spacing, shape, offsets);
                const BoxGridSpec geometry = grids.geometry();
                {
                    py::gil_scoped_release release;
                    box_fft.prepare(geometry);
                }
            },
            py::arg("origin"), py::arg("spacing"), py::arg("shape"), py::arg("offsets"),
            "每盒 FFT plan 缓存（setup 一次）：origin/spacing/shape = (box_count·3,) C 连续 float64、"
            "offsets = (box_count+1,) int64；同值重 prepare 不重建；几何变更重建（禁静默改尺寸）；"
            "非法几何 ValueError。")
        .def_property_readonly("box_count", &BoxFft::box_count, "已 prepare 的盒数 box_count。")
        .def_property_readonly("worker_count", &BoxFft::worker_count,
                               "plan 缓存 worker 副本数（= prepare 期 OMP 最大线程数）。")
        .def_property_readonly("plan_build_count", &BoxFft::plan_build_count,
                               "累计 plan 缓存构建计数（每次实际重建 += box_count）。")
        .def_property_readonly("plan_bytes", &BoxFft::plan_bytes,
                               "plan 缓存与工作缓冲字节数（不含 FFTW 内部 plan 结构）。");

    scope.def(
        "fft_boxes_to_g",
        [](const BoxFft& box_fft, const py::handle& origin, const py::handle& spacing,
           const py::handle& shape, const py::handle& offsets, const py::handle& values,
           std::size_t nbands) -> py::array_t<Complex> {
            const BoxGridBinding grids = box_grid_binding(origin, spacing, shape, offsets);
            const BoxGridSpec geometry = grids.geometry();
            const std::size_t total_points = box_grid_total_points(grids);
            if (!py::isinstance<py::array>(values)) {
                throw py::type_error("values 必须是 numpy 数组（不接受 list，避免隐式拷贝）");
            }
            const py::array input_array = py::reinterpret_borrow<py::array>(values);
            const bool complex_input = input_array.dtype().is(py::dtype::of<Complex>());
            if (!complex_input && !input_array.dtype().is(py::dtype::of<double>())) {
                throw py::type_error(
                    "values 的 dtype 必须是 float64 或 complex128（不做隐式转换）");
            }
            py::array array = complex_input
                                  ? checked_array(values, py::dtype::of<Complex>(), "values")
                                  : checked_array(values, py::dtype::of<double>(), "values");
            require_flat_input(array, "values", nbands, total_points);
            py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, total_points);
            const std::span<Complex> output(results.mutable_data(), nbands * total_points);
            {
                py::gil_scoped_release release;
                if (complex_input) {
                    const std::span<const Complex> input(
                        static_cast<const Complex*>(array.data()), nbands * total_points);
                    fft_boxes_to_g<Complex>(box_fft, geometry, input, nbands, output);
                } else {
                    const std::span<const double> input(static_cast<const double*>(array.data()),
                                                        nbands * total_points);
                    fft_boxes_to_g<double>(box_fft, geometry, input, nbands, output);
                }
            }
            return results;
        },
        py::arg("box_fft"), py::arg("origin"), py::arg("spacing"), py::arg("shape"),
        py::arg("offsets"), py::arg("values"), py::arg("nbands"),
        "批量盒 FFT（正）：values (nbands, Σnb) float64 或 complex128 → 新分配 complex128 "
        "(nbands, Σnb)。逐盒 fftn/nb，盒内 C-order z 最快；空批 no-op；尺寸/几何不符 ValueError；"
        "入参零拷贝借用（checked_array）；OMP 盒×带并行、逐位与线程数无关；本地核（无 MPI 通信）。");

    scope.def(
        "fft_g_to_boxes",
        [](const BoxFft& box_fft, const py::handle& origin, const py::handle& spacing,
           const py::handle& shape, const py::handle& offsets, const py::handle& coeff,
           std::size_t nbands) -> py::array_t<Complex> {
            const BoxGridBinding grids = box_grid_binding(origin, spacing, shape, offsets);
            const BoxGridSpec geometry = grids.geometry();
            const std::size_t total_points = box_grid_total_points(grids);
            py::array array = checked_array(coeff, py::dtype::of<Complex>(), "coeff");
            require_flat_input(array, "coeff", nbands, total_points);
            py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, total_points);
            const std::span<const Complex> input(static_cast<const Complex*>(array.data()),
                                                 nbands * total_points);
            const std::span<Complex> output(results.mutable_data(), nbands * total_points);
            {
                py::gil_scoped_release release;
                fft_g_to_boxes<Complex>(box_fft, geometry, input, nbands, output);
            }
            return results;
        },
        py::arg("box_fft"), py::arg("origin"), py::arg("spacing"), py::arg("shape"),
        py::arg("offsets"), py::arg("coeff"), py::arg("nbands"),
        "批量盒 FFT（逆）：coeff (nbands, Σnb) complex128 → 新分配 complex128 (nbands, Σnb)。"
        "逐盒 nb·ifftn（fft_boxes_to_g 的互逆）；空批 no-op；尺寸/几何不符 ValueError；OMP 盒×带、"
        "逐位与线程数无关；本地核（无 MPI 通信）。");

    // ---- wave-22/B3（ADR-0064 D6.5，设计问 2.2 U5 / 问 2.3）：盒局域 KB-NUFFT 核 ----------
    py::class_<BoxSpectral>(
        scope, "BoxSpectral",
        "盒局域 KB 窗 NUFFT 的 RAII 句柄：setup prepare 一次建 KB 窗值表/每盒去卷积表/padded 盒"
        "FFT plan 缓存；几何/w 变更随槽作废（禁静默重建）。窗表/plan 是不透明 C++ 对象，不进 "
        "Field 数据面；padded_shapes/kernel_width/window_bytes/plan_bytes 为描述符标量元数据。")
        .def(py::init<const CommunicationDomain&>(), py::arg("comm"), py::keep_alive<1, 2>(),
             "用通讯域构造（被引用域须活过句柄，keep_alive 保证）。")
        .def_property_readonly("domain", &BoxSpectral::domain,
                               py::return_value_policy::reference_internal,
                               "所持通讯域引用（非拥有；返回同一 Python 对象）。")
        .def(
            "prepare",
            [](BoxSpectral& spectral, const py::handle& origin, const py::handle& spacing,
               const py::handle& shape, const py::handle& offsets, std::size_t kernel_width) {
                const BoxGridBinding grids =
                    box_grid_binding(origin, spacing, shape, offsets);
                const BoxGridSpec geometry = grids.geometry();
                {
                    py::gil_scoped_release release;
                    spectral.prepare(geometry, kernel_width);
                }
            },
            py::arg("origin"), py::arg("spacing"), py::arg("shape"), py::arg("offsets"),
            py::arg("kernel_width"),
            "setup 一次：按盒几何 + kernel_width 建 KB 窗值表/去卷积表/padded 盒 FFT plan；"
            "每轴 padded = max(2·n_a, 2·w) ≥ 2w；同值重 prepare 不重建；几何/w 变更重建。")
        .def_property_readonly("kernel_width", &BoxSpectral::kernel_width, "声明的 KB 窗宽 w。")
        .def_property_readonly("box_count", &BoxSpectral::box_count, "已 prepare 的盒数 box_count。")
        .def_property_readonly("worker_count", &BoxSpectral::worker_count,
                               "padded FFT worker 副本数（= prepare 期 OMP 最大线程数）。")
        .def_property_readonly("window_build_count", &BoxSpectral::window_build_count,
                               "累计窗表/去卷积表构建计数（每次实际重建 +1）。")
        .def_property_readonly("window_bytes", &BoxSpectral::window_bytes,
                               "窗值表 + 去卷积/索引表 + 暂存字节数（不含 padded plan 缓存）。")
        .def_property_readonly("plan_bytes", &BoxSpectral::plan_bytes,
                               "padded 盒 FFT plan 缓存字节数。")
        .def_property_readonly("padded_shapes",
                               [](const BoxSpectral& spectral) { return padded_shapes_array(spectral); },
                               "每盒 padded 形状 (box_count, 3) int64（每轴 ≥ 2w）。");

    scope.def(
        "spread_g_to_boxes",
        [](const BoxSpectral& spectral, const py::handle& origin, const py::handle& spacing,
           const py::handle& shape, const py::handle& offsets, const py::handle& coefficients,
           std::size_t nbands, std::size_t ng, const py::handle& g_vectors) -> py::array_t<Complex> {
            const BoxGridBinding grids = box_grid_binding(origin, spacing, shape, offsets);
            const BoxGridSpec geometry = grids.geometry();
            const std::size_t total_points = box_grid_total_points(grids);
            py::array coeff_array = checked_array(coefficients, py::dtype::of<Complex>(), "coefficients");
            require_flat_input(coeff_array, "coefficients", nbands, ng);
            py::array g_array = checked_array(g_vectors, py::dtype::of<double>(), "g_vectors");
            if (g_array.ndim() != 2 || g_array.shape(1) != 3 ||
                static_cast<std::size_t>(g_array.shape(0)) != ng) {
                throw py::value_error("g_vectors 必须是 (ng, 3) 的 float64 数组（G+k，Bohr⁻¹）");
            }
            py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, total_points);
            const std::span<const Complex> input(static_cast<const Complex*>(coeff_array.data()),
                                                 nbands * ng);
            const std::span<const double> g_values(static_cast<const double*>(g_array.data()),
                                                   3U * ng);
            const std::span<Complex> output(results.mutable_data(), nbands * total_points);
            {
                py::gil_scoped_release release;
                spread_g_to_boxes(spectral, geometry, input, nbands, ng, g_values, output);
            }
            return results;
        },
        py::arg("box_spectral"), py::arg("origin"), py::arg("spacing"), py::arg("shape"),
        py::arg("offsets"), py::arg("coefficients"), py::arg("nbands"), py::arg("ng"),
        py::arg("g_vectors"),
        "type-2 NUFFT：全局 G 系数 (nbands, ng) complex128 → 新分配盒自有格点值 (nbands, Σnb) "
        "complex128（ψ_b(r_p)=Σ_G c·exp(+iG·r_p)，无 1/√Ω，与 W4 spectral_sum 同相位约定）。"
        "g_vectors = (ng, 3) float64（G+k，Bohr⁻¹）；KB 窗 spreading + padded 盒 IFFT + 去卷积；"
        "公度/非公度 G 均可（声明接口后开）；空批 no-op；ng=0 输出全零；尺寸/几何不符 ValueError。");

    scope.def(
        "gather_boxes_to_g",
        [](const BoxSpectral& spectral, const py::handle& origin, const py::handle& spacing,
           const py::handle& shape, const py::handle& offsets, const py::handle& values,
           std::size_t nbands, std::size_t ng,
           const py::handle& g_vectors) -> py::array_t<Complex> {
            const BoxGridBinding grids = box_grid_binding(origin, spacing, shape, offsets);
            const BoxGridSpec geometry = grids.geometry();
            const std::size_t total_points = box_grid_total_points(grids);
            py::array values_array = checked_array(values, py::dtype::of<Complex>(), "values");
            require_flat_input(values_array, "values", nbands, total_points);
            py::array g_array = checked_array(g_vectors, py::dtype::of<double>(), "g_vectors");
            if (g_array.ndim() != 2 || g_array.shape(1) != 3 ||
                static_cast<std::size_t>(g_array.shape(0)) != ng) {
                throw py::value_error("g_vectors 必须是 (ng, 3) 的 float64 数组（G+k，Bohr⁻¹）");
            }
            py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, ng);
            const std::span<const Complex> input(static_cast<const Complex*>(values_array.data()),
                                                 nbands * total_points);
            const std::span<const double> g_values(static_cast<const double*>(g_array.data()),
                                                   3U * ng);
            const std::span<Complex> output(results.mutable_data(), nbands * ng);
            {
                py::gil_scoped_release release;
                gather_boxes_to_g(spectral, geometry, input, nbands, ng, g_values, output);
            }
            return results;
        },
        py::arg("box_spectral"), py::arg("origin"), py::arg("spacing"), py::arg("shape"),
        py::arg("offsets"), py::arg("values"), py::arg("nbands"), py::arg("ng"),
        py::arg("g_vectors"),
        "type-1 NUFFT（spread_g_to_boxes 的离散伴随）：盒值 (nbands, Σnb) complex128 → 新分配 G "
        "系数 (nbands, ng) complex128；满足 ⟨spread(c), v⟩ = ⟨c, gather(v)⟩（离散伴随恒等式）。");

}

} // namespace adm::binding
