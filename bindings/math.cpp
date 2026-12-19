#include <algorithm>
#include <cstddef>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <span>
#include <string>
#include <vector>

#include "adm/math/cubic_spline.h"

#include "bindings.h"
#include "span_bridge.h"

// ADR-0014：本 TU 只做 marshal（numpy ↔ span）与异常翻译，**一行数值都不算**——求值全部在
// `src/math/cubic_spline.cpp`（ADR-0058 D2 的「binding 层禁做数值计算」）。
namespace py = pybind11;

namespace adm::binding {
namespace {

// 一维 float64 C 连续输入（长度不限：长度契约由内核校验，dtype/C 连续由 span 桥校验）。
std::span<const double> read_vector(const py::handle& object, const char* name) {
    py::array array = checked_array(object, py::dtype::of<double>(), name);
    if (array.ndim() != 1) {
        throw py::value_error(std::string(name) + " 必须是一维数组");
    }
    return {static_cast<const double*>(array.data()), static_cast<std::size_t>(array.size())};
}

// Python 面的边界条件名（snake_case）→ C++ 枚举；未知取值抛 ValueError。
SplineBoundary parse_boundary(const std::string& name) {
    if (name == "natural") {
        return SplineBoundary::NATURAL;
    }
    if (name == "not_a_knot") {
        return SplineBoundary::NOT_A_KNOT;
    }
    throw py::value_error("boundary 须为 'natural' 或 'not_a_knot'，收到 '" + name + "'");
}

} // namespace

void expose_math(py::module_& scope) {
    py::class_<CubicSpline1D>(
        scope, "CubicSpline1D",
        "1D 三次样条（C² 分段三次多项式）：标量值，或经 vector_valued 建的多通道向量值。"
        "节点须严格递增；区间外端点一阶导线性外推。boundary='natural'（默认）或 'not_a_knot'。")
        .def(py::init([](const py::handle& nodes, const py::handle& values,
                         const std::string& boundary) {
                 return CubicSpline1D(read_vector(nodes, "nodes"), read_vector(values, "values"),
                                      parse_boundary(boundary));
             }),
             py::arg("nodes"), py::arg("values"), py::arg("boundary") = "natural",
             "按节点与函数值构造（values 与 nodes 同长）。")
        .def(
            "evaluate",
            [](const CubicSpline1D& self, const py::handle& x_new) {
                const std::span<const double> query = read_vector(x_new, "x_new");
                py::array_t<double> result = zeroed_array<double>(query.size());
                const std::span<double> output =
                    mutable_flat_span<double>(result, "result", query.size());
                {
                    py::gil_scoped_release release;
                    self.evaluate_batch(query, output);
                }
                return result;
            },
            py::arg("x_new"), "在 x_new（1-D float64）处批量求值，返回同长 float64 数组。")
        .def_static(
            "vector_valued",
            [](const py::handle& nodes, const py::handle& channels, const std::string& boundary) {
                const std::vector<std::span<const double>> channel_spans =
                    const_flat_spans<double>(channels, "channels");
                return CubicSpline1D::vector_valued(read_vector(nodes, "nodes"), channel_spans,
                                                    parse_boundary(boundary));
            },
            py::arg("nodes"), py::arg("channels"), py::arg("boundary") = "natural",
            "向量值构造：channels 为 list[1-D float64]，各通道与 nodes 同长。")
        .def(
            "evaluate_vector_batch",
            [](const CubicSpline1D& self, const py::handle& x_new) {
                const std::span<const double> query = read_vector(x_new, "x_new");
                const std::size_t channel_count = self.channel_count();
                std::vector<py::array_t<double>> arrays;
                std::vector<std::span<double>> outputs;
                arrays.reserve(channel_count);
                outputs.reserve(channel_count);
                for (std::size_t channel = 0; channel < channel_count; ++channel) {
                    arrays.push_back(zeroed_array<double>(query.size()));
                    outputs.emplace_back(
                        mutable_flat_span<double>(arrays.back(), "result", query.size()));
                }
                {
                    py::gil_scoped_release release;
                    self.evaluate_vector_batch(query, outputs);
                }
                py::list result;
                for (py::array_t<double>& array : arrays) {
                    result.append(std::move(array));
                }
                return result;
            },
            py::arg("x_new"), "逐通道批量求值，返回与通道数等长的 float64 数组（各同 x_new 长）。")
        .def_property_readonly("node_count", &CubicSpline1D::node_count, "节点数。")
        .def_property_readonly("channel_count", &CubicSpline1D::channel_count, "通道数。");

    py::class_<CubicSpline3D>(scope, "CubicSpline3D",
                              "3D 张量积三次样条：三轴各自 1D 样条（同一边界条件）的张量积，"
                              "values 为 (nx, ny, nz) C-order 展平（z 最快）；区间外逐轴线性外推。")
        .def(py::init([](const py::handle& nodes_x, const py::handle& nodes_y,
                         const py::handle& nodes_z, const py::handle& values,
                         const std::string& boundary) {
                 return CubicSpline3D(read_vector(nodes_x, "nodes_x"),
                                      read_vector(nodes_y, "nodes_y"),
                                      read_vector(nodes_z, "nodes_z"),
                                      read_vector(values, "values"), parse_boundary(boundary));
             }),
             py::arg("nodes_x"), py::arg("nodes_y"), py::arg("nodes_z"), py::arg("values"),
             py::arg("boundary") = "natural", "按三轴节点与 (nx, ny, nz) C-order 展平表构造。")
        .def(
            "evaluate",
            [](const CubicSpline3D& self, const py::handle& x_new, const py::handle& y_new,
               const py::handle& z_new) {
                const std::span<const double> query_x = read_vector(x_new, "x_new");
                const std::span<const double> query_y = read_vector(y_new, "y_new");
                const std::span<const double> query_z = read_vector(z_new, "z_new");
                if (query_y.size() != query_x.size() || query_z.size() != query_x.size()) {
                    throw py::value_error("x_new / y_new / z_new 须同长");
                }
                py::array_t<double> result = zeroed_array<double>(query_x.size());
                const std::span<double> output =
                    mutable_flat_span<double>(result, "result", query_x.size());
                {
                    py::gil_scoped_release release;
                    self.evaluate_batch(query_x, query_y, query_z, output);
                }
                return result;
            },
            py::arg("x_new"), py::arg("y_new"), py::arg("z_new"),
            "在一组点上批量求值（三个坐标数组须同长），返回同长 float64 数组。")
        .def(
            "hermite_table",
            [](const CubicSpline3D& self, std::size_t index) {
                const std::span<const double> table = self.hermite_table(index);
                py::array_t<double> result(static_cast<py::ssize_t>(table.size()));
                std::copy(table.begin(), table.end(), result.mutable_data());
                return result;
            },
            py::arg("index"),
            "第 index 张 Hermite 节点数据表（(nx,ny,nz) C-order 展平；index = bit0 ∂x + "
            "2·bit1 ∂y + 4·bit2 ∂z，0..7）返回 float64 数组副本；越界 IndexError。\n"
            "wave-22/B2a：与 build_interpolation_stencil 稀疏乘配套（table[k % 8][offset[p,k]]）。")
        .def_property_readonly("ngrid_x", &CubicSpline3D::ngrid_x, "x 轴节点数。")
        .def_property_readonly("ngrid_y", &CubicSpline3D::ngrid_y, "y 轴节点数。")
        .def_property_readonly("ngrid_z", &CubicSpline3D::ngrid_z, "z 轴节点数。")
        .def_property_readonly_static(
            "HERMITE_TABLE_COUNT",
            [](py::object) { return CubicSpline3D::HERMITE_TABLE_COUNT; },
            "Hermite 节点数据表张数（= 8）。");
}

} // namespace adm::binding
