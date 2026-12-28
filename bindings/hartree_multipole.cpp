#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "adm/scf/hartree_multipole.h"
#include "bindings.h"
#include "span_bridge.h"

namespace py = pybind11;

namespace adm::binding {
namespace {

// dtype 精确 + C 连续 + 维度校验（输入方向零拷贝；非连续/错 dtype 一律抛异常，不静默拷贝）。
py::array require_array(const py::handle& object, const py::dtype& element, const char* name,
                        int dimensions) {
    py::array array = checked_array(object, element, name);
    if (array.ndim() != dimensions) {
        throw py::value_error(std::string(name) + " 的维度必须为 " + std::to_string(dimensions) +
                              "，实际 " + std::to_string(array.ndim()));
    }
    return array;
}

py::array_t<double> calc_hartree_multipole_sr(const py::handle& points_object,
                                              const py::handle& centers_object,
                                              const py::handle& table_object,
                                              const py::handle& r_v_object,
                                              const py::handle& coeffs_object, int l_max,
                                              double cutoff_radius, double background_constant, int chunk_size) {
    py::array points = require_array(points_object, py::dtype::of<double>(), "points", 2);
    if (points.shape(1) != 3) {
        throw py::value_error("points 形状须为 (point_count, 3)");
    }
    py::array centers = require_array(centers_object, py::dtype::of<double>(), "centers", 2);
    if (centers.shape(1) != 3) {
        throw py::value_error("centers 形状须为 (center_count, 3)");
    }
    py::array table =
        require_array(table_object, py::dtype::of<std::int64_t>(), "center_table_idx", 1);
    if (table.size() != centers.shape(0)) {
        throw py::value_error("center_table_idx 长度须等于中心数");
    }
    py::array r_v = require_array(r_v_object, py::dtype::of<double>(), "r_v", 1);
    if (r_v.size() < 2) {
        throw py::value_error("r_v 至少需 2 个节点");
    }
    if (l_max < 0) {
        throw py::value_error("l_max 必须 >= 0");
    }
    if (chunk_size < 1) {
        throw py::value_error("chunk_size 必须为正整数");
    }
    py::array coeffs = require_array(coeffs_object, py::dtype::of<double>(), "coeffs", 4);
    const std::size_t side = static_cast<std::size_t>(l_max) + 1U;
    const std::size_t channel_count = side * side;
    if (coeffs.shape(1) != static_cast<py::ssize_t>(channel_count)) {
        throw py::value_error("coeffs 第二维必须等于 (l_max+1)^2");
    }
    if (coeffs.shape(2) != r_v.shape(0) - 1) {
        throw py::value_error("coeffs 第三维必须等于 n_rv − 1");
    }
    if (coeffs.shape(3) != 4) {
        throw py::value_error("coeffs 第四维必须等于 4（三次样条系数）");
    }
    if (coeffs.shape(0) < 1) {
        throw py::value_error("coeffs 至少需 1 张表");
    }
    const py::ssize_t point_count = points.shape(0);
    py::array_t<double> result(std::vector<py::ssize_t>{point_count});
    {
        py::gil_scoped_release release;
        adm::calc_hartree_multipole_sr(
            {static_cast<const double*>(points.data()), static_cast<std::size_t>(points.size())},
            {static_cast<const double*>(centers.data()),
             static_cast<std::size_t>(centers.size())},
            {static_cast<const std::int64_t*>(table.data()),
             static_cast<std::size_t>(table.size())},
            {static_cast<const double*>(r_v.data()), static_cast<std::size_t>(r_v.size())},
            {static_cast<const double*>(coeffs.data()), static_cast<std::size_t>(coeffs.size())},
            l_max, cutoff_radius, background_constant, static_cast<std::size_t>(chunk_size),
            {result.mutable_data(), static_cast<std::size_t>(point_count)});
    }
    return result;
}

} // namespace

void expose_hartree_multipole(py::module_& scope) {
    scope.def("calc_hartree_multipole_sr", &calc_hartree_multipole_sr, py::arg("points"),
              py::arg("centers"), py::arg("center_table_idx"), py::arg("r_v"), py::arg("coeffs"),
              py::arg("l_max"), py::arg("r_cut"), py::arg("c_bg"), py::arg("chunk_size") = 1024);
}

} // namespace adm::binding
