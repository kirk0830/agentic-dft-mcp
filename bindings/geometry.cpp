#include <array>
#include <cstddef>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>

#include "adm/geometry/real_space_partition_scheme.h"
#include "adm/geometry/reciprocal_space_partition_scheme.h"

#include "bindings.h"

namespace py = pybind11;

namespace adm::binding {
namespace {

using GridPointCounts = std::array<std::size_t, 3>;
using Matrix = std::array<std::array<double, 3>, 3>;

GridPointCounts to_array3(const std::size_t values[3]) {
    return {values[0], values[1], values[2]};
}

Matrix to_matrix3(const double values[3][3]) {
    Matrix matrix{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            matrix[row][column] = values[row][column];
        }
    }
    return matrix;
}

void copy_into(double target[3][3], const Matrix& matrix) {
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            target[row][column] = matrix[row][column];
        }
    }
}

} // namespace

void expose_geometry(py::module_& scope) {
    // T001：实空间几何剖分方案（method 可选，今仅 uniform）。
    py::enum_<RealSpacePartitionMethod>(scope, "RealSpacePartitionMethod",
                                        "实空间剖分方法 tag；今仅 UNIFORM，atom_centered 后置。")
        .value("UNIFORM", RealSpacePartitionMethod::UNIFORM, "均匀网格。");

    py::class_<RealSpacePartitionScheme>(
        scope, "RealSpacePartitionScheme",
        "T001：实空间剖分**方案**描述符。静态 plain data，不带场、不带划分（那些是 T005）。"
        "长度单位 Bohr（RULES §5 原子单位）。")
        .def(py::init<>())
        .def_readwrite("method", &RealSpacePartitionScheme::method, "剖分方法 tag。")
        .def_property(
            "ngrid", [](const RealSpacePartitionScheme& scheme) { return to_array3(scheme.ngrid); },
            [](RealSpacePartitionScheme& scheme, const GridPointCounts& ngrid) {
                scheme.ngrid[0] = ngrid[0];
                scheme.ngrid[1] = ngrid[1];
                scheme.ngrid[2] = ngrid[2];
            },
            "每轴网格点数（长度必须是 3）。")
        .def_property(
            "lattice",
            [](const RealSpacePartitionScheme& scheme) { return to_matrix3(scheme.lattice); },
            [](RealSpacePartitionScheme& scheme, const Matrix& lattice) {
                copy_into(scheme.lattice, lattice);
            },
            "晶格矢量行 = a1,a2,a3（Bohr）；形状必须是 3x3。")
        .def("__repr__", [](const RealSpacePartitionScheme& scheme) {
            return "<adm.geometry.RealSpacePartitionScheme ngrid=(" +
                   std::to_string(scheme.ngrid[0]) + ", " + std::to_string(scheme.ngrid[1]) + ", " +
                   std::to_string(scheme.ngrid[2]) + ")>";
        });

    scope.def("npt", &npt, py::arg("scheme"), "实空间格点总数 = ngrid_x*ngrid_y*ngrid_z。");

    // T002：倒空间截断方案（方案与枚举分离：不持 G 列表）。
    py::class_<ReciprocalSpacePartitionScheme>(
        scope, "ReciprocalSpacePartitionScheme",
        "T002：倒空间剖分（截断）**方案**描述符。只带方案参数，不持 G 列表（那是 T003）。"
        "lattice 行 = a1,a2,a3（Bohr）；reciprocal_lattice 行 = "
        "b1,b2,b3（1/Bohr，a_i·b_j=2πδ_ij）；"
        "cutoff 单位 Hartree，判据 |G+k|²/2 ≤ cutoff。")
        .def(py::init<>())
        .def_property(
            "lattice",
            [](const ReciprocalSpacePartitionScheme& scheme) { return to_matrix3(scheme.lattice); },
            [](ReciprocalSpacePartitionScheme& scheme, const Matrix& lattice) {
                copy_into(scheme.lattice, lattice);
            },
            "晶格矢量行 = a1,a2,a3（Bohr）；形状必须是 3x3。")
        .def_property(
            "reciprocal_lattice",
            [](const ReciprocalSpacePartitionScheme& scheme) {
                return to_matrix3(scheme.reciprocal_lattice);
            },
            [](ReciprocalSpacePartitionScheme& scheme, const Matrix& reciprocal_lattice) {
                copy_into(scheme.reciprocal_lattice, reciprocal_lattice);
            },
            "倒格矢量行 = b1,b2,b3（1/Bohr）；形状必须是 3x3。")
        .def_readwrite("cutoff", &ReciprocalSpacePartitionScheme::cutoff,
                       "截断（Hartree）：|G+k|²/2 ≤ cutoff。");

    scope.def(
        "is_inside_cutoff",
        [](const ReciprocalSpacePartitionScheme& scheme, const std::array<double, 3>& g_cart) {
            const double shifted[3] = {g_cart[0], g_cart[1], g_cart[2]};
            return is_inside_cutoff(scheme, shifted);
        },
        py::arg("scheme"), py::arg("g_cart"),
        "截断判据：g_cart 是笛卡尔 (G+k)（1/Bohr），返回其动能 |G+k|²/2 是否不超 cutoff。");
}

} // namespace adm::binding
