#include "adm/scf/quadratic_contract.h"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "adm/math/cubic_spline.h"
#include "adm/parallel/communication_domain.h"
#include "adm/pw/box_cache.h"
#include "adm/pw/box_spectral.h"
#include "adm/pw/grid_interpolate.h"
#include "adm/scf/box_force.h"
#include "adm/scf/forces.h"
#include "span_bridge.h"

namespace py = pybind11;

namespace adm::binding {
namespace {

using Complex = std::complex<double>;

std::vector<std::span<const double>> parse_blocks(const py::handle& block_data,
                                                  std::span<const std::size_t> offsets) {
    py::array data = checked_array(block_data, py::dtype::of<double>(), "block_data");
    if (data.ndim() != 1 || offsets.size() < 2U || offsets[0] != 0U) {
        throw py::value_error("block_data 须为 1-D float64，block_offsets 首项须为 0");
    }
    std::size_t total = 0U;
    std::vector<std::span<const double>> blocks;
    blocks.reserve(offsets.size() - 1U);
    for (std::size_t block = 0; block + 1U < offsets.size(); ++block) {
        if (offsets[block + 1U] < offsets[block]) {
            throw py::value_error("block_offsets 须非降");
        }
        const std::size_t width = offsets[block + 1U] - offsets[block];
        blocks.push_back({static_cast<const double*>(data.data()) + total, width * width});
        total += width * width;
    }
    if (total != static_cast<std::size_t>(data.size())) {
        throw py::value_error("block_data 长度与 block_offsets 块宽平方和不一致");
    }
    return blocks;
}

std::vector<std::size_t> parse_offsets(const py::handle& object) {
    py::array array = checked_array(object, py::dtype::of<std::int64_t>(), "block_offsets");
    if (array.ndim() != 1) {
        throw py::value_error("block_offsets 必须是一维 int64 数组");
    }
    std::vector<std::size_t> offsets;
    offsets.reserve(static_cast<std::size_t>(array.size()));
    for (const std::int64_t* item = static_cast<const std::int64_t*>(array.data());
         item != static_cast<const std::int64_t*>(array.data()) + array.size(); ++item) {
        if (*item < 0) {
            throw py::value_error("block_offsets 不得为负");
        }
        offsets.push_back(static_cast<std::size_t>(*item));
    }
    return offsets;
}

// 角动量通道表：list[int] 或 None（空表 ⇒ 纯径向档）；非整数元素显式拒绝。
std::vector<int> parse_channel_angular(const py::handle& object) {
    std::vector<int> angular;
    if (object.is_none()) {
        return angular;
    }
    for (const py::handle& item : py::reinterpret_borrow<py::sequence>(object)) {
        if (!py::isinstance<py::int_>(item)) {
            throw py::type_error("channel_angular 须为整数列表（每通道 l ≥ 0）");
        }
        angular.push_back(py::cast<int>(item));
    }
    return angular;
}

} // namespace

// ADR-0085 A3.3 G-C/G-D：去算符语义通用收缩原语（零 KB/UPF 依赖，normalization 显式透传）。
void expose_generic(py::module_& scope) {
    scope.def(
        "calc_quadratic_form_value",
        [](py::handle projection, py::handle block_data, py::handle block_offsets,
           py::handle band_weights, double normalization) {
            py::array projection_array = checked_array(projection, py::dtype::of<Complex>(), "projection");
            if (projection_array.ndim() != 2) {
                throw py::value_error("projection 须为 (nband, rank) complex128");
            }
            const std::size_t rank = static_cast<std::size_t>(projection_array.shape(1));
            const std::size_t band_count = static_cast<std::size_t>(projection_array.shape(0));
            std::vector<std::size_t> offsets = parse_offsets(block_offsets);
            if (offsets.empty() || offsets.back() != rank) {
                throw py::value_error("block_offsets 末项须等于 projection 的 rank");
            }
            const std::vector<std::span<const double>> blocks = parse_blocks(block_data, offsets);
            const std::span<const double> weights =
                const_flat_span<double>(band_weights, "band_weights", band_count);
            py::array_t<double> energy = zeroed_array<double>(1);
            BoxForceStatus status;
            {
                py::gil_scoped_release release;
                status = calc_quadratic_form_value(
                    {static_cast<const Complex*>(projection_array.data()), static_cast<std::size_t>(projection_array.size())}, blocks, offsets,
                    weights, normalization, {energy.mutable_data(), 1U});
            }
            if (status != BoxForceStatus::OK) {
                throw py::value_error("calc_quadratic_form_value 输入非法（status=" +
                                      std::to_string(static_cast<int>(status)) + "）");
            }
            return energy.at(0);
        },
        py::arg("projection"), py::arg("block_data"), py::arg("block_offsets"),
        py::arg("band_weights"), py::arg("normalization") = 1.0,
        "通用二次型能量 normalization·Σ_n f_n Re(A_n† D A_n)：block_data 为逐块行主序平铺，"
        "block_offsets 为长 nblocks+1 的列偏移前缀和（首 0 末 rank）。");

    scope.def(
        "calc_quadratic_force_contraction",
        [](py::handle projection, py::handle projection_gradient, py::handle block_data,
           py::handle block_offsets, py::handle atom_of_column, py::handle band_weights,
           double normalization, std::size_t natom, std::size_t ncomp) {
            py::array projection_array = checked_array(projection, py::dtype::of<Complex>(), "projection");
            py::array gradient_array =
                checked_array(projection_gradient, py::dtype::of<Complex>(), "projection_gradient");
            if (projection_array.ndim() != 2 || gradient_array.ndim() != 3) {
                throw py::value_error("projection 须 (nband, rank)，projection_gradient 须 "
                                      "(nband, rank, ncomp)");
            }
            const std::size_t band_count = static_cast<std::size_t>(projection_array.shape(0));
            const std::size_t rank = static_cast<std::size_t>(projection_array.shape(1));
            if (static_cast<std::size_t>(gradient_array.shape(0)) != band_count ||
                static_cast<std::size_t>(gradient_array.shape(1)) != rank ||
                static_cast<std::size_t>(gradient_array.shape(2)) != ncomp) {
                throw py::value_error("projection_gradient 形状与 projection/ncomp 不符");
            }
            const std::vector<std::size_t> offsets = parse_offsets(block_offsets);
            if (offsets.empty() || offsets.back() != rank) {
                throw py::value_error("block_offsets 末项须等于 projection 的 rank");
            }
            const std::vector<std::span<const double>> blocks = parse_blocks(block_data, offsets);
            const std::span<const std::int32_t> columns =
                const_flat_span<std::int32_t>(atom_of_column, "atom_of_column", rank);
            const std::span<const double> weights =
                const_flat_span<double>(band_weights, "band_weights", band_count);
            py::array_t<double> force = zeroed_matrix<double>(natom, ncomp);
            BoxForceStatus status;
            {
                py::gil_scoped_release release;
                status = calc_quadratic_force_contraction(
                    {static_cast<const Complex*>(projection_array.data()), static_cast<std::size_t>(projection_array.size())},
                    {static_cast<const Complex*>(gradient_array.data()), static_cast<std::size_t>(gradient_array.size())}, blocks, offsets,
                    columns, weights, normalization, natom, {force.mutable_data(), natom * ncomp},
                    ncomp);
            }
            if (status != BoxForceStatus::OK) {
                throw py::value_error("calc_quadratic_force_contraction 输入非法（status=" +
                                      std::to_string(static_cast<int>(status)) + "）");
            }
            return force;
        },
        py::arg("projection"), py::arg("projection_gradient"), py::arg("block_data"),
        py::arg("block_offsets"), py::arg("atom_of_column"), py::arg("band_weights"),
        py::arg("normalization") = 1.0, py::arg("natom"), py::arg("ncomp") = 3U,
        "通用二次型位置/应变导数收缩（薄封装既有 C++ 核，纯本地零通信），返回 (natom, ncomp)。");

    scope.def(
        "calc_field_form_factor",
        [](py::handle atom_positions, py::handle g_cart, py::handle field_g,
           py::handle form_factor, double volume, double normalization) {
            py::array positions =
                checked_array(atom_positions, py::dtype::of<double>(), "atom_positions");
            py::array vectors = checked_array(g_cart, py::dtype::of<double>(), "g_cart");
            py::array field = checked_array(field_g, py::dtype::of<Complex>(), "field_g");
            py::array factor =
                checked_array(form_factor, py::dtype::of<Complex>(), "form_factor");
            if (positions.ndim() != 2 || positions.shape(1) != 3 || vectors.ndim() != 2 ||
                vectors.shape(1) != 3) {
                throw py::value_error("atom_positions/g_cart 须为 (n, 3) float64");
            }
            const std::size_t natom = static_cast<std::size_t>(positions.shape(0));
            const std::size_t npt = static_cast<std::size_t>(vectors.shape(0));
            if (field.ndim() != 1 || factor.ndim() != 1 ||
                static_cast<std::size_t>(field.size()) != npt ||
                static_cast<std::size_t>(factor.size()) != npt) {
                throw py::value_error("field_g/form_factor 须为长度 npt 的 1-D complex128");
            }
            py::array_t<double> force = zeroed_matrix<double>(natom, 3);
            py::array_t<double> energy = zeroed_array<double>(1);
            std::vector<double> work(3U * natom, 0.0);
            CommunicationDomain cd;
            FormFactorForceStatus status;
            {
                py::gil_scoped_release release;
                status = calc_field_form_factor(
                    cd, {static_cast<const double*>(positions.data()), 3U * natom},
                    {static_cast<const double*>(vectors.data()), 3U * npt},
                    {static_cast<const Complex*>(field.data()), npt},
                    {static_cast<const Complex*>(factor.data()), npt}, volume, normalization,
                    work, {force.mutable_data(), 3U * natom}, {energy.mutable_data(), 1U});
            }
            if (status != FormFactorForceStatus::OK) {
                throw py::value_error("calc_field_form_factor 输入非法（status=" +
                                      std::to_string(static_cast<int>(status)) + "）");
            }
            return py::make_tuple(force, energy.at(0));
        },
        py::arg("atom_positions"), py::arg("g_cart"), py::arg("field_g"),
        py::arg("form_factor"), py::arg("volume"), py::arg("normalization") = 1.0,
        "通用 G 空间形式因子力与能量（薄封装既有 C++ 核），返回 (force(natom,3), energy)。");

    // ---- wave-39/W6-3b（ADR-0085 A3.3 G-A）：任意点集紧凑 Lagrange stencil（算符中立）----
    // 薄封装 `adm::build_spherical_lagrange_stencil`（历史函数名带 spherical，输入实为任意点
    // 笛卡尔坐标 + 网格 cell，无任何球格点语义）。驻留表只含每点 24 个一维权 + 3 个基格点下标。
    scope.def(
        "build_point_stencil",
        [](py::handle points, std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
           py::handle cell) {
            py::array point_array = checked_array(points, py::dtype::of<double>(), "points");
            if (point_array.ndim() != 2 || point_array.shape(1) != 3) {
                throw py::value_error("points 须为 (npoints, 3) 的二维 float64 数组（Bohr）");
            }
            const std::size_t point_count = static_cast<std::size_t>(point_array.shape(0));
            const std::span<const double> coordinates(
                static_cast<const double*>(point_array.data()), 3U * point_count);
            const std::span<const double> cell_values =
                const_matrix_span<double>(cell, "cell", 3U, 3U);
            const std::vector<py::ssize_t> table_shape{static_cast<py::ssize_t>(point_count), 24};
            const std::vector<py::ssize_t> base_shape{static_cast<py::ssize_t>(point_count), 3};
            py::array_t<double> weights(table_shape);
            py::array_t<std::int64_t> offsets(base_shape);
            {
                py::gil_scoped_release release;
                build_spherical_lagrange_stencil(
                    coordinates, point_count, ngrid_x, ngrid_y, ngrid_z, cell_values,
                    std::span<double>(weights.mutable_data(), 24U * point_count),
                    std::span<std::int64_t>(offsets.mutable_data(), 3U * point_count));
            }
            return py::make_tuple(weights, offsets);
        },
        py::arg("points"), py::arg("ngrid_x"), py::arg("ngrid_y"), py::arg("ngrid_z"),
        py::arg("cell"),
        "任意点集 → 紧凑 Lagrange 8 节点表（薄封装 build_spherical_lagrange_stencil，无球格点语义）。\n"
        "points = (n, 3) C 连续 float64 笛卡尔坐标（Bohr）；cell = (3,3) 行主序晶格（行 = 晶格矢）；\n"
        "每轴网格点数须 ≥ 8。返回 (weights (n, 24) float64 [Lx(0..7), Ly, Lz], offsets (n, 3) int64\n"
        "基格点下标 b0)。恰在网格节点上的点退化为单权 1（节点吸附）。紧凑字节账 =\n"
        "24·n·8 + 3·n·8（不物化 512·n 平铺大表）。");

    // ---- 通用点集 gather（W）/ 精确转置 scatter（Wᵀ）：薄封装 packed 数值核 ----
    scope.def(
        "points_compact_gather",
        [](py::handle weights, py::handle base_index, py::handle grid_values,
           std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
            py::array weight_array = checked_array(weights, py::dtype::of<double>(), "weights");
            py::array base_array =
                checked_array(base_index, py::dtype::of<std::int64_t>(), "base_index");
            py::array grid_array =
                checked_array(grid_values, py::dtype::of<Complex>(), "grid_values");
            if (weight_array.size() % 24 != 0 || base_array.size() * 8 != weight_array.size()) {
                throw py::value_error("weights 长须为 24·npoints、base_index 长须为 3·npoints");
            }
            const std::size_t point_count = static_cast<std::size_t>(weight_array.size()) / 24U;
            const std::size_t npt = ngrid_x * ngrid_y * ngrid_z;
            if (grid_array.ndim() != 2 || static_cast<std::size_t>(grid_array.shape(1)) != npt) {
                throw py::value_error("grid_values 须为 (nband, ngrid_x·ngrid_y·ngrid_z)");
            }
            const std::size_t band_count = static_cast<std::size_t>(grid_array.shape(0));
            py::array_t<Complex> values = zeroed_matrix<Complex>(band_count, point_count);
            {
                py::gil_scoped_release release;
                points_compact_gather(
                    {static_cast<const double*>(weight_array.data()),
                     static_cast<std::size_t>(weight_array.size())},
                    {static_cast<const std::int64_t*>(base_array.data()),
                     static_cast<std::size_t>(base_array.size())},
                    {}, point_count, ngrid_x, ngrid_y, ngrid_z,
                    {static_cast<const Complex*>(grid_array.data()), band_count * npt},
                    band_count, {values.mutable_data(), band_count * point_count});
            }
            return values;
        },
        py::arg("weights"), py::arg("base_index"), py::arg("grid_values"), py::arg("ngrid_x"),
        py::arg("ngrid_y"), py::arg("ngrid_z"),
        "紧凑 Lagrange 表 gather（W，薄封装 adm::points_compact_gather 全 z 模式）。\n"
        "weights (n,24) / base_index (n,3)；grid_values (nband, nx·ny·nz) complex128（规范\n"
        "C-order，z 最快）；返回覆盖写点值 (nband, n)。");

    scope.def(
        "points_compact_scatter",
        [](py::handle weights, py::handle base_index, py::handle point_values,
           std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
            py::array weight_array = checked_array(weights, py::dtype::of<double>(), "weights");
            py::array base_array =
                checked_array(base_index, py::dtype::of<std::int64_t>(), "base_index");
            py::array value_array =
                checked_array(point_values, py::dtype::of<Complex>(), "point_values");
            if (weight_array.size() % 24 != 0 || base_array.size() * 8 != weight_array.size()) {
                throw py::value_error("weights 长须为 24·npoints、base_index 长须为 3·npoints");
            }
            const std::size_t point_count = static_cast<std::size_t>(weight_array.size()) / 24U;
            const std::size_t npt = ngrid_x * ngrid_y * ngrid_z;
            if (value_array.ndim() != 2 ||
                static_cast<std::size_t>(value_array.shape(1)) != point_count) {
                throw py::value_error("point_values 须为 (nband, npoints)");
            }
            const std::size_t band_count = static_cast<std::size_t>(value_array.shape(0));
            py::array_t<Complex> grid = zeroed_matrix<Complex>(band_count, npt);
            {
                py::gil_scoped_release release;
                points_compact_scatter(
                    {static_cast<const double*>(weight_array.data()),
                     static_cast<std::size_t>(weight_array.size())},
                    {static_cast<const std::int64_t*>(base_array.data()),
                     static_cast<std::size_t>(base_array.size())},
                    {}, point_count, ngrid_x, ngrid_y, ngrid_z,
                    {static_cast<const Complex*>(value_array.data()), band_count * point_count},
                    band_count, {grid.mutable_data(), band_count * npt});
            }
            return grid;
        },
        py::arg("weights"), py::arg("base_index"), py::arg("point_values"), py::arg("ngrid_x"),
        py::arg("ngrid_y"), py::arg("ngrid_z"),
        "紧凑 Lagrange 表转置 scatter（Wᵀ，薄封装 adm::points_compact_scatter 全 z 模式）。\n"
        "point_values (nband, n) → 新分配网格增量 (nband, nx·ny·nz)（核内 += 累加语义，"
        "输出零初始化）。");

    // ---- G-B（ADR-0085 A3.3）：通用基函数/径向值表与 ∇_r 梯度表（薄封装既有 C++ 核）----
    scope.def(
        "displacement_radii_unit",
        [](py::handle deltas) {
            py::array delta_array = checked_array(deltas, py::dtype::of<double>(), "deltas");
            if (delta_array.ndim() != 2 || delta_array.shape(1) != 3) {
                throw py::value_error("deltas 须为 (n, 3) 的二维 float64 数组");
            }
            const std::size_t point_count = static_cast<std::size_t>(delta_array.shape(0));
            py::array_t<double> radii = zeroed_array<double>(point_count);
            py::array_t<double> unit = zeroed_matrix<double>(point_count, 3);
            {
                py::gil_scoped_release release;
                calc_displacement_radii_unit(
                    {static_cast<const double*>(delta_array.data()), 3U * point_count},
                    {radii.mutable_data(), point_count},
                    {unit.mutable_data(), 3U * point_count});
            }
            return py::make_tuple(radii, unit);
        },
        py::arg("deltas"),
        "位移 u_p → 半径 |u_p| 与单位方向 u_p/|u_p|（零向量给零方向；薄封装既有 C++ 核）。"
        "返回 (radii (n,), unit (n, 3))。");

    scope.def(
        "radial_basis_values",
        [](const CubicSpline1D& radial_spline, py::handle channel_angular, double cutoff_radius,
           py::handle radii, py::handle unit) -> py::array_t<double> {
            const std::vector<int> angular = parse_channel_angular(channel_angular);
            py::array radius_array = checked_array(radii, py::dtype::of<double>(), "radii");
            py::array unit_array = checked_array(unit, py::dtype::of<double>(), "unit");
            if (radius_array.ndim() != 1) {
                throw py::value_error("radii 须为一维 float64 数组");
            }
            const std::size_t point_count = static_cast<std::size_t>(radius_array.size());
            const std::span<const double> radius_span(
                static_cast<const double*>(radius_array.data()), point_count);
            const std::span<const double> unit_span =
                const_flat_span<double>(unit, "unit", 3U * point_count);
            const std::size_t rows =
                angular.empty() ? 1U : beta_y_row_count(std::span<const int>(angular));
            py::array_t<double> values = zeroed_matrix<double>(rows, point_count);
            {
                py::gil_scoped_release release;
                if (angular.empty()) {
                    calc_short_box_table(radial_spline, cutoff_radius, radius_span,
                                         std::span<double>(values.mutable_data(), point_count));
                } else {
                    calc_beta_y_table(radial_spline, std::span<const int>(angular), cutoff_radius,
                                      radius_span, unit_span,
                                      std::span<double>(values.mutable_data(), rows * point_count));
                }
            }
            return values;
        },
        py::arg("radial_spline"), py::arg("channel_angular"), py::arg("cutoff_radius"),
        py::arg("radii"), py::arg("unit"),
        "通用径向/基函数值表：channel_angular 空 ⇒ 纯径向 f(r)（行数 1，r > cutoff 严格 0，"
        "薄封装 calc_short_box_table）；非空 ⇒ Σ(2l+1) 行 f(r)·Y_lm(r̂)（行序 = 通道序 → "
        "m=−l..+l，薄封装 calc_beta_y_table）。返回 (nrows, npoint)。");

    scope.def(
        "radial_basis_gradient",
        [](const CubicSpline1D& radial_spline, py::handle channel_angular, double cutoff_radius,
           py::handle radii, py::handle unit) -> py::array_t<double> {
            const std::vector<int> angular = parse_channel_angular(channel_angular);
            py::array radius_array = checked_array(radii, py::dtype::of<double>(), "radii");
            if (radius_array.ndim() != 1) {
                throw py::value_error("radii 须为一维 float64 数组");
            }
            const std::size_t point_count = static_cast<std::size_t>(radius_array.size());
            const std::span<const double> radius_span(
                static_cast<const double*>(radius_array.data()), point_count);
            const std::span<const double> unit_span =
                const_flat_span<double>(unit, "unit", 3U * point_count);
            const std::size_t rows =
                angular.empty() ? 1U : beta_y_row_count(std::span<const int>(angular));
            py::array_t<double> gradient = zeroed_matrix<double>(3U * rows, point_count);
            std::vector<double> point_major;
            {
                py::gil_scoped_release release;
                if (angular.empty()) {
                    point_major.assign(3U * point_count, 0.0);
                    calc_short_gradient_table(radial_spline, cutoff_radius, radius_span, unit_span,
                                              point_major);
                } else {
                    calc_beta_y_gradient(radial_spline, std::span<const int>(angular),
                                         cutoff_radius, radius_span, unit_span,
                                         std::span<double>(gradient.mutable_data(),
                                                           3U * rows * point_count));
                    point_major.clear();
                }
            }
            if (!point_major.empty()) {
                // 纯径向核输出 (npoint, 3) 点主序；统一重排为 (3·nrows, npoint) 行主序
                // （行 = 3·row + component），与带通道档同一布局约定（纯重排，无第二套公式）。
                double* output = gradient.mutable_data();
                for (std::size_t point = 0; point < point_count; ++point) {
                    for (std::size_t component = 0; component < 3U; ++component) {
                        output[component * point_count + point] =
                            point_major[3U * point + component];
                    }
                }
            }
            return gradient;
        },
        py::arg("radial_spline"), py::arg("channel_angular"), py::arg("cutoff_radius"),
        py::arg("radii"), py::arg("unit"),
        "通用径向/基函数 ∇_r 梯度表：channel_angular 空 ⇒ 纯径向 ∇f = (df/dr)·unit（薄封装 "
        "calc_short_gradient_table，布局重排到 (3, npoint)）；非空 ⇒ 薄封装 calc_beta_y_gradient。"
        "返回 (3·nrows, npoint)，行 = 3·table_row + component（component 0/1/2 = x/y/z）。");
}

} // namespace adm::binding
